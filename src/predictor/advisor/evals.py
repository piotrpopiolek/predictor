"""Local p9 eval. Calls the model. Not part of test-ci.

``--mode golden`` scores the frozen cases twice.
``--mode replay`` scores a historical sample with no future stats.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Numeric, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from predictor.constants import FINISHED_FIXTURE_STATUSES
from predictor.models.catalog import League, OddsBet, OddsLiveBet
from predictor.models.children import FixtureEvent, FixtureStatistic
from predictor.models.fixtures import Fixture
from predictor.models.odds import FixtureOdds, FixtureOddsLive
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.advisor import AdvisorSettings, LlmDecision
from predictor.schemas.settings import Settings
from predictor.services.advisor.budget import call_cost
from predictor.services.advisor.cycle import CycleCandidate
from predictor.services.advisor.domain import (
    REGULATION_OVER_UNDER,
    LineQuote,
    over_line_matches,
)
from predictor.services.advisor.evals import (
    EvalMetrics,
    ModelCall,
    brier_score,
    calibration_bias,
    decision_counts,
    describe_golden_misses,
    describe_pair_misses,
    describe_stability_misses,
    discrimination_spread,
    expected_calibration_error,
    gate_failures,
    golden_failures,
    golden_pass_rate,
    pair_failures,
    pool_label,
    simulate_portfolio,
    stability_scores,
)
from predictor.services.advisor.llm.gemini import GeminiProvider
from predictor.services.advisor.llm.protocol import ProviderError
from predictor.services.advisor.llm.schema import response_json_schema
from predictor.services.advisor.llm.validate import PricedCandidate, review_model_output
from predictor.services.advisor.prompts.cycle import render_v9_prompt

_CASES = (
    Path(__file__).resolve().parents[1] / "services" / "advisor" / "eval_cases.json"
)
_QUOTE = datetime(2026, 1, 1, tzinfo=UTC)
_CANDIDATES = 1200
_PER_POOL = 30
_HANDICAP = r"^[0-9]+([.,][0-9]+)?$"
_RULES = {
    "a": "diff2_league",
    "b": "high_o25_draw",
    "c": "favorite_losing_v2",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the p9 advisor eval.")
    parser.add_argument("--mode", choices=("golden", "replay"), required=True)
    raise SystemExit(asyncio.run(_run(parser.parse_args().mode)))


async def _run(mode: str) -> int:
    try:
        settings = AdvisorSettings()
    except ValidationError:
        print("LLM_API_KEY and token prices are required", file=sys.stderr)
        return 2
    provider = GeminiProvider(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
    )
    schema = response_json_schema(LlmDecision)
    notes: tuple[str, ...] = ()
    metrics: EvalMetrics
    if mode == "golden":
        metrics, notes = await _golden(provider, settings, schema)
    else:
        loaded = await _replay(provider, settings, schema)
        if loaded is None:
            print("replay sample is empty", file=sys.stderr)
            return 2
        metrics = loaded
    for note in notes:
        print(note)
    print(_render(metrics), end="")
    missed = gate_failures(metrics)
    if missed:
        print("no-go: " + ", ".join(missed))
        return 1
    print("go")
    return 0


async def _golden(
    provider: GeminiProvider, settings: AdvisorSettings, schema: Mapping[str, Any]
) -> tuple[EvalMetrics, tuple[str, ...]]:
    document = json.loads(_CASES.read_text(encoding="utf-8"))
    matches = document["matches"]
    first = await _score_matches(provider, settings, schema, matches)
    second = await _score_matches(provider, settings, schema, matches)
    by_id = {item.fixture_id: item for item in first}
    named = {str(spec["id"]): by_id[int(spec["fixture_id"])] for spec in matches}
    names = {int(spec["fixture_id"]): str(spec["id"]) for spec in matches}
    case_sets = [golden_failures(spec, named[str(spec["id"])]) for spec in matches]
    pair_sets = [pair_failures(spec, named) for spec in document["pairs"]]
    notes = (
        describe_golden_misses(matches, named)
        + describe_pair_misses(document["pairs"], named)
        + describe_stability_misses(first, second, names)
    )
    invalid = sum(1 for item in (*first, *second) if not item.validation_ok)
    agreement, gap = stability_scores(first, second)
    metrics = EvalMetrics(
        validation_failures=invalid,
        golden_pass_rate=golden_pass_rate(case_sets + pair_sets),
        stability_agreement=agreement,
        mean_abs_prob_diff=gap,
    )
    return metrics, notes


async def _replay(
    provider: GeminiProvider, settings: AdvisorSettings, schema: Mapping[str, Any]
) -> EvalMetrics | None:
    rows = await _load_replay()
    if not rows:
        return None
    calls: list[ModelCall] = []
    spent = Decimal("0")
    for spec in rows:
        call, cost = await _one(provider, settings, schema, spec)
        calls.append(call)
        spent += cost
    best_immediate: Decimal | None = None
    best_delayed: Decimal | None = None
    grouped: dict[str, list[ModelCall]] = {}
    for spec, call in zip(rows, calls, strict=True):
        grouped.setdefault(str(spec["strategy"]), []).append(call)
    counts = decision_counts(calls)
    print(
        "decisions:"
        f" bet={counts['bet']} wait={counts['wait']}"
        f" reject={counts['reject']} invalid={counts['invalid']}"
    )
    for label in ("a", "b", "c"):
        group = grouped.get(label, [])
        immediate = simulate_portfolio((group,), drop_delayed=False)
        delayed = simulate_portfolio((group,), drop_delayed=True)
        print(
            f"pool {label}: bets={sum(item.decision == 'bet' for item in group)}"
            f" coupons={immediate.coupons} yield={_text(immediate.yield_net)}"
            f" delayed={_text(delayed.yield_net)}"
        )
        if immediate.yield_net is None or delayed.yield_net is None:
            continue
        best_immediate = immediate.yield_net
        best_delayed = delayed.yield_net
        if best_immediate > 0 and best_delayed > 0:
            break
    return EvalMetrics(
        validation_failures=sum(1 for item in calls if not item.validation_ok),
        calibration_bias=calibration_bias(calls),
        calibration_ece=expected_calibration_error(calls),
        discrimination_spread=discrimination_spread(calls),
        brier_model=brier_score(calls, market=False),
        brier_market=brier_score(calls, market=True),
        portfolio_yield=Decimal("0") if best_immediate is None else best_immediate,
        delayed_yield=Decimal("0") if best_delayed is None else best_delayed,
        token_cost_pln=spent,
    )


async def _score_matches(
    provider: GeminiProvider,
    settings: AdvisorSettings,
    schema: Mapping[str, Any],
    matches: Sequence[Mapping[str, Any]],
) -> tuple[ModelCall, ...]:
    calls = []
    for spec in matches:
        call, _cost = await _one(provider, settings, schema, spec)
        calls.append(call)
    return tuple(calls)


async def _one(
    provider: GeminiProvider,
    settings: AdvisorSettings,
    schema: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[ModelCall, Decimal]:
    prompt, fair = _prompt(spec)
    try:
        completion = await provider.decide(
            prompt,
            timeout=float(settings.llm_timeout_seconds),
            response_schema=schema,
        )
    except ProviderError:
        return _blank(spec, fair), Decimal("0")
    cost = call_cost(
        completion.input_tokens,
        completion.output_tokens,
        completion.thoughts_tokens,
        price_input=settings.llm_price_input_pln_per_mtok,
        price_output=settings.llm_price_output_pln_per_mtok,
    )
    priced = PricedCandidate(int(spec["fixture_id"]), Decimal(str(spec["odd"])))
    verdict = review_model_output(
        completion.text,
        (priced,),
        set(),
        min_odd=Decimal("1.350"),
        max_legs=2,
        prompt_version="p9",
        contexts={int(spec["fixture_id"]): _detail(spec)},
    )
    if verdict.status != "ok" or verdict.decision is None:
        return _blank(spec, fair), cost
    chosen = next(
        item
        for item in verdict.decision.candidates
        if item.fixture_id == int(spec["fixture_id"])
    )
    hit = spec.get("hit")
    return (
        ModelCall(
            fixture_id=int(spec["fixture_id"]),
            decision=chosen.decision,
            probability=chosen.estimated_probability,
            reasons=tuple(code.value for code in chosen.reasons),
            odd=Decimal(str(spec["odd"])),
            fair_prob=fair,
            hit=hit if isinstance(hit, bool) else None,
            goals_home=int(spec["goals_home"]),
            goals_away=int(spec["goals_away"]),
            n=int(spec["goals_home"]) + int(spec["goals_away"]),
            survives_delay=bool(spec.get("survives_delay", True)),
        ),
        cost,
    )


def _prompt(spec: Mapping[str, Any]) -> tuple[str, Decimal | None]:
    odd = Decimal(str(spec["odd"]))
    under = spec.get("under_odd")
    under_odd = None if under is None else Decimal(str(under))
    fair = None
    if under_odd is not None:
        fair = LineQuote(
            odd=odd, tradable=True, captured_at=_QUOTE, under_odd=under_odd
        ).fair_probability()
    total = int(spec["goals_home"]) + int(spec["goals_away"])
    candidate = CycleCandidate(
        fixture_id=int(spec["fixture_id"]),
        period="regulation",
        goals_home=int(spec["goals_home"]),
        goals_away=int(spec["goals_away"]),
        ordinal=total + 1,
        candidate_rule=str(spec["rule"]),
        odd=odd,
        n=total,
        under_odd=under_odd,
    )
    changes = {}
    if spec.get("odd_change_10m") is not None:
        changes[candidate.fixture_id] = Decimal(str(spec["odd_change_10m"]))
    prompt, _body = render_v9_prompt(
        (candidate,),
        match_details={candidate.fixture_id: _detail(spec)},
        odd_changes=changes,
    )
    return prompt, fair


def _detail(spec: Mapping[str, Any]) -> dict[str, Any]:
    stats = {}
    second = {}
    if spec.get("shots_1h") is not None:
        stats["shots_on"] = spec["shots_1h"]
    if spec.get("shots_2h") is not None:
        second["shots_on"] = spec["shots_2h"]
    return {
        "minute": spec.get("minute"),
        "stats_available": spec.get("stats_available", False),
        "match": {
            "home_reds": spec.get("home_reds", 0),
            "away_reds": spec.get("away_reds", 0),
        },
        "stats": stats or None,
        "stats_2h": second or None,
    }


def _blank(spec: Mapping[str, Any], fair: Decimal | None) -> ModelCall:
    return ModelCall(
        fixture_id=int(spec["fixture_id"]),
        decision="reject",
        probability=Decimal("0"),
        reasons=(),
        odd=Decimal(str(spec["odd"])),
        fair_prob=fair,
        validation_ok=False,
    )


async def _load_replay() -> list[dict[str, Any]]:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    try:
        async with factory() as session:
            quotes = list(await _quotes(session))
            if not quotes:
                return []
            ids = [int(row.fixture_id) for row in quotes]
            prematch = await _prematch_over(session, ids)
            favorites = await _favorites(session, ids)
            picked = _pick_replay(quotes, prematch, favorites)
            if not picked:
                return []
            chosen = [row for _label, row in picked]
            reds, late = await _events(session, chosen)
            shots = await _shots_1h(session, [int(row.fixture_id) for row in chosen])
            unders = await _unders(session, chosen)
    finally:
        await engine.dispose()
    buckets: dict[str, list[dict[str, Any]]] = {"a": [], "b": [], "c": []}
    for label, row in picked:
        home = int(row.home_goals)
        away = int(row.away_goals)
        red = reds.get(int(row.fixture_id), (0, 0))
        buckets[label].append(
            {
                "id": f"{label}-{row.fixture_id}",
                "fixture_id": int(row.fixture_id),
                "strategy": label,
                "rule": _RULES[label],
                "minute": int(row.elapsed_minutes),
                "goals_home": home,
                "goals_away": away,
                "odd": str(row.odd),
                "under_odd": _under_text(unders, row),
                "shots_1h": shots.get(int(row.fixture_id)),
                "stats_available": int(row.fixture_id) in shots,
                "home_reds": red[0],
                "away_reds": red[1],
                "hit": int(row.full_home) + int(row.full_away) > home + away,
                "survives_delay": int(row.fixture_id) not in late,
            }
        )
    return [item for label in ("a", "b", "c") for item in buckets[label]]


async def _quotes(session: AsyncSession) -> Sequence[Any]:
    """One latest Over N+0.5 quote per finished match, newest first."""
    scored = cast(FixtureOddsLive.home_goals, Numeric(6, 1)) + cast(
        FixtureOddsLive.away_goals, Numeric(6, 1)
    )
    one_each = (
        select(
            FixtureOddsLive.fixture_id.label("fixture_id"),
            FixtureOddsLive.odd.label("odd"),
            FixtureOddsLive.handicap.label("handicap"),
            FixtureOddsLive.home_goals.label("home_goals"),
            FixtureOddsLive.away_goals.label("away_goals"),
            FixtureOddsLive.elapsed_minutes.label("elapsed_minutes"),
            FixtureOddsLive.captured_at.label("captured_at"),
            Fixture.goals_home_fulltime.label("full_home"),
            Fixture.goals_away_fulltime.label("full_away"),
            Fixture.home_team_id.label("home_team_id"),
            League.type.label("league_type"),
        )
        .join(OddsLiveBet, OddsLiveBet.id == FixtureOddsLive.bet_id)
        .join(Fixture, Fixture.id == FixtureOddsLive.fixture_id)
        .join(League, League.id == Fixture.league_id)
        .where(func.lower(OddsLiveBet.name) == REGULATION_OVER_UNDER)
        .where(func.lower(FixtureOddsLive.value_label) == "over")
        .where(FixtureOddsLive.elapsed_minutes.between(50, 75))
        .where(FixtureOddsLive.home_goals.is_not(None))
        .where(FixtureOddsLive.away_goals.is_not(None))
        .where(FixtureOddsLive.handicap.op("~")(_HANDICAP))
        .where(
            cast(func.replace(FixtureOddsLive.handicap, ",", "."), Numeric(6, 2))
            == scored + Decimal("0.5")
        )
        .where(Fixture.status_short.in_(tuple(FINISHED_FIXTURE_STATUSES)))
        .where(Fixture.goals_home_fulltime.is_not(None))
        .where(Fixture.goals_away_fulltime.is_not(None))
        .distinct(FixtureOddsLive.fixture_id)
        .order_by(FixtureOddsLive.fixture_id, FixtureOddsLive.captured_at.desc())
        .subquery()
    )
    result = await session.execute(
        select(one_each).order_by(one_each.c.captured_at.desc()).limit(_CANDIDATES)
    )
    return result.all()


def _pick_replay(
    quotes: Sequence[Any],
    prematch: Mapping[int, Decimal],
    favorites: Mapping[int, str],
) -> list[tuple[str, Any]]:
    """Keep the newest quote in each pool, and at most ``_PER_POOL`` of them."""
    counts = {"a": 0, "b": 0, "c": 0}
    picked: list[tuple[str, Any]] = []
    for row in quotes:
        home = int(row.home_goals)
        away = int(row.away_goals)
        if not over_line_matches("Over", str(row.handicap), home + away):
            continue
        label = pool_label(
            league_type=str(row.league_type or ""),
            goals_home=home,
            goals_away=away,
            minute=int(row.elapsed_minutes),
            prematch_over25=prematch.get(int(row.fixture_id)),
            favorite_trailing=_favorite_trails(row, favorites),
        )
        if label is None or counts[label] >= _PER_POOL:
            continue
        counts[label] += 1
        picked.append((label, row))
        if all(count >= _PER_POOL for count in counts.values()):
            break
    return picked


async def _prematch_over(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, Decimal]:
    rows = await session.execute(
        select(FixtureOdds.fixture_id, func.avg(FixtureOdds.odd))
        .join(OddsBet, OddsBet.id == FixtureOdds.bet_id)
        .where(FixtureOdds.fixture_id.in_(fixture_ids))
        .where(func.lower(OddsBet.name) == "goals over/under")
        .where(func.lower(FixtureOdds.value_label) == "over 2.5")
        .group_by(FixtureOdds.fixture_id)
    )
    return {
        int(fixture_id): Decimal(str(odd))
        for fixture_id, odd in rows.all()
        if odd is not None
    }


async def _events(
    session: AsyncSession, quotes: Sequence[Any]
) -> tuple[dict[int, tuple[int, int]], set[int]]:
    ids = [int(row.fixture_id) for row in quotes]
    minutes = {int(row.fixture_id): int(row.elapsed_minutes) for row in quotes}
    homes = {int(row.fixture_id): int(row.home_team_id) for row in quotes}
    rows = await session.execute(
        select(
            FixtureEvent.fixture_id,
            FixtureEvent.team_id,
            FixtureEvent.event_type,
            FixtureEvent.detail,
            FixtureEvent.minute,
        ).where(FixtureEvent.fixture_id.in_(ids))
    )
    reds: dict[int, list[int]] = {}
    late: set[int] = set()
    for fixture_id, team_id, event_type, detail, minute in rows.all():
        cutoff = minutes[int(fixture_id)]
        if int(minute) > cutoff:
            if event_type == "Goal" and int(minute) == cutoff + 1:
                late.add(int(fixture_id))
            continue
        folded = (detail or "").strip().casefold()
        if event_type == "Card" and folded in {"red card", "second yellow"}:
            side = 0 if int(team_id) == homes[int(fixture_id)] else 1
            reds.setdefault(int(fixture_id), [0, 0])[side] += 1
    return {key: (value[0], value[1]) for key, value in reds.items()}, late


async def _favorites(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, str]:
    rows = await session.execute(
        select(FixtureOdds.fixture_id, FixtureOdds.value_label, FixtureOdds.odd)
        .join(OddsBet, OddsBet.id == FixtureOdds.bet_id)
        .where(FixtureOdds.fixture_id.in_(fixture_ids))
        .where(func.lower(OddsBet.name) == "match winner")
        .where(func.lower(FixtureOdds.value_label).in_(("home", "away")))
    )
    best: dict[int, tuple[str, Decimal]] = {}
    for fixture_id, label, odd in rows.all():
        current = best.get(int(fixture_id))
        price = Decimal(str(odd))
        if current is None or price < current[1]:
            best[int(fixture_id)] = (str(label).casefold(), price)
    return {fixture_id: side for fixture_id, (side, _price) in best.items()}


def _favorite_trails(row: Any, favorites: Mapping[int, str]) -> bool:
    side = favorites.get(int(row.fixture_id))
    if side is None:
        return False
    home = int(row.home_goals)
    away = int(row.away_goals)
    if side == "home":
        return away - home == 1
    return home - away == 1


async def _shots_1h(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, int]:
    rows = await session.execute(
        select(FixtureStatistic.fixture_id, FixtureStatistic.stat_value)
        .where(FixtureStatistic.fixture_id.in_(fixture_ids))
        .where(FixtureStatistic.period == "1H")
        .where(FixtureStatistic.stat_type == "Shots on Goal")
        .where(FixtureStatistic.stat_value.is_not(None))
    )
    found: dict[int, int] = {}
    for fixture_id, value in rows.all():
        try:
            found[int(fixture_id)] = found.get(int(fixture_id), 0) + int(str(value))
        except ValueError:
            continue
    return found


def _text(value: Decimal | None) -> str:
    return "n/a" if value is None else str(value)


def _under_text(
    unders: Mapping[tuple[int, str, datetime], Decimal], row: Any
) -> str | None:
    odd = unders.get((int(row.fixture_id), str(row.handicap), row.captured_at))
    return None if odd is None else str(odd)


async def _unders(
    session: AsyncSession, rows: Sequence[Any]
) -> dict[tuple[int, str, datetime], Decimal]:
    """Under N+0.5 at the same snapshot as the chosen Over quote."""
    if not rows:
        return {}
    found = await session.execute(
        select(
            FixtureOddsLive.fixture_id,
            FixtureOddsLive.handicap,
            FixtureOddsLive.captured_at,
            FixtureOddsLive.odd,
        )
        .join(OddsLiveBet, OddsLiveBet.id == FixtureOddsLive.bet_id)
        .where(FixtureOddsLive.fixture_id.in_([int(row.fixture_id) for row in rows]))
        .where(FixtureOddsLive.captured_at.in_({row.captured_at for row in rows}))
        .where(func.lower(OddsLiveBet.name) == REGULATION_OVER_UNDER)
        .where(func.lower(FixtureOddsLive.value_label) == "under")
    )
    wanted = {(int(row.fixture_id), str(row.handicap), row.captured_at) for row in rows}
    priced: dict[tuple[int, str, datetime], Decimal] = {}
    for fixture_id, handicap, captured_at, odd in found.all():
        key = (int(fixture_id), str(handicap), captured_at)
        if key in wanted:
            priced[key] = Decimal(str(odd))
    return priced


def _render(metrics: EvalMetrics) -> str:
    fields = (
        ("validation_failures", metrics.validation_failures),
        ("golden_pass_rate", metrics.golden_pass_rate),
        ("stability_agreement", metrics.stability_agreement),
        ("mean_abs_prob_diff", metrics.mean_abs_prob_diff),
        ("calibration_bias", metrics.calibration_bias),
        ("calibration_ece", metrics.calibration_ece),
        ("discrimination_spread", metrics.discrimination_spread),
        ("brier_model", metrics.brier_model),
        ("brier_market", metrics.brier_market),
        ("portfolio_yield", metrics.portfolio_yield),
        ("delayed_yield", metrics.delayed_yield),
        ("token_cost_pln", metrics.token_cost_pln),
    )
    lines = [f"{name}: {'n/a' if value is None else value}" for name, value in fields]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
