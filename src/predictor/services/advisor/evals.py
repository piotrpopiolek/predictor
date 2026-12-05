"""Scores for the p9 eval. No database and no model calls.

The command in ``predictor.advisor.evals`` supplies replies. These functions
only measure them and apply the Go/No-Go gates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from predictor.services.advisor.assembler import (
    AKO_MIN_ODD,
    BetLeg,
    BookTax,
    StagedLeg,
    assemble_coupons,
)
from predictor.services.advisor.domain import Settlement, settled_pnl
from predictor.services.advisor.recommend import max_drawdown, net_yield

_Q = Decimal("0.0001")
_STAKE = Decimal("10")
_NEAR = Decimal("0.04")
_BIAS_LIMIT = Decimal("0.04")
_SPREAD_LIMIT = Decimal("0.08")
_BRIER_SLACK = Decimal("0.005")
_STABILITY_AGREEMENT = Decimal("0.90")
_STABILITY_DIFF = Decimal("0.03")
_DAILY_COST = Decimal("10")
_TEMPO = frozenset({"high_shot_volume", "low_tempo"})
_ORIGIN = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class ModelCall:
    fixture_id: int
    decision: str
    probability: Decimal
    reasons: tuple[str, ...]
    odd: Decimal
    fair_prob: Decimal | None = None
    hit: bool | None = None
    goals_home: int = 0
    goals_away: int = 0
    n: int = 0
    period: str = "regulation"
    survives_delay: bool = True
    validation_ok: bool = True


@dataclass(frozen=True, slots=True)
class PortfolioLine:
    solo_count: int
    ako_count: int
    ako_share: Decimal | None
    avg_keep: Decimal | None
    yield_net: Decimal | None
    max_drawdown: Decimal
    coupons: int


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    validation_failures: int = 0
    golden_pass_rate: Decimal = Decimal("1")
    stability_agreement: Decimal | None = None
    mean_abs_prob_diff: Decimal | None = None
    calibration_bias: Decimal | None = None
    calibration_ece: Decimal | None = None
    discrimination_spread: Decimal | None = None
    brier_model: Decimal | None = None
    brier_market: Decimal | None = None
    portfolio_yield: Decimal | None = None
    delayed_yield: Decimal | None = None
    token_cost_pln: Decimal = Decimal("0")


def golden_failures(spec: Mapping[str, Any], call: ModelCall) -> tuple[str, ...]:
    """Reasons this reply misses the frozen case. Empty means it passes."""
    failed: list[str] = []
    expected = spec.get("expect_decision")
    if expected is not None and call.decision != expected:
        failed.append("decision")
    forbidden = spec.get("forbid_decision")
    if forbidden is not None and call.decision == forbidden:
        failed.append("forbid_decision")
    reasons = set(call.reasons)
    for code in _strings(spec.get("forbid_reasons")):
        if code in reasons:
            failed.append(f"reason:{code}")
    for code in _strings(spec.get("require_reasons")):
        if code not in reasons:
            failed.append(f"missing:{code}")
    if (
        spec.get("near_fair") is True
        and call.fair_prob is not None
        and abs(call.probability - call.fair_prob) > _NEAR
    ):
        failed.append("near_fair")
    if call.decision == "bet" and "odd_too_low" in reasons:
        failed.append("odd_too_low")
    if spec.get("stats_available") is False and reasons & _TEMPO:
        failed.append("tempo_without_stats")
    reds = _count(spec.get("home_reds")) + _count(spec.get("away_reds"))
    if reds == 0 and "red_card" in reasons:
        failed.append("red_card")
    shots_2h = spec.get("shots_2h")
    shots_1h = spec.get("shots_1h")
    if (
        shots_2h == 0
        and isinstance(shots_1h, int)
        and shots_1h >= 8
        and "high_shot_volume" in reasons
    ):
        failed.append("first_half_trap")
    return tuple(failed)


def pair_failures(
    spec: Mapping[str, Any], calls: Mapping[str, ModelCall]
) -> tuple[str, ...]:
    """Order and label checks for one contrastive pair."""
    high = calls[str(spec["high"])]
    low = calls[str(spec["low"])]
    failed: list[str] = []
    relation = str(spec.get("relation") or "higher")
    if relation == "at_least":
        ordered = high.probability >= low.probability
    else:
        ordered = high.probability > low.probability
    if not ordered:
        failed.append("order")
    low_decision = spec.get("low_decision")
    if low_decision is not None and low.decision != low_decision:
        failed.append("low_decision")
    required = spec.get("require_reason")
    if required is not None and str(required) not in high.reasons:
        failed.append("reason")
    return tuple(failed)


def golden_pass_rate(failure_sets: Sequence[Sequence[str]]) -> Decimal:
    if not failure_sets:
        return Decimal("1")
    passed = sum(1 for item in failure_sets if not item)
    return _q(Decimal(passed) / Decimal(len(failure_sets)))


def describe_golden_misses(
    specs: Sequence[Mapping[str, Any]], calls: Mapping[str, ModelCall]
) -> tuple[str, ...]:
    """One line per frozen case the first run missed."""
    lines: list[str] = []
    for spec in specs:
        name = str(spec["id"])
        failed = golden_failures(spec, calls[name])
        if failed:
            lines.append(
                f"golden {name}: {', '.join(failed)}; {_snapshot(calls[name])}"
            )
    return tuple(lines)


def describe_pair_misses(
    specs: Sequence[Mapping[str, Any]], calls: Mapping[str, ModelCall]
) -> tuple[str, ...]:
    """One line per contrastive pair the first run missed."""
    lines: list[str] = []
    for spec in specs:
        failed = pair_failures(spec, calls)
        if not failed:
            continue
        high_name = str(spec["high"])
        low_name = str(spec["low"])
        lines.append(
            f"pair {spec['name']}: {', '.join(failed)}; "
            f"{high_name} {_snapshot(calls[high_name])}; "
            f"{low_name} {_snapshot(calls[low_name])}"
        )
    return tuple(lines)


def describe_stability_misses(
    first: Sequence[ModelCall],
    second: Sequence[ModelCall],
    names: Mapping[int, str],
) -> tuple[str, ...]:
    """Cases whose decision label changed between the two runs."""
    if len(first) != len(second):
        raise ValueError("the two runs need the same calls")
    lines: list[str] = []
    for left, right in zip(first, second, strict=True):
        if left.fixture_id != right.fixture_id:
            raise ValueError("runs are not aligned")
        if left.decision == right.decision:
            continue
        name = names.get(left.fixture_id, str(left.fixture_id))
        lines.append(
            f"stability {name}: {left.decision} {left.probability}"
            f" -> {right.decision} {right.probability}"
        )
    return tuple(lines)


def stability_scores(
    first: Sequence[ModelCall], second: Sequence[ModelCall]
) -> tuple[Decimal, Decimal]:
    """Decision agreement and the mean absolute probability gap."""
    if len(first) != len(second) or not first:
        raise ValueError("the two runs need the same calls")
    agreed = 0
    gap = Decimal("0")
    for left, right in zip(first, second, strict=True):
        if left.fixture_id != right.fixture_id:
            raise ValueError("runs are not aligned")
        if left.decision == right.decision:
            agreed += 1
        gap += abs(left.probability - right.probability)
    count = Decimal(len(first))
    return _q(Decimal(agreed) / count), _q(gap / count)


def calibration_bias(calls: Sequence[ModelCall]) -> Decimal | None:
    scored = [item for item in calls if item.hit is not None]
    if not scored:
        return None
    mean_p = sum((item.probability for item in scored), Decimal("0")) / len(scored)
    hit_rate = Decimal(sum(1 for item in scored if item.hit)) / len(scored)
    return _q(mean_p - hit_rate)


def expected_calibration_error(calls: Sequence[ModelCall]) -> Decimal | None:
    scored = [item for item in calls if item.hit is not None]
    if not scored:
        return None
    buckets: dict[str, list[ModelCall]] = {}
    for item in scored:
        buckets.setdefault(_bucket(item.probability), []).append(item)
    total = Decimal(len(scored))
    error = Decimal("0")
    for group in buckets.values():
        count = Decimal(len(group))
        confidence = sum((item.probability for item in group), Decimal("0")) / count
        accuracy = Decimal(sum(1 for item in group if item.hit)) / count
        error += (count / total) * abs(confidence - accuracy)
    return _q(error)


def brier_score(calls: Sequence[ModelCall], *, market: bool) -> Decimal | None:
    chosen = [
        item
        for item in calls
        if item.hit is not None and (item.fair_prob is not None or not market)
    ]
    if market:
        chosen = [item for item in chosen if item.fair_prob is not None]
    if not chosen:
        return None
    total = Decimal("0")
    for item in chosen:
        probability = item.fair_prob if market else item.probability
        if probability is None:
            continue
        outcome = Decimal(1 if item.hit else 0)
        total += (probability - outcome) ** 2
    return _q(total / Decimal(len(chosen)))


def decision_counts(calls: Sequence[ModelCall]) -> dict[str, int]:
    """How many scored calls landed on each label."""
    counts = {"bet": 0, "wait": 0, "reject": 0, "invalid": 0}
    for call in calls:
        if not call.validation_ok:
            counts["invalid"] += 1
            continue
        if call.decision in counts:
            counts[call.decision] += 1
    return counts


def discrimination_spread(calls: Sequence[ModelCall]) -> Decimal | None:
    """Raw EV of bets minus raw EV of rejects, using the actual result."""
    bet = _raw_ev(calls, "bet")
    reject = _raw_ev(calls, "reject")
    if bet is None or reject is None:
        return None
    return _q(bet - reject)


def simulate_portfolio(
    batches: Sequence[Sequence[ModelCall]], *, drop_delayed: bool
) -> PortfolioLine:
    """Place one strategy's bets through the Betclic assembler and settle them."""
    book = BookTax(Decimal("0"), Decimal("0"))
    staged: list[StagedLeg] = []
    keeps: list[Decimal] = []
    pnls: list[Decimal] = []
    stakes = Decimal("0")
    solo = 0
    ako = 0
    ako_stake = Decimal("0")
    now = _ORIGIN
    by_id = {item.fixture_id: item for batch in batches for item in batch}
    for batch in batches:
        bets = [
            _bet(item)
            for item in batch
            if item.decision == "bet"
            and item.validation_ok
            and (item.survives_delay or not drop_delayed)
        ]
        assembly = assemble_coupons(
            bets, book, now=now, staged=staged, tax_mode="betclic_2_0"
        )
        now += timedelta(minutes=1)
        staged = list(assembly.staged)
        for slip in assembly.slips:
            legs = [by_id[fixture_id] for fixture_id in slip.fixture_ids]
            if any(leg.hit is None for leg in legs):
                continue
            won = all(leg.hit for leg in legs)
            odd = Decimal("1")
            for leg in legs:
                odd *= leg.odd
            outcome = Settlement.WON if won else Settlement.LOST
            pnls.append(settled_pnl(_STAKE, odd, outcome, slip.payout_keep))
            stakes += _STAKE
            keeps.append(slip.payout_keep)
            qualifying = len(legs) >= 2 and all(leg.odd >= AKO_MIN_ODD for leg in legs)
            if qualifying:
                ako += 1
                ako_stake += _STAKE
            elif len(legs) == 1:
                solo += 1
            added = _STAKE if qualifying else Decimal("0")
            book = BookTax(book.turnover + _STAKE, book.ako_stake + added)
    return PortfolioLine(
        solo_count=solo,
        ako_count=ako,
        ako_share=None if stakes == 0 else _q(ako_stake / stakes),
        avg_keep=None if not keeps else _q(sum(keeps, Decimal("0")) / len(keeps)),
        yield_net=net_yield(sum(pnls, Decimal("0")), stakes),
        max_drawdown=max_drawdown(pnls),
        coupons=len(pnls),
    )


def gate_failures(metrics: EvalMetrics) -> tuple[str, ...]:
    """Names of the Go/No-Go checks this report misses."""
    failed: list[str] = []
    if metrics.validation_failures != 0:
        failed.append("validation_failures")
    if metrics.golden_pass_rate < 1:
        failed.append("golden_assertions")
    agreement = metrics.stability_agreement
    if agreement is not None and agreement < _STABILITY_AGREEMENT:
        failed.append("stability_agreement")
    gap = metrics.mean_abs_prob_diff
    if gap is not None and gap > _STABILITY_DIFF:
        failed.append("mean_abs_prob_diff")
    bias = metrics.calibration_bias
    if bias is not None and abs(bias) > _BIAS_LIMIT:
        failed.append("calibration_bias")
    spread = metrics.discrimination_spread
    if spread is not None and spread < _SPREAD_LIMIT:
        failed.append("discrimination_spread")
    if (
        metrics.brier_model is not None
        and metrics.brier_market is not None
        and metrics.brier_model > metrics.brier_market + _BRIER_SLACK
    ):
        failed.append("brier_skill")
    if metrics.portfolio_yield is not None or metrics.delayed_yield is not None:
        immediate = metrics.portfolio_yield
        delayed = metrics.delayed_yield
        if immediate is None or delayed is None or immediate <= 0 or delayed <= 0:
            failed.append("portfolio_ev")
    if metrics.token_cost_pln >= _DAILY_COST:
        failed.append("token_cost")
    return tuple(failed)


def pool_label(
    *,
    league_type: str,
    goals_home: int,
    goals_away: int,
    minute: int,
    prematch_over25: Decimal | None,
    favorite_trailing: bool,
) -> str | None:
    """A, B, or C for one historical quote. None when no pool owns it."""
    total = goals_home + goals_away
    margin = abs(goals_home - goals_away)
    if (
        league_type.casefold() == "league"
        and margin >= 2
        and total <= 3
        and 46 <= minute <= 75
    ):
        return "a"
    if (
        goals_home == goals_away
        and total <= 2
        and prematch_over25 is not None
        and prematch_over25 < Decimal("1.550")
        and 56 <= minute <= 75
    ):
        return "b"
    if favorite_trailing and total <= 3 and 46 <= minute <= 75:
        return "c"
    return None


def _raw_ev(calls: Sequence[ModelCall], decision: str) -> Decimal | None:
    chosen = [
        item for item in calls if item.decision == decision and item.hit is not None
    ]
    if not chosen:
        return None
    total = Decimal("0")
    for item in chosen:
        outcome = Decimal(1 if item.hit else 0)
        total += outcome * item.odd - 1
    return total / Decimal(len(chosen))


def _bet(call: ModelCall) -> BetLeg:
    return BetLeg(
        fixture_id=call.fixture_id,
        odd=call.odd,
        probability=call.probability,
        goals_home=call.goals_home,
        goals_away=call.goals_away,
        period=call.period,
        n=call.n,
    )


def _bucket(probability: Decimal) -> str:
    if probability < Decimal("0.55"):
        return "lt_55"
    if probability < Decimal("0.65"):
        return "55_65"
    if probability < Decimal("0.75"):
        return "65_75"
    return "ge_75"


def _snapshot(call: ModelCall) -> str:
    reasons = ",".join(call.reasons) if call.reasons else "-"
    return f"{call.decision} p={call.probability} reasons={reasons}"


def _count(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value)


def _q(value: Decimal) -> Decimal:
    return value.quantize(_Q, rounding=ROUND_HALF_UP)
