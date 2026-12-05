"""One tick places A, B and C coupons without touching the live books."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import delete, select

from predictor.models.advisor import (
    AdvisorCoupon,
    AdvisorCycle,
    AdvisorDecision,
    AdvisorGraphCheckpoint,
    AdvisorLangfuseOutbox,
    AdvisorLeg,
    AdvisorStrategy,
    AdvisorStrategyVersion,
)
from predictor.models.catalog import League, OddsLiveBet
from predictor.models.children import FixtureStatistic
from predictor.models.fixtures import Fixture, Team
from predictor.models.odds import FixtureOddsLive
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.advisor import AdvisorSettings
from predictor.schemas.settings import Settings
from predictor.services.advisor.llm.protocol import LlmCompletion
from predictor.services.advisor.tick import CandidateWindow, run_tick
from predictor.services.live_board.domain import LiveMatch, PrematchOdds

_NOW = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)
_LEAGUE = 2_104_001
_HOME = 2_104_011
_AWAY = 2_104_012
_DIFF_HOME = 2_104_000_101
_DIFF_AWAY = 2_104_000_102
_FAV = 2_104_000_103
_HISTORY = 2_104_000_104
_BET = 2_104_201
_FIXTURES = (_DIFF_HOME, _DIFF_AWAY, _FAV, _HISTORY)
_NAMES = ("pool-tick-a", "pool-tick-b", "pool-tick-c")
_RULES = {
    "pool-tick-a": ["diff2_league"],
    "pool-tick-b": ["diff2_league", "high_o25_draw"],
    "pool-tick-c": ["favorite_losing_v2", "tie_deficit_v2"],
}


class _Bets:
    provider_name = "google"
    model = "gemini-4-hydrogen"

    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []

    async def decide(
        self, prompt: str, *, timeout: float, response_schema: object
    ) -> LlmCompletion:
        self.calls += 1
        self.prompts.append(prompt)
        payload = json.loads(prompt.split("Candidates: ", 1)[1])
        candidates = [
            {
                "fixture_id": item["fixture_id"],
                "decision": "bet",
                "estimated_probability": "0.80",
                "confidence": "0.50",
                "reasons": ["favorite_pressure"],
                "rationale": "the chance is above the no-vig price",
            }
            for item in payload["candidates"]
        ]
        return LlmCompletion(
            text=json.dumps({"candidates": candidates, "coupons": []}),
            provider=self.provider_name,
            model=self.model,
            model_version="gemini-4-hydrogen",
            input_tokens=20,
            output_tokens=20,
            thoughts_tokens=0,
        )


def _settings() -> AdvisorSettings:
    return AdvisorSettings(
        llm_api_key="secret-key-value",
        llm_price_input_pln_per_mtok=Decimal("6.00"),
        llm_price_output_pln_per_mtok=Decimal("30.00"),
        advisor_debounce_seconds=20,
        advisor_tax_mode="betclic_2_0",
    )


def _match(
    fixture_id: int,
    goals_home: int,
    goals_away: int,
    elapsed: int,
    prematch: PrematchOdds,
) -> LiveMatch:
    return LiveMatch(
        fixture_id=fixture_id,
        country="Poland",
        league="Pool Tick",
        round=None,
        home="Home",
        away="Away",
        home_logo=None,
        away_logo=None,
        goals_home=goals_home,
        goals_away=goals_away,
        status_short="2H",
        status_long=None,
        elapsed=elapsed,
        extra=None,
        home_team_id=_HOME,
        away_team_id=_AWAY,
        league_id=_LEAGUE,
        prematch=prematch,
    )


@pytest.mark.asyncio
async def test_parallel_pool_tick_places_ako_and_taxed_solo() -> None:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    provider = _Bets()
    window = CandidateWindow()
    extra: dict[int, CandidateWindow] = {}
    even = PrematchOdds("2.40", "3.20", "2.80", "Match Winner", "Book")
    short = PrematchOdds("1.40", "4.50", "7.00", "Match Winner", "Book")
    matches = [
        _match(_DIFF_HOME, 2, 0, 60, even),
        _match(_DIFF_AWAY, 0, 2, 62, even),
        _match(_FAV, 0, 1, 58, short),
    ]
    try:
        async with factory() as session, session.begin():
            await _clear(session)
            await _seed(session)
        kwargs = {
            "only_strategy_ids": frozenset(await _strategy_ids(factory)),
            "live_matches": matches,
            "extra_windows": extra,
        }
        assert (
            await run_tick(
                engine, factory, provider, _settings(), window, _NOW, **kwargs
            )
            is False
        )
        assert provider.calls == 0
        assert (
            await run_tick(
                engine,
                factory,
                provider,
                _settings(),
                window,
                _NOW + timedelta(seconds=20),
                **kwargs,
            )
            is True
        )
        assert provider.calls == 3
        assert all("fair_prob_pct" in prompt for prompt in provider.prompts)
        async with factory() as session:
            placed = await _open_legs(session)
            cycles = await _cycle_status(session)
        assert cycles == {
            "pool-tick-a": "ok",
            "pool-tick-b": "ok",
            "pool-tick-c": "ok",
        }
        assert placed["pool-tick-a"][0] == Decimal("1.000")
        assert placed["pool-tick-a"][1] == {_DIFF_HOME, _DIFF_AWAY}
        assert placed["pool-tick-b"][0] == Decimal("1.000")
        assert placed["pool-tick-b"][1] == {_DIFF_HOME, _DIFF_AWAY}
        assert placed["pool-tick-c"][0] == Decimal("0.940")
        assert placed["pool-tick-c"][1] == {_FAV}
        assert (
            await run_tick(
                engine,
                factory,
                provider,
                _settings(),
                window,
                _NOW + timedelta(seconds=40),
                **kwargs,
            )
            is False
        )
        assert provider.calls == 3
        async with factory() as session:
            again = await _open_legs(session)
        assert again == placed
    finally:
        async with factory() as session, session.begin():
            await _clear(session)
        await engine.dispose()


async def _strategy_ids(factory) -> set[int]:
    async with factory() as session:
        rows = (
            await session.scalars(
                select(AdvisorStrategy.id).where(AdvisorStrategy.name.in_(_NAMES))
            )
        ).all()
    return {int(row) for row in rows}


async def _open_legs(session) -> dict[str, tuple[Decimal, set[int]]]:
    rows = (
        await session.execute(
            select(
                AdvisorStrategy.name,
                AdvisorCoupon.id,
                AdvisorCoupon.payout_keep,
                AdvisorLeg.fixture_id,
            )
            .join(
                AdvisorStrategyVersion,
                AdvisorStrategyVersion.id == AdvisorCoupon.strategy_version_id,
            )
            .join(
                AdvisorStrategy,
                AdvisorStrategy.id == AdvisorStrategyVersion.strategy_id,
            )
            .join(AdvisorLeg, AdvisorLeg.coupon_id == AdvisorCoupon.id)
            .where(AdvisorStrategy.name.in_(_NAMES))
            .where(AdvisorCoupon.status == "open")
        )
    ).all()
    found: dict[str, tuple[Decimal, set[int], set[int]]] = {}
    for name, coupon_id, keep, fixture_id in rows:
        keep_value, fixtures, coupons = found.get(
            str(name), (Decimal(keep), set(), set())
        )
        fixtures.add(int(fixture_id))
        coupons.add(int(coupon_id))
        found[str(name)] = (keep_value, fixtures, coupons)
    return {
        name: (keep, fixtures)
        for name, (keep, fixtures, coupons) in found.items()
        if len(coupons) == 1
    }


async def _cycle_status(session) -> dict[str, str]:
    rows = (
        await session.execute(
            select(AdvisorStrategy.name, AdvisorCycle.validation_status)
            .join(
                AdvisorStrategyVersion,
                AdvisorStrategyVersion.id == AdvisorCycle.strategy_version_id,
            )
            .join(
                AdvisorStrategy,
                AdvisorStrategy.id == AdvisorStrategyVersion.strategy_id,
            )
            .where(AdvisorStrategy.name.in_(_NAMES))
        )
    ).all()
    return {str(name): str(status) for name, status in rows}


async def _seed(session) -> None:
    session.add(League(id=_LEAGUE, name="pool-tick", type="League"))
    session.add(Team(id=_HOME, name="Home"))
    session.add(Team(id=_AWAY, name="Away"))
    session.add(OddsLiveBet(id=_BET, name="Over/Under Line"))
    await session.flush()
    captured = _NOW - timedelta(seconds=20)
    quotes = (
        (_DIFF_HOME, 2, 0, "2.5", "1.550", "2.500"),
        (_DIFF_AWAY, 0, 2, "2.5", "1.550", "2.500"),
        (_FAV, 0, 1, "1.5", "1.800", "2.100"),
    )
    for fixture_id, home_goals, away_goals, _line, _over, _under in quotes:
        session.add(
            Fixture(
                id=fixture_id,
                league_id=_LEAGUE,
                season=2026,
                home_team_id=_HOME,
                away_team_id=_AWAY,
                status_short="2H",
                elapsed_minutes=60,
                goals_home=home_goals,
                goals_away=away_goals,
                date=_NOW,
            )
        )
    session.add(
        Fixture(
            id=_HISTORY,
            league_id=_LEAGUE,
            season=2026,
            home_team_id=_HOME,
            away_team_id=_AWAY,
            status_short="FT",
            date=_NOW - timedelta(days=3),
        )
    )
    await session.flush()
    for fixture_id, home_goals, away_goals, line, over, under in quotes:
        session.add(
            FixtureStatistic(
                fixture_id=fixture_id,
                team_id=_HOME,
                stat_type="Shots on Goal",
                stat_value="4",
                period="FT",
            )
        )
        for label, price in (("Over", over), ("Under", under)):
            session.add(
                FixtureOddsLive(
                    fixture_id=fixture_id,
                    bet_id=_BET,
                    value_label=label,
                    handicap=line,
                    odd=Decimal(price),
                    home_goals=home_goals,
                    away_goals=away_goals,
                    captured_at=captured,
                )
            )
    await session.flush()
    versions: dict[str, AdvisorStrategyVersion] = {}
    for name in _NAMES:
        strategy = AdvisorStrategy(name=name, kind="llm", status="sandbox")
        session.add(strategy)
        await session.flush()
        version = AdvisorStrategyVersion(
            strategy_id=strategy.id,
            version_no=1,
            prompt_version="p9",
            min_combined_odd=Decimal("1.350"),
            max_legs=2,
            max_minute_regulation=75,
            max_minute_extra=110,
            wait_minutes=6,
            candidate_rules=list(_RULES[name]),
        )
        session.add(version)
        versions[name] = version
    await session.flush()
    taxed = versions["pool-tick-c"]
    # Void stake counts toward the 1000 PLN tax threshold and leaves the
    # 500 PLN sandbox bankroll intact, so the next solo can still be placed.
    coupon = AdvisorCoupon(
        mode="sandbox",
        strategy_version_id=taxed.id,
        status="void",
        stake=Decimal("1001.00"),
        payout_keep=Decimal("0.880"),
        placed_at=_NOW - timedelta(days=1),
        combined_odd=Decimal("1.500"),
    )
    session.add(coupon)
    await session.flush()
    session.add(
        AdvisorLeg(
            coupon_id=coupon.id,
            strategy_id=taxed.strategy_id,
            fixture_id=_HISTORY,
            mode="sandbox",
            period="regulation",
            n=1,
            odd=Decimal("1.500"),
            goals_home=1,
            goals_away=0,
            status="void",
        )
    )


async def _clear(session) -> None:
    ids = select(AdvisorStrategy.id).where(AdvisorStrategy.name.in_(_NAMES))
    version_ids = select(AdvisorStrategyVersion.id).where(
        AdvisorStrategyVersion.strategy_id.in_(ids)
    )
    coupon_ids = select(AdvisorCoupon.id).where(
        AdvisorCoupon.strategy_version_id.in_(version_ids)
    )
    cycle_ids = select(AdvisorCycle.id).where(
        AdvisorCycle.strategy_version_id.in_(version_ids)
    )
    await session.execute(
        delete(AdvisorLeg).where(AdvisorLeg.coupon_id.in_(coupon_ids))
    )
    await session.execute(delete(AdvisorLeg).where(AdvisorLeg.strategy_id.in_(ids)))
    await session.execute(
        delete(AdvisorCoupon).where(AdvisorCoupon.strategy_version_id.in_(version_ids))
    )
    await session.execute(
        delete(AdvisorDecision).where(AdvisorDecision.cycle_id.in_(cycle_ids))
    )
    await session.execute(
        delete(AdvisorDecision).where(AdvisorDecision.strategy_id.in_(ids))
    )
    await session.execute(
        delete(AdvisorGraphCheckpoint).where(
            AdvisorGraphCheckpoint.cycle_id.in_(cycle_ids)
        )
    )
    await session.execute(
        delete(AdvisorLangfuseOutbox).where(
            AdvisorLangfuseOutbox.cycle_id.in_(cycle_ids)
        )
    )
    await session.execute(
        delete(AdvisorCycle).where(AdvisorCycle.strategy_version_id.in_(version_ids))
    )
    await session.execute(
        delete(AdvisorStrategyVersion).where(
            AdvisorStrategyVersion.strategy_id.in_(ids)
        )
    )
    await session.execute(delete(AdvisorStrategy).where(AdvisorStrategy.id.in_(ids)))
    await session.execute(
        delete(FixtureStatistic).where(FixtureStatistic.fixture_id.in_(_FIXTURES))
    )
    await session.execute(
        delete(FixtureOddsLive).where(FixtureOddsLive.fixture_id.in_(_FIXTURES))
    )
    await session.execute(delete(Fixture).where(Fixture.id.in_(_FIXTURES)))
    await session.execute(delete(Team).where(Team.id.in_((_HOME, _AWAY))))
    await session.execute(delete(League).where(League.id == _LEAGUE))
    await session.execute(delete(OddsLiveBet).where(OddsLiveBet.id == _BET))
