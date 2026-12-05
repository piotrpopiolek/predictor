"""Postgres read of the latest wait, including a state settled by a later bet."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import delete, select

from predictor.models.advisor import (
    AdvisorCycle,
    AdvisorDecision,
    AdvisorStrategy,
    AdvisorStrategyVersion,
)
from predictor.models.catalog import League
from predictor.models.fixtures import Fixture, Team
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.settings import Settings
from predictor.services.advisor.sql import last_wait_evals

_LEAGUE = 2_102_001
_HOME = 2_102_003
_AWAY = 2_102_004
_FIXTURE = 2_102_000_001
_WHEN = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
_NAME = "wait-watch-test"


@pytest.mark.asyncio
async def test_last_wait_evals_keep_only_the_open_wait() -> None:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            await _clear(session)
            strategy_id = await _seed(session)
        async with factory() as session:
            marks = await last_wait_evals(session, strategy_id)
        assert (_FIXTURE, "regulation", 0, 2, 3) not in marks
        kept = marks[(_FIXTURE, "regulation", 2, 0, 3)]
        assert kept.odd == Decimal("1.480")
        assert kept.evaluated_at == _WHEN + timedelta(minutes=8)
        assert kept.reds == 1
        assert kept.attack_subs == frozenset({"70'|Home|wchodzi napastnik"})
    finally:
        async with factory() as session, session.begin():
            await _clear(session)
        await engine.dispose()


async def _seed(session) -> int:
    session.add(League(id=_LEAGUE, name="wait-watch", type="League"))
    session.add(Team(id=_HOME, name="Home"))
    session.add(Team(id=_AWAY, name="Away"))
    await session.flush()
    session.add(
        Fixture(
            id=_FIXTURE,
            league_id=_LEAGUE,
            season=2026,
            home_team_id=_HOME,
            away_team_id=_AWAY,
            status_short="2H",
            date=_WHEN,
        )
    )
    strategy = AdvisorStrategy(name=_NAME, kind="llm", status="sandbox")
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
        candidate_rules=["diff2_league"],
    )
    session.add(version)
    await session.flush()
    old = _cycle(version.id, reds=0, subs=())
    new = _cycle(
        version.id,
        reds=1,
        subs=({"clock": "70'", "team": "Home", "summary": "wchodzi napastnik"},),
    )
    session.add_all((old, new))
    await session.flush()
    session.add(
        _decision(
            strategy.id,
            old.id,
            goals_home=0,
            goals_away=2,
            decision="wait",
            odd="1.300",
            at=_WHEN,
        )
    )
    session.add(
        _decision(
            strategy.id,
            new.id,
            goals_home=0,
            goals_away=2,
            decision="bet",
            odd="1.450",
            at=_WHEN + timedelta(minutes=4),
        )
    )
    session.add(
        _decision(
            strategy.id,
            new.id,
            goals_home=2,
            goals_away=0,
            decision="wait",
            odd="1.480",
            at=_WHEN + timedelta(minutes=8),
        )
    )
    await session.flush()
    return int(strategy.id)


def _cycle(
    version_id: int, *, reds: int, subs: tuple[dict[str, str], ...]
) -> AdvisorCycle:
    return AdvisorCycle(
        strategy_version_id=version_id,
        mode="sandbox",
        provider="google",
        model="test",
        model_version="test",
        prompt_version="p9",
        prompt_text="test",
        input_json={
            "candidates": [
                {
                    "fixture_id": _FIXTURE,
                    "detail": {
                        "match": {"home_reds": reds, "away_reds": 0},
                        "attack_subs": list(subs),
                    },
                }
            ]
        },
        validation_status="ok",
        input_tokens=0,
        output_tokens=0,
        thoughts_tokens=0,
        cost_pln=Decimal("0"),
    )


def _decision(
    strategy_id: int,
    cycle_id: int,
    *,
    goals_home: int,
    goals_away: int,
    decision: str,
    odd: str,
    at: datetime,
) -> AdvisorDecision:
    return AdvisorDecision(
        cycle_id=cycle_id,
        strategy_id=strategy_id,
        fixture_id=_FIXTURE,
        period="regulation",
        goals_home=goals_home,
        goals_away=goals_away,
        ordinal=3,
        candidate_rule="diff2_league",
        decision=decision,
        reasons=["low_tempo"],
        rationale="watch",
        odd_at_eval=Decimal(odd),
        n=goals_home + goals_away,
        created_at=at,
    )


async def _clear(session) -> None:
    ids = (
        await session.scalars(
            select(AdvisorStrategy.id).where(AdvisorStrategy.name == _NAME)
        )
    ).all()
    if ids:
        version_ids = (
            await session.scalars(
                select(AdvisorStrategyVersion.id).where(
                    AdvisorStrategyVersion.strategy_id.in_(ids)
                )
            )
        ).all()
        if version_ids:
            cycle_ids = (
                await session.scalars(
                    select(AdvisorCycle.id).where(
                        AdvisorCycle.strategy_version_id.in_(version_ids)
                    )
                )
            ).all()
            if cycle_ids:
                await session.execute(
                    delete(AdvisorDecision).where(
                        AdvisorDecision.cycle_id.in_(cycle_ids)
                    )
                )
            await session.execute(
                delete(AdvisorCycle).where(
                    AdvisorCycle.strategy_version_id.in_(version_ids)
                )
            )
            await session.execute(
                delete(AdvisorStrategyVersion).where(
                    AdvisorStrategyVersion.id.in_(version_ids)
                )
            )
        await session.execute(
            delete(AdvisorDecision).where(AdvisorDecision.strategy_id.in_(ids))
        )
        await session.execute(
            delete(AdvisorStrategy).where(AdvisorStrategy.id.in_(ids))
        )
    await session.execute(delete(Fixture).where(Fixture.id == _FIXTURE))
    await session.execute(delete(Team).where(Team.id.in_((_HOME, _AWAY))))
    await session.execute(delete(League).where(League.id == _LEAGUE))
