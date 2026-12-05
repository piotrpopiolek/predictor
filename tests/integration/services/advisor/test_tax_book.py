"""Postgres book for Betclic 2.0: which coupons count, and the newest 5000."""

from __future__ import annotations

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
from predictor.models.catalog import League
from predictor.models.fixtures import Fixture, Team
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.settings import Settings
from predictor.services.advisor.sql import strategy_tax_book

_LEAGUE = 2_103_001
_HOME = 2_103_003
_AWAY = 2_103_004
_LEFT = 2_103_000_001
_RIGHT = 2_103_000_002
_NOW = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)
_NAME = "tax-book-test"
_OTHER = "tax-book-other"
_FILLERS = 5000


@pytest.mark.asyncio
async def test_strategy_tax_book_counts_recent_sandbox_coupons() -> None:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            await _clear(session)
            strategy_id, version_id = await _seed(session)
        async with factory() as session:
            book = await strategy_tax_book(session, strategy_id, _NOW)
        assert book.turnover == Decimal("45")
        assert book.ako_stake == Decimal("20")
        async with factory() as session, session.begin():
            await _fill_newer(session, version_id)
        async with factory() as session:
            capped = await strategy_tax_book(session, strategy_id, _NOW)
        assert capped.turnover == Decimal("5000")
        assert capped.ako_stake == Decimal("0")
    finally:
        async with factory() as session, session.begin():
            await _clear(session)
        await engine.dispose()


async def _seed(session) -> tuple[int, int]:
    session.add(League(id=_LEAGUE, name="tax-book", type="League"))
    session.add(Team(id=_HOME, name="Home"))
    session.add(Team(id=_AWAY, name="Away"))
    await session.flush()
    for fixture_id in (_LEFT, _RIGHT):
        session.add(
            Fixture(
                id=fixture_id,
                league_id=_LEAGUE,
                season=2026,
                home_team_id=_HOME,
                away_team_id=_AWAY,
                status_short="FT",
                date=_NOW - timedelta(days=2),
            )
        )
    strategy = AdvisorStrategy(name=_NAME, kind="llm", status="sandbox")
    other = AdvisorStrategy(name=_OTHER, kind="llm", status="sandbox")
    session.add_all((strategy, other))
    await session.flush()
    version = _version(strategy.id)
    other_version = _version(other.id)
    session.add_all((version, other_version))
    await session.flush()
    recent = _NOW - timedelta(days=1)
    old = _NOW - timedelta(days=366)
    coupons = {
        "ako": _coupon(version.id, "20", "won", recent),
        "short": _coupon(version.id, "10", "won", recent),
        "open": _coupon(version.id, "5", "open", recent),
        "lost": _coupon(version.id, "7", "lost", recent),
        "void": _coupon(version.id, "3", "void", recent),
        "proposed": _coupon(version.id, "100", "proposed", recent),
        "recommendation": _coupon(
            version.id, "50", "won", recent, mode="recommendation"
        ),
        "stale": _coupon(version.id, "9", "won", old),
        "other": _coupon(other_version.id, "80", "won", recent),
    }
    session.add_all(coupons.values())
    await session.flush()
    session.add_all(
        [
            *_legs(coupons["ako"].id, strategy.id, ("1.300", "1.200"), "won"),
            *_legs(coupons["short"].id, strategy.id, ("1.500", "1.190"), "won"),
            _leg(coupons["open"].id, strategy.id, _LEFT, "1.800", "open"),
        ]
    )
    return int(strategy.id), int(version.id)


async def _fill_newer(session, version_id: int) -> None:
    for start in range(0, _FILLERS, 500):
        session.add_all(
            [
                _coupon(version_id, "1", "won", _NOW)
                for _index in range(start, min(start + 500, _FILLERS))
            ]
        )
        await session.flush()


def _version(strategy_id: int) -> AdvisorStrategyVersion:
    return AdvisorStrategyVersion(
        strategy_id=strategy_id,
        version_no=1,
        prompt_version="p9",
        min_combined_odd=Decimal("1.350"),
        max_legs=2,
        max_minute_regulation=75,
        max_minute_extra=110,
        wait_minutes=6,
        candidate_rules=["diff2_league"],
    )


def _coupon(
    version_id: int,
    stake: str,
    status: str,
    placed_at: datetime,
    *,
    mode: str = "sandbox",
) -> AdvisorCoupon:
    return AdvisorCoupon(
        mode=mode,
        strategy_version_id=version_id,
        status=status,
        stake=Decimal(stake),
        payout_keep=Decimal("0.880"),
        placed_at=placed_at,
        combined_odd=Decimal("1.500"),
    )


def _legs(
    coupon_id: int, strategy_id: int, odds: tuple[str, str], status: str
) -> tuple[AdvisorLeg, AdvisorLeg]:
    return (
        _leg(coupon_id, strategy_id, _LEFT, odds[0], status),
        _leg(coupon_id, strategy_id, _RIGHT, odds[1], status),
    )


def _leg(
    coupon_id: int,
    strategy_id: int,
    fixture_id: int,
    odd: str,
    status: str,
) -> AdvisorLeg:
    return AdvisorLeg(
        coupon_id=coupon_id,
        strategy_id=strategy_id,
        fixture_id=fixture_id,
        mode="sandbox",
        period="regulation",
        n=2,
        odd=Decimal(odd),
        goals_home=2,
        goals_away=0,
        status=status,
    )


async def _clear(session) -> None:
    ids = select(AdvisorStrategy.id).where(AdvisorStrategy.name.in_((_NAME, _OTHER)))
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
    await _clear_fixtures(session)


async def _clear_fixtures(session) -> None:
    await session.execute(delete(Fixture).where(Fixture.id.in_((_LEFT, _RIGHT))))
    await session.execute(delete(Team).where(Team.id.in_((_HOME, _AWAY))))
    await session.execute(delete(League).where(League.id == _LEAGUE))
