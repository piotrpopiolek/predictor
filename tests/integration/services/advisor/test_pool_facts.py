"""Postgres reads behind pool facts: league, Over 2.5, stats, goal average."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import delete

from predictor.models.catalog import Bookmaker, League, OddsBet
from predictor.models.children import FixtureStatistic
from predictor.models.fixtures import Fixture, Team
from predictor.models.odds import FixtureOdds
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.settings import Settings
from predictor.services.advisor.sql import load_pool_facts

_LEAGUE = 2_100_001
_THIN_LEAGUE = 2_100_002
_HOME = 2_100_003
_AWAY = 2_100_004
_LIVE = 2_100_000_001
_QUIET = 2_100_000_002
_FUTURE = 2_100_000_003
_HISTORY = 2_100_000_100
_THIN_HISTORY = 2_100_000_200
_BET = 2_100_010
_DECOY_BET = 2_100_011
_BOOK_A = 2_100_020
_BOOK_B = 2_100_021
_SAMPLE = 50
_THIN = 49
_NOW = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
_PAST = datetime(2024, 6, 1, tzinfo=UTC)


@pytest.mark.asyncio
async def test_pool_facts_read_league_price_stats_and_goal_average() -> None:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            await _clear(session)
            await _seed(session)
        async with factory() as session:
            facts = await load_pool_facts(session, (_LIVE, _QUIET), now=_NOW)
        live = facts[_LIVE]
        quiet = facts[_QUIET]
        assert live.league_type == "League"
        assert live.prematch_over25 == Decimal("1.500")
        assert live.stats_available is True
        assert live.league_avg_goals == Decimal("3.00")
        assert quiet.league_type == "Cup"
        assert quiet.prematch_over25 is None
        assert quiet.stats_available is False
        assert quiet.league_avg_goals is None
    finally:
        async with factory() as session, session.begin():
            await _clear(session)
        await engine.dispose()


async def _seed(session) -> None:
    session.add(League(id=_LEAGUE, name="pool-facts", type="League"))
    session.add(League(id=_THIN_LEAGUE, name="pool-facts-thin", type="Cup"))
    session.add(Team(id=_HOME, name="Home"))
    session.add(Team(id=_AWAY, name="Away"))
    session.add(Bookmaker(id=_BOOK_A, name="pool-a"))
    session.add(Bookmaker(id=_BOOK_B, name="pool-b"))
    session.add(OddsBet(id=_BET, name="Goals Over/Under"))
    session.add(OddsBet(id=_DECOY_BET, name="Match Goals"))
    await session.flush()
    session.add(_match(_LIVE, _LEAGUE, "2H", _NOW))
    session.add(_match(_QUIET, _THIN_LEAGUE, "2H", _NOW))
    session.add(
        _match(
            _FUTURE,
            _LEAGUE,
            "FT",
            _NOW + timedelta(days=1),
            fulltime_home=5,
            fulltime_away=5,
        )
    )
    for index in range(_SAMPLE):
        session.add(
            _match(
                _HISTORY + index,
                _LEAGUE,
                "FT",
                _PAST,
                fulltime_home=2,
                fulltime_away=1,
            )
        )
    for index in range(_THIN):
        session.add(
            _match(
                _THIN_HISTORY + index,
                _THIN_LEAGUE,
                "FT",
                _PAST,
                fulltime_home=0,
                fulltime_away=0,
            )
        )
    await session.flush()
    for book_id, price in ((_BOOK_A, "1.400"), (_BOOK_B, "1.600")):
        session.add(
            FixtureOdds(
                fixture_id=_LIVE,
                bookmaker_id=book_id,
                bet_id=_BET,
                value_label="Over 2.5",
                odd=Decimal(price),
            )
        )
    session.add(
        FixtureOdds(
            fixture_id=_LIVE,
            bookmaker_id=_BOOK_A,
            bet_id=_DECOY_BET,
            value_label="Over 2.5",
            odd=Decimal("9.990"),
        )
    )
    session.add(
        FixtureStatistic(
            fixture_id=_LIVE,
            team_id=_HOME,
            stat_type="Shots on Goal",
            stat_value="6",
            period="FT",
        )
    )
    session.add(
        FixtureStatistic(
            fixture_id=_QUIET,
            team_id=_HOME,
            stat_type="Shots on Goal",
            stat_value="9",
            period="1H",
        )
    )
    session.add(
        FixtureStatistic(
            fixture_id=_QUIET,
            team_id=_HOME,
            stat_type="Shots on Goal",
            stat_value="",
            period="FT",
        )
    )
    session.add(
        FixtureStatistic(
            fixture_id=_QUIET,
            team_id=_AWAY,
            stat_type="Yellow Cards",
            stat_value="2",
            period="FT",
        )
    )


def _match(
    fixture_id: int,
    league_id: int,
    status: str,
    kickoff: datetime,
    *,
    fulltime_home: int | None = None,
    fulltime_away: int | None = None,
) -> Fixture:
    return Fixture(
        id=fixture_id,
        league_id=league_id,
        season=2026,
        home_team_id=_HOME,
        away_team_id=_AWAY,
        status_short=status,
        date=kickoff,
        goals_home_fulltime=fulltime_home,
        goals_away_fulltime=fulltime_away,
    )


async def _clear(session) -> None:
    history = [_HISTORY + index for index in range(_SAMPLE)]
    thin = [_THIN_HISTORY + index for index in range(_THIN)]
    fixtures = [_LIVE, _QUIET, _FUTURE, *history, *thin]
    await session.execute(
        delete(FixtureStatistic).where(FixtureStatistic.fixture_id.in_(fixtures))
    )
    await session.execute(
        delete(FixtureOdds).where(FixtureOdds.fixture_id.in_(fixtures))
    )
    await session.execute(delete(Fixture).where(Fixture.id.in_(fixtures)))
    await session.execute(delete(Team).where(Team.id.in_((_HOME, _AWAY))))
    await session.execute(delete(League).where(League.id.in_((_LEAGUE, _THIN_LEAGUE))))
    await session.execute(delete(OddsBet).where(OddsBet.id.in_((_BET, _DECOY_BET))))
    await session.execute(delete(Bookmaker).where(Bookmaker.id.in_((_BOOK_A, _BOOK_B))))
