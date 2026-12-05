"""Postgres reads for the p9 match context: Over 2.5, league goals, half stats."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from predictor.models.catalog import Bookmaker, League, OddsBet
from predictor.models.children import FixtureStatistic
from predictor.models.fixtures import Fixture, Team
from predictor.models.odds import FixtureOdds
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.settings import Settings
from predictor.services.live_board import LiveMatch
from predictor.services.match_detail.sql import (
    _league_avg_goals,
    _prematch_over25,
    _stats_by_period,
)

_LEAGUE = 2_101_001
_THIN_LEAGUE = 2_101_002
_HOME = 2_101_003
_AWAY = 2_101_004
_LIVE = 2_101_000_001
_QUIET = 2_101_000_002
_FUTURE = 2_101_000_003
_SAME_KICK = 2_101_000_004
_NOT_STARTED = 2_101_000_005
_AET = 2_101_000_006
_HISTORY = 2_101_000_100
_THIN_HISTORY = 2_101_000_200
_BET = 2_101_010
_DECOY_BET = 2_101_011
_BOOK_A = 2_101_020
_BOOK_B = 2_101_021
_HISTORY_COUNT = 49
_THIN_COUNT = 49
_KICKOFF = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
_PAST = datetime(2024, 6, 1, tzinfo=UTC)


@pytest.mark.asyncio
async def test_llm_context_reads_over25_league_goals_and_half_stats() -> None:
    engine = make_async_engine(Settings())
    factory = make_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            await _clear(session)
            await _seed(session)
        async with factory() as session:
            live = _view(_LIVE, _LEAGUE, kickoff=_KICKOFF)
            quiet = _view(_QUIET, _THIN_LEAGUE, kickoff=_KICKOFF)
            assert await _prematch_over25(session, _LIVE) == "1.50"
            assert await _prematch_over25(session, _QUIET) is None
            assert await _league_avg_goals(session, live) == "2.96"
            assert await _league_avg_goals(session, quiet) is None
            assert await _league_avg_goals(session, _view(_LIVE, _LEAGUE)) == "3.19"
            full, first, second = await _stats_by_period(session, live)
        assert [(row.stat_type, row.home, row.away) for row in full] == [
            ("Shots on Goal", "6", "2"),
            ("Fouls", None, "3"),
        ]
        assert [(row.stat_type, row.home, row.away) for row in first] == [
            ("Shots on Goal", "4", "1")
        ]
        assert [(row.stat_type, row.home, row.away) for row in second] == [
            ("expected_goals", "0.65", "0.10")
        ]
    finally:
        async with factory() as session, session.begin():
            await _clear(session)
        await engine.dispose()


def _view(
    fixture_id: int, league_id: int, *, kickoff: datetime | None = None
) -> LiveMatch:
    return LiveMatch(
        fixture_id=fixture_id,
        country="",
        league="",
        round=None,
        home="Home",
        away="Away",
        home_logo=None,
        away_logo=None,
        goals_home=2,
        goals_away=0,
        status_short="2H",
        status_long=None,
        elapsed=60,
        extra=None,
        home_team_id=_HOME,
        away_team_id=_AWAY,
        league_id=league_id,
        season=2026,
        kickoff=kickoff,
    )


async def _seed(session: AsyncSession) -> None:
    session.add(League(id=_LEAGUE, name="llm-context", type="League"))
    session.add(League(id=_THIN_LEAGUE, name="llm-context-thin", type="League"))
    session.add(Team(id=_HOME, name="Home"))
    session.add(Team(id=_AWAY, name="Away"))
    session.add(Bookmaker(id=_BOOK_A, name="llm-a"))
    session.add(Bookmaker(id=_BOOK_B, name="llm-b"))
    session.add(OddsBet(id=_BET, name="Goals Over/Under"))
    session.add(OddsBet(id=_DECOY_BET, name="Match Goals"))
    await session.flush()
    session.add(_match(_LIVE, _LEAGUE, "2H", _KICKOFF))
    session.add(_match(_QUIET, _THIN_LEAGUE, "2H", _KICKOFF))
    session.add(
        _match(_FUTURE, _LEAGUE, "FT", _KICKOFF + timedelta(days=1), home=5, away=5)
    )
    session.add(_match(_SAME_KICK, _LEAGUE, "FT", _KICKOFF, home=4, away=4))
    session.add(_match(_NOT_STARTED, _LEAGUE, "NS", _PAST, home=9, away=9))
    session.add(_match(_AET, _LEAGUE, "AET", _PAST, home=1, away=0))
    for index in range(_HISTORY_COUNT):
        session.add(_match(_HISTORY + index, _LEAGUE, "FT", _PAST, home=2, away=1))
    for index in range(_THIN_COUNT):
        session.add(
            _match(_THIN_HISTORY + index, _THIN_LEAGUE, "FT", _PAST, home=0, away=0)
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
        FixtureOdds(
            fixture_id=_LIVE,
            bookmaker_id=_BOOK_B,
            bet_id=_BET,
            value_label="Over 2.50",
            odd=Decimal("9.990"),
        )
    )
    session.add_all(
        [
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_HOME,
                stat_type="Shots on Goal",
                stat_value="6",
                period="FT",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_AWAY,
                stat_type="Shots on Goal",
                stat_value="2",
                period="FT",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_HOME,
                stat_type="Fouls",
                stat_value="",
                period="FT",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_AWAY,
                stat_type="Fouls",
                stat_value=" 3 ",
                period="FT",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_HOME,
                stat_type="Shots on Goal",
                stat_value="4",
                period="1H",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_AWAY,
                stat_type="Shots on Goal",
                stat_value="1",
                period="1H",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_HOME,
                stat_type="expected_goals",
                stat_value="0.65",
                period="2H",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_AWAY,
                stat_type="expected_goals",
                stat_value="0.10",
                period="2H",
            ),
            FixtureStatistic(
                fixture_id=_LIVE,
                team_id=_HOME,
                stat_type="Shots on Goal",
                stat_value="99",
                period="ET",
            ),
        ]
    )


def _match(
    fixture_id: int,
    league_id: int,
    status: str,
    kickoff: datetime,
    *,
    home: int | None = None,
    away: int | None = None,
) -> Fixture:
    return Fixture(
        id=fixture_id,
        league_id=league_id,
        season=2026,
        home_team_id=_HOME,
        away_team_id=_AWAY,
        status_short=status,
        date=kickoff,
        goals_home_fulltime=home,
        goals_away_fulltime=away,
    )


async def _clear(session: AsyncSession) -> None:
    history = [_HISTORY + index for index in range(_HISTORY_COUNT)]
    thin = [_THIN_HISTORY + index for index in range(_THIN_COUNT)]
    fixtures = [
        _LIVE,
        _QUIET,
        _FUTURE,
        _SAME_KICK,
        _NOT_STARTED,
        _AET,
        *history,
        *thin,
    ]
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
