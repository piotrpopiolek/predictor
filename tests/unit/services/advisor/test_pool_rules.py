"""Pool A/B/C shape and quote hygiene. No database."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from predictor.services.advisor.candidates import select_strategy_snapshots
from predictor.services.advisor.domain import (
    RULE_DIFF2_LEAGUE,
    RULE_FAVORITE_LOSING_V2,
    RULE_HIGH_O25_DRAW,
    RULE_TIE_DEFICIT_V2,
    LineQuote,
    Period,
    PoolFacts,
    over_odd_change,
    pool_hygiene_miss,
    pool_shape,
)
from predictor.services.advisor.sql import OverUnderRow
from predictor.services.live_board.domain import FirstLegScore, LiveMatch, PrematchOdds

NOW = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
RULES = (
    RULE_DIFF2_LEAGUE,
    RULE_HIGH_O25_DRAW,
    RULE_FAVORITE_LOSING_V2,
    RULE_TIE_DEFICIT_V2,
)


def _live(**overrides: object) -> LiveMatch:
    base = dict(
        fixture_id=1,
        country="c",
        league="l",
        round=None,
        home="H",
        away="A",
        home_logo=None,
        away_logo=None,
        goals_home=2,
        goals_away=0,
        status_short="2H",
        status_long=None,
        elapsed=68,
        extra=None,
        home_team_id=10,
        away_team_id=20,
        league_id=7,
        prematch=PrematchOdds("2.40", "3.30", "2.80", "Match Winner", "Book"),
    )
    base.update(overrides)
    return LiveMatch(**base)  # type: ignore[arg-type]


def _facts(**overrides: object) -> PoolFacts:
    base = PoolFacts(
        league_type="League",
        prematch_over25=Decimal("1.70"),
        stats_available=True,
        league_avg_goals=Decimal("2.60"),
    )
    values = dict(
        league_type=base.league_type,
        prematch_over25=base.prematch_over25,
        stats_available=base.stats_available,
        league_avg_goals=base.league_avg_goals,
        odd_change_10m=base.odd_change_10m,
    )
    values.update(overrides)
    return PoolFacts(**values)  # type: ignore[arg-type]


def _book(over: str = "1.55", under: str = "2.40", age: int = 20) -> OverUnderRow:
    captured = NOW - timedelta(seconds=age)
    return OverUnderRow(
        fixture_id=1,
        label="Over",
        handicap="2.5",
        odd=Decimal(over),
        tradable=True,
        captured_at=captured,
        home_goals=2,
        away_goals=0,
    )


def _under(odd: str = "2.40", age: int = 20) -> OverUnderRow:
    return OverUnderRow(
        fixture_id=1,
        label="Under",
        handicap="2.5",
        odd=Decimal(odd),
        tradable=True,
        captured_at=NOW - timedelta(seconds=age),
        home_goals=2,
        away_goals=0,
    )


def _select(match: LiveMatch, facts: PoolFacts, rows: tuple[OverUnderRow, ...]):
    return select_strategy_snapshots(
        (match,),
        RULES,
        facts={match.fixture_id: facts},
        quotes={match.fixture_id: rows},
        now=NOW,
    )


def test_open_league_margin_enters_pool_a() -> None:
    selected = _select(_live(), _facts(), (_book(), _under()))
    assert [item.rule for item in selected] == [RULE_DIFF2_LEAGUE]
    assert selected[0].stats_available is True
    assert selected[0].league_type == "League"


def test_cup_late_minute_and_four_goals_stay_out_of_pool_a() -> None:
    assert _select(_live(), _facts(league_type="Cup"), (_book(), _under())) == ()
    assert _select(_live(elapsed=80), _facts(), (_book(), _under())) == ()
    late = _live(goals_home=3, goals_away=1, elapsed=70)
    rows = (
        _book_at(late, "1.50"),
        _under_at(late, "2.50"),
    )
    assert _select(late, _facts(), rows) == ()


def test_high_scoring_draw_enters_only_inside_its_window() -> None:
    draw = _live(
        goals_home=1,
        goals_away=1,
        elapsed=64,
        prematch=PrematchOdds("2.10", "3.40", "3.20", "Match Winner", "Book"),
    )
    facts = _facts(prematch_over25=Decimal("1.48"))
    rows = (_book_at(draw, "1.62"), _under_at(draw, "2.25"))
    assert [item.rule for item in _select(draw, facts, rows)] == [RULE_HIGH_O25_DRAW]
    early = _live(
        fixture_id=draw.fixture_id,
        goals_home=0,
        goals_away=0,
        elapsed=52,
        prematch=draw.prematch,
    )
    early_rows = (_book_at(early, "1.40"), _under_at(early, "2.80"))
    assert _select(early, facts, early_rows) == ()
    expensive = _facts(prematch_over25=Decimal("1.70"))
    assert _select(draw, expensive, rows) == ()


def test_favorite_trailing_by_one_includes_two_one_and_requires_hygiene() -> None:
    trailing = _live(
        goals_home=1,
        goals_away=2,
        elapsed=70,
        prematch=PrematchOdds("1.55", "4.00", "5.50", "Match Winner", "Book"),
    )
    rows = (_book_at(trailing, "1.48"), _under_at(trailing, "2.55"))
    assert [item.rule for item in _select(trailing, _facts(), rows)] == [
        RULE_FAVORITE_LOSING_V2
    ]
    assert _select(trailing, _facts(stats_available=False), rows) == ()
    wide = (_book_at(trailing, "1.20"), _under_at(trailing, "1.20"))
    assert _select(trailing, _facts(), wide) == ()
    stale = (_book_at(trailing, "1.48", age=120), _under_at(trailing, "2.55", age=120))
    assert _select(trailing, _facts(), stale) == ()


def test_tie_deficit_v2_uses_the_first_leg_without_replacing_pool_a() -> None:
    level = _live(
        goals_home=1,
        goals_away=1,
        elapsed=60,
        round="Round of 16",
        leg=2,
        prematch=PrematchOdds("1.70", "3.60", "4.40", "Match Winner", "Book"),
    )
    first = FirstLegScore(home_team_id=20, away_team_id=10, goals_home=1, goals_away=0)
    rows = (_book_at(level, "1.60"), _under_at(level, "2.30"))
    selected = select_strategy_snapshots(
        (level,),
        (RULE_TIE_DEFICIT_V2,),
        facts={level.fixture_id: _facts()},
        quotes={level.fixture_id: rows},
        now=NOW,
        first_legs={level.fixture_id: first},
    )
    assert [item.rule for item in selected] == [RULE_TIE_DEFICIT_V2]


def test_legacy_board_rule_ignores_pool_hygiene() -> None:
    trailing = _live(
        goals_home=0,
        goals_away=1,
        elapsed=70,
        prematch=PrematchOdds("1.40", "4.20", "6.00", "Match Winner", "Book"),
    )
    selected = select_strategy_snapshots(
        (trailing,),
        ("favorite_losing",),
        facts={trailing.fixture_id: _facts(stats_available=False)},
        now=NOW,
    )
    assert [item.rule for item in selected] == ["favorite_losing"]
    assert selected[0].stats_available is False


def test_older_under_is_not_paired_with_a_fresh_over() -> None:
    fresh = _book(age=20)
    stale = _under(age=180)
    assert _select(_live(), _facts(), (fresh, stale)) == ()


def test_quote_book_and_recent_move() -> None:
    quote = LineQuote(
        odd=Decimal("1.50"),
        tradable=True,
        captured_at=NOW,
        under_odd=Decimal("2.50"),
    )
    assert quote.overround() == Decimal("1.0667")
    assert quote.fair_probability() == Decimal("0.6250")
    assert (
        pool_hygiene_miss(
            period=Period.REGULATION,
            status_short="2H",
            odd=Decimal("1.50"),
            under_odd=Decimal("2.50"),
            captured_at=NOW - timedelta(seconds=10),
            now=NOW,
            stats_available=True,
        )
        is None
    )
    change = over_odd_change(
        Decimal("1.70"),
        NOW,
        (
            (NOW - timedelta(minutes=8), Decimal("1.50")),
            (NOW - timedelta(minutes=2), Decimal("1.65")),
            (NOW - timedelta(minutes=20), Decimal("1.30")),
        ),
    )
    assert change == Decimal("0.200")


def test_pool_shape_rejects_unknown_rule() -> None:
    assert (
        pool_shape(
            "baseline",
            league_type="League",
            goals_home=2,
            goals_away=0,
            minute=60,
            prematch_over25=None,
            favorite_trailing=False,
            tie_deficit=False,
        )
        is False
    )


def _book_at(match: LiveMatch, odd: str, age: int = 15) -> OverUnderRow:
    total = int(match.goals_home or 0) + int(match.goals_away or 0)
    return OverUnderRow(
        fixture_id=match.fixture_id,
        label="Over",
        handicap=f"{total}.5" if total == int(total) else str(total + Decimal("0.5")),
        odd=Decimal(odd),
        tradable=True,
        captured_at=NOW - timedelta(seconds=age),
        home_goals=match.goals_home,
        away_goals=match.goals_away,
    )


def _under_at(match: LiveMatch, odd: str, age: int = 15) -> OverUnderRow:
    row = _book_at(match, odd, age)
    return OverUnderRow(
        fixture_id=row.fixture_id,
        label="Under",
        handicap=row.handicap,
        odd=row.odd,
        tradable=True,
        captured_at=row.captured_at,
        home_goals=row.home_goals,
        away_goals=row.away_goals,
    )
