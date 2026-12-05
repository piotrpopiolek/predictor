from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from html import escape

import pytest

from predictor.services.lineup_strength import LineupStrength
from predictor.services.live_board import (
    LiveMatch,
    NextGoalOdds,
    PrematchOdds,
    TeamGoalForm,
)
from predictor.services.match_detail import (
    DetailEvent,
    DetailH2H,
    DetailPlayer,
    DetailStat,
    GroupTable,
    MatchDetail,
    StandingSlot,
    _goal_price,
    _lineup_strength,
    _live_markets,
    _none_odd,
    _over_odd,
    _snapshot_includes_match,
    build_group_table,
    read_goal_price,
    recent_attack_changes,
    select_display_markets,
)
from predictor.services.match_detail.sql import (
    _league_avg_goals,
    _prematch_over25,
    _stats_by_period,
)
from predictor.ui import render_match_html, render_match_missing


def _detail() -> MatchDetail:
    match = LiveMatch(
        fixture_id=42,
        country="Iran",
        league="Azadegan League",
        round="Regular Season - 2",
        home="Mes Kerman",
        away="Saipa",
        home_logo=None,
        away_logo=None,
        goals_home=0,
        goals_away=1,
        status_short="2H",
        status_long="Second Half",
        elapsed=90,
        extra=1,
        venue="Shahid Bahonar Stadium",
        venue_city="Kerman",
        ht_home=0,
        ht_away=1,
        home_formation="4-4-2",
        away_formation="4-3-3",
        prematch=PrematchOdds("2.10", "3.20", "3.40", "Match Winner", "Bet365"),
        form_home=TeamGoalForm(5, 0.4, 40.0),
        prediction_pct_home=45.0,
        prediction_pct_away=28.0,
    )
    return MatchDetail(
        match=match,
        events=(DetailEvent(55, None, "away", "Goal", "Normal Goal", "Saipa", None),),
        stats=(DetailStat("Posiadanie", "48%", "52%", stat_type="Ball Possession"),),
        home_xi=(DetailPlayer("Ali", 9, "F", True),),
        away_xi=(DetailPlayer("Reza", 10, "M", True),),
        home_bench=(),
        away_bench=(DetailPlayer("Omid", 17, None, False),),
        advice="Double chance : Saipa or draw",
        expected_home="1.1",
        expected_away="1.4",
        pct_draw="27%",
        comparison=(("Forma", "40%", "60%"),),
        h2h=(DetailH2H("2026-05-01", "Saipa", "Mes Kerman", "1–0"),),
        form_results=(
            (
                "Mes Kerman",
                (DetailH2H("2019-08-14", "Jubilo Iwata", "Vanraure Hachinohe", "6–0"),),
            ),
        ),
    )


def test_match_detail_as_dict_covers_match_page_sections() -> None:
    payload = _detail().as_dict()
    assert payload["match"]["fixture_id"] == 42
    assert payload["match"]["prediction_pct_home"] == 45.0
    assert payload["stats"][0]["label"] == "Posiadanie"
    assert payload["events"][0]["type"] == "Goal"
    assert payload["home_xi"][0]["name"] == "Ali"
    assert payload["away_bench"][0]["number"] == 17
    assert payload["advice"] == "Double chance : Saipa or draw"
    assert payload["expected_home"] == "1.1"
    assert payload["comparison"][0]["label"] == "Forma"
    assert payload["h2h"][0]["score"] == "1–0"
    assert payload["form_results"][0]["team"] == "Mes Kerman"
    assert payload["table"] is None
    assert payload["markets"] == []
    assert payload["goal_price"] is None


def test_match_detail_as_llm_dict_drops_low_signal_sections() -> None:
    detail = _detail()
    detail = replace(
        detail,
        events=(
            DetailEvent(55, None, "away", "Goal", "Normal Goal", "Saipa", None),
            DetailEvent(60, None, "home", "subst", None, "Ali", "Omid"),
            DetailEvent(70, None, "home", "Card", "Yellow Card", "Ali", None),
            DetailEvent(80, 1, "home", "Goal", "Penalty", "Ali", None),
        ),
        stats=(
            DetailStat("Posiadanie", "48%", "52%", stat_type="Ball Possession"),
            DetailStat("Strzały celne", "5", "1", stat_type="Shots on Goal"),
            DetailStat("Faule", "10", "8", stat_type="Fouls"),
        ),
        home_strength=LineupStrength(label="silny", note="ignored", missing=("X",)),
    )
    payload = detail.as_llm_dict()
    assert "table" not in payload
    assert "markets" not in payload
    assert "h2h" not in payload
    assert "form_results" not in payload
    assert "home_xi" not in payload
    assert "away_bench" not in payload
    assert "goal_price" not in payload
    assert "fixture_id" not in payload["match"]
    assert "scorers" not in payload["match"]
    assert "status_short" not in payload["match"]
    assert "clock" not in payload["match"]
    assert "next_goal" not in payload["match"]
    assert "home_formation" not in payload["match"]
    assert payload["match"]["home"] == "Mes Kerman"
    assert payload["match"]["prematch"] == {
        "home": "2.10",
        "draw": "3.20",
        "away": "3.40",
    }
    assert "market" not in payload["match"]["prematch"]
    assert payload["stats"] == {
        "possession": {"home": "48%", "away": "52%"},
        "shots_on": {"home": "5", "away": "1"},
    }
    assert payload["stats_available"] is True
    assert payload["events"] == [
        {"minute": 55, "side": "away"},
        {"minute": 81, "side": "home", "detail": "Penalty"},
    ]
    assert payload["home_strength"] == {"label": "silny", "missing": ["X"]}
    assert "note" not in payload["home_strength"]
    assert payload["comparison"][0]["label"] == "Forma"
    assert payload["advice"] == "Double chance : Saipa or draw"
    assert payload["expected_home"] == "1.1"
    assert payload["expected_away"] == "1.4"
    assert payload["pct_draw"] == "27%"
    assert payload["minute"] == 91
    assert payload["minutes_left"] == 0
    assert payload["favorite"] == {"side": "home", "prematch_odd": "2.10"}
    assert payload["last_goal"] == {
        "minute": 81,
        "side": "home",
        "by_favorite": True,
    }
    assert payload["minutes_since_last_goal"] == 10
    assert "next_goal_odds" not in payload


def test_match_detail_as_llm_dict_stats_available_false_without_whitelist() -> None:
    detail = replace(
        _detail(),
        stats=(DetailStat("Faule", "10", "8", stat_type="Fouls"),),
    )
    payload = detail.as_llm_dict()
    assert "stats" not in payload
    assert payload["stats_available"] is False


def test_match_detail_as_llm_dict_keeps_null_stat_side() -> None:
    detail = replace(
        _detail(),
        stats=(DetailStat("Strzały", "3", None, stat_type="Total Shots"),),
    )
    payload = detail.as_llm_dict()
    assert payload["stats"]["shots"] == {"home": "3", "away": None}


def test_match_detail_as_llm_dict_ignores_polish_label_for_whitelist() -> None:
    detail = replace(
        _detail(),
        stats=(
            DetailStat("Zmieniona etykieta", "48%", "52%", stat_type="Ball Possession"),
        ),
    )
    payload = detail.as_llm_dict()
    assert payload["stats"] == {
        "possession": {"home": "48%", "away": "52%"},
    }


def test_match_detail_as_llm_dict_includes_et_goals_in_extra_time() -> None:
    match = replace(
        _detail().match,
        status_short="ET",
        et_home=0,
        et_away=1,
    )
    payload = replace(_detail(), match=match).as_llm_dict()
    assert payload["match"]["et_home"] == 0
    assert payload["match"]["et_away"] == 1
    assert "et_home" not in _detail().as_llm_dict()["match"]


def test_match_detail_as_llm_dict_minutes_left_uses_et_period_end() -> None:
    match = replace(
        _detail().match,
        status_short="ET",
        elapsed=100,
        extra=None,
        et_home=0,
        et_away=0,
    )
    payload = replace(_detail(), match=match, events=()).as_llm_dict()
    assert payload["minute"] == 100
    assert payload["minutes_left"] == 20
    assert payload["match"]["et_home"] == 0
    assert payload["match"]["et_away"] == 0
    assert "last_goal" not in payload
    assert "minutes_since_last_goal" not in payload
    regulation = replace(
        _detail().match,
        status_short="2H",
        elapsed=70,
        extra=None,
    )
    reg_payload = replace(_detail(), match=regulation, events=()).as_llm_dict()
    assert reg_payload["minute"] == 70
    assert reg_payload["minutes_left"] == 20
    assert "et_home" not in reg_payload["match"]
    assert "et_away" not in reg_payload["match"]


def test_match_detail_as_llm_dict_next_goal_odds_by_favorite() -> None:
    match = replace(
        _detail().match,
        next_goal=NextGoalOdds("1.90", "3.50", "4.20", "Next Goal"),
    )
    payload = replace(_detail(), match=match).as_llm_dict()
    assert payload["favorite"]["side"] == "home"
    assert payload["next_goal_odds"] == {"favorite": "1.90", "opponent": "4.20"}


def test_match_detail_as_llm_dict_next_goal_odds_away_favorite() -> None:
    match = replace(
        _detail().match,
        prematch=PrematchOdds("3.40", "3.20", "1.90", "Match Winner", "Bet365"),
        next_goal=NextGoalOdds("1.90", "3.50", "4.20", "Next Goal"),
        prediction_pct_home=None,
        prediction_pct_away=None,
    )
    payload = replace(_detail(), match=match).as_llm_dict()
    assert payload["favorite"] == {"side": "away", "prematch_odd": "1.90"}
    assert payload["next_goal_odds"] == {"favorite": "4.20", "opponent": "1.90"}


def test_match_detail_as_llm_dict_skips_suspended_next_goal_odds() -> None:
    match = replace(
        _detail().match,
        next_goal=NextGoalOdds("1.90", "3.50", "4.20", "Next Goal", suspended=True),
    )
    payload = replace(_detail(), match=match).as_llm_dict()
    assert "next_goal_odds" not in payload


def test_match_detail_as_llm_dict_favorite_omits_prematch_odd_for_live_source() -> None:
    match = replace(
        _detail().match,
        prematch=PrematchOdds("1.80", "3.40", "4.50", "Match Winner", source="live"),
        prediction_pct_home=None,
        prediction_pct_away=None,
        prediction_winner_team_id=None,
    )
    payload = replace(_detail(), match=match).as_llm_dict()
    assert payload["favorite"] == {"side": "home"}


def test_match_detail_as_llm_dict_own_goal_uses_benefiting_side() -> None:
    detail = replace(
        _detail(),
        events=(DetailEvent(62, None, "away", "Goal", "Own Goal", "Saipa", None),),
    )
    payload = detail.as_llm_dict()
    assert payload["events"] == [
        {"minute": 62, "side": "home", "detail": "Own Goal"},
    ]
    assert payload["last_goal"] == {
        "minute": 62,
        "side": "home",
        "by_favorite": True,
    }


def test_read_goal_price_treats_over_line_as_another_goal() -> None:
    price = read_goal_price(
        none_odd=Decimal("3.40"),
        over_odd=Decimal("1.25"),
        line=1.5,
        ht_odd=Decimal("1.45"),
        ht_elapsed=46,
    )
    assert price is not None
    assert price.none_odd == "3.40"
    assert price.none_implied == "29%"
    assert price.line == "1,5"
    assert price.over_odd == "1.25"
    assert "1.45 → 1.25" in (price.move or "")
    assert "więcej sytuacji" in (price.move or "")
    flat = read_goal_price(
        none_odd=None,
        over_odd=Decimal("1.45"),
        line=1.5,
        ht_odd=Decimal("1.45"),
        ht_elapsed=46,
    )
    assert flat is not None
    assert flat.move is None


def test_recent_attack_changes_marks_striker_on_and_only_winger_off() -> None:
    spots = [
        (1, 11, "F", "4:2", True),
        (1, 10, "F", "3:1", True),
        (1, 20, "F", None, False),
    ]
    changes = recent_attack_changes(
        [(78, None, 1, 10, 20, "Wing", "Striker")],
        spots,
        home_id=1,
        away_id=2,
        home="Home",
        away="Away",
        elapsed=85,
        extra=None,
    )
    assert len(changes) == 1
    assert "schodzi Wing (skrzydłowy)" in changes[0].summary
    assert "wchodzi Striker (napastnik)" in changes[0].summary
    assert changes[0].effect is not None
    assert "Wszedł napastnik" in changes[0].effect
    assert "jedyne skrzydło" in changes[0].effect
    early = recent_attack_changes(
        [(40, None, 1, 10, 20, "Wing", "Striker")],
        spots,
        home_id=1,
        away_id=2,
        home="Home",
        away="Away",
        elapsed=85,
        extra=None,
    )
    assert early == ()


def test_attack_sub_id_stays_when_the_display_window_moves() -> None:
    spots = [
        (1, 11, "F", "4:2", True),
        (1, 10, "F", "3:1", True),
        (1, 21, "F", None, False),
        (1, 22, "F", None, False),
    ]
    subs = [
        (50, None, 1, 10, 21, "Wing", "Striker"),
        (70, None, 1, 11, 22, "Wing", "Striker"),
    ]
    shared = {
        "home_id": 1,
        "away_id": 2,
        "home": "Home",
        "away": "Away",
        "extra": None,
    }
    at_60 = recent_attack_changes(subs, spots, elapsed=60, **shared)
    at_80 = recent_attack_changes(subs, spots, elapsed=80, **shared)
    whole = recent_attack_changes(subs, spots, elapsed=80, window=None, **shared)
    assert [item.sub_id for item in at_60] == [
        "50|0|1|10|21|0",
        "70|0|1|11|22|1",
    ]
    assert [item.sub_id for item in at_80] == ["70|0|1|11|22|1"]
    assert [item.sub_id for item in whole] == [item.sub_id for item in at_60]
    twins = recent_attack_changes(
        [
            (70, None, 1, 21, 22, "Wing", "Striker"),
            (70, None, 1, 23, 24, "Wing", "Striker"),
        ],
        [
            (1, 11, "F", "4:1", True),
            (1, 21, "F", None, False),
            (1, 22, "F", None, False),
            (1, 23, "F", None, False),
            (1, 24, "F", None, False),
        ],
        elapsed=75,
        window=None,
        **shared,
    )
    assert twins[0].clock == twins[1].clock == "70'"
    assert twins[0].team == twins[1].team
    assert twins[0].summary == twins[1].summary
    assert twins[0].sub_id == "70|0|1|21|22|0"
    assert twins[1].sub_id == "70|0|1|23|24|1"


def test_select_display_markets_keeps_main_lines_and_next_goal() -> None:
    rows = [
        ("Fulltime Result", "Home", "", Decimal("1.615"), None, False),
        ("Fulltime Result", "Draw", "", Decimal("3.5"), None, False),
        ("Fulltime Result", "Away", "", Decimal("6"), None, False),
        ("Over/Under Line", "Over", "2.5", Decimal("2"), True, False),
        ("Over/Under Line", "Under", "2.5", Decimal("1.8"), True, False),
        ("Over/Under Line", "Over", "3", Decimal("3.1"), False, False),
        (
            "Which team will score the 2nd goal?",
            "Away",
            "",
            Decimal("2.1"),
            None,
            False,
        ),
        ("Final Score", "1-0", "", Decimal("7"), None, False),
        ("Double Chance", "Home or Draw", "", Decimal("1.1"), None, True),
    ]
    markets = select_display_markets(
        rows, home="Uzbekistan", away="Iran", goals_home=1, goals_away=0
    )
    titles = [market.title for market in markets]
    assert titles == ["Wynik", "Powyżej / poniżej", "Kto strzeli 2. gola"]
    assert markets[0].quotes[0].label == "Uzbekistan"
    assert markets[0].quotes[0].odd == "1.62"
    assert markets[1].quotes[0].label == "Powyżej 2.5"
    assert len(markets[1].quotes) == 2
    assert all(quote.odd != "1.10" for market in markets for quote in market.quotes)


def test_render_match_html_marks_sandbox_coupon_in_the_hero() -> None:
    html = render_match_html(
        _detail(),
        generated_at=datetime(2026, 9, 22, 14, 0, tzinfo=UTC),
        sandbox_coupon="Kupon",
    )
    assert 'class="sandbox-coupon"' in html
    assert "Kupon" in html
    assert "Baseline zagrał" in html
    plain = render_match_html(
        _detail(), generated_at=datetime(2026, 9, 22, 14, 0, tzinfo=UTC)
    )
    assert 'class="sandbox-coupon"' not in plain


def test_render_match_html_shows_collected_sections() -> None:
    html = render_match_html(
        _detail(), generated_at=datetime(2026, 9, 22, 14, 0, tzinfo=UTC)
    )
    assert "Mes Kerman" in html
    assert "Saipa" in html
    assert "0–1" in html
    assert "90+1" in html
    assert "Shahid Bahonar Stadium" in html
    assert "HT 0–1" in html
    assert "Zdarzenia" in html
    assert "Normal Goal" in html
    assert 'class="club">Saipa</span>' in html
    assert 'class="away"' in html
    assert "Posiadanie" in html
    assert "Składy" in html
    assert "Ostatnie 15 meczów" in html
    assert "0.40 gola" in html
    assert escape("śr. 40'") in html
    assert 'class="form-cols"' in html
    form_start = html.index('class="form-cols"')
    assert html.index("<h3>Mes Kerman</h3>", form_start) < html.index(
        "0.40 gola", form_start
    )
    assert "2019-08-14" in html
    assert "Jubilo Iwata 6–0 Vanraure Hachinohe" in html
    assert html.index("Ostatnie 15 meczów") < html.index("Składy")
    assert html.index("Składy") < html.index(">Kursy<")
    assert "Ali" in html
    assert "Ławka" in html
    assert "Prognoza" in html
    assert "Double chance" in html
    assert "Otwarcie" in html
    assert 'class="team-odd">2.10' in html
    assert 'class="score-odd">3.20' in html
    assert 'class="team-odd">3.40' in html


def test_render_match_html_shows_lineup_strength_for_both_teams() -> None:
    detail = replace(
        _detail(),
        home_strength=LineupStrength(
            "Najmocniejszy skład",
            "z ostatnich 8 meczów ligowych",
            ("Pedri (kontuzja)",),
        ),
        away_strength=LineupStrength("Rezerwy", "z ostatnich 8 meczów ligowych", ()),
    )
    html = render_match_html(
        detail, generated_at=datetime(2026, 9, 22, 14, 0, tzinfo=UTC)
    )
    assert "Najmocniejszy skład" in html
    assert "Rezerwy" in html
    assert "Nie gra: Pedri (kontuzja)" in html
    assert "z ostatnich 8 meczów ligowych" in html
    thin = render_match_html(
        replace(
            _detail(),
            home_strength=LineupStrength("Za mało danych", None, ()),
        ),
        generated_at=datetime(2026, 9, 22, 14, 0, tzinfo=UTC),
    )
    assert "Za mało danych" in thin
    assert '<p class="strength-note">' not in thin


class _Rows:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[object, ...]]:
        return self._rows


class _EmptySession:
    async def scalar(self, _statement: object) -> None:
        return None

    async def execute(self, _statement: object) -> _Rows:
        return _Rows([])


async def test_lineup_strength_skips_without_a_full_named_side() -> None:
    match = _detail().match
    assert await _lineup_strength(None, match, 11, home=True) is None  # type: ignore[arg-type]
    named = replace(match, home_team_id=1, away_team_id=2)
    assert await _lineup_strength(None, named, 10, home=True) is None  # type: ignore[arg-type]
    session = _EmptySession()
    home = await _lineup_strength(session, named, 11, home=True)  # type: ignore[arg-type]
    away = await _lineup_strength(session, named, 11, home=False)  # type: ignore[arg-type]
    assert home is not None and home.label is None
    assert away is not None and away.label is None


def test_render_match_html_shows_live_result_when_opening_is_missing() -> None:
    detail = replace(
        _detail(),
        match=replace(
            _detail().match,
            prematch=PrematchOdds(
                "1.80", "3.00", "6.00", "Fulltime Result", source="live"
            ),
        ),
        markets=(),
    )
    html = render_match_html(
        detail, generated_at=datetime(2026, 9, 30, 11, 52, tzinfo=UTC)
    )
    assert 'class="team-odd">1.80' in html
    assert 'class="score-odd">3.00' in html
    assert 'class="team-odd">6.00' in html
    assert "Bezpośrednie" in html
    assert 'href="/live"' in html


def test_render_match_missing() -> None:
    html = render_match_missing()
    assert "Nie ma takiego meczu" in html


def _group_b() -> list[StandingSlot]:
    return [
        StandingSlot(1, "Iran U23", 4, 2, 3, 1, 1),
        StandingSlot(2, "China PR U23", 4, 2, 2, 1, 2),
        StandingSlot(3, "Korea DPR U23", 1, 2, 1, 2, 3),
        StandingSlot(4, "UAE U23", 1, 2, 1, 3, 4),
    ]


def test_live_score_moves_the_group() -> None:
    table = build_group_table(
        group="Group B",
        rows=_group_b(),
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=1,
        away_goals=2,
        status_short="2H",
        included=False,
        captured="23.09 00:00 UTC",
    )
    assert table.projected is not None
    assert [row.slot.name for row in table.before] == [
        "Iran U23",
        "China PR U23",
        "Korea DPR U23",
        "UAE U23",
    ]
    assert [row.slot.name for row in table.projected] == [
        "Iran U23",
        "China PR U23",
        "Korea DPR U23",
        "UAE U23",
    ]
    korea = table.projected[2]
    assert korea.slot.points == 4
    assert korea.slot.gd == 0
    assert korea.delta == 0
    assert table.projected[1].slot.gd == 1
    assert table.moves == "Miejsca się nie zmieniają."
    assert table.splits[2].active
    assert table.split == "Korea DPR U23 +3, Iran U23 +0"


def test_two_goal_win_reorders_the_group() -> None:
    table = build_group_table(
        group="Group B",
        rows=_group_b(),
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=0,
        away_goals=2,
        status_short="2H",
        included=False,
        captured=None,
    )
    assert table.projected is not None
    assert [row.slot.name for row in table.projected] == [
        "Korea DPR U23",
        "China PR U23",
        "Iran U23",
        "UAE U23",
    ]
    deltas = {row.slot.name: row.delta for row in table.projected}
    assert deltas["Korea DPR U23"] == 2
    assert deltas["Iran U23"] == -2
    assert table.moves is not None
    assert "Korea DPR U23 awansuje na 1." in table.moves
    assert "Iran U23 spada na 3." in table.moves


def test_kickoff_shows_splits_without_a_live_table() -> None:
    table = build_group_table(
        group="Group B",
        rows=_group_b(),
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=None,
        away_goals=None,
        status_short="NS",
        included=False,
        captured=None,
    )
    assert table.projected is None
    assert not any(item.active for item in table.splits)
    assert table.splits[0].home_points == 7
    assert table.splits[1].home_points == 5
    assert table.splits[2].away_points == 4


def test_finished_table_is_not_counted_twice() -> None:
    live = build_group_table(
        group="Group B",
        rows=_group_b(),
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=1,
        away_goals=2,
        status_short="2H",
        included=False,
        captured=None,
    )
    assert live.projected is not None
    finished = build_group_table(
        group="Group B",
        rows=[row.slot for row in live.projected],
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=1,
        away_goals=2,
        status_short="FT",
        included=True,
        captured=None,
    )
    assert [row.slot.points for row in finished.before] == [
        row.slot.points for row in live.before
    ]
    assert finished.projected is not None
    assert [row.slot.name for row in finished.projected] == [
        row.slot.name for row in live.projected
    ]


def test_snapshot_includes_only_a_finished_match() -> None:
    others = {1: 2, 3: 2}
    assert not _snapshot_includes_match(
        status_short="2H",
        home_played=2,
        away_played=2,
        other_finished=others,
        home_id=1,
        away_id=3,
    )
    assert _snapshot_includes_match(
        status_short="FT",
        home_played=3,
        away_played=3,
        other_finished=others,
        home_id=1,
        away_id=3,
    )
    assert not _snapshot_includes_match(
        status_short="FT",
        home_played=2,
        away_played=2,
        other_finished=others,
        home_id=1,
        away_id=3,
    )


def test_render_match_html_shows_table_movement() -> None:
    table = build_group_table(
        group="Group B",
        rows=_group_b(),
        home_id=1,
        away_id=3,
        home_name="Iran U23",
        away_name="Korea DPR U23",
        home_goals=0,
        away_goals=2,
        status_short="2H",
        included=False,
        captured="23.09 00:00 UTC",
    )
    detail = replace(
        _detail(),
        match=replace(
            _detail().match,
            home="Iran U23",
            away="Korea DPR U23",
            home_team_id=1,
            away_team_id=3,
            goals_home=0,
            goals_away=2,
            status_short="2H",
        ),
        table=table,
    )
    html = render_match_html(
        detail, generated_at=datetime(2026, 9, 23, 6, 40, tzinfo=UTC)
    )
    assert "Tabela" in html
    assert "Otwarcie" in html
    assert "Przy wyniku 0–2" in html
    assert "Korea DPR U23 awansuje na 1." in html
    assert "Iran U23 spada na 3." in html
    assert 'class="split-card active"' in html


def test_goal_price_and_live_markets_render() -> None:
    rows = [
        (
            "Which team will score the 2nd goal?",
            "No goal",
            "",
            Decimal("2.40"),
            None,
            False,
        ),
        ("Which team will score the 2nd goal?", "1", "", Decimal("1.80"), None, False),
        ("Over/Under Line", "Over", "1.5", Decimal("1.70"), True, False),
        ("Over/Under Line", "Under", "1.5", Decimal("2.10"), True, False),
        ("Match Goals", "Over", "2.5", Decimal("1.90"), False, False),
        ("Fulltime Result", "Home", "", Decimal("1.50"), True, False),
        ("Fulltime Result", "Draw", "", Decimal("3.40"), True, False),
        ("Fulltime Result", "Away", "", Decimal("6.00"), True, False),
        ("Both Teams To Score", "Yes", "", Decimal("1.80"), True, False),
        ("Both Teams To Score", "No", "", Decimal("1.95"), True, False),
        ("Double Chance", "Home/Draw", "", Decimal("1.20"), True, False),
        ("Asian Handicap", "Home", "-0.5", Decimal("1.90"), True, False),
        ("Suspended Market", "Home", "", Decimal("1.10"), True, True),
    ]
    markets = select_display_markets(
        rows, home="Iran", away="Korea", goals_home=1, goals_away=0
    )
    assert any(market.title == "Wynik" for market in markets)
    assert any("gola" in market.title for market in markets)
    assert _none_odd(
        [
            (
                "Which team will score the 2nd goal?",
                "No goal",
                "",
                Decimal("2.40"),
                False,
            )
        ],
        1,
    ) == Decimal("2.40")
    assert (
        _none_odd(
            [
                (
                    "Which team will score the 2nd goal?",
                    "No goal",
                    "",
                    Decimal("2.40"),
                    True,
                )
            ],
            1,
        )
        is None
    )
    assert _over_odd(
        [("Over/Under Line", "Over", "1.5", Decimal("1.70"), False)],
        1.5,
    ) == Decimal("1.70")
    price = read_goal_price(
        none_odd=Decimal("2.40"),
        over_odd=Decimal("1.70"),
        line=1.5,
        ht_odd=Decimal("2.10"),
        ht_elapsed=67,
    )
    assert price is not None
    assert "więcej sytuacji" in (price.move or "")
    quieter = read_goal_price(
        none_odd=None,
        over_odd=Decimal("2.20"),
        line=1.5,
        ht_odd=Decimal("1.70"),
        ht_elapsed=None,
    )
    assert quieter is not None
    assert "mniej sytuacji" in (quieter.move or "")
    assert (
        read_goal_price(
            none_odd=None, over_odd=None, line=1.5, ht_odd=None, ht_elapsed=None
        )
        is None
    )
    detail = replace(
        _detail(),
        match=replace(
            _detail().match,
            goals_home=1,
            goals_away=0,
            next_goal=NextGoalOdds("1.80", "2.40", "3.10", "2nd goal"),
            prematch=PrematchOdds("2.10", "3.20", "3.40", "Match Winner", "Bet365"),
        ),
        markets=markets,
        goal_price=price,
    )
    html = render_match_html(
        detail, generated_at=datetime(2026, 9, 24, 12, 0, tzinfo=UTC)
    )
    assert "Czy padnie gol" in html
    assert "Brak gola" in html
    assert "Powyżej" in html
    assert "Otwarcie" in html
    assert "Wynik" in html


class _Rows:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def all(self) -> list[object]:
        return self._rows

    def one(self) -> object:
        return self._rows[0]


class _PriceSession:
    def __init__(self, latest: datetime | None, batches: list[list[object]]) -> None:
        self._latest = latest
        self._batches = batches

    async def scalar(self, stmt: object) -> datetime | None:
        del stmt
        return self._latest

    async def execute(self, stmt: object) -> _Rows:
        del stmt
        if not self._batches:
            return _Rows([])
        return _Rows(self._batches.pop(0))


@pytest.mark.asyncio
async def test_goal_price_reads_live_rows_and_halftime_line() -> None:
    match = replace(_detail().match, goals_home=0, goals_away=0, next_goal=None)
    session = _PriceSession(
        datetime(2026, 9, 24, 12, 0, tzinfo=UTC),
        [
            [
                (
                    "Which team will score the 1st goal?",
                    "No goal",
                    "",
                    Decimal("3.20"),
                    False,
                ),
                ("Over/Under Line", "Over", "0.5", Decimal("1.40"), False),
                (None, "Over", "0.5", Decimal("1.10"), False),
            ],
            [(Decimal("1.90"), "0.5", 45), (Decimal("1.80"), "bad", 50)],
        ],
    )
    price = await _goal_price(session, match)  # type: ignore[arg-type]
    assert price is not None
    assert price.none_odd == "3.20"
    assert price.over_odd == "1.40"
    markets = await _live_markets(session, match)  # type: ignore[arg-type]
    assert markets == []


def test_match_detail_as_llm_dict_computes_2h_stats_delta() -> None:
    detail = replace(
        _detail(),
        stats=(
            DetailStat("Posiadanie", "55%", "45%", stat_type="Ball Possession"),
            DetailStat("Strzały celne", "7", "2", stat_type="Shots on Goal"),
            DetailStat("Strzały", "14", "5", stat_type="Total Shots"),
            DetailStat("W polu karnym", "9", "3", stat_type="Shots insidebox"),
            DetailStat("Rzuty rożne", "6", "2", stat_type="Corner Kicks"),
            DetailStat("xG", "1.85", "0.40", stat_type="expected_goals"),
            DetailStat("Faule", "12", "11", stat_type="Fouls"),
        ),
        stats_1h=(
            DetailStat("Posiadanie", "60%", "40%", stat_type="Ball Possession"),
            DetailStat("Strzały celne", "4", "3", stat_type="Shots on Goal"),
            DetailStat("Strzały", "10", "5", stat_type="Total Shots"),
            DetailStat("W polu karnym", "6", "2", stat_type="Shots insidebox"),
            DetailStat("Rzuty rożne", "4", "2", stat_type="Corner Kicks"),
            DetailStat("xG", "1.10", "0.40", stat_type="expected_goals"),
        ),
    )
    payload = detail.as_llm_dict()
    assert payload["stats_2h"] == {
        "shots_on": {"home": "3", "away": None},
        "shots": {"home": "4", "away": "0"},
        "shots_inside_box": {"home": "3", "away": "1"},
        "corners": {"home": "2", "away": "0"},
        "xg": {"home": "0.75", "away": "0.00"},
    }
    assert "possession" not in payload["stats_2h"]
    assert "fouls" not in payload["stats_2h"]


def test_match_detail_as_llm_dict_omits_negative_2h_delta() -> None:
    detail = replace(
        _detail(),
        stats=(
            DetailStat("Strzały celne", "3", "1", stat_type="Shots on Goal"),
            DetailStat("xG", "0.40", "1.20", stat_type="expected_goals"),
        ),
        stats_1h=(
            DetailStat("Strzały celne", "5", "4", stat_type="Shots on Goal"),
            DetailStat("xG", "0.90", "0.20", stat_type="expected_goals"),
        ),
    )
    payload = detail.as_llm_dict()
    assert "shots_on" not in payload["stats_2h"]
    assert payload["stats_2h"]["xg"] == {"home": None, "away": "1.00"}


def test_match_detail_as_llm_dict_prefers_direct_2h_stats() -> None:
    detail = replace(
        _detail(),
        stats=(DetailStat("Strzały celne", "7", "2", stat_type="Shots on Goal"),),
        stats_1h=(DetailStat("Strzały celne", "4", "1", stat_type="Shots on Goal"),),
        stats_2h=(
            DetailStat("Strzały celne", "5", None, stat_type="Shots on Goal"),
            DetailStat("xG", "0.95", "0.20", stat_type="expected_goals"),
        ),
    )
    payload = detail.as_llm_dict()
    assert payload["stats_2h"] == {
        "shots_on": {"home": "5", "away": "1"},
        "xg": {"home": "0.95", "away": "0.20"},
    }


def test_match_detail_as_llm_dict_omits_2h_stats_before_second_half_or_without_1h() -> (
    None
):
    first_half = replace(
        _detail(),
        match=replace(_detail().match, status_short="1H", elapsed=35),
        stats=(DetailStat("Strzały celne", "4", "1", stat_type="Shots on Goal"),),
        stats_1h=(DetailStat("Strzały celne", "4", "1", stat_type="Shots on Goal"),),
    )
    assert "stats_2h" not in first_half.as_llm_dict()

    no_1h = replace(
        _detail(),
        stats=(DetailStat("Strzały celne", "6", "2", stat_type="Shots on Goal"),),
    )
    assert "stats_2h" not in no_1h.as_llm_dict()


def test_match_detail_as_llm_dict_stats_available_with_only_2h_stats() -> None:
    detail = replace(
        _detail(),
        stats=(),
        stats_2h=(DetailStat("Strzały celne", "2", "1", stat_type="Shots on Goal"),),
    )
    payload = detail.as_llm_dict()
    assert payload["stats_available"] is True
    assert payload["stats_2h"] == {"shots_on": {"home": "2", "away": "1"}}


def test_match_detail_as_llm_dict_includes_table_context_over25_and_league_avg() -> (
    None
):
    table = GroupTable(
        group="Group A",
        before=(),
        projected=(),
        splits=(),
        heading="Przy wyniku 0–1",
        split="Saipa +3, Mes Kerman +0",
        moves="Saipa awansuje na 1.",
        captured="2026-09-24 12:00",
    )
    detail = replace(
        _detail(),
        table=table,
        prematch_over25="1.52",
        league_avg_goals="2.84",
    )
    payload = detail.as_llm_dict()
    assert "table" not in payload
    assert payload["table_context"] == {
        "split": "Saipa +3, Mes Kerman +0",
        "moves": "Saipa awansuje na 1.",
    }
    assert payload["over_2_5_odd"] == "1.52"
    assert payload["league_avg_goals"] == "2.84"
    assert payload["match"]["prematch"] == {
        "home": "2.10",
        "draw": "3.20",
        "away": "3.40",
    }


@pytest.mark.asyncio
async def test_stats_by_period_groups_ft_1h_and_2h() -> None:
    match = replace(_detail().match, home_team_id=10, away_team_id=20)
    session = _PriceSession(
        None,
        [
            [
                ("FT", 10, "Shots on Goal", "6"),
                ("FT", 20, "Shots on Goal", "2"),
                ("1H", 10, "Shots on Goal", "4"),
                ("1H", 20, "Shots on Goal", "1"),
                ("2H", 10, "expected_goals", "0.65"),
                ("2H", 20, "expected_goals", "0.10"),
            ]
        ],
    )
    ft, h1, h2 = await _stats_by_period(session, match)  # type: ignore[arg-type]
    assert [(s.stat_type, s.home, s.away) for s in ft] == [("Shots on Goal", "6", "2")]
    assert [(s.stat_type, s.home, s.away) for s in h1] == [("Shots on Goal", "4", "1")]
    assert [(s.stat_type, s.home, s.away) for s in h2] == [
        ("expected_goals", "0.65", "0.10")
    ]


@pytest.mark.asyncio
async def test_prematch_over25_and_league_avg_goals_helpers() -> None:
    match = replace(_detail().match, league_id=39)
    over25_session = _PriceSession(Decimal("1.524"), [])  # type: ignore[arg-type]
    assert await _prematch_over25(over25_session, 42) == "1.52"  # type: ignore[arg-type]
    empty_session = _PriceSession(None, [])
    assert await _prematch_over25(empty_session, 42) is None  # type: ignore[arg-type]

    small_sample = _PriceSession(None, [[(Decimal("2.90"), 49)]])
    assert await _league_avg_goals(small_sample, match) is None  # type: ignore[arg-type]

    enough_sample = _PriceSession(None, [[(Decimal("2.846"), 50)]])
    assert await _league_avg_goals(enough_sample, match) == "2.85"  # type: ignore[arg-type]
