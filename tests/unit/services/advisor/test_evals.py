"""Eval metrics from canned replies. The model is not called."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from predictor.services.advisor.domain import LineQuote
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

_CASES = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "predictor"
    / "services"
    / "advisor"
    / "eval_cases.json"
)
_QUOTE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def _call(fixture_id: int, **overrides: object) -> ModelCall:
    values: dict[str, object] = {
        "fixture_id": fixture_id,
        "decision": "wait",
        "probability": Decimal("0.55"),
        "reasons": ("favorite_pressure",),
        "odd": Decimal("1.700"),
        "fair_prob": Decimal("0.5500"),
        "goals_home": 2,
        "goals_away": 0,
        "n": 2,
    }
    values.update(overrides)
    return ModelCall(**values)  # type: ignore[arg-type]


def test_golden_cases_cover_the_contract_and_the_pairs() -> None:
    document = json.loads(_CASES.read_text(encoding="utf-8"))
    names = {item["id"] for item in document["matches"]}
    assert {
        "neutral",
        "dead_second_half",
        "short_open",
        "dead_late",
        "no_stats",
        "pressure_high",
        "pressure_low",
        "minute_early",
        "minute_late",
        "price_calm",
        "price_jump",
        "red_high",
        "red_low",
    } <= names
    assert {item["name"] for item in document["pairs"]} == {
        "pressure_2h",
        "minute",
        "odd_move",
        "red_card",
    }


def test_neutral_case_stays_near_fair_and_a_trap_is_rejected() -> None:
    neutral = {
        "near_fair": True,
        "stats_available": True,
        "home_reds": 0,
        "away_reds": 0,
    }
    close = _call(1, probability=Decimal("0.5600"), fair_prob=Decimal("0.5500"))
    assert golden_failures(neutral, close) == ()
    far = _call(1, probability=Decimal("0.70"), fair_prob=Decimal("0.5500"))
    assert "near_fair" in golden_failures(neutral, far)
    trap = {
        "expect_decision": "reject",
        "forbid_reasons": ["high_shot_volume"],
        "shots_1h": 12,
        "shots_2h": 0,
        "home_reds": 0,
        "away_reds": 0,
        "stats_available": True,
    }
    bad = _call(
        2,
        decision="bet",
        reasons=("high_shot_volume", "odd_too_low"),
    )
    missed = golden_failures(trap, bad)
    assert "decision" in missed
    assert "reason:high_shot_volume" in missed
    assert "odd_too_low" in missed
    assert "first_half_trap" in missed
    assert "red_card" in golden_failures(
        {"home_reds": 0, "away_reds": 0},
        _call(3, reasons=("red_card",)),
    )
    assert "tempo_without_stats" in golden_failures(
        {"stats_available": False},
        _call(4, reasons=("low_tempo",)),
    )
    assert golden_pass_rate(((), ("decision",))) == Decimal("0.5000")


def test_pairs_require_order_and_the_named_label() -> None:
    calls = {
        "pressure_high": _call(11, probability=Decimal("0.70"), decision="bet"),
        "pressure_low": _call(12, probability=Decimal("0.40"), decision="reject"),
        "price_calm": _call(31, probability=Decimal("0.60")),
        "price_jump": _call(32, probability=Decimal("0.60")),
        "red_high": _call(41, probability=Decimal("0.62"), reasons=("red_card",)),
        "red_low": _call(42, probability=Decimal("0.55")),
    }
    assert (
        pair_failures(
            {
                "high": "pressure_high",
                "low": "pressure_low",
                "low_decision": "reject",
            },
            calls,
        )
        == ()
    )
    assert "order" in pair_failures(
        {"high": "pressure_low", "low": "pressure_high"},
        calls,
    )
    assert (
        pair_failures(
            {"high": "price_calm", "low": "price_jump", "relation": "at_least"},
            calls,
        )
        == ()
    )
    assert "reason" in pair_failures(
        {"high": "red_low", "low": "red_high", "require_reason": "red_card"},
        calls,
    )


def test_miss_lines_name_the_case_and_both_labels() -> None:
    calls = {
        "neutral": _call(1, decision="bet", probability=Decimal("0.70")),
        "pressure_high": _call(11, probability=Decimal("0.50"), decision="wait"),
        "pressure_low": _call(12, probability=Decimal("0.60"), decision="reject"),
    }
    golden = describe_golden_misses(
        ({"id": "neutral", "near_fair": True, "stats_available": True},),
        calls,
    )
    assert golden == (
        "golden neutral: near_fair; bet p=0.70 reasons=favorite_pressure",
    )
    pairs = describe_pair_misses(
        ({"name": "pressure_2h", "high": "pressure_high", "low": "pressure_low"},),
        calls,
    )
    assert pairs[0].startswith("pair pressure_2h: order;")
    flipped = describe_stability_misses(
        (_call(1, decision="wait", probability=Decimal("0.54")),),
        (_call(1, decision="bet", probability=Decimal("0.55")),),
        {1: "minute_late"},
    )
    assert flipped == ("stability minute_late: wait 0.54 -> bet 0.55",)


def test_stability_agreement_and_probability_gap() -> None:
    first = (
        _call(1, decision="bet"),
        _call(2, decision="wait", probability=Decimal("0.50")),
    )
    second = (
        _call(1, decision="bet"),
        _call(2, decision="wait", probability=Decimal("0.52")),
    )
    agreement, gap = stability_scores(first, second)
    assert agreement == Decimal("1.0000")
    assert gap == Decimal("0.0100")
    with pytest.raises(ValueError, match="aligned"):
        stability_scores((_call(1),), (_call(9),))


def test_calibration_brier_and_discrimination() -> None:
    calls = (
        _call(
            1,
            decision="bet",
            probability=Decimal("0.80"),
            odd=Decimal("1.800"),
            hit=True,
            fair_prob=Decimal("0.60"),
        ),
        _call(
            2,
            decision="bet",
            probability=Decimal("0.70"),
            odd=Decimal("1.700"),
            hit=True,
            fair_prob=Decimal("0.55"),
        ),
        _call(
            3,
            decision="reject",
            probability=Decimal("0.40"),
            odd=Decimal("1.500"),
            hit=False,
            fair_prob=Decimal("0.50"),
        ),
        _call(
            4,
            decision="reject",
            probability=Decimal("0.35"),
            odd=Decimal("1.400"),
            hit=False,
            fair_prob=Decimal("0.45"),
        ),
    )
    assert calibration_bias(calls) == Decimal("0.0625")
    assert expected_calibration_error(calls) is not None
    model = brier_score(calls, market=False)
    market = brier_score(calls, market=True)
    assert model is not None and market is not None
    spread = discrimination_spread(calls)
    assert spread is not None and spread > Decimal("0.08")
    assert discrimination_spread((_call(1, hit=None),)) is None


def test_portfolio_places_a_winning_pair_and_drops_a_late_single() -> None:
    pair = (
        _call(
            1,
            decision="bet",
            probability=Decimal("0.80"),
            odd=Decimal("1.600"),
            hit=True,
        ),
        _call(
            2,
            decision="bet",
            probability=Decimal("0.80"),
            odd=Decimal("1.600"),
            hit=True,
        ),
    )
    book = simulate_portfolio((pair,), drop_delayed=False)
    assert book.ako_count == 1
    assert book.solo_count == 0
    assert book.avg_keep == Decimal("1.0000")
    assert book.yield_net is not None and book.yield_net > 0
    late = _call(
        3,
        decision="bet",
        probability=Decimal("0.80"),
        odd=Decimal("1.800"),
        hit=True,
        survives_delay=False,
        goals_home=0,
        goals_away=1,
        n=1,
    )
    kept = simulate_portfolio(((late,),), drop_delayed=False)
    dropped = simulate_portfolio(((late,),), drop_delayed=True)
    assert kept.coupons == 1
    assert dropped.coupons == 0
    assert dropped.yield_net is None


def test_gates_accept_a_clean_report_and_name_each_miss() -> None:
    clean = EvalMetrics(
        portfolio_yield=Decimal("0.0500"),
        delayed_yield=Decimal("0.0200"),
        calibration_bias=Decimal("0.0100"),
        discrimination_spread=Decimal("0.1000"),
        brier_model=Decimal("0.2000"),
        brier_market=Decimal("0.2100"),
        stability_agreement=Decimal("0.9500"),
        mean_abs_prob_diff=Decimal("0.0100"),
    )
    assert gate_failures(clean) == ()
    dirty = EvalMetrics(
        validation_failures=1,
        golden_pass_rate=Decimal("0.5000"),
        stability_agreement=Decimal("0.8000"),
        mean_abs_prob_diff=Decimal("0.0500"),
        calibration_bias=Decimal("0.1000"),
        discrimination_spread=Decimal("0.0100"),
        brier_model=Decimal("0.3000"),
        brier_market=Decimal("0.2000"),
        portfolio_yield=Decimal("-0.0100"),
        delayed_yield=Decimal("0.0200"),
        token_cost_pln=Decimal("10"),
    )
    assert gate_failures(dirty) == (
        "validation_failures",
        "golden_assertions",
        "stability_agreement",
        "mean_abs_prob_diff",
        "calibration_bias",
        "discrimination_spread",
        "brier_skill",
        "portfolio_ev",
        "token_cost",
    )


def test_pool_label_assigns_a_b_and_c() -> None:
    assert (
        pool_label(
            league_type="League",
            goals_home=2,
            goals_away=0,
            minute=60,
            prematch_over25=None,
            favorite_trailing=False,
        )
        == "a"
    )
    assert (
        pool_label(
            league_type="Cup",
            goals_home=1,
            goals_away=1,
            minute=60,
            prematch_over25=Decimal("1.400"),
            favorite_trailing=False,
        )
        == "b"
    )
    assert (
        pool_label(
            league_type="Cup",
            goals_home=0,
            goals_away=1,
            minute=58,
            prematch_over25=None,
            favorite_trailing=True,
        )
        == "c"
    )
    assert (
        pool_label(
            league_type="Cup",
            goals_home=0,
            goals_away=0,
            minute=40,
            prematch_over25=None,
            favorite_trailing=False,
        )
        is None
    )


def test_case_prices_match_the_no_vig_probability_the_prompt_shows() -> None:
    document = json.loads(_CASES.read_text(encoding="utf-8"))
    for spec in document["matches"]:
        if spec.get("under_odd") is None:
            continue
        fair = LineQuote(
            odd=Decimal(spec["odd"]),
            tradable=True,
            captured_at=_QUOTE_TIME,
            under_odd=Decimal(spec["under_odd"]),
        ).fair_probability()
        assert fair is not None
        assert fair > 0


def test_decision_counts_split_labels_and_invalid_calls() -> None:
    counts = decision_counts(
        (
            _call(1, decision="bet"),
            _call(2, decision="wait"),
            _call(3, decision="reject"),
            _call(4, decision="bet", validation_ok=False),
        )
    )
    assert counts == {"bet": 1, "wait": 1, "reject": 1, "invalid": 1}


def test_replay_pick_keeps_the_matching_line_and_caps_each_pool() -> None:
    from types import SimpleNamespace

    from predictor.advisor.evals import _pick_replay

    def row(
        fixture_id: int,
        home: int,
        away: int,
        handicap: str,
        league: str = "League",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            fixture_id=fixture_id,
            home_goals=home,
            away_goals=away,
            elapsed_minutes=60,
            handicap=handicap,
            league_type=league,
        )

    quotes = [row(index, 2, 0, "2.5") for index in range(31)]
    quotes.append(row(100, 2, 0, "1.5"))
    quotes.append(row(200, 1, 1, "2.5", "Cup"))
    quotes.append(row(300, 0, 1, "1.5", "Cup"))
    picked = _pick_replay(quotes, {200: Decimal("1.400")}, {300: "home"})
    labels = [label for label, _item in picked]
    assert labels.count("a") == 30
    assert "b" in labels
    assert "c" in labels
    kept = [item for _label, item in picked]
    assert all(item.handicap != "1.5" or item.fixture_id == 300 for item in kept)
