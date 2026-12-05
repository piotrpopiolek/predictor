from __future__ import annotations

import json
from decimal import Decimal

from predictor.services.advisor.cycle import CycleCandidate
from predictor.services.advisor.langfuse import redact
from predictor.services.advisor.prompts.cycle import (
    PROMPT_V9,
    PROMPT_VERSION,
    _price_v9,
    render_v9_prompt,
)
from predictor.services.advisor.sql import FirstOver


def test_price_v9_computes_no_vig_fair_prob_and_omits_breakeven() -> None:
    block = _price_v9(
        Decimal("1.500"),
        under_odd=Decimal("2.500"),
        first=FirstOver(odd=Decimal("1.380"), minute=48),
        odd_change_10m=Decimal("0.070"),
    )
    assert block == {
        "odd": "1.500",
        "under_odd": "2.500",
        "overround": "1.067",
        "fair_prob_pct": "62.5",
        "first_odd": "1.380",
        "first_odd_minute": 48,
        "odd_change_10m": "+0.070",
    }
    assert "implied_pct" not in block
    assert "breakeven_single_pct" not in block
    assert "breakeven_pair_leg_pct" not in block


def test_price_v9_handles_missing_under_and_negative_move() -> None:
    block = _price_v9(
        Decimal("1.800"),
        under_odd=None,
        first=None,
        odd_change_10m=Decimal("-0.050"),
    )
    assert block == {
        "odd": "1.800",
        "odd_change_10m": "-0.050",
    }
    assert "under_odd" not in block
    assert "overround" not in block
    assert "fair_prob_pct" not in block


def test_render_v9_prompt_uses_no_vig_and_removes_coupon_assembly() -> None:
    assert PROMPT_V9 == "p9"
    assert PROMPT_VERSION == "p8"
    candidates = (
        CycleCandidate(
            fixture_id=101,
            period="regulation",
            goals_home=2,
            goals_away=0,
            ordinal=3,
            n=2,
            odd=Decimal("1.500"),
            under_odd=Decimal("2.500"),
            candidate_rule="diff2_league",
        ),
        CycleCandidate(
            fixture_id=202,
            period="regulation",
            goals_home=1,
            goals_away=1,
            ordinal=3,
            n=2,
            odd=Decimal("1.650"),
            under_odd=Decimal("2.200"),
            candidate_rule="high_o25_draw",
        ),
    )
    prompt, body = render_v9_prompt(
        candidates,
        match_details={
            101: {
                "stats": {"shots_on": {"home": "6", "away": "1"}},
                "stats_2h": {"shots_on": {"home": "3", "away": "0"}},
                "stats_available": True,
                "table_context": {"split": "Home +3, Away +0"},
                "over_2_5_odd": "1.48",
                "league_avg_goals": "2.91",
            }
        },
        first_odds={101: FirstOver(odd=Decimal("1.360"), minute=47)},
        odd_changes={101: Decimal("0.040"), 202: Decimal("0.320")},
    )
    assert set(body.keys()) == {"candidates"}
    assert "min_combined_odd" not in body
    assert "max_legs" not in body
    first = body["candidates"][0]
    assert first["fixture_id"] == 101
    assert first["candidate_rule"] == "diff2_league"
    assert first["price"] == {
        "odd": "1.500",
        "under_odd": "2.500",
        "overround": "1.067",
        "fair_prob_pct": "62.5",
        "first_odd": "1.360",
        "first_odd_minute": 47,
        "odd_change_10m": "+0.040",
    }
    assert first["detail"]["stats_2h"] == {"shots_on": {"home": "3", "away": "0"}}
    assert first["detail"]["over_2_5_odd"] == "1.48"
    assert first["detail"]["league_avg_goals"] == "2.91"
    second = body["candidates"][1]
    assert second["price"]["odd_change_10m"] == "+0.320"
    assert second["detail"] is None

    assert "implied_pct" not in prompt
    assert "breakeven" not in prompt
    assert "0.88" not in prompt
    assert "fair_prob_pct" in prompt
    assert "detail.stats_2h" in prompt
    assert "table_context.split and table_context.moves are Polish" in prompt
    assert "odd_change_10m" in prompt
    assert "empty coupons list []" in prompt
    assert "diff2_league" in prompt
    assert "high_o25_draw" in prompt
    assert "favorite_losing_v2" in prompt
    assert "tie_deficit_v2" in prompt
    assert "odd_too_low applies only to a short Over price" in prompt
    assert "never be attached to a bet decision" in prompt
    assert "reasons must include red_card" in prompt
    assert "within 0.04 of fair_prob_pct / 100" in prompt
    assert "2 to 4 shots_on" in prompt
    assert prompt.endswith(json.dumps(body, ensure_ascii=True))


def test_v9_prompt_redacts_secrets_cleanly() -> None:
    secret = "super-secret-api-key-123"
    candidate = CycleCandidate(
        fixture_id=303,
        period="regulation",
        goals_home=0,
        goals_away=2,
        ordinal=3,
        n=2,
        odd=Decimal("1.450"),
        under_odd=Decimal("2.700"),
        candidate_rule="diff2_league",
    )
    prompt, body = render_v9_prompt(
        (candidate,),
        match_details={303: {"advice": f"leaked {secret}"}},
    )
    assert secret not in redact(prompt, (secret,))
    assert secret not in json.dumps(redact(body, (secret,)))
