"""Prompt for one sandbox cycle. Version p8: a short break-even waits.

Odds are context, not an output.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Protocol

from predictor.constants import PAYOUT_KEEP
from predictor.services.advisor.cycle import CycleCandidate
from predictor.services.advisor.domain import (
    LLM_MAX_FAVORITE_ODD,
    LLM_MAX_PERIOD_GOALS,
    LLM_SHORT_FAVORITE_ODD,
    LLM_SHORT_ODD,
    LLM_SHORT_ODD_AFTER_MINUTE,
    LLM_SINGLE_MIN_ODD,
    LLM_WEAK_FAVORITE_ODD,
    MAX_MINUTE_REGULATION,
    MIN_ANALYSIS_ODD,
    POOL_DRAW_MIN_MINUTE,
    POOL_HIGH_SCORING_OVER25,
    POOL_MAX_MINUTE,
    POOL_MAX_OVERROUND,
    POOL_MAX_PERIOD_GOALS,
    POOL_MIN_MINUTE,
    POOL_MIN_ODD,
    POOL_QUOTE_MAX_AGE,
    QUOTE_MAX_AGE,
    RULE_DIFF2_LEAGUE,
    RULE_FAVORITE_LOSING_V2,
    RULE_HIGH_O25_DRAW,
    RULE_TIE_DEFICIT_V2,
    LineQuote,
)

PROMPT_VERSION = "p8"
PROMPT_V9 = "p9"

# minutes_left counts to these period ends. A match drops out of later cycles
# once the clock passes the last entry minute, so a short break-even still
# waits while a later cycle can see it.
_REGULATION_END = 90
_EXTRA_END = 120
_MAX_MINUTE_EXTRA = 110
_REGULATION_WAIT = _REGULATION_END - MAX_MINUTE_REGULATION
_EXTRA_WAIT = _EXTRA_END - _MAX_MINUTE_EXTRA

_PCT = Decimal("1")
_FAIR_PCT = Decimal("0.1")
_BOOK_QUANTUM = Decimal("0.001")
_HUNDRED = Decimal("100")


class _FirstOdd(Protocol):
    """Read-only. Frozen FirstOver has no setters, so neither does this."""

    @property
    def odd(self) -> Decimal: ...

    @property
    def minute(self) -> int | None: ...


def _odd_text(value: Decimal) -> str:
    return f"{value:.2f}"


def _price(odd: Decimal, first: _FirstOdd | None = None) -> dict[str, str | int]:
    """Break-even percentages after tax, plus optional first same-score Over."""
    implied = (_HUNDRED / odd).quantize(_PCT, rounding=ROUND_HALF_UP)
    breakeven_single = (_HUNDRED / (odd * PAYOUT_KEEP)).quantize(
        _PCT, rounding=ROUND_HALF_UP
    )
    pair_factor = (Decimal(1) / PAYOUT_KEEP).sqrt()
    breakeven_pair = ((_HUNDRED * pair_factor) / odd).quantize(
        _PCT, rounding=ROUND_HALF_UP
    )
    out: dict[str, str | int] = {
        "odd": str(odd),
        "implied_pct": str(implied),
        "breakeven_single_pct": str(breakeven_single),
        "breakeven_pair_leg_pct": str(breakeven_pair),
    }
    if first is not None:
        out["first_odd"] = str(first.odd)
        if first.minute is not None:
            out["first_odd_minute"] = int(first.minute)
    return out


def _instructions(*, min_combined_odd: Decimal, max_legs: int) -> str:
    keep = _odd_text(PAYOUT_KEEP)
    floor = _odd_text(min_combined_odd)
    quote_seconds = int(QUOTE_MAX_AGE.total_seconds())
    return " ".join(
        (
            "You are a risk filter over the baseline rule. Every candidate is "
            "a match in the second half or in extra time where the pre-match "
            "favourite trails by exactly one goal (or by one goal on aggregate "
            "for candidate_rule tie_deficit). The bet is Over N+0.5 for the "
            "candidate's period: one more goal by either team in that period. "
            "Baseline bets all of them. Keep the states that make money and "
            "drop the ones that lose it. Protecting the bankroll matters more "
            "than volume: when evidence is thin, do not bet.",
            f"A coupon pays stake x product of leg odds x {keep}. "
            "Each candidate.price gives implied_pct, breakeven_single_pct and "
            "breakeven_pair_leg_pct. Bet a leg only when your "
            "estimated_probability, as a percent, is at least the break-even "
            "of the coupon you put it in.",
            "Start from implied_pct and move away from it only with evidence "
            "present in the input.",
            "period = extra_time settles on extra-time goals only: n counts "
            "goals scored in extra time, goals from the 90 minutes do not "
            "count, and penalties never count. There is no track record for "
            "extra time in this sandbox, so bet only with clear evidence and "
            "prefer reject or wait otherwise. minutes_left counts to minute "
            "120.",
            f"The default coupon is a pair: the {keep} cut is taken once per "
            "coupon, so a leg in a pair only needs breakeven_pair_leg_pct "
            "while a single needs breakeven_single_pct. Any two candidates "
            "here clear the combined-odd floor together. Add a third leg only "
            "when it clears its own break-even. Never add a leg only to reach "
            "the floor; use wait instead. A single is allowed only when this "
            "cycle has exactly one candidate, and only when "
            f"estimated_probability x odd x {keep} is at least 1. A single in "
            "a cycle with two or more candidates, or a single below that "
            "value, rejects the whole reply. When one of two candidates is "
            "weak, do not bet the other alone. If estimated_probability is "
            "below breakeven_pair_leg_pct, or below breakeven_single_pct "
            "when the candidate is alone, and minutes_left is greater than "
            f"{_REGULATION_WAIT} in regulation or greater than {_EXTRA_WAIT} "
            "in extra time, decide wait, not reject. The price, an attacking "
            "substitute, or a later cycle can still change the state. Those "
            f"cutoffs are minute {_REGULATION_END} minus the last regulation "
            f"entry minute {MAX_MINUTE_REGULATION}, and minute {_EXTRA_END} "
            f"minus the last extra-time entry minute {_MAX_MINUTE_EXTRA}. "
            "reject only when minutes_left is equal to that cutoff or "
            "smaller, because a later cycle will not see the match. A coupon is "
            "accepted only when the product of its database odds is at least "
            f"{floor}; legs from different periods may share a coupon.",
            "Candidates were already filtered: at most "
            f"{LLM_MAX_PERIOD_GOALS} goals in the settlement period, a "
            "pre-match favourite priced under "
            f"{_odd_text(LLM_MAX_FAVORITE_ODD)}, no odd under "
            f"{_odd_text(LLM_SHORT_ODD)} after minute "
            f"{LLM_SHORT_ODD_AFTER_MINUTE} in regulation, and a lone candidate "
            "only when it is in regulation with an odd of at least "
            f"{_odd_text(LLM_SINGLE_MIN_ODD)}. Each one is already 2H or extra "
            "time (ET/BT), within the strategy minute cutoff for its period, "
            "with an open Over N+0.5 line for that period at odd >= "
            f"{_odd_text(MIN_ANALYSIS_ODD)} from a snapshot at most "
            f"{quote_seconds} seconds old.",
            "When stats_available is false, do not use high_shot_volume or "
            "low_tempo, and do not guess numbers that are absent. In extra "
            "time, stats cover the whole match, not only extra time.",
            "The Over price rises on its own while no goal is scored, so a "
            "rise from price.first_odd to price.odd is not a signal. A price "
            "that stayed flat or fell despite time passing, or next_goal_odds "
            "clearly favouring the favourite, is.",
            "Every reason code must follow from a field present in the input: "
            "high_shot_volume and low_tempo need stats, and red_card needs "
            "home_reds or away_reds above 0. short_favorite and weak_favorite "
            "read only detail.favorite.prematch_odd: short_favorite when it is "
            f"below {_odd_text(LLM_SHORT_FAVORITE_ODD)}, weak_favorite when it "
            f"is {_odd_text(LLM_WEAK_FAVORITE_ODD)} or higher. Between those "
            "bounds, and when prematch_odd is absent, use neither. Attach the "
            "matching code on bet, reject, and wait alike. Do not move "
            "estimated_probability because of it, and do not bet, reject, or "
            "wait because of it. The Over price is odd_too_low, never a "
            "favourite code.",
            "reject means the state itself is bad and stays rejected for this "
            "score and period. wait means the state is fine but this cycle "
            "has no valid coupon for it. A wait in regulation does not carry "
            "into extra time.",
            "Each candidate.detail is compact match context: minute, "
            "minutes_left, favorite (side and prematch_odd), next_goal_odds, "
            "last_goal and minutes_since_last_goal, Goal events, et_home and "
            "et_away in extra time, stats when available, reds, team goal "
            "form, lineup strength, attack subs, plus the pre-match "
            "predictions advice, expected_home, expected_away, pct_draw and "
            "comparison. Those predictions describe the match before kickoff, "
            "and the comparison labels are Polish (Atak, Obrona, H2H, Forma, "
            "Gole, Ogółem, Poisson).",
            "Reply with JSON only, no markdown, matching the response schema. "
            "Field types, ranges, and reason codes are in that schema. Do not "
            "add fields and do not send an odd. Decide each listed fixture_id "
            "exactly once. A bet must appear in exactly one coupon of 1 to "
            f"{max_legs} fixture ids.",
        )
    )


def render_cycle_prompt(
    candidates: Sequence[CycleCandidate],
    *,
    min_combined_odd: Decimal,
    max_legs: int,
    match_details: Mapping[int, dict[str, Any]] | None = None,
    first_odds: Mapping[int, _FirstOdd] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the prompt and the JSON stored on the cycle."""
    details = {} if match_details is None else match_details
    first = {} if first_odds is None else first_odds
    body = {
        "candidates": [
            {
                "fixture_id": item.fixture_id,
                "period": item.period,
                "goals_home": item.goals_home,
                "goals_away": item.goals_away,
                "n": item.n,
                "candidate_rule": item.candidate_rule,
                "price": _price(item.odd, first.get(item.fixture_id)),
                "detail": details.get(item.fixture_id),
            }
            for item in candidates
        ],
        "min_combined_odd": str(min_combined_odd),
        "max_legs": max_legs,
    }
    prompt = (
        _instructions(min_combined_odd=min_combined_odd, max_legs=max_legs)
        + f" Candidates: {json.dumps(body, ensure_ascii=True)}"
    )
    return prompt, body


def _price_v9(
    odd: Decimal,
    *,
    under_odd: Decimal | None = None,
    first: _FirstOdd | None = None,
    odd_change_10m: Decimal | None = None,
) -> dict[str, str | int]:
    """No-vig market context for p9. Never includes break-even or tax."""
    out: dict[str, str | int] = {"odd": str(odd)}
    if under_odd is not None:
        quote = LineQuote(odd=odd, tradable=True, captured_at=None, under_odd=under_odd)
        book = quote.overround()
        fair = quote.fair_probability()
        if book is not None and fair is not None:
            out["under_odd"] = str(under_odd)
            out["overround"] = str(book.quantize(_BOOK_QUANTUM, rounding=ROUND_HALF_UP))
            out["fair_prob_pct"] = str(
                (fair * _HUNDRED).quantize(_FAIR_PCT, rounding=ROUND_HALF_UP)
            )
    if first is not None:
        out["first_odd"] = str(first.odd)
        if first.minute is not None:
            out["first_odd_minute"] = int(first.minute)
    if odd_change_10m is not None:
        out["odd_change_10m"] = f"{odd_change_10m:+.3f}"
    return out


def _instructions_v9() -> str:
    quote_seconds = int(POOL_QUOTE_MAX_AGE.total_seconds())
    return " ".join(
        (
            "You evaluate live football matches independently for an Over "
            "N+0.5 bet (at least one more goal by either team before full "
            "time in regulation). Judge each match solely on its own "
            "evidence. Do not compare candidates against each other, do not "
            "apply tax or coupon rules, and do not assemble coupons: always "
            "return an empty coupons list []. A separate deterministic engine "
            "handles coupon assembly and staking from your calibrated "
            "probabilities.",
            "Every candidate already passed data-hygiene gates: second half "
            f"minutes {POOL_MIN_MINUTE} to {POOL_MAX_MINUTE}, at most "
            f"{POOL_MAX_PERIOD_GOALS} goals scored, live stats present "
            "(stats_available is true), open Over N+0.5 odd >= "
            f"{_odd_text(POOL_MIN_ODD)}, quote age <= {quote_seconds} "
            f"seconds, and two-way overround <= {POOL_MAX_OVERROUND:.3f}. "
            f"Candidate rules: {RULE_DIFF2_LEAGUE} is a League match with a "
            "2- or 3-goal lead (2:0, 0:2, 3:0, 0:3); "
            f"{RULE_HIGH_O25_DRAW} is a 0:0 or 1:1 draw in minutes "
            f"{POOL_DRAW_MIN_MINUTE} to {POOL_MAX_MINUTE} with pre-match "
            f"over_2_5_odd < {_odd_text(POOL_HIGH_SCORING_OVER25)}; "
            f"{RULE_FAVORITE_LOSING_V2} and {RULE_TIE_DEFICIT_V2} are a "
            "pre-match favourite priced under "
            f"{_odd_text(LLM_MAX_FAVORITE_ODD)} trailing by 1 goal (or 1 "
            "goal on aggregate).",
            "Calibration: price.fair_prob_pct is the bookmaker's no-vig "
            "probability of another goal with margin removed. Treat "
            "fair_prob_pct / 100 as your calibrated baseline prior. In an "
            "average or neutral match, keep estimated_probability within "
            "0.04 of fair_prob_pct / 100. Move away from that band only "
            "when detail.stats_2h is clearly elevated or clearly dead, and "
            "keep the move modest. Never inflate estimated_probability to "
            "force a bet. All else equal, fewer minutes_left strictly "
            "lowers the probability of another goal.",
            "Second-half tempo: detail.stats holds full-match cumulative "
            "totals, whereas detail.stats_2h holds second-half volume only "
            "(shots_on, shots, shots_inside_box, corners, xg). Always "
            "prioritise detail.stats_2h to judge current tempo. About 2 to "
            "4 shots_on in the whole second half is ordinary tempo: do not "
            "call it high_shot_volume and do not leave the 0.04 band. "
            "high_shot_volume needs a clearly higher second-half volume. "
            "High first-half totals in detail.stats with near-zero "
            "detail.stats_2h mean the game has died in the second half: "
            "classify that as low_tempo and reject, never high_shot_volume.",
            "Price movement: Over odds naturally drift upward as time "
            "passes without a goal. price.odd_change_10m is the Over price "
            "change over the last 5 to 12 minutes at the same score. A "
            "flat, falling, or slowly rising price (odd_change_10m <= "
            "+0.08) is that normal drift: it is not by itself attacking "
            "pressure and it does not justify leaving the 0.04 band. A "
            "steep rise (odd_change_10m >= +0.30) signals a flat or dying "
            "match and must not be scored above the same match with a slow "
            "drift. Use detail.over_2_5_odd, detail.league_avg_goals, "
            "detail.table_context (points split and standings moves), "
            "detail.attack_subs, home_reds, away_reds, and "
            "minutes_since_last_goal as supporting context.",
            "Decision meanings: bet when concrete second-half attacking "
            "evidence puts your true estimated_probability meaningfully above "
            "fair_prob_pct / 100. wait when the match is open or promising "
            "rather than dead, but the current price is short or second-half "
            "pressure needs a few more minutes to confirm — a waited match "
            "will be re-evaluated automatically. Do not permanently reject an "
            "open match solely because the price is short. reject when the "
            "match state itself is poor (low second-half tempo, defensive "
            "lockdown, sterile possession, or little time left without "
            "pressure); a rejected score state is not re-evaluated.",
            "Reason codes must follow strictly from fields present in the "
            "input: high_shot_volume and low_tempo require stats_available "
            "and must reflect second-half tempo (stats_2h when present, "
            "otherwise stats); red_card requires detail.match.home_reds > 0 "
            "or detail.match.away_reds > 0. When either count is above 0, "
            "reasons must include red_card. A red card for the side "
            "protecting the lead raises or holds estimated_probability "
            "versus the same match with no red card; favorite_pressure "
            "requires attacking pressure evidence; odd_too_low applies only "
            "to a short Over price and must never be attached to a bet "
            "decision; late_minute applies when minutes_left is small; "
            "short_favorite requires detail.favorite.prematch_odd below "
            f"{_odd_text(LLM_SHORT_FAVORITE_ODD)} and weak_favorite requires "
            f"{_odd_text(LLM_WEAK_FAVORITE_ODD)} or higher (use neither "
            "when absent or between those bounds).",
            "Each candidate.detail is compact match context: minute, "
            "minutes_left, favorite (side and prematch_odd), next_goal_odds, "
            "last_goal and minutes_since_last_goal, Goal events, stats and "
            "stats_2h, table_context, over_2_5_odd, league_avg_goals, reds, "
            "team goal form, lineup strength, attack subs, plus pre-match "
            "predictions (advice, expected_home, expected_away, pct_draw, "
            "comparison with Polish labels: Atak, Obrona, H2H, Forma, Gole, "
            "Ogółem, Poisson). table_context.split and table_context.moves "
            "are Polish sentences about the points split and rank moves.",
            "Reply with JSON only, no markdown, matching the response schema. "
            "Do not add fields and do not output an odd. Decide each listed "
            "fixture_id exactly once, and set coupons to [].",
        )
    )


def render_v9_prompt(
    candidates: Sequence[CycleCandidate],
    *,
    match_details: Mapping[int, dict[str, Any]] | None = None,
    first_odds: Mapping[int, _FirstOdd] | None = None,
    odd_changes: Mapping[int, Decimal] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the p9 prompt (no-vig, independent scoring) and cycle body."""
    details = {} if match_details is None else match_details
    first = {} if first_odds is None else first_odds
    changes = {} if odd_changes is None else odd_changes
    body = {
        "candidates": [
            {
                "fixture_id": item.fixture_id,
                "period": item.period,
                "goals_home": item.goals_home,
                "goals_away": item.goals_away,
                "n": item.n,
                "candidate_rule": item.candidate_rule,
                "price": _price_v9(
                    item.odd,
                    under_odd=item.under_odd,
                    first=first.get(item.fixture_id),
                    odd_change_10m=changes.get(item.fixture_id),
                ),
                "detail": details.get(item.fixture_id),
            }
            for item in candidates
        ],
    }
    prompt = _instructions_v9() + f" Candidates: {json.dumps(body, ensure_ascii=True)}"
    return prompt, body
