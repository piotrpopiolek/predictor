"""Price an Over N+0.5 leg and select pool A/B/C candidates. No I/O.

The board leg uses the Over price alone. A pool also needs the Under from
that same snapshot, so the book is not mixed across two quote times.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from predictor.services.advisor.cycle import CycleCandidate
from predictor.services.advisor.domain import (
    LLM_MAX_FAVORITE_ODD,
    LLM_SINGLE_MIN_ODD,
    LLM_STATUSES,
    MIN_ANALYSIS_ODD,
    CandidateView,
    LineQuote,
    Period,
    PlayLimits,
    PoolFacts,
    assess,
    over_line_matches,
    over_under_market,
    period_for,
    pool_hygiene_miss,
    pool_shape,
    prompt_gate_misses,
    under_line_matches,
)
from predictor.services.advisor.sql import OverUnderRow
from predictor.services.live_board.domain import (
    FirstLegScore,
    LiveMatch,
    favorite_outnumbered_after_red,
    favorite_prematch_odd,
    is_favorite_losing,
    is_opening_leg,
    is_second_leg,
    is_tie_deficit,
    next_goal_reasons,
)
from predictor.services.next_goal_rules import match_minute

StateKey = tuple[int, str, int, int, int]


@dataclass(frozen=True, slots=True)
class MatchSnapshot:
    fixture_id: int
    status_short: str
    elapsed: int | None
    extra: int | None
    goals_home: int | None
    goals_away: int | None
    extratime_home: int | None
    extratime_away: int | None
    rule: str
    league_id: int = 0
    favorite_odd: Decimal | None = None
    league_type: str = ""
    prematch_over25: Decimal | None = None
    stats_available: bool = False
    home_reds: int = 0
    away_reds: int = 0


def candidate_signature(
    candidates: Sequence[CycleCandidate],
) -> tuple[StateKey, ...]:
    return tuple(
        sorted(
            (
                item.fixture_id,
                item.period,
                item.goals_home,
                item.goals_away,
                item.ordinal,
            )
            for item in candidates
        )
    )


def playable_candidate(
    match: MatchSnapshot,
    rows: Sequence[OverUnderRow],
    *,
    limits: PlayLimits,
    now: datetime,
    open_fixtures: frozenset[int],
    rejected: frozenset[StateKey],
    for_llm: bool = False,
    min_odd: Decimal = MIN_ANALYSIS_ODD,
) -> CycleCandidate | None:
    """Build a priced Over N+0.5 leg, or None when the match is not playable.

    Always requires a playable Over N+0.5 (period line, minute limits,
    ``min_odd``, quote age). LLM analysis keeps ``MIN_ANALYSIS_ODD`` so
    partners can combine; baseline passes strategy ``min_combined_odd``.
    ``for_llm`` also requires status in ``LLM_STATUSES`` and an empty
    ``prompt_gate_misses`` (period goals, favourite odd, short late).
    """
    if for_llm and match.status_short not in LLM_STATUSES:
        return None
    period = period_for(match.status_short)
    if period is None:
        return None
    quote = quote_for_period(
        rows,
        period=period,
        goals_home=match.goals_home,
        goals_away=match.goals_away,
        extratime_home=match.extratime_home,
        extratime_away=match.extratime_away,
    )
    view = CandidateView(
        fixture_id=match.fixture_id,
        status_short=match.status_short,
        elapsed=match.elapsed,
        extra=match.extra,
        goals_home=match.goals_home,
        goals_away=match.goals_away,
        extratime_home=match.extratime_home,
        extratime_away=match.extratime_away,
        quote=quote,
        market_known=over_under_market(period) is not None,
        in_open_coupon=match.fixture_id in open_fixtures,
        state_rejected=False,
    )
    play = assess(view, limits, now)
    floor = max(MIN_ANALYSIS_ODD, min_odd)
    if (
        not play.playable
        or play.period is None
        or play.n is None
        or play.state is None
        or quote is None
        or quote.odd is None
        or quote.odd < floor
    ):
        return None
    if for_llm and prompt_gate_misses(
        period=play.period,
        n=play.n,
        minute=match_minute(match.status_short, match.elapsed, match.extra),
        odd=quote.odd,
        favorite_odd=match.favorite_odd,
    ):
        return None
    key = (
        play.state.fixture_id,
        play.state.period.value,
        play.state.goals_home,
        play.state.goals_away,
        play.state.ordinal,
    )
    if key in rejected or match.fixture_id in open_fixtures:
        return None
    return CycleCandidate(
        fixture_id=match.fixture_id,
        period=play.state.period.value,
        goals_home=play.state.goals_home,
        goals_away=play.state.goals_away,
        ordinal=play.state.ordinal,
        candidate_rule=match.rule,
        odd=quote.odd,
        n=play.n,
        under_odd=quote.under_odd,
    )


def lone_candidate_allowed(
    candidates: Sequence[CycleCandidate],
    *,
    min_combined_odd: Decimal,
) -> bool:
    """Whether a candidate set may call the model. Empty or 2+ always ok."""
    if len(candidates) != 1:
        return True
    sole = candidates[0]
    if sole.period != Period.REGULATION.value:
        return False
    return sole.odd >= max(min_combined_odd, LLM_SINGLE_MIN_ODD)


_LEGACY_RULES = frozenset({"favorite_losing", "tie_deficit"})


def select_strategy_snapshots(
    matches: Sequence[LiveMatch],
    rules: Sequence[str],
    *,
    facts: Mapping[int, PoolFacts] | None = None,
    quotes: Mapping[int, Sequence[OverUnderRow]] | None = None,
    now: datetime | None = None,
    first_legs: Mapping[int, FirstLegScore] | None = None,
    opening_leg_ids: Collection[int] | None = None,
) -> tuple[MatchSnapshot, ...]:
    """One snapshot per match, using the first requested rule that fits.

    Legacy ``favorite_losing`` / ``tie_deficit`` follow the next-goal board.
    Pool rules A/B/C also require the quote hygiene (stats, 90s, overround).
    """
    known = facts or {}
    priced = quotes or {}
    legs = first_legs or {}
    openings = opening_leg_ids or ()
    chosen: list[MatchSnapshot] = []
    for match in matches:
        rule = _first_rule(
            match,
            rules,
            facts=known.get(match.fixture_id, PoolFacts()),
            rows=priced.get(match.fixture_id, ()),
            now=now,
            first_leg=legs.get(match.fixture_id),
            opening=match.fixture_id in openings,
        )
        if rule is None:
            continue
        context = known.get(match.fixture_id, PoolFacts())
        chosen.append(_snapshot(match, rule, context))
    return tuple(chosen)


def _first_rule(
    match: LiveMatch,
    rules: Sequence[str],
    *,
    facts: PoolFacts,
    rows: Sequence[OverUnderRow],
    now: datetime | None,
    first_leg: FirstLegScore | None,
    opening: bool,
) -> str | None:
    legacy = next_goal_reasons(match, first_leg, opening_leg=opening)
    trailing, deficit = _pool_flags(match, first_leg, opening)
    minute = match_minute(match.status_short, match.elapsed, match.extra)
    scored = match.goals_home is not None and match.goals_away is not None
    for rule in rules:
        if rule in _LEGACY_RULES:
            if rule in legacy:
                return rule
            continue
        if not scored:
            continue
        if not pool_shape(
            rule,
            league_type=facts.league_type,
            goals_home=int(match.goals_home or 0),
            goals_away=int(match.goals_away or 0),
            minute=minute,
            prematch_over25=facts.prematch_over25,
            favorite_trailing=trailing and _short_favorite(match),
            tie_deficit=deficit and _short_favorite(match),
        ):
            continue
        if _pool_quote_miss(match, rows, now, facts.stats_available) is not None:
            continue
        return rule
    return None


def _pool_flags(
    match: LiveMatch, first_leg: FirstLegScore | None, opening: bool
) -> tuple[bool, bool]:
    if opening or is_opening_leg(match.round, match.leg):
        return False, False
    if favorite_outnumbered_after_red(match):
        return False, False
    return_leg = is_second_leg(match.round, match.leg) or first_leg is not None
    trailing = (not return_leg) and is_favorite_losing(match)
    return trailing, is_tie_deficit(match, first_leg)


def _short_favorite(match: LiveMatch) -> bool:
    odd = favorite_prematch_odd(match)
    return odd is not None and odd < LLM_MAX_FAVORITE_ODD


def _pool_quote_miss(
    match: LiveMatch,
    rows: Sequence[OverUnderRow],
    now: datetime | None,
    stats_available: bool,
) -> str | None:
    if now is None or match.goals_home is None or match.goals_away is None:
        return "quote_age"
    quote = quote_for_period(
        rows,
        period=Period.REGULATION,
        goals_home=match.goals_home,
        goals_away=match.goals_away,
        extratime_home=match.et_home,
        extratime_away=match.et_away,
    )
    odd = None if quote is None else quote.odd
    under = None if quote is None else quote.under_odd
    captured = None if quote is None else quote.captured_at
    if quote is None or not quote.tradable:
        return "odd"
    return pool_hygiene_miss(
        period=Period.REGULATION,
        status_short=match.status_short,
        odd=odd,
        under_odd=under,
        captured_at=captured,
        now=now,
        stats_available=stats_available,
    )


def _snapshot(match: LiveMatch, rule: str, facts: PoolFacts) -> MatchSnapshot:
    return MatchSnapshot(
        fixture_id=match.fixture_id,
        status_short=match.status_short,
        elapsed=match.elapsed,
        extra=match.extra,
        goals_home=match.goals_home,
        goals_away=match.goals_away,
        extratime_home=match.et_home,
        extratime_away=match.et_away,
        rule=rule,
        league_id=match.league_id,
        favorite_odd=favorite_prematch_odd(match),
        league_type=facts.league_type,
        prematch_over25=facts.prematch_over25,
        stats_available=facts.stats_available,
        home_reds=match.home_reds,
        away_reds=match.away_reds,
    )


def quote_for_period(
    rows: Sequence[OverUnderRow],
    *,
    period: Period,
    goals_home: int | None,
    goals_away: int | None,
    extratime_home: int | None,
    extratime_away: int | None,
) -> LineQuote | None:
    """Over N+0.5 for the settlement period's own market.

    The odds row must carry the same scoreboard as the candidate. Live
    snapshots stamp total goals; a pre-goal Over line must not price a
    post-goal board. Under is attached only when it shares the Over
    snapshot time.
    """
    market = over_under_market(period)
    if market is None:
        return None
    if period is Period.EXTRA_TIME:
        n = (extratime_home or 0) + (extratime_away or 0)
        board = _board_score(goals_home, goals_away)
    else:
        if goals_home is None or goals_away is None:
            return None
        n = goals_home + goals_away
        board = (goals_home, goals_away)
    if board is None:
        return None
    over = None
    under_at: dict[datetime, OverUnderRow] = {}
    for row in rows:
        if row.market != market:
            continue
        if (row.home_goals, row.away_goals) != board:
            continue
        if over_line_matches(row.label, row.handicap, n):
            over = row
        elif under_line_matches(row.label, row.handicap, n) and row.captured_at:
            under_at[row.captured_at] = row
    if over is None:
        return None
    paired = under_at.get(over.captured_at) if over.captured_at else None
    return LineQuote(
        odd=over.odd,
        tradable=over.tradable,
        captured_at=over.captured_at,
        under_odd=None if paired is None else paired.odd,
    )


def fixtures_needing_odds_refresh(
    matches: Sequence[MatchSnapshot],
    quotes: dict[int, tuple[OverUnderRow, ...]],
    *,
    only: frozenset[int] | None = None,
) -> tuple[int, ...]:
    """Fixtures whose Over/Under snapshot is stamped at a different board score.

    ``only`` limits the check to LLM-gate fixtures (the set about to enter the
    prompt). A true ``no_line`` at the matching score does not need a refresh.
    """
    need: list[int] = []
    for match in matches:
        if only is not None and match.fixture_id not in only:
            continue
        rows = quotes.get(match.fixture_id, ())
        if not rows:
            continue
        period = period_for(match.status_short)
        if period is None:
            continue
        market = over_under_market(period)
        if market is None:
            continue
        board = _board_score(match.goals_home, match.goals_away)
        if board is None:
            continue
        stamped = tuple(row for row in rows if row.market == market)
        if not stamped:
            continue
        if any((row.home_goals, row.away_goals) == board for row in stamped):
            continue
        need.append(match.fixture_id)
    return tuple(need)


def _board_score(
    goals_home: int | None, goals_away: int | None
) -> tuple[int, int] | None:
    if goals_home is None or goals_away is None:
        return None
    return goals_home, goals_away
