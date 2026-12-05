"""Pure next-goal rules for the advisor. No database, clock, or HTTP.

A bet is Over N+0.5 inside one settlement period. A goal in the other
period does not settle it. Callers pass the quote for that period's own
Over/Under market; this module does not borrow the other period's line.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum

from predictor.constants import (
    FINISHED_FIXTURE_STATUSES,
    IRREGULAR_FIXTURE_STATUSES,
    PAYOUT_KEEP,
)
from predictor.services.next_goal_rules import (
    LLM_MAX_FAVORITE_ODD as LLM_MAX_FAVORITE_ODD,
)
from predictor.services.next_goal_rules import (
    LLM_MAX_PERIOD_GOALS as LLM_MAX_PERIOD_GOALS,
)
from predictor.services.next_goal_rules import match_minute

_ODD_QUANTUM = Decimal("0.001")
_RATE_QUANTUM = Decimal("0.0001")
_MONEY_QUANTUM = Decimal("0.01")
_ONE = Decimal(1)
# Single-leg floor to enter LLM analysis. Coupon profitability stays on
# strategy min_combined_odd (typically 1.600) across 1–3 legs. Baseline
# singles use that strategy floor directly (see playable_candidate min_odd).
MIN_ANALYSIS_ODD = Decimal("1.200")
# Freshness of the Over N+0.5 snapshot for every strategy (baseline and LLM).
QUOTE_MAX_AGE = timedelta(seconds=300)
# LLM prompt: 2H or extra time, Over N+0.5 open, odd >= MIN_ANALYSIS_ODD,
# snapshot within QUOTE_MAX_AGE. Baseline also uses 1H/HT, but only at or
# above strategy min_combined_odd.
LLM_STATUS = "2H"
LLM_STATUSES = frozenset({"2H", "ET", "BT"})
# Prompt gate (for_llm only). Short-late floor matches MIN_ANALYSIS_ODD so
# the model sees more late candidates; coupon floor stays min_combined_odd
# and lone singles still need LLM_SINGLE_MIN_ODD. G1/G2 live in
# next_goal_rules (LLM_MAX_PERIOD_GOALS, LLM_MAX_FAVORITE_ODD).
LLM_SHORT_FAVORITE_ODD = Decimal("1.500")  # below: short_favorite
LLM_WEAK_FAVORITE_ODD = Decimal("1.800")  # at or above: weak_favorite
LLM_SHORT_ODD = Decimal("1.200")
LLM_SHORT_ODD_AFTER_MINUTE = 60
LLM_SINGLE_MIN_ODD = Decimal("1.800")
# Default last regulation minute on a new strategy version.
MAX_MINUTE_REGULATION = 83
# Pools A/B/C. The live next-goal board keeps QUOTE_MAX_AGE and G1 (N ≤ 2).
POOL_QUOTE_MAX_AGE = timedelta(seconds=90)
POOL_MAX_OVERROUND = Decimal("1.085")
POOL_MIN_ODD = Decimal("1.250")
POOL_MAX_PERIOD_GOALS = 3
POOL_MIN_MINUTE = 46
POOL_DRAW_MIN_MINUTE = 56
POOL_MAX_MINUTE = 75
POOL_HIGH_SCORING_OVER25 = Decimal("1.550")
# A waited state is priced again when the Over rises by at least this much.
WAIT_ODD_JUMP = Decimal("0.150")
RULE_DIFF2_LEAGUE = "diff2_league"
RULE_HIGH_O25_DRAW = "high_o25_draw"
RULE_FAVORITE_LOSING_V2 = "favorite_losing_v2"
RULE_TIE_DEFICIT_V2 = "tie_deficit_v2"
_POOL_RULES = frozenset(
    {
        RULE_DIFF2_LEAGUE,
        RULE_HIGH_O25_DRAW,
        RULE_FAVORITE_LOSING_V2,
        RULE_TIE_DEFICIT_V2,
    }
)

REGULATION_OVER_UNDER = "over/under line"
# Live dictionary name (lowercased). Same Over value labels as regulation.
EXTRA_TIME_OVER_UNDER = "over/under extra time"

_REGULATION = frozenset({"1H", "HT", "2H"})
_EXTRA_TIME = frozenset({"ET", "BT"})
_PENALTIES = frozenset({"P"})


class Period(StrEnum):
    REGULATION = "regulation"
    EXTRA_TIME = "extra_time"


class Skip(StrEnum):
    NO_LINE = "no_line"
    SUSPENDED = "suspended"
    STALE_ODD = "stale_odd"
    MINUTE_CUTOFF = "minute_cutoff"
    PENALTIES = "penalties"
    NOT_IN_PLAY = "not_in_play"
    OPEN_COUPON = "open_coupon"
    REJECTED_STATE = "rejected_state"


class PromptGate(StrEnum):
    """LLM-only candidate filters beyond status / minute / line / min odd."""

    PERIOD_GOALS = "period_goals"
    FAVORITE_ODD = "favorite_odd"
    SHORT_LATE = "short_late"


class Settlement(StrEnum):
    PENDING = "pending"
    WON = "won"
    LOST = "lost"
    VOID = "void"
    MANUAL = "manual"


class LiveProgress(StrEnum):
    """Live preview of a leg or coupon. Not a ledger settlement."""

    HIT = "hit"
    OPEN = "open"
    LOST = "lost"
    VOID = "void"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class StateKey:
    fixture_id: int
    period: Period
    goals_home: int
    goals_away: int
    ordinal: int


@dataclass(frozen=True, slots=True)
class PoolFacts:
    """Market context for pools A/B/C. The next-goal board does not read it."""

    league_type: str = ""
    prematch_over25: Decimal | None = None
    stats_available: bool = False
    league_avg_goals: Decimal | None = None
    odd_change_10m: Decimal | None = None


@dataclass(frozen=True, slots=True)
class LineQuote:
    odd: Decimal | None
    tradable: bool
    captured_at: datetime | None
    under_odd: Decimal | None = None

    def overround(self) -> Decimal | None:
        """Book of Over and Under. None until both prices exist."""
        if self.odd is None or self.under_odd is None:
            return None
        if self.odd <= _ONE or self.under_odd <= _ONE:
            return None
        book = _ONE / self.odd + _ONE / self.under_odd
        return book.quantize(_RATE_QUANTUM, rounding=ROUND_HALF_UP)

    def fair_probability(self) -> Decimal | None:
        """No-vig probability of Over. None until the book is known."""
        book = self.overround()
        if book is None or self.odd is None or book == 0:
            return None
        return ((_ONE / self.odd) / book).quantize(
            _RATE_QUANTUM, rounding=ROUND_HALF_UP
        )


@dataclass(frozen=True, slots=True)
class CandidateView:
    fixture_id: int
    status_short: str
    elapsed: int | None
    extra: int | None
    goals_home: int | None
    goals_away: int | None
    extratime_home: int | None
    extratime_away: int | None
    quote: LineQuote | None
    market_known: bool
    in_open_coupon: bool
    state_rejected: bool


@dataclass(frozen=True, slots=True)
class PlayLimits:
    max_minute_regulation: int
    max_minute_extra: int
    max_quote_age: timedelta


@dataclass(frozen=True, slots=True)
class Playability:
    code: Skip | None
    period: Period | None
    n: int | None
    state: StateKey | None

    @property
    def playable(self) -> bool:
        return self.code is None


@dataclass(frozen=True, slots=True)
class FinalScore:
    status_short: str
    fulltime_home: int | None
    fulltime_away: int | None
    extratime_home: int | None
    extratime_away: int | None
    final_refreshed: bool
    awaiting_manual: bool


@dataclass(frozen=True, slots=True)
class LiveScore:
    """Fixture scoreboard for a live coupon preview. No settlement flags."""

    status_short: str
    goals_home: int | None
    goals_away: int | None
    fulltime_home: int | None
    fulltime_away: int | None
    extratime_home: int | None
    extratime_away: int | None


# Regulation period is over once the match leaves 1H/HT/2H (including ET).
_REGULATION_ENDED = frozenset({"ET", "BT", "P", "FT", "AET", "PEN"})
# Extra-time period ends at penalties or a finished status.
_EXTRA_TIME_ENDED = frozenset({"P", "FT", "AET", "PEN"})
# Interrupt mid-match: keep reading the live board for the open period.
_IN_PLAY_PAUSE = frozenset({"SUSP", "INT", "LIVE"})


def period_for(status_short: str) -> Period | None:
    if status_short in _REGULATION:
        return Period.REGULATION
    if status_short in _EXTRA_TIME:
        return Period.EXTRA_TIME
    return None


def over_half_line(n: int) -> Decimal:
    """The Over price line for N goals already scored: N+0.5."""
    return (Decimal(n) + Decimal("0.5")).quantize(Decimal("0.1"))


def over_line_matches(label: str, handicap: str, n: int) -> bool:
    """True when this live row is Over N+0.5, not another total."""
    return _half_line_matches(label, handicap, n, "over")


def under_line_matches(label: str, handicap: str, n: int) -> bool:
    """True when this live row is Under N+0.5, the other side of the book."""
    return _half_line_matches(label, handicap, n, "under")


def _half_line_matches(label: str, handicap: str, n: int, side: str) -> bool:
    target = over_half_line(n)
    folded = " ".join(label.strip().casefold().split())
    handicap_line = _line_number(handicap)
    if folded == side and handicap_line == target:
        return True
    prefix = f"{side} "
    if folded.startswith(prefix):
        named = _line_number(folded.removeprefix(prefix))
        return named == target and handicap_line in (None, target)
    return False


def over_under_market(period: Period) -> str | None:
    if period is Period.REGULATION:
        return REGULATION_OVER_UNDER
    return EXTRA_TIME_OVER_UNDER


def assess(candidate: CandidateView, limits: PlayLimits, now: datetime) -> Playability:
    if candidate.status_short in _PENALTIES:
        return _blocked(Skip.PENALTIES)
    period = period_for(candidate.status_short)
    if period is None:
        return _blocked(Skip.NOT_IN_PLAY)
    score = _scoreboard(candidate)
    if score is None:
        return _blocked(Skip.NOT_IN_PLAY, period)
    n = _period_goals(period, score, candidate)
    state = StateKey(
        fixture_id=candidate.fixture_id,
        period=period,
        goals_home=score[0],
        goals_away=score[1],
        ordinal=n + 1,
    )
    minute = match_minute(candidate.status_short, candidate.elapsed, candidate.extra)
    limit = (
        limits.max_minute_extra
        if period is Period.EXTRA_TIME
        else limits.max_minute_regulation
    )
    if minute is None or minute > limit:
        return _blocked(Skip.MINUTE_CUTOFF, period, n, state)
    blocked = _quote_block(candidate, limits.max_quote_age, now)
    if blocked is None and candidate.in_open_coupon:
        blocked = Skip.OPEN_COUPON
    if blocked is None and candidate.state_rejected:
        blocked = Skip.REJECTED_STATE
    if blocked is not None:
        return _blocked(blocked, period, n, state)
    return Playability(code=None, period=period, n=n, state=state)


def wait_continues(started: Period, current: Period) -> bool:
    """A wait does not cross from regulation into extra time."""
    return started == current


def pool_shape(
    rule: str,
    *,
    league_type: str,
    goals_home: int,
    goals_away: int,
    minute: int | None,
    prematch_over25: Decimal | None,
    favorite_trailing: bool,
    tie_deficit: bool,
) -> bool:
    """Score and clock shape of one pool rule. Hygiene is separate."""
    if rule not in _POOL_RULES:
        return False
    total = goals_home + goals_away
    margin = abs(goals_home - goals_away)
    if rule == RULE_DIFF2_LEAGUE:
        return (
            league_type.casefold() == "league"
            and margin >= 2
            and total <= POOL_MAX_PERIOD_GOALS
            and _minute_in(minute, POOL_MIN_MINUTE, POOL_MAX_MINUTE)
        )
    if rule == RULE_HIGH_O25_DRAW:
        return (
            goals_home == goals_away
            and total <= LLM_MAX_PERIOD_GOALS
            and prematch_over25 is not None
            and prematch_over25 < POOL_HIGH_SCORING_OVER25
            and _minute_in(minute, POOL_DRAW_MIN_MINUTE, POOL_MAX_MINUTE)
        )
    if rule == RULE_FAVORITE_LOSING_V2:
        return favorite_trailing and _open_score(total, minute)
    return tie_deficit and _open_score(total, minute)


def pool_hygiene_miss(
    *,
    period: Period | None,
    status_short: str,
    odd: Decimal | None,
    under_odd: Decimal | None,
    captured_at: datetime | None,
    now: datetime,
    stats_available: bool,
) -> str | None:
    """Why a shaped pool match is not quotable. None means it passes."""
    if period is not Period.REGULATION or status_short not in LLM_STATUSES:
        return "period"
    if not stats_available:
        return "stats"
    if odd is None or odd < POOL_MIN_ODD:
        return "odd"
    book = LineQuote(
        odd=odd, tradable=True, captured_at=captured_at, under_odd=under_odd
    ).overround()
    if book is None or book > POOL_MAX_OVERROUND:
        return "overround"
    if captured_at is None or _stale(captured_at, now, POOL_QUOTE_MAX_AGE):
        return "quote_age"
    return None


def _open_score(total: int, minute: int | None) -> bool:
    return total <= POOL_MAX_PERIOD_GOALS and _minute_in(
        minute, POOL_MIN_MINUTE, POOL_MAX_MINUTE
    )


def _minute_in(minute: int | None, start: int, end: int) -> bool:
    return minute is not None and start <= minute <= end


_MOVE_MIN = timedelta(minutes=5)
_MOVE_MAX = timedelta(minutes=12)


def over_odd_change(
    current_odd: Decimal,
    current_at: datetime,
    rows: Sequence[tuple[datetime, Decimal]],
) -> Decimal | None:
    """Current Over minus the earliest price 5–12 minutes earlier.

    ``rows`` are already the same fixture, score and N+0.5 line.
    """
    if current_at.tzinfo is None:
        return None
    earlier: datetime | None = None
    price: Decimal | None = None
    for captured, odd in rows:
        if captured.tzinfo is None or captured >= current_at:
            continue
        age = current_at - captured
        if age < _MOVE_MIN or age > _MOVE_MAX:
            continue
        if earlier is None or captured < earlier:
            earlier = captured
            price = odd
    if price is None:
        return None
    return (current_odd - price).quantize(_ODD_QUANTUM, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class WaitMark:
    """Last wait for one score state. Reds and subs are what the model saw."""

    evaluated_at: datetime
    odd: Decimal | None
    reds: int
    attack_subs: frozenset[str]


def attack_sub_key(clock: object, team: object, summary: object) -> str:
    """Display key kept for cycles stored before sub ids."""
    return f"{clock}|{team}|{summary}"


def wait_mark_from_detail(
    *,
    evaluated_at: datetime,
    odd: Decimal | None,
    detail: object,
) -> WaitMark:
    """Build a wait mark from the detail stored on that cycle."""
    return WaitMark(
        evaluated_at=evaluated_at,
        odd=odd,
        reds=_detail_reds(detail),
        attack_subs=_detail_subs(detail),
    )


def wait_reopen(
    mark: WaitMark,
    *,
    now: datetime,
    wait_minutes: int,
    odd: Decimal,
    reds: int,
    attack_subs: frozenset[str],
) -> bool:
    """Whether a waited state should enter another model call.

    The same score stays waited until the wait timer elapses, the Over
    price jumps, a new red card appears, or an attacking substitute appears
    that was not in the match at the last wait. A changed candidate set is
    handled by the window itself.
    """
    if (
        mark.evaluated_at.tzinfo is not None
        and now.tzinfo is not None
        and now - mark.evaluated_at >= timedelta(minutes=wait_minutes)
    ):
        return True
    if mark.odd is not None and odd - mark.odd >= WAIT_ODD_JUMP:
        return True
    if reds > mark.reds:
        return True
    return bool(attack_subs - mark.attack_subs)


def _detail_reds(detail: object) -> int:
    if not isinstance(detail, dict):
        return 0
    match = detail.get("match")
    if not isinstance(match, dict):
        return 0
    return _nonneg(match.get("home_reds")) + _nonneg(match.get("away_reds"))


def _detail_subs(detail: object) -> frozenset[str]:
    if not isinstance(detail, dict):
        return frozenset()
    stored = detail.get("attack_sub_ids")
    if isinstance(stored, list):
        return frozenset(item for item in stored if isinstance(item, str) and item)
    rows = detail.get("attack_subs")
    if not isinstance(rows, list):
        return frozenset()
    keys: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        keys.add(
            attack_sub_key(item.get("clock"), item.get("team"), item.get("summary"))
        )
    return frozenset(keys)


def _nonneg(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    if value < 0:
        return 0
    return value


def prompt_gate_misses(
    *,
    period: Period,
    n: int,
    minute: int | None,
    odd: Decimal,
    favorite_odd: Decimal | None,
) -> tuple[PromptGate, ...]:
    """Which prompt-gate rules this candidate fails. Empty means it passes."""
    missed: list[PromptGate] = []
    if n > LLM_MAX_PERIOD_GOALS:
        missed.append(PromptGate.PERIOD_GOALS)
    if favorite_odd is None or favorite_odd >= LLM_MAX_FAVORITE_ODD:
        missed.append(PromptGate.FAVORITE_ODD)
    if (
        period is Period.REGULATION
        and minute is not None
        and minute > LLM_SHORT_ODD_AFTER_MINUTE
        and odd < LLM_SHORT_ODD
    ):
        missed.append(PromptGate.SHORT_LATE)
    return tuple(missed)


def combined_odd(odds: Sequence[Decimal]) -> Decimal:
    if not odds:
        raise ValueError("coupon has no legs")
    total = _ONE
    for odd in odds:
        if odd <= _ONE:
            raise ValueError("odd must be above 1")
        total *= odd
    return total.quantize(_ODD_QUANTUM, rounding=ROUND_HALF_UP)


def coupon_within_limits(
    odds: Sequence[Decimal], *, min_odd: Decimal, max_legs: int
) -> bool:
    if not odds or len(odds) > max_legs:
        return False
    try:
        total = combined_odd(odds)
    except ValueError:
        return False
    return total >= min_odd


def settle_leg(period: Period, n: int, score: FinalScore) -> Settlement:
    if score.status_short in IRREGULAR_FIXTURE_STATUSES:
        return Settlement.VOID
    if score.status_short not in FINISHED_FIXTURE_STATUSES:
        if score.awaiting_manual:
            return Settlement.MANUAL
        return Settlement.PENDING
    if not score.final_refreshed:
        return Settlement.PENDING
    total = _final_goals(period, score)
    if total is None:
        return Settlement.MANUAL
    if total > n:
        return Settlement.WON
    return Settlement.LOST


def settle_coupon(outcomes: Sequence[Settlement]) -> Settlement:
    """One lost leg loses the coupon even while another leg is still open."""
    if not outcomes:
        raise ValueError("coupon has no legs")
    if any(item is Settlement.LOST for item in outcomes):
        return Settlement.LOST
    if any(item is Settlement.MANUAL for item in outcomes):
        return Settlement.MANUAL
    if any(item is Settlement.PENDING for item in outcomes):
        return Settlement.PENDING
    active = [item for item in outcomes if item is not Settlement.VOID]
    if not active:
        return Settlement.VOID
    return Settlement.WON


def period_score_now(period: Period, score: LiveScore) -> tuple[int, int] | None:
    """Home/away goals that settle the period right now. None when incomplete."""
    status = score.status_short
    if period is Period.REGULATION:
        if status in _REGULATION_ENDED:
            return _pair(score.fulltime_home, score.fulltime_away)
        if status in _REGULATION or status in _IN_PLAY_PAUSE:
            if (
                status in _IN_PLAY_PAUSE
                and score.fulltime_home is not None
                and score.fulltime_away is not None
            ):
                return score.fulltime_home, score.fulltime_away
            return _pair(score.goals_home, score.goals_away)
        return None
    et = _pair(score.extratime_home, score.extratime_away)
    if et is not None:
        return et
    if status in _EXTRA_TIME or status in _IN_PLAY_PAUSE:
        live = _pair(score.goals_home, score.goals_away)
        fulltime = _pair(score.fulltime_home, score.fulltime_away)
        if live is None or fulltime is None:
            return None
        return live[0] - fulltime[0], live[1] - fulltime[1]
    return None


def period_goals_now(period: Period, score: LiveScore) -> int | None:
    """Goals that settle the period right now. None when the board is incomplete."""
    board = period_score_now(period, score)
    if board is None:
        return None
    return board[0] + board[1]


def live_leg_progress(period: Period, n: int, score: LiveScore) -> LiveProgress:
    """Preview whether the Over N+0.5 condition already holds. Not a settlement."""
    if score.status_short in IRREGULAR_FIXTURE_STATUSES:
        return LiveProgress.VOID
    goals = period_goals_now(period, score)
    if goals is None:
        # Period over without a usable board: treat as failed, not unknown.
        if _period_finished(period, score.status_short):
            return LiveProgress.LOST
        return LiveProgress.UNKNOWN
    if goals > n:
        return LiveProgress.HIT
    if _period_finished(period, score.status_short):
        return LiveProgress.LOST
    return LiveProgress.OPEN


def live_coupon_progress(outcomes: Sequence[LiveProgress]) -> LiveProgress:
    """Same precedence as settle_coupon; hit/open/unknown stand in for won/pending."""
    if not outcomes:
        raise ValueError("coupon has no legs")
    if any(item is LiveProgress.LOST for item in outcomes):
        return LiveProgress.LOST
    if any(item is LiveProgress.UNKNOWN for item in outcomes):
        return LiveProgress.UNKNOWN
    if any(item is LiveProgress.OPEN for item in outcomes):
        return LiveProgress.OPEN
    active = [item for item in outcomes if item is not LiveProgress.VOID]
    if not active:
        return LiveProgress.VOID
    return LiveProgress.HIT


def active_combined_odd(
    legs: Sequence[tuple[Decimal, Settlement]],
) -> Decimal | None:
    """Product of odds that are not void. None while the coupon is open."""
    if any(item is Settlement.PENDING or item is Settlement.MANUAL for _, item in legs):
        return None
    active = [odd for odd, item in legs if item is not Settlement.VOID]
    if not active:
        return None
    return combined_odd(active)


def settled_pnl(
    stake: Decimal,
    odd: Decimal,
    outcome: Settlement,
    keep: Decimal = PAYOUT_KEEP,
) -> Decimal:
    if outcome is Settlement.WON:
        return (stake * odd * keep - stake).quantize(
            _MONEY_QUANTUM, rounding=ROUND_HALF_UP
        )
    if outcome is Settlement.LOST:
        return (-stake).quantize(_MONEY_QUANTUM, rounding=ROUND_HALF_UP)
    if outcome is Settlement.VOID:
        return Decimal("0.00")
    raise ValueError("coupon is not settled")


def _line_number(text: str) -> Decimal | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return Decimal(stripped).quantize(Decimal("0.1"))
    except InvalidOperation:
        return None


def _scoreboard(candidate: CandidateView) -> tuple[int, int] | None:
    if candidate.goals_home is None or candidate.goals_away is None:
        return None
    return candidate.goals_home, candidate.goals_away


def _period_goals(
    period: Period, score: tuple[int, int], candidate: CandidateView
) -> int:
    if period is Period.REGULATION:
        return score[0] + score[1]
    return (candidate.extratime_home or 0) + (candidate.extratime_away or 0)


def _quote_block(
    candidate: CandidateView, max_age: timedelta, now: datetime
) -> Skip | None:
    if not candidate.market_known:
        return Skip.NO_LINE
    quote = candidate.quote
    if quote is None or quote.odd is None or quote.odd <= _ONE:
        return Skip.NO_LINE
    if not quote.tradable:
        return Skip.SUSPENDED
    captured = quote.captured_at
    if captured is None or _stale(captured, now, max_age):
        return Skip.STALE_ODD
    return None


def _stale(captured: datetime, now: datetime, max_age: timedelta) -> bool:
    if captured.tzinfo is None or now.tzinfo is None:
        return True
    age = now - captured
    return age < timedelta(0) or age > max_age


def _final_goals(period: Period, score: FinalScore) -> int | None:
    if period is Period.REGULATION:
        if score.fulltime_home is None or score.fulltime_away is None:
            return None
        return score.fulltime_home + score.fulltime_away
    if score.extratime_home is None or score.extratime_away is None:
        return None
    return score.extratime_home + score.extratime_away


def _period_finished(period: Period, status_short: str) -> bool:
    if period is Period.REGULATION:
        return status_short in _REGULATION_ENDED
    return status_short in _EXTRA_TIME_ENDED


def _pair(home: int | None, away: int | None) -> tuple[int, int] | None:
    if home is None or away is None:
        return None
    return home, away


def _blocked(
    code: Skip,
    period: Period | None = None,
    n: int | None = None,
    state: StateKey | None = None,
) -> Playability:
    return Playability(code=code, period=period, n=n, state=state)
