"""Read-only inputs for one advisor pass. Writes stay in the cycle and sandbox."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from predictor.constants import FINISHED_FIXTURE_STATUSES
from predictor.models.advisor import (
    AdvisorCoupon,
    AdvisorCycle,
    AdvisorDecision,
    AdvisorLeg,
    AdvisorStrategy,
    AdvisorStrategyVersion,
)
from predictor.models.catalog import League, OddsBet, OddsLiveBet
from predictor.models.children import FixtureStatistic
from predictor.models.fixtures import Fixture
from predictor.models.odds import FixtureOdds, FixtureOddsLive
from predictor.services.advisor.assembler import AKO_MIN_ODD, BookTax
from predictor.services.advisor.domain import (
    EXTRA_TIME_OVER_UNDER,
    REGULATION_OVER_UNDER,
    Period,
    PoolFacts,
    WaitMark,
    over_line_matches,
    over_odd_change,
    over_under_market,
    wait_mark_from_detail,
)

_OVER25_MARKET = "goals over/under"
_OVER25_LABEL = "over 2.5"
_TAX_STATUSES = ("open", "won", "lost", "void")
_TAX_LOOKBACK = timedelta(days=365)
_TAX_LIMIT = 5000
_LIVE_STAT_PERIODS = ("FT", "2H")
_LIVE_STAT_TYPES = (
    "Shots on Goal",
    "Total Shots",
    "Corner Kicks",
    "expected_goals",
)
_LEAGUE_SAMPLE = 50
_MOVE_LOOKBACK = timedelta(minutes=12)


class _PeriodOverCandidate(Protocol):
    """Read-only. Frozen candidates have no setters, so neither does this."""

    @property
    def fixture_id(self) -> int: ...

    @property
    def period(self) -> str: ...

    @property
    def goals_home(self) -> int: ...

    @property
    def goals_away(self) -> int: ...

    @property
    def n(self) -> int: ...


@dataclass(frozen=True, slots=True)
class OverUnderRow:
    fixture_id: int
    label: str
    handicap: str
    odd: Decimal
    tradable: bool
    captured_at: datetime
    market: str = REGULATION_OVER_UNDER
    home_goals: int | None = None
    away_goals: int | None = None


@dataclass(frozen=True, slots=True)
class FirstOver:
    """Earliest same-score Over N+0.5 in the candidate's settlement market."""

    odd: Decimal
    minute: int | None


@dataclass(frozen=True, slots=True)
class _OverHistoryRow:
    fixture_id: int
    market: str
    label: str
    handicap: str
    odd: Decimal
    captured_at: datetime
    home_goals: int | None
    away_goals: int | None
    elapsed_minutes: int | None


_OVER_UNDER_MARKETS = frozenset(
    name for name in (REGULATION_OVER_UNDER, EXTRA_TIME_OVER_UNDER) if name is not None
)
_REGULATION_FIRST_MINUTE = 45


async def latest_over_under(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, tuple[OverUnderRow, ...]]:
    """Newest regulation and extra-time Over/Under snapshots per fixture."""
    if not fixture_ids:
        return {}
    bets = (
        await session.execute(
            select(OddsLiveBet.id, OddsLiveBet.name).where(
                func.lower(OddsLiveBet.name).in_(_OVER_UNDER_MARKETS)
            )
        )
    ).all()
    if not bets:
        return {}
    market_by_bet = {int(bet_id): str(name).casefold() for bet_id, name in bets}
    bet_ids = list(market_by_bet)
    latest = (
        select(
            FixtureOddsLive.fixture_id,
            FixtureOddsLive.bet_id,
            func.max(FixtureOddsLive.captured_at).label("captured_at"),
        )
        .where(FixtureOddsLive.fixture_id.in_(fixture_ids))
        .where(FixtureOddsLive.bet_id.in_(bet_ids))
        .group_by(FixtureOddsLive.fixture_id, FixtureOddsLive.bet_id)
        .subquery()
    )
    rows = (
        await session.execute(
            select(
                FixtureOddsLive.fixture_id,
                FixtureOddsLive.bet_id,
                FixtureOddsLive.value_label,
                FixtureOddsLive.handicap,
                FixtureOddsLive.odd,
                FixtureOddsLive.suspended,
                FixtureOddsLive.stopped,
                FixtureOddsLive.blocked,
                FixtureOddsLive.finished,
                FixtureOddsLive.captured_at,
                FixtureOddsLive.home_goals,
                FixtureOddsLive.away_goals,
            )
            .join(
                latest,
                (FixtureOddsLive.fixture_id == latest.c.fixture_id)
                & (FixtureOddsLive.bet_id == latest.c.bet_id)
                & (FixtureOddsLive.captured_at == latest.c.captured_at),
            )
            .where(FixtureOddsLive.bet_id.in_(bet_ids))
        )
    ).all()
    grouped: dict[int, list[OverUnderRow]] = {}
    for row in rows:
        fixture_id = int(row.fixture_id)
        market = market_by_bet.get(int(row.bet_id))
        if market is None:
            continue
        grouped.setdefault(fixture_id, []).append(
            OverUnderRow(
                fixture_id=fixture_id,
                label=str(row.value_label),
                handicap=str(row.handicap or ""),
                odd=row.odd,
                tradable=not any(
                    flag is True
                    for flag in (row.suspended, row.stopped, row.blocked, row.finished)
                ),
                captured_at=row.captured_at,
                market=market,
                home_goals=row.home_goals,
                away_goals=row.away_goals,
            )
        )
    return {fixture_id: tuple(items) for fixture_id, items in grouped.items()}


async def first_period_over(
    session: AsyncSession, candidates: Sequence[_PeriodOverCandidate]
) -> dict[int, FirstOver]:
    """First tradable Over N+0.5 at the candidate board in that period's market.

    Regulation rows need ``elapsed_minutes >= 45``. Extra-time rows have no
    minute floor. Suspended / stopped / blocked / finished snapshots drop out.
    """
    if not candidates:
        return {}
    fixture_ids = sorted({item.fixture_id for item in candidates})
    bets = (
        await session.execute(
            select(OddsLiveBet.id, OddsLiveBet.name).where(
                func.lower(OddsLiveBet.name).in_(_OVER_UNDER_MARKETS)
            )
        )
    ).all()
    if not bets:
        return {}
    market_by_bet = {int(bet_id): str(name).casefold() for bet_id, name in bets}
    bet_ids = list(market_by_bet)
    rows = (
        await session.execute(
            select(
                FixtureOddsLive.fixture_id,
                FixtureOddsLive.bet_id,
                FixtureOddsLive.value_label,
                FixtureOddsLive.handicap,
                FixtureOddsLive.odd,
                FixtureOddsLive.captured_at,
                FixtureOddsLive.home_goals,
                FixtureOddsLive.away_goals,
                FixtureOddsLive.elapsed_minutes,
            )
            .where(FixtureOddsLive.fixture_id.in_(fixture_ids))
            .where(FixtureOddsLive.bet_id.in_(bet_ids))
            .where(func.lower(FixtureOddsLive.value_label).like("over%"))
            .where(
                or_(
                    FixtureOddsLive.suspended.is_(None),
                    FixtureOddsLive.suspended.is_(False),
                )
            )
            .where(
                or_(
                    FixtureOddsLive.stopped.is_(None),
                    FixtureOddsLive.stopped.is_(False),
                )
            )
            .where(
                or_(
                    FixtureOddsLive.blocked.is_(None),
                    FixtureOddsLive.blocked.is_(False),
                )
            )
            .where(
                or_(
                    FixtureOddsLive.finished.is_(None),
                    FixtureOddsLive.finished.is_(False),
                )
            )
        )
    ).all()
    history: dict[int, list[_OverHistoryRow]] = {}
    for row in rows:
        market = market_by_bet.get(int(row.bet_id))
        if market is None:
            continue
        elapsed = row.elapsed_minutes
        if market == REGULATION_OVER_UNDER and (
            elapsed is None or int(elapsed) < _REGULATION_FIRST_MINUTE
        ):
            continue
        fixture_id = int(row.fixture_id)
        history.setdefault(fixture_id, []).append(
            _OverHistoryRow(
                fixture_id=fixture_id,
                market=market,
                label=str(row.value_label),
                handicap=str(row.handicap or ""),
                odd=row.odd,
                captured_at=row.captured_at,
                home_goals=row.home_goals,
                away_goals=row.away_goals,
                elapsed_minutes=elapsed if elapsed is None else int(elapsed),
            )
        )
    out: dict[int, FirstOver] = {}
    for candidate in candidates:
        first = _first_over_for(candidate, history.get(candidate.fixture_id, ()))
        if first is not None:
            out[candidate.fixture_id] = first
    return out


def _first_over_for(
    candidate: _PeriodOverCandidate, rows: Sequence[_OverHistoryRow]
) -> FirstOver | None:
    try:
        period = Period(candidate.period)
    except ValueError:
        return None
    market = over_under_market(period)
    if market is None:
        return None
    board = (candidate.goals_home, candidate.goals_away)
    matched = [
        row
        for row in rows
        if row.market == market
        and (row.home_goals, row.away_goals) == board
        and over_line_matches(row.label, row.handicap, candidate.n)
    ]
    if not matched:
        return None
    earliest = min(matched, key=lambda row: row.captured_at)
    return FirstOver(odd=earliest.odd, minute=earliest.elapsed_minutes)


async def open_fixture_ids(session: AsyncSession, strategy_id: int) -> frozenset[int]:
    rows = await session.scalars(
        select(AdvisorLeg.fixture_id).where(
            AdvisorLeg.strategy_id == strategy_id,
            AdvisorLeg.mode == "sandbox",
            AdvisorLeg.status.in_(("open", "manual")),
        )
    )
    return frozenset(int(fixture_id) for fixture_id in rows)


async def open_sandbox_coupon_labels(
    session: AsyncSession, fixture_ids: Sequence[int] | None = None
) -> dict[int, str]:
    """Corner badge text for fixtures on an open sandbox leg.

    LLM wins the label when both baseline and LLM cover the same match.
    """
    stmt = (
        select(AdvisorLeg.fixture_id, AdvisorStrategy.kind)
        .join(AdvisorStrategy, AdvisorStrategy.id == AdvisorLeg.strategy_id)
        .where(AdvisorStrategy.kind.in_(("baseline", "llm")))
        .where(AdvisorLeg.mode == "sandbox")
        .where(AdvisorLeg.status.in_(("open", "manual")))
    )
    if fixture_ids is not None:
        if not fixture_ids:
            return {}
        stmt = stmt.where(AdvisorLeg.fixture_id.in_(fixture_ids))
    labels: dict[int, str] = {}
    for fixture_id, kind in (await session.execute(stmt)).all():
        fid = int(fixture_id)
        if kind == "llm":
            labels[fid] = "Kupon LLM"
        elif fid not in labels:
            labels[fid] = "Kupon"
    return labels


async def llm_open_coupon_fixtures(
    session: AsyncSession, fixture_ids: Sequence[int] | None = None
) -> frozenset[int]:
    """Fixtures on an open sandbox leg of any LLM strategy."""
    labels = await open_sandbox_coupon_labels(session, fixture_ids)
    return frozenset(
        fixture_id for fixture_id, label in labels.items() if label == "Kupon LLM"
    )


async def rejected_states(
    session: AsyncSession, strategy_id: int
) -> frozenset[tuple[int, str, int, int, int]]:
    rows = (
        await session.execute(
            select(
                AdvisorDecision.fixture_id,
                AdvisorDecision.period,
                AdvisorDecision.goals_home,
                AdvisorDecision.goals_away,
                AdvisorDecision.ordinal,
            ).where(
                AdvisorDecision.strategy_id == strategy_id,
                AdvisorDecision.decision.in_(("reject", "wait_timeout")),
            )
        )
    ).all()
    return frozenset(
        (
            int(row.fixture_id),
            str(row.period),
            row.goals_home,
            row.goals_away,
            row.ordinal,
        )
        for row in rows
    )


async def last_signature(
    session: AsyncSession, strategy_id: int
) -> tuple[tuple[int, str, int, int, int], ...]:
    """State keys stored on the newest cycle. Empty when this strategy never called."""
    raw = await session.scalar(
        select(AdvisorCycle.input_json)
        .join(
            AdvisorStrategyVersion,
            AdvisorStrategyVersion.id == AdvisorCycle.strategy_version_id,
        )
        .where(AdvisorStrategyVersion.strategy_id == strategy_id)
        .order_by(AdvisorCycle.id.desc())
        .limit(1)
    )
    if not isinstance(raw, dict):
        return ()
    candidates = raw.get("candidates")
    if not isinstance(candidates, list):
        return ()
    keys: list[tuple[int, str, int, int, int]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        try:
            keys.append(
                (
                    int(item["fixture_id"]),
                    str(item["period"]),
                    int(item["goals_home"]),
                    int(item["goals_away"]),
                    _candidate_ordinal(item),
                )
            )
        except KeyError, TypeError, ValueError:
            continue
    return tuple(sorted(keys))


def _detail_for_fixture(raw: object, fixture_id: int) -> object:
    if not isinstance(raw, dict):
        return None
    rows = raw.get("candidates")
    if not isinstance(rows, list):
        return None
    for item in rows:
        if isinstance(item, dict) and item.get("fixture_id") == fixture_id:
            return item.get("detail")
    return None


async def last_wait_evals(
    session: AsyncSession, strategy_id: int
) -> dict[tuple[int, str, int, int, int], WaitMark]:
    """Latest wait for each score state, ignoring a state decided later."""
    latest = (
        select(
            AdvisorDecision.id.label("decision_id"),
            AdvisorDecision.fixture_id,
            AdvisorDecision.period,
            AdvisorDecision.goals_home,
            AdvisorDecision.goals_away,
            AdvisorDecision.ordinal,
            AdvisorDecision.decision,
            AdvisorDecision.odd_at_eval,
            AdvisorDecision.created_at,
            AdvisorDecision.cycle_id,
        )
        .where(AdvisorDecision.strategy_id == strategy_id)
        .distinct(
            AdvisorDecision.fixture_id,
            AdvisorDecision.period,
            AdvisorDecision.goals_home,
            AdvisorDecision.goals_away,
            AdvisorDecision.ordinal,
        )
        .order_by(
            AdvisorDecision.fixture_id,
            AdvisorDecision.period,
            AdvisorDecision.goals_home,
            AdvisorDecision.goals_away,
            AdvisorDecision.ordinal,
            AdvisorDecision.id.desc(),
        )
        .subquery()
    )
    rows = (
        await session.execute(
            select(
                latest.c.fixture_id,
                latest.c.period,
                latest.c.goals_home,
                latest.c.goals_away,
                latest.c.ordinal,
                latest.c.odd_at_eval,
                latest.c.created_at,
                AdvisorCycle.input_json,
            )
            .outerjoin(AdvisorCycle, AdvisorCycle.id == latest.c.cycle_id)
            .where(latest.c.decision == "wait")
        )
    ).all()
    marks: dict[tuple[int, str, int, int, int], WaitMark] = {}
    for fixture_id, period, goals_home, goals_away, ordinal, odd, at, raw in rows:
        key = (int(fixture_id), str(period), goals_home, goals_away, ordinal)
        marks[key] = wait_mark_from_detail(
            evaluated_at=at,
            odd=None if odd is None else Decimal(str(odd)),
            detail=_detail_for_fixture(raw, int(fixture_id)),
        )
    return marks


async def strategy_tax_book(
    session: AsyncSession, strategy_id: int, now: datetime
) -> BookTax:
    """Turnover and qualifying AKO stake over the last year, at most 5000 coupons."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    coupons = (
        await session.execute(
            select(AdvisorCoupon.id, AdvisorCoupon.stake)
            .join(
                AdvisorStrategyVersion,
                AdvisorCoupon.strategy_version_id == AdvisorStrategyVersion.id,
            )
            .where(AdvisorStrategyVersion.strategy_id == strategy_id)
            .where(AdvisorCoupon.mode == "sandbox")
            .where(AdvisorCoupon.status.in_(_TAX_STATUSES))
            .where(AdvisorCoupon.placed_at >= now - _TAX_LOOKBACK)
            .order_by(AdvisorCoupon.placed_at.desc(), AdvisorCoupon.id.desc())
            .limit(_TAX_LIMIT)
        )
    ).all()
    if not coupons:
        return BookTax(Decimal(0), Decimal(0))
    ids = [int(coupon_id) for coupon_id, _stake in coupons]
    legs = (
        await session.execute(
            select(AdvisorLeg.coupon_id, AdvisorLeg.odd).where(
                AdvisorLeg.coupon_id.in_(ids)
            )
        )
    ).all()
    odds: dict[int, list[Decimal]] = {}
    for coupon_id, odd in legs:
        odds.setdefault(int(coupon_id), []).append(Decimal(str(odd)))
    turnover = Decimal(0)
    ako = Decimal(0)
    for coupon_id, stake in coupons:
        amount = Decimal(str(stake))
        turnover += amount
        prices = odds.get(int(coupon_id), [])
        if len(prices) >= 2 and all(price >= AKO_MIN_ODD for price in prices):
            ako += amount
    return BookTax(turnover, ako)


async def load_pool_facts(
    session: AsyncSession,
    fixture_ids: Sequence[int],
    *,
    now: datetime,
) -> dict[int, PoolFacts]:
    """League type, prematch Over 2.5, live stats and historical league goals."""
    if not fixture_ids:
        return {}
    ids = list(dict.fromkeys(fixture_ids))
    leagues = await _fixture_leagues(session, ids)
    over25 = await _prematch_over25(session, ids)
    with_stats = await _fixtures_with_stats(session, ids)
    averages = await _league_goal_averages(
        session, {league_id for league_id, _name in leagues.values()}, now
    )
    return {
        fixture_id: PoolFacts(
            league_type=leagues.get(fixture_id, (0, ""))[1],
            prematch_over25=over25.get(fixture_id),
            stats_available=fixture_id in with_stats,
            league_avg_goals=averages.get(leagues.get(fixture_id, (0, ""))[0]),
        )
        for fixture_id in ids
    }


async def load_over_odd_changes(
    session: AsyncSession,
    quotes: Mapping[int, Sequence[OverUnderRow]],
    *,
    now: datetime,
) -> dict[int, Decimal]:
    """Over N+0.5 move versus the earliest same-score price 5–12 minutes earlier."""
    current = _current_overs(quotes)
    if not current:
        return {}
    # The 5–12 minute window is measured from the quote, which can be older than now.
    oldest = min(row.captured_at for row in current.values())
    since = min(now, oldest) - _MOVE_LOOKBACK
    history = await _recent_overs(session, tuple(current), since=since)
    changes: dict[int, Decimal] = {}
    for fixture_id, odd, captured, rows in _priced_history(current, history):
        change = over_odd_change(odd, captured, rows)
        if change is not None:
            changes[fixture_id] = change
    return changes


def _current_overs(
    quotes: Mapping[int, Sequence[OverUnderRow]],
) -> dict[int, OverUnderRow]:
    found: dict[int, OverUnderRow] = {}
    for fixture_id, rows in quotes.items():
        for row in rows:
            if row.market != REGULATION_OVER_UNDER:
                continue
            if row.home_goals is None or row.away_goals is None:
                continue
            n = row.home_goals + row.away_goals
            if not over_line_matches(row.label, row.handicap, n):
                continue
            if not row.tradable:
                continue
            found[fixture_id] = row
            break
    return found


def _priced_history(
    current: Mapping[int, OverUnderRow],
    history: Sequence[tuple[int, datetime, Decimal, int | None, int | None, str, str]],
) -> tuple[tuple[int, Decimal, datetime, tuple[tuple[datetime, Decimal], ...]], ...]:
    grouped: dict[int, list[tuple[datetime, Decimal]]] = {}
    for fixture_id, captured, odd, home, away, label, handicap in history:
        quote = current.get(fixture_id)
        if quote is None or home != quote.home_goals or away != quote.away_goals:
            continue
        n = home + away if home is not None and away is not None else -1
        if not over_line_matches(label, handicap, n):
            continue
        grouped.setdefault(fixture_id, []).append((captured, odd))
    return tuple(
        (fixture_id, row.odd, row.captured_at, tuple(grouped.get(fixture_id, ())))
        for fixture_id, row in current.items()
    )


async def _fixture_leagues(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, tuple[int, str]]:
    rows = (
        await session.execute(
            select(Fixture.id, Fixture.league_id, League.type)
            .join(League, League.id == Fixture.league_id)
            .where(Fixture.id.in_(fixture_ids))
        )
    ).all()
    found: dict[int, tuple[int, str]] = {}
    for fixture_id, league_id, league_type in rows:
        kind = "" if league_type is None else str(league_type)
        found[int(fixture_id)] = (int(league_id), kind)
    return found


async def _prematch_over25(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> dict[int, Decimal]:
    rows = (
        await session.execute(
            select(FixtureOdds.fixture_id, func.avg(FixtureOdds.odd))
            .join(OddsBet, OddsBet.id == FixtureOdds.bet_id)
            .where(FixtureOdds.fixture_id.in_(fixture_ids))
            .where(func.lower(OddsBet.name) == _OVER25_MARKET)
            .where(func.lower(FixtureOdds.value_label) == _OVER25_LABEL)
            .group_by(FixtureOdds.fixture_id)
        )
    ).all()
    return {
        int(fixture_id): Decimal(str(average)).quantize(Decimal("0.001"))
        for fixture_id, average in rows
        if average is not None
    }


async def _fixtures_with_stats(
    session: AsyncSession, fixture_ids: Sequence[int]
) -> frozenset[int]:
    rows = await session.scalars(
        select(FixtureStatistic.fixture_id)
        .where(FixtureStatistic.fixture_id.in_(fixture_ids))
        .where(FixtureStatistic.period.in_(_LIVE_STAT_PERIODS))
        .where(FixtureStatistic.stat_type.in_(_LIVE_STAT_TYPES))
        .where(FixtureStatistic.stat_value.is_not(None))
        .where(FixtureStatistic.stat_value != "")
        .distinct()
    )
    return frozenset(int(fixture_id) for fixture_id in rows)


async def _league_goal_averages(
    session: AsyncSession, league_ids: set[int], now: datetime
) -> dict[int, Decimal]:
    if not league_ids:
        return {}
    total = Fixture.goals_home_fulltime + Fixture.goals_away_fulltime
    rows = (
        await session.execute(
            select(Fixture.league_id, func.avg(total), func.count())
            .where(Fixture.league_id.in_(league_ids))
            .where(Fixture.status_short.in_(tuple(FINISHED_FIXTURE_STATUSES)))
            .where(Fixture.date < now)
            .where(Fixture.goals_home_fulltime.is_not(None))
            .where(Fixture.goals_away_fulltime.is_not(None))
            .group_by(Fixture.league_id)
        )
    ).all()
    averages: dict[int, Decimal] = {}
    for league_id, average, count in rows:
        if league_id is None or average is None or int(count) < _LEAGUE_SAMPLE:
            continue
        averages[int(league_id)] = Decimal(str(average)).quantize(Decimal("0.01"))
    return averages


async def _recent_overs(
    session: AsyncSession,
    fixture_ids: Sequence[int],
    *,
    since: datetime,
) -> tuple[tuple[int, datetime, Decimal, int | None, int | None, str, str], ...]:
    bets = (
        await session.execute(
            select(OddsLiveBet.id).where(
                func.lower(OddsLiveBet.name) == REGULATION_OVER_UNDER
            )
        )
    ).all()
    if not bets:
        return ()
    rows = (
        await session.execute(
            select(
                FixtureOddsLive.fixture_id,
                FixtureOddsLive.captured_at,
                FixtureOddsLive.odd,
                FixtureOddsLive.home_goals,
                FixtureOddsLive.away_goals,
                FixtureOddsLive.value_label,
                FixtureOddsLive.handicap,
            )
            .where(FixtureOddsLive.fixture_id.in_(fixture_ids))
            .where(FixtureOddsLive.bet_id.in_([int(row[0]) for row in bets]))
            .where(FixtureOddsLive.captured_at >= since)
            .where(func.lower(FixtureOddsLive.value_label).like("over%"))
        )
    ).all()
    return tuple(
        (
            int(fixture_id),
            captured,
            odd,
            home,
            away,
            str(label),
            str(handicap or ""),
        )
        for fixture_id, captured, odd, home, away, label, handicap in rows
    )


def _candidate_ordinal(item: Mapping[str, Any]) -> int:
    """Ordinal from body, or ``n + 1`` for p5 payloads that omit it."""
    if "ordinal" in item:
        return int(item["ordinal"])
    return int(item["n"]) + 1
