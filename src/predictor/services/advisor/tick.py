"""One advisor pass: baseline coupons now, one LLM call after the debounce."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from predictor.constants import (
    ODDS_REFRESH_POLL_SECONDS,
    ODDS_REFRESH_WAIT_SECONDS,
    SANDBOX_LLM_NAME,
)
from predictor.models.advisor import (
    AdvisorCycle,
    AdvisorStrategy,
    AdvisorStrategyVersion,
)
from predictor.schemas.advisor import AdvisorSettings
from predictor.services.advisor.candidates import (
    MatchSnapshot,
    candidate_signature,
    fixtures_needing_odds_refresh,
    lone_candidate_allowed,
    playable_candidate,
)
from predictor.services.advisor.cycle import CycleCandidate, CycleRequest, run_cycle
from predictor.services.advisor.domain import (
    MAX_MINUTE_REGULATION,
    MIN_ANALYSIS_ODD,
    QUOTE_MAX_AGE,
    PlayLimits,
)
from predictor.services.advisor.langfuse import TraceSink
from predictor.services.advisor.llm.protocol import LlmProvider
from predictor.services.advisor.llm.validate import PricedCandidate, review_model_output
from predictor.services.advisor.odds_refresh import enqueue_odds_refresh
from predictor.services.advisor.prompts.cycle import PROMPT_VERSION, render_cycle_prompt
from predictor.services.advisor.recommend import (
    RecommendationSetup,
    inactive_reason,
    league_allowed,
)
from predictor.services.advisor.recommend_ops import (
    open_recommendation_fixtures,
    recommendation_usage,
)
from predictor.services.advisor.sandbox import place_baseline, release_funded_strategies
from predictor.services.advisor.sql import (
    OverUnderRow,
    first_period_over,
    last_signature,
    latest_over_under,
    open_fixture_ids,
    rejected_states,
)
from predictor.services.live_board.domain import (
    FirstLegScore,
    LiveMatch,
    favorite_prematch_odd,
    select_next_goal_matches,
)
from predictor.services.live_board.sql import (
    list_live_matches,
    load_first_legs,
    load_opening_leg_ids,
)
from predictor.services.match_detail import load_match_detail
from predictor.services.queue import untracked_league_ids

POLL_SECONDS = 15
BASELINE_NAME = "baseline"
LLM_NAME = SANDBOX_LLM_NAME
_BOARD_RULES = ["favorite_losing", "tie_deficit"]
_ACTIVE = frozenset({"sandbox", "promoted"})


def board_snapshots(
    matches: Sequence[LiveMatch],
    first_legs: dict[int, FirstLegScore] | None = None,
    opening_leg_ids: set[int] | None = None,
) -> tuple[MatchSnapshot, ...]:
    """The one candidate list. Baseline and every LLM strategy share it."""
    return tuple(
        MatchSnapshot(
            fixture_id=match.fixture_id,
            status_short=match.status_short,
            elapsed=match.elapsed,
            extra=match.extra,
            goals_home=match.goals_home,
            goals_away=match.goals_away,
            extratime_home=match.et_home,
            extratime_away=match.et_away,
            rule=rules[0],
            league_id=match.league_id,
            favorite_odd=favorite_prematch_odd(match),
        )
        for match, rules in select_next_goal_matches(
            matches, first_legs, opening_leg_ids
        )
        if rules
    )


@dataclass(frozen=True, slots=True)
class StrategyBook:
    strategy_id: int
    version_id: int
    kind: str
    status: str
    min_odd: Decimal
    max_legs: int
    max_minute_regulation: int
    max_minute_extra: int


@dataclass
class CandidateWindow:
    """In-memory debounce. The last fired set is reloaded from Postgres."""

    signature: tuple[tuple[int, str, int, int, int], ...] = ()
    since: datetime | None = None
    fired: bool = True

    def ready(
        self,
        signature: tuple[tuple[int, str, int, int, int], ...],
        now: datetime,
        wait: timedelta,
    ) -> bool:
        if signature != self.signature:
            self.signature = signature
            self.since = now
            self.fired = False
            return False
        if not signature or self.fired:
            return False
        if self.since is None:
            self.since = now
            return False
        return now - self.since >= wait

    def mark_fired(self) -> None:
        """The set was sent to the model. A budget skip must not call this."""
        self.fired = True

    def hold_for_retry(self, now: datetime) -> None:
        """Ask this same set again after another debounce.

        A coupon under the combined-odd floor is not a decision. The
        candidates stay in the pool until one can be placed.
        """
        self.since = now
        self.fired = False

    def next_sleep(self, now: datetime, wait: timedelta, poll: float) -> float:
        """Sleep until this set is due, and never longer than the poll."""
        if self.fired or not self.signature or self.since is None:
            return poll
        remaining = (self.since + wait - now).total_seconds()
        if remaining <= 0:
            return poll
        return min(poll, remaining)


async def run_tick(
    engine: AsyncEngine,
    factory: async_sessionmaker[AsyncSession],
    provider: LlmProvider,
    settings: AdvisorSettings,
    window: CandidateWindow,
    now: datetime,
    *,
    extra_windows: dict[int, CandidateWindow] | None = None,
    recommendation: RecommendationSetup | None = None,
    traces: TraceSink | None = None,
    redact_secrets: tuple[str, ...] = (),
) -> bool:
    """Place baseline coupons and, when the window is due, call the model once.

    Returns whether the model was called.
    """
    matches = await list_live_matches(engine)
    legs = await load_first_legs(engine, matches)
    openings = await load_opening_leg_ids(engine, matches)
    selected = board_snapshots(matches, legs, openings)
    async with factory() as session:
        async with session.begin():
            await release_funded_strategies(session)
            baseline = await ensure_strategy(session, BASELINE_NAME, "baseline")
            books = await _active_llm(session)
            quotes = await latest_over_under(
                session,
                [item.fixture_id for item in selected],
            )
            baseline_candidates = await _playable(
                session, baseline, selected, quotes, now, for_llm=False
            )
            prepared = []
            for book in books:
                candidates = await _playable(
                    session, book, selected, quotes, now, for_llm=True
                )
                if not lone_candidate_allowed(
                    candidates, min_combined_odd=book.min_odd
                ):
                    candidates = ()
                opened = await open_fixture_ids(session, book.strategy_id)
                prepared.append((book, candidates, opened))
            reco_open = await open_recommendation_fixtures(session)
            ignored = frozenset(await untracked_league_ids(session))
            coupons_today, loss_today = (0, Decimal("0"))
            if recommendation is not None:
                coupons_today, loss_today = await recommendation_usage(session, now)
        if baseline.status in _ACTIVE and baseline_candidates:
            await place_baseline(
                session,
                strategy_id=baseline.strategy_id,
                strategy_version_id=baseline.version_id,
                candidates=baseline_candidates,
                clock=lambda: now,
            )
        called = False
        wait = timedelta(seconds=settings.advisor_debounce_seconds)
        gate = (
            None
            if recommendation is None
            else inactive_reason(
                recommendation,
                now,
                coupons_today=coupons_today,
                loss_today=loss_today,
            )
        )
        allowed = frozenset(
            item.fixture_id
            for item in selected
            if recommendation is not None
            and item.fixture_id not in reco_open
            and league_allowed(item.league_id, recommendation, untracked=ignored)
        )
        windows = extra_windows if extra_windows is not None else {}
        for index, (book, candidates, opened) in enumerate(prepared):
            own = (
                window
                if index == 0
                else windows.setdefault(book.strategy_id, CandidateWindow())
            )
            signature = candidate_signature(candidates)
            if book.status not in _ACTIVE or not own.ready(signature, now, wait):
                continue
            refreshed = await _refresh_before_llm(
                engine,
                factory,
                book,
                selected,
                quotes,
                now,
                candidates=candidates,
            )
            if refreshed is None:
                continue
            selected, quotes, candidates, opened = refreshed
            if not candidates:
                continue
            allowed = frozenset(
                item.fixture_id
                for item in selected
                if recommendation is not None
                and item.fixture_id not in reco_open
                and league_allowed(item.league_id, recommendation, untracked=ignored)
            )
            details = await _match_details(
                engine, [item.fixture_id for item in candidates]
            )
            async with session.begin():
                first_odds = await first_period_over(session, candidates)
            prompt, body = render_cycle_prompt(
                candidates,
                min_combined_odd=book.min_odd,
                max_legs=book.max_legs,
                match_details=details,
                first_odds=first_odds,
            )
            recommend = book.status == "promoted" and gate is None
            outcome = await run_cycle(
                session,
                provider,
                settings,
                CycleRequest(
                    strategy_id=book.strategy_id,
                    strategy_version_id=book.version_id,
                    mode="recommendation" if recommend else "sandbox",
                    prompt_version=PROMPT_VERSION,
                    prompt=prompt,
                    input_json=body,
                    candidates=tuple(candidates),
                    open_fixture_ids=opened,
                    min_odd=book.min_odd,
                    max_legs=book.max_legs,
                    recommend=recommend,
                    recommendation_stake=(
                        None if recommendation is None else recommendation.stake
                    ),
                    recommendation_fixtures=allowed,
                ),
                clock=lambda: now,
                traces=traces,
                redact_secrets=redact_secrets,
            )
            if outcome.detail == "below_threshold":
                own.hold_for_retry(now)
            elif outcome.called:
                own.mark_fired()
            if outcome.called:
                called = True
        return called


async def _refresh_before_llm(
    engine: AsyncEngine,
    factory: async_sessionmaker[AsyncSession],
    book: StrategyBook,
    selected: tuple[MatchSnapshot, ...],
    quotes: dict[int, tuple[OverUnderRow, ...]],
    now: datetime,
    *,
    candidates: tuple[CycleCandidate, ...],
    monotonic: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> (
    tuple[
        tuple[MatchSnapshot, ...],
        dict[int, tuple[OverUnderRow, ...]],
        tuple[CycleCandidate, ...],
        frozenset[int],
    ]
    | None
):
    """Ask the worker for score-mismatched LLM fixtures, then re-price from DB.

    Only fixtures that already passed the LLM gate are enqueued or can block
    the call. Returns None on wait timeout or a gated fixture still mismatched.
    """
    llm_ids = frozenset(item.fixture_id for item in candidates)
    need = fixtures_needing_odds_refresh(selected, quotes, only=llm_ids)
    if need:
        async with factory() as session, session.begin():
            await enqueue_odds_refresh(session, need, now=now)
        waited = await _wait_for_matching_quotes(
            engine,
            factory,
            selected,
            llm_ids=llm_ids,
            monotonic=monotonic,
            sleep=sleep,
        )
        if waited is None:
            return None
        selected, quotes = waited
    async with factory() as session, session.begin():
        quotes = await latest_over_under(
            session,
            [item.fixture_id for item in selected],
        )
        if fixtures_needing_odds_refresh(selected, quotes, only=llm_ids):
            return None
        candidates = await _playable(session, book, selected, quotes, now, for_llm=True)
        if not lone_candidate_allowed(candidates, min_combined_odd=book.min_odd):
            candidates = ()
        opened = await open_fixture_ids(session, book.strategy_id)
    return selected, quotes, candidates, opened


async def _wait_for_matching_quotes(
    engine: AsyncEngine,
    factory: async_sessionmaker[AsyncSession],
    selected: tuple[MatchSnapshot, ...],
    *,
    llm_ids: frozenset[int],
    monotonic: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> tuple[tuple[MatchSnapshot, ...], dict[int, tuple[OverUnderRow, ...]]] | None:
    """Poll until gated fixtures have score-matched quotes, or time out."""
    clock = monotonic or time.monotonic
    pause = sleep or asyncio.sleep
    originals = {
        item.fixture_id: item for item in selected if item.fixture_id in llm_ids
    }
    deadline = clock() + ODDS_REFRESH_WAIT_SECONDS
    while True:
        matches = await list_live_matches(engine)
        legs = await load_first_legs(engine, matches)
        openings = await load_opening_leg_ids(engine, matches)
        board = board_snapshots(matches, legs, openings)
        by_id = {item.fixture_id: item for item in board}
        tracked = tuple(
            by_id.get(fixture_id, originals[fixture_id])
            for fixture_id in llm_ids
            if fixture_id in by_id or fixture_id in originals
        )
        async with factory() as session:
            quotes = await latest_over_under(
                session,
                [item.fixture_id for item in tracked],
            )
        if tracked and not fixtures_needing_odds_refresh(tracked, quotes, only=llm_ids):
            return (board if board else tracked), quotes
        remaining = deadline - clock()
        if remaining <= 0:
            return None
        await pause(min(ODDS_REFRESH_POLL_SECONDS, remaining))


async def restore_window(session: AsyncSession, strategy_id: int) -> CandidateWindow:
    """Reopen a set whose last call was under the combined-odd floor."""
    signature = await last_signature(session, strategy_id)
    retry = await _below_threshold_open(session, strategy_id)
    return CandidateWindow(signature=signature, fired=not retry)


def _candidate_body_odd(item: dict[str, Any]) -> Decimal:
    """Read odd from p5 ``price.odd`` or legacy flat ``odd``."""
    price = item.get("price")
    if isinstance(price, dict) and "odd" in price:
        return Decimal(str(price["odd"]))
    return Decimal(str(item["odd"]))


async def _below_threshold_open(session: AsyncSession, strategy_id: int) -> bool:
    row = (
        await session.execute(
            select(
                AdvisorCycle.validation_status,
                AdvisorCycle.raw_output,
                AdvisorCycle.input_json,
                AdvisorStrategyVersion.min_combined_odd,
                AdvisorStrategyVersion.max_legs,
            )
            .join(
                AdvisorStrategyVersion,
                AdvisorStrategyVersion.id == AdvisorCycle.strategy_version_id,
            )
            .where(AdvisorStrategyVersion.strategy_id == strategy_id)
            .order_by(AdvisorCycle.id.desc())
            .limit(1)
        )
    ).first()
    if row is None:
        return False
    if row.validation_status == "below_threshold":
        return True
    if row.validation_status != "invalid_output":
        return False
    payload = row.input_json if isinstance(row.input_json, dict) else {}
    playable: list[PricedCandidate] = []
    for item in payload.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        try:
            playable.append(
                PricedCandidate(int(item["fixture_id"]), _candidate_body_odd(item))
            )
        except KeyError, TypeError, ValueError:
            return False
    if not playable:
        return False
    verdict = review_model_output(
        row.raw_output or "",
        playable,
        set(),
        min_odd=row.min_combined_odd,
        max_legs=int(row.max_legs),
    )
    return verdict.detail == "below_threshold"


async def _active_llm(session: AsyncSession) -> list[StrategyBook]:
    rows = (
        await session.scalars(
            select(AdvisorStrategy)
            .where(
                AdvisorStrategy.kind == "llm",
                AdvisorStrategy.status.in_(_ACTIVE),
            )
            .order_by(AdvisorStrategy.id)
        )
    ).all()
    books: list[StrategyBook] = []
    for row in rows:
        version = await session.scalar(
            select(AdvisorStrategyVersion)
            .where(AdvisorStrategyVersion.strategy_id == row.id)
            .order_by(AdvisorStrategyVersion.version_no.desc())
            .limit(1)
        )
        if version is None:
            continue
        version = await _align_llm_prompt_version(session, version)
        books.append(
            StrategyBook(
                strategy_id=row.id,
                version_id=version.id,
                kind=row.kind,
                status=row.status,
                min_odd=version.min_combined_odd,
                max_legs=version.max_legs,
                max_minute_regulation=version.max_minute_regulation,
                max_minute_extra=version.max_minute_extra,
            )
        )
    if books:
        return books
    return [await ensure_strategy(session, LLM_NAME, "llm")]


async def _align_llm_prompt_version(
    session: AsyncSession, version: AdvisorStrategyVersion
) -> AdvisorStrategyVersion:
    """Insert a new version row when the live prompt moved past this one.

    Same strategy (e.g. sandbox-llm). Never edits the old row. Summary
    versions are left alone.
    """
    current = version.prompt_version
    if current == PROMPT_VERSION or current == "summary":
        return version
    bumped = AdvisorStrategyVersion(
        strategy_id=version.strategy_id,
        version_no=int(version.version_no) + 1,
        prompt_version=PROMPT_VERSION,
        min_combined_odd=version.min_combined_odd,
        max_legs=version.max_legs,
        max_minute_regulation=version.max_minute_regulation,
        max_minute_extra=version.max_minute_extra,
        wait_minutes=version.wait_minutes,
        candidate_rules=list(version.candidate_rules),
        notes=f"prompt {PROMPT_VERSION}",
    )
    session.add(bumped)
    await session.flush()
    return bumped


async def ensure_strategy(session: AsyncSession, name: str, kind: str) -> StrategyBook:
    """Use an active strategy of this kind, the named row, or create it.

    A paused or retired row keeps its name. Inserting another row with that
    name violates ``advisor_strategies_name_key`` and kills the tick.
    """
    row = await session.scalar(
        select(AdvisorStrategy)
        .where(
            AdvisorStrategy.kind == kind,
            AdvisorStrategy.status.in_(_ACTIVE),
        )
        .order_by(AdvisorStrategy.id)
        .limit(1)
    )
    if row is None:
        row = await session.scalar(
            select(AdvisorStrategy).where(
                AdvisorStrategy.name == name,
                AdvisorStrategy.kind == kind,
            )
        )
    if row is None:
        row = AdvisorStrategy(name=name, kind=kind, status="sandbox")
        session.add(row)
        await session.flush()
    version = await session.scalar(
        select(AdvisorStrategyVersion)
        .where(AdvisorStrategyVersion.strategy_id == row.id)
        .order_by(AdvisorStrategyVersion.version_no.desc())
        .limit(1)
    )
    if version is None:
        version = AdvisorStrategyVersion(
            strategy_id=row.id,
            version_no=1,
            prompt_version=PROMPT_VERSION,
            min_combined_odd=Decimal("1.600"),
            max_legs=3,
            max_minute_regulation=MAX_MINUTE_REGULATION,
            max_minute_extra=110,
            wait_minutes=10,
            candidate_rules=list(_BOARD_RULES),
        )
        session.add(version)
        await session.flush()
    elif kind == "llm":
        version = await _align_llm_prompt_version(session, version)
    return StrategyBook(
        strategy_id=row.id,
        version_id=version.id,
        kind=row.kind,
        status=row.status,
        min_odd=version.min_combined_odd,
        max_legs=version.max_legs,
        max_minute_regulation=version.max_minute_regulation,
        max_minute_extra=version.max_minute_extra,
    )


async def _match_details(
    engine: AsyncEngine, fixture_ids: Sequence[int]
) -> dict[int, dict[str, Any]]:
    unique = tuple(dict.fromkeys(fixture_ids))
    if not unique:
        return {}
    loaded = await asyncio.gather(
        *(load_match_detail(engine, fixture_id) for fixture_id in unique)
    )
    return {
        fixture_id: detail.as_llm_dict()
        for fixture_id, detail in zip(unique, loaded, strict=True)
        if detail is not None
    }


async def _playable(
    session: AsyncSession,
    book: StrategyBook,
    matches: Sequence[MatchSnapshot],
    quotes: dict[int, tuple[OverUnderRow, ...]],
    now: datetime,
    *,
    for_llm: bool,
) -> tuple[CycleCandidate, ...]:
    limits = PlayLimits(
        max_minute_regulation=book.max_minute_regulation,
        max_minute_extra=book.max_minute_extra,
        max_quote_age=QUOTE_MAX_AGE,
    )
    opened = await open_fixture_ids(session, book.strategy_id)
    rejected = await rejected_states(session, book.strategy_id)
    chosen: list[CycleCandidate] = []
    # Baseline is always one leg, so strategy min_combined_odd is the leg floor.
    # LLM keeps MIN_ANALYSIS_ODD so short legs can still enter a combined coupon.
    floor = MIN_ANALYSIS_ODD if for_llm else book.min_odd
    for match in matches:
        candidate = playable_candidate(
            match,
            quotes.get(match.fixture_id, ()),
            limits=limits,
            now=now,
            open_fixtures=opened,
            rejected=rejected,
            for_llm=for_llm,
            min_odd=floor,
        )
        if candidate is not None:
            chosen.append(candidate)
    return tuple(chosen)
