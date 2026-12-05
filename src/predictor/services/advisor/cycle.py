"""Run one model call and append the cycle.

A sandbox cycle whose status is ``ok`` writes its virtual coupons in that
same transaction. A recommendation cycle uses the reserved budget share and
may also write proposed coupons when ``recommend`` is set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from time import perf_counter
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from predictor.constants import ADVISOR_CYCLE_LOCK_KEY
from predictor.models.advisor import (
    AdvisorCycle,
    AdvisorDecision,
    AdvisorGraphCheckpoint,
    AdvisorLangfuseOutbox,
)
from predictor.models.fixtures import Fixture
from predictor.schemas.advisor import AdvisorSettings, CandidateDecision, LlmDecision
from predictor.services.advisor.assembler import (
    BetLeg,
    LegStaging,
    StagedLeg,
    assemble_coupons,
)
from predictor.services.advisor.budget import (
    budget_allows,
    call_cost,
    estimate_call_cost,
    estimate_tokens,
    utc_day_bounds,
)
from predictor.services.advisor.domain import Period, period_for
from predictor.services.advisor.graph import (
    CycleGraphState,
    decision_label,
    interrupt_closed,
    recommendation_waits,
    run_graph,
)
from predictor.services.advisor.langfuse import (
    TraceDraft,
    TraceExport,
    TraceSink,
    build_trace,
    deliver_trace,
)
from predictor.services.advisor.llm.protocol import LlmProvider, ProviderError
from predictor.services.advisor.llm.schema import response_json_schema
from predictor.services.advisor.llm.validate import PricedCandidate, review_model_output
from predictor.services.advisor.recommend import RecommendationSetup, inactive_reason
from predictor.services.advisor.recommend_ops import (
    place_proposed,
    recommendation_usage,
)
from predictor.services.advisor.sandbox import (
    LegSnapshot,
    SandboxSlip,
    place_sandbox_coupons,
    reply_slips,
)
from predictor.services.advisor.sql import strategy_tax_book
from predictor.services.advisor.telegram import (
    KIND_DECISION_WAIT,
    enqueue,
    waiting_decision_text,
)
from predictor.services.lock import hold_session_lock
from predictor.telemetry import start_span

_DECISION_SCHEMA = response_json_schema(LlmDecision)


@dataclass(frozen=True, slots=True)
class CycleCandidate:
    fixture_id: int
    period: str
    goals_home: int
    goals_away: int
    ordinal: int
    candidate_rule: str
    odd: Decimal
    n: int
    under_odd: Decimal | None = None


@dataclass(frozen=True, slots=True)
class CycleRequest:
    strategy_id: int
    strategy_version_id: int
    mode: str
    prompt_version: str
    prompt: str
    input_json: dict[str, Any]
    candidates: tuple[CycleCandidate, ...]
    open_fixture_ids: frozenset[int]
    min_odd: Decimal
    max_legs: int
    recommend: bool = False
    recommendation_stake: Decimal | None = None
    recommendation_fixtures: frozenset[int] = frozenset()
    tax_mode: str = "betclic_2_0"


@dataclass(frozen=True, slots=True)
class CycleOutcome:
    called: bool
    status: str
    cycle_id: int | None
    detail: str
    skipped_fixture_ids: tuple[int, ...] = ()
    coupon_ids: tuple[int, ...] = ()


def _clock() -> datetime:
    return datetime.now(UTC)


async def spent_today(session: AsyncSession, now: datetime) -> Decimal:
    start, end = utc_day_bounds(now)
    total = await session.scalar(
        select(func.coalesce(func.sum(AdvisorCycle.cost_pln), 0)).where(
            AdvisorCycle.started_at >= start,
            AdvisorCycle.started_at < end,
        )
    )
    if total is None:
        return Decimal(0)
    return Decimal(total)


async def run_cycle(
    session: AsyncSession,
    provider: LlmProvider,
    settings: AdvisorSettings,
    request: CycleRequest,
    *,
    clock: Callable[[], datetime] = _clock,
    traces: TraceSink | None = None,
    redact_secrets: tuple[str, ...] = (),
    staging: LegStaging | None = None,
) -> CycleOutcome:
    """Append one cycle and commit it.

    The model call sits between two short transactions: the budget read and
    the insert. A session advisory lock is held across that gap, so a second
    cycle waits until this cost is committed before it reads the daily sum.
    A crash after the call still leaves the paid cost in the sum.

    A parsed rejection is stored only when the reply is valid. An invalid
    reply stays in ``raw_output`` so the match can be asked again. Virtual
    coupons are inserted in the same transaction as those decisions, and
    only when the reply is valid and the mode is sandbox.

    When ``traces`` is set, the same transaction stores a Langfuse export.
    The HTTP send happens after the lock, and a failure leaves the decision
    committed.
    """
    _require_idle(session)
    async with hold_session_lock(_engine(session), ADVISOR_CYCLE_LOCK_KEY):
        outcome = await _run_locked(
            session,
            provider,
            settings,
            request,
            clock=clock,
            traces=traces,
            redact_secrets=redact_secrets,
            staging=staging,
        )
    if traces is not None and outcome.cycle_id is not None:
        await deliver_trace(session, traces, outcome.cycle_id)
    return outcome


async def _run_locked(
    session: AsyncSession,
    provider: LlmProvider,
    settings: AdvisorSettings,
    request: CycleRequest,
    *,
    clock: Callable[[], datetime],
    traces: TraceSink | None,
    redact_secrets: tuple[str, ...],
    staging: LegStaging | None = None,
) -> CycleOutcome:
    now = clock()
    estimated = estimate_call_cost(
        request.prompt,
        price_input=settings.llm_price_input_pln_per_mtok,
        price_output=settings.llm_price_output_pln_per_mtok,
    )
    async with session.begin():
        spent = await spent_today(session, now)
    if not budget_allows(
        spent,
        estimated,
        mode=request.mode,
        limit=settings.advisor_daily_budget_pln,
    ):
        return CycleOutcome(False, "budget", None, "budget")
    started = perf_counter()
    try:
        _require_idle(session)
        completion = await provider.decide(
            request.prompt,
            timeout=float(settings.llm_timeout_seconds),
            response_schema=_DECISION_SCHEMA,
        )
    except ProviderError as exc:
        # The SDK error has no usage. Bill the pre-call estimate so the day
        # still counts a call Google may already have metered.
        input_tokens, output_tokens, thoughts_tokens = estimate_tokens(request.prompt)
        failed = _cycle(
            request,
            provider_name=provider.provider_name,
            model=provider.model,
            model_version=provider.model,
            status="provider_error",
            # Keep the code in raw_output so Langfuse shows why the call failed.
            raw_output=exc.code,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thoughts_tokens=thoughts_tokens,
            cost=estimated,
            started_at=now,
            finished_at=clock(),
            latency_ms=_latency(started),
        )
        cycle_id, _skipped, _coupons = await _commit_cycle(
            session,
            failed,
            export=None if traces is None else _export(failed, redact_secrets),
        )
        return CycleOutcome(True, "provider_error", cycle_id, exc.code)
    verdict = review_model_output(
        completion.text,
        tuple(
            PricedCandidate(item.fixture_id, item.odd) for item in request.candidates
        ),
        set(request.open_fixture_ids),
        min_odd=request.min_odd,
        max_legs=request.max_legs,
        prompt_version=request.prompt_version,
        contexts=_detail_contexts(request.input_json),
    )
    cost = call_cost(
        completion.input_tokens,
        completion.output_tokens,
        completion.thoughts_tokens,
        price_input=settings.llm_price_input_pln_per_mtok,
        price_output=settings.llm_price_output_pln_per_mtok,
    )
    cycle = _cycle(
        request,
        provider_name=completion.provider,
        model=completion.model,
        model_version=completion.model_version,
        status=verdict.status,
        raw_output=completion.text,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        thoughts_tokens=completion.thoughts_tokens,
        cost=cost,
        started_at=now,
        finished_at=clock(),
        latency_ms=_latency(started),
    )
    parsed = verdict.decision if verdict.status == "ok" else None
    decisions = parsed.candidates if parsed is not None else ()
    coupon_fixtures = (
        tuple(coupon.fixture_ids for coupon in verdict.coupons)
        if parsed is not None
        else ()
    )
    cycle_id, skipped, coupon_ids = await _commit_cycle(
        session,
        cycle,
        request,
        decisions,
        coupon_fixtures,
        export=None if traces is None else _export(cycle, redact_secrets),
        redact_secrets=redact_secrets,
        staging=staging,
    )
    return CycleOutcome(
        True,
        verdict.status,
        cycle_id,
        verdict.detail,
        skipped_fixture_ids=skipped,
        coupon_ids=coupon_ids,
    )


def _cycle(
    request: CycleRequest,
    *,
    provider_name: str,
    model: str,
    model_version: str,
    status: str,
    raw_output: str | None,
    input_tokens: int,
    output_tokens: int,
    thoughts_tokens: int,
    cost: Decimal,
    started_at: datetime,
    finished_at: datetime,
    latency_ms: int,
) -> AdvisorCycle:
    return AdvisorCycle(
        strategy_version_id=request.strategy_version_id,
        mode=request.mode,
        started_at=started_at,
        finished_at=finished_at,
        provider=provider_name,
        model=model,
        model_version=model_version,
        prompt_version=request.prompt_version,
        prompt_text=request.prompt,
        input_json=request.input_json,
        raw_output=raw_output,
        validation_status=status,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thoughts_tokens=thoughts_tokens,
        cost_pln=cost,
        latency_ms=latency_ms,
    )


def _engine(session: AsyncSession) -> AsyncEngine:
    bind = session.bind
    if not isinstance(bind, AsyncEngine):
        raise RuntimeError("run_cycle needs a bound async engine")
    return bind


def _require_idle(session: AsyncSession) -> None:
    if session.in_transaction():
        raise RuntimeError("run_cycle must be called without an open transaction")


async def _commit_cycle(
    session: AsyncSession,
    cycle: AdvisorCycle,
    request: CycleRequest | None = None,
    decisions: Sequence[CandidateDecision] = (),
    coupon_fixtures: Sequence[Sequence[int]] = (),
    export: TraceExport | None = None,
    redact_secrets: tuple[str, ...] = (),
    staging: LegStaging | None = None,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    skipped: list[int] = []
    coupon_ids: tuple[int, ...] = ()
    async with session.begin():
        session.add(cycle)
        await session.flush()
        if request is not None:
            stored: set[int] = set()
            for decision in decisions:
                if await _insert_decision(session, cycle.id, request, decision):
                    stored.add(decision.fixture_id)
                else:
                    skipped.append(decision.fixture_id)
            prepared = None
            if request.prompt_version == _P9 and cycle.validation_status == "ok":
                prepared = await _p9_slips(
                    session, cycle, request, stored, decisions, staging
                )
            coupon_ids = await _place_if_sandbox(
                session, cycle, request, stored, coupon_fixtures, prepared
            )
            label = decision_label(
                cycle.validation_status,
                tuple(item.decision for item in decisions),
            )
            reco = _recommendation_slips(request, stored, coupon_fixtures, prepared)
            waiting = recommendation_waits(
                recommend=request.recommend,
                validation_status=cycle.validation_status,
                decision=label,
                has_slip=bool(reco),
            )
            if (
                request.recommend
                and request.recommendation_stake is not None
                and not waiting
            ):
                await place_proposed(
                    session,
                    strategy_id=request.strategy_id,
                    strategy_version_id=request.strategy_version_id,
                    slips=reco,
                    cycle_id=cycle.id,
                    stake=request.recommendation_stake,
                    created_at=cycle.finished_at or cycle.started_at,
                )
        else:
            waiting = False
            label = "invalid"
            reco = ()
        if export is not None and request is not None:
            export = _export(
                cycle,
                redact_secrets,
                exit_node="interrupt" if waiting else "commit",
            )
        if export is not None:
            cycle.langfuse_trace_id = export.trace_id
            session.add(
                AdvisorLangfuseOutbox(
                    cycle_id=cycle.id,
                    trace_id=export.trace_id,
                    payload=export.body,
                    attempts=0,
                    status="pending",
                )
            )
        cycle_id = cycle.id
    if request is not None:
        with start_span("advisor.cycle"):
            final = run_graph(
                CycleGraphState(
                    mode=request.mode,
                    recommend=request.recommend,
                    validation_status=cycle.validation_status,
                    decision=label,
                    interrupt=waiting,
                    node="",
                    trail=(),
                )
            )
        if final["node"] == "interrupt":
            async with session.begin():
                _save_checkpoint(
                    session,
                    cycle_id=cycle_id,
                    node=str(final["node"]),
                    status="waiting_human",
                    state=_checkpoint_state(request, label, reco),
                )
                enqueue(session, KIND_DECISION_WAIT, waiting_decision_text(cycle_id))
    return cycle_id, tuple(skipped), coupon_ids


def _recommendation_slips(
    request: CycleRequest,
    stored: set[int],
    coupon_fixtures: Sequence[Sequence[int]],
    prepared: Sequence[SandboxSlip] | None = None,
) -> tuple[SandboxSlip, ...]:
    if prepared is not None:
        return tuple(
            slip
            for slip in prepared
            if slip.legs
            and all(
                leg.fixture_id in request.recommendation_fixtures
                and leg.fixture_id in stored
                for leg in slip.legs
            )
        )
    allowed = [
        fixtures
        for fixtures in coupon_fixtures
        if fixtures
        and all(
            fixture_id in request.recommendation_fixtures for fixture_id in fixtures
        )
    ]
    return reply_slips(allowed, request.candidates, stored)


def _checkpoint_state(
    request: CycleRequest,
    decision: str,
    reco: Sequence[SandboxSlip],
) -> dict[str, Any]:
    return {
        "mode": request.mode,
        "decision": decision,
        "prompt_version": request.prompt_version,
        "strategy_id": request.strategy_id,
        "strategy_version_id": request.strategy_version_id,
        "candidate_ids": [item.fixture_id for item in request.candidates],
        "stake": (
            None
            if request.recommendation_stake is None
            else str(request.recommendation_stake)
        ),
        "coupons": [
            [
                {
                    "fixture_id": leg.fixture_id,
                    "period": leg.period,
                    "goals_home": leg.goals_home,
                    "goals_away": leg.goals_away,
                    "odd": str(leg.odd),
                    "n": leg.n,
                }
                for leg in slip.legs
            ]
            for slip in reco
        ],
    }


def _save_checkpoint(
    session: AsyncSession,
    *,
    cycle_id: int,
    node: str,
    status: str,
    state: dict[str, Any],
) -> None:
    session.add(
        AdvisorGraphCheckpoint(
            cycle_id=cycle_id,
            node_name=node,
            state=state,
            status=status,
            updated_at=datetime.now(UTC),
        )
    )


async def resume_recommendation(
    session: AsyncSession,
    cycle_id: int,
    verdict: str,
    *,
    now: datetime,
    setup: RecommendationSetup,
) -> str:
    """Continue a waiting recommendation. The caller has no open transaction."""
    _require_idle(session)
    async with session.begin():
        return await resume_waiting(session, cycle_id, verdict, now=now, setup=setup)


async def resume_waiting(
    session: AsyncSession,
    cycle_id: int,
    verdict: str,
    *,
    now: datetime,
    setup: RecommendationSetup,
) -> str:
    """Continue a waiting recommendation inside the caller's transaction.

    Reads the live score and period. Does not change the cycle row.
    """
    row = await session.get(AdvisorGraphCheckpoint, cycle_id, with_for_update=True)
    if row is None or row.status != "waiting_human":
        return "missing"
    state = dict(row.state)
    coupons = state.get("coupons", ())
    if verdict == "reject":
        _close_wait(row, now)
        return "rejected"
    changed = await _score_or_period_changed(session, coupons)
    if interrupt_closed(row.updated_at, now, score_changed=changed):
        _close_wait(row, now)
        return "closed"
    coupons_today, loss_today = await recommendation_usage(session, now)
    if inactive_reason(setup, now, coupons_today=coupons_today, loss_today=loss_today):
        return "limited"
    if state.get("stake") is None:
        return "limited"
    stake = Decimal(str(state["stake"]))
    slips = _slips_from_state(coupons)
    placed = await place_proposed(
        session,
        strategy_id=int(state["strategy_id"]),
        strategy_version_id=int(state["strategy_version_id"]),
        slips=slips,
        cycle_id=cycle_id,
        stake=stake,
        created_at=now,
    )
    _close_wait(row, now)
    if not placed:
        return "conflict"
    return "accepted"


def _close_wait(row: AdvisorGraphCheckpoint, now: datetime) -> None:
    row.status = "done"
    row.node_name = "commit"
    row.updated_at = now


def _stored_legs(coupons: object) -> list[dict[str, Any]]:
    if not isinstance(coupons, list):
        return []
    legs: list[dict[str, Any]] = []
    for coupon in coupons:
        if not isinstance(coupon, list):
            continue
        legs.extend(leg for leg in coupon if isinstance(leg, dict))
    return legs


def _slips_from_state(coupons: object) -> tuple[SandboxSlip, ...]:
    grouped: list[list[dict[str, Any]]] = []
    if isinstance(coupons, list):
        for coupon in coupons:
            if isinstance(coupon, list):
                grouped.append([leg for leg in coupon if isinstance(leg, dict)])
    return tuple(
        SandboxSlip(
            tuple(
                LegSnapshot(
                    fixture_id=int(leg["fixture_id"]),
                    period=str(leg["period"]),
                    goals_home=int(leg["goals_home"]),
                    goals_away=int(leg["goals_away"]),
                    odd=Decimal(str(leg["odd"])),
                    n=int(leg["n"]),
                )
                for leg in coupon
            )
        )
        for coupon in grouped
        if coupon
    )


async def _score_or_period_changed(session: AsyncSession, coupons: object) -> bool:
    legs = _stored_legs(coupons)
    if not legs:
        return True
    fixture_ids = [int(leg["fixture_id"]) for leg in legs]
    rows = (
        await session.scalars(select(Fixture).where(Fixture.id.in_(fixture_ids)))
    ).all()
    found = {int(row.id): row for row in rows}
    for leg in legs:
        fixture = found.get(int(leg["fixture_id"]))
        if fixture is None or fixture.goals_home is None or fixture.goals_away is None:
            return True
        period = period_for(fixture.status_short or "")
        if period is None or period is not Period(str(leg["period"])):
            return True
        if fixture.goals_home != int(leg["goals_home"]):
            return True
        if fixture.goals_away != int(leg["goals_away"]):
            return True
    return False


_P9 = "p9"


def _detail_contexts(body: dict[str, Any]) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    rows = body.get("candidates")
    if not isinstance(rows, list):
        return found
    for item in rows:
        if not isinstance(item, dict):
            continue
        fixture_id = item.get("fixture_id")
        detail = item.get("detail")
        if isinstance(fixture_id, int) and isinstance(detail, dict):
            found[fixture_id] = detail
    return found


async def _p9_slips(
    session: AsyncSession,
    cycle: AdvisorCycle,
    request: CycleRequest,
    stored: set[int],
    decisions: Sequence[CandidateDecision],
    staging: LegStaging | None,
) -> tuple[SandboxSlip, ...]:
    """Coupons from calibrated probabilities, not from the model reply."""
    if cycle.finished_at is None:
        return ()
    book = await strategy_tax_book(session, request.strategy_id, cycle.finished_at)
    by_id = {item.fixture_id: item for item in request.candidates}
    rejected = {item.fixture_id for item in decisions if item.decision == "reject"}
    bets: list[BetLeg] = []
    for decision in decisions:
        if decision.decision != "bet" or decision.fixture_id not in stored:
            continue
        context = by_id.get(decision.fixture_id)
        if context is None:
            continue
        bets.append(
            BetLeg(
                fixture_id=context.fixture_id,
                odd=context.odd,
                probability=decision.estimated_probability,
                goals_home=context.goals_home,
                goals_away=context.goals_away,
                period=context.period,
                n=context.n,
            )
        )
    prior: tuple[StagedLeg, ...] = ()
    if staging is not None:
        prior = tuple(
            leg
            for leg in staging.peek(request.strategy_id)
            if leg.fixture_id not in rejected
            and _stage_still_valid(leg, by_id.get(leg.fixture_id))
        )
    assembly = assemble_coupons(
        bets,
        book,
        now=cycle.finished_at,
        staged=prior,
        tax_mode=request.tax_mode,
    )
    if staging is not None:
        staging.replace(request.strategy_id, assembly.staged)
    held: dict[int, StagedLeg] = {leg.fixture_id: leg for leg in prior}
    slips: list[SandboxSlip] = []
    for slip in assembly.slips:
        rows = _slip_legs(slip.fixture_ids, by_id, stored, held)
        if rows is None:
            continue
        slips.append(SandboxSlip(rows, payout_keep=slip.payout_keep))
    return tuple(slips)


def _stage_still_valid(leg: StagedLeg, candidate: CycleCandidate | None) -> bool:
    """Keep a held leg until it reappears with a different score or price."""
    if candidate is None:
        return True
    return (
        candidate.odd == leg.odd
        and candidate.goals_home == leg.goals_home
        and candidate.goals_away == leg.goals_away
        and candidate.period == leg.period
    )


def _slip_legs(
    fixture_ids: Sequence[int],
    by_id: dict[int, CycleCandidate],
    stored: set[int],
    held: dict[int, StagedLeg],
) -> tuple[LegSnapshot, ...] | None:
    rows: list[LegSnapshot] = []
    for fixture_id in fixture_ids:
        if fixture_id in by_id and fixture_id in stored:
            rows.append(_leg_snapshot(by_id[fixture_id]))
        elif fixture_id in held:
            rows.append(_staged_snapshot(held[fixture_id]))
        else:
            return None
    return tuple(rows)


def _staged_snapshot(leg: StagedLeg) -> LegSnapshot:
    return LegSnapshot(
        fixture_id=leg.fixture_id,
        period=leg.period,
        goals_home=leg.goals_home,
        goals_away=leg.goals_away,
        odd=leg.odd,
        n=leg.n,
    )


def _leg_snapshot(candidate: CycleCandidate) -> LegSnapshot:
    return LegSnapshot(
        fixture_id=candidate.fixture_id,
        period=candidate.period,
        goals_home=candidate.goals_home,
        goals_away=candidate.goals_away,
        odd=candidate.odd,
        n=candidate.n,
    )


async def _place_if_sandbox(
    session: AsyncSession,
    cycle: AdvisorCycle,
    request: CycleRequest,
    stored: set[int],
    coupon_fixtures: Sequence[Sequence[int]],
    prepared: Sequence[SandboxSlip] | None = None,
) -> tuple[int, ...]:
    """Virtual book is committed before a recommendation wait.

    Sandbox mode and an open recommendation gate both write it. The
    recommendation coupon itself is not created here.
    """
    if cycle.validation_status != "ok":
        return ()
    if request.mode != "sandbox" and not request.recommend:
        return ()
    if cycle.finished_at is None:
        return ()
    slips = (
        prepared
        if prepared is not None
        else reply_slips(coupon_fixtures, request.candidates, stored)
    )
    if not slips:
        return ()
    placement = await place_sandbox_coupons(
        session,
        strategy_id=request.strategy_id,
        strategy_version_id=request.strategy_version_id,
        slips=slips,
        cycle_id=cycle.id,
        placed_at=cycle.finished_at,
        kind="llm",
    )
    return placement.coupon_ids


async def _insert_decision(
    session: AsyncSession,
    cycle_id: int,
    request: CycleRequest,
    decision: CandidateDecision,
) -> bool:
    """False when this reject or wait_timeout is already stored for the state."""
    context = _context(request, decision.fixture_id)
    try:
        async with session.begin_nested():
            session.add(_decision_row(cycle_id, request.strategy_id, context, decision))
            await session.flush()
    except IntegrityError as exc:
        if not _is_rejected_state_conflict(exc):
            raise
        return False
    return True


def _context(request: CycleRequest, fixture_id: int) -> CycleCandidate:
    for item in request.candidates:
        if item.fixture_id == fixture_id:
            return item
    raise KeyError(fixture_id)


def _is_rejected_state_conflict(exc: IntegrityError) -> bool:
    orig = getattr(exc, "orig", None)
    diag = getattr(orig, "diag", None)
    return (
        getattr(diag, "constraint_name", None) == "uq_advisor_decisions_rejected_state"
    )


def _decision_row(
    cycle_id: int,
    strategy_id: int,
    context: CycleCandidate,
    decision: CandidateDecision,
) -> AdvisorDecision:
    return AdvisorDecision(
        cycle_id=cycle_id,
        strategy_id=strategy_id,
        fixture_id=context.fixture_id,
        period=context.period,
        goals_home=context.goals_home,
        goals_away=context.goals_away,
        ordinal=context.ordinal,
        candidate_rule=context.candidate_rule,
        decision=decision.decision,
        reasons=[reason.value for reason in decision.reasons],
        rationale=decision.rationale,
        estimated_probability=decision.estimated_probability,
        confidence=decision.confidence,
        odd_at_eval=context.odd,
        n=context.n,
    )


def _latency(started: float) -> int:
    return int((perf_counter() - started) * 1000)


def _export(
    cycle: AdvisorCycle,
    secrets: tuple[str, ...],
    *,
    exit_node: str = "commit",
) -> TraceExport:
    finished = cycle.finished_at or cycle.started_at
    return build_trace(
        TraceDraft(
            prompt_version=cycle.prompt_version,
            prompt=cycle.prompt_text,
            model_input=cycle.input_json,
            output=cycle.raw_output,
            provider=cycle.provider,
            model=cycle.model,
            model_version=cycle.model_version,
            mode=cycle.mode,
            status=cycle.validation_status,
            input_tokens=cycle.input_tokens,
            output_tokens=cycle.output_tokens,
            thoughts_tokens=cycle.thoughts_tokens,
            cost_pln=cycle.cost_pln,
            latency_ms=cycle.latency_ms,
            started_at=cycle.started_at,
            finished_at=finished,
            exit_node=exit_node,
        ),
        secrets,
    )
