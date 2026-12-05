"""Semantic checks after the schema. A failure drops the whole cycle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from predictor.constants import PAYOUT_KEEP
from predictor.schemas.advisor import CandidateDecision, LlmDecision, ReasonCode
from predictor.services.advisor.domain import (
    LLM_SHORT_FAVORITE_ODD,
    LLM_WEAK_FAVORITE_ODD,
    combined_odd,
)
from predictor.services.advisor.llm.parse import InvalidDecision, parse_decision

_PROMPT_V9 = "p9"


@dataclass(frozen=True, slots=True)
class PricedCandidate:
    fixture_id: int
    odd: Decimal


@dataclass(frozen=True, slots=True)
class AcceptedCoupon:
    fixture_ids: tuple[int, ...]
    combined_odd: Decimal


@dataclass(frozen=True, slots=True)
class Verdict:
    status: str
    detail: str
    decision: LlmDecision | None
    coupons: tuple[AcceptedCoupon, ...]


def review_model_output(
    raw: str,
    playable: Sequence[PricedCandidate],
    open_fixture_ids: set[int],
    *,
    min_odd: Decimal,
    max_legs: int,
    prompt_version: str = "p8",
    contexts: Mapping[int, Mapping[str, Any]] | None = None,
) -> Verdict:
    try:
        parsed = parse_decision(raw)
    except InvalidDecision as exc:
        return _invalid(exc.code)
    if prompt_version == _PROMPT_V9:
        detail = _semantics_v9(parsed, playable)
        if detail is not None:
            return Verdict(detail, detail, parsed, ())
        grounded = _ground_decision(parsed, contexts or {})
        return Verdict("ok", "", grounded, ())
    detail = _semantics(parsed, playable, open_fixture_ids, min_odd, max_legs)
    if detail is not None:
        # The JSON matches the schema. The status is the rule that failed.
        return Verdict(detail, detail, parsed, ())
    odds = {item.fixture_id: item.odd for item in playable}
    accepted = tuple(
        AcceptedCoupon(
            fixture_ids=tuple(coupon.fixture_ids),
            combined_odd=combined_odd(tuple(odds[fid] for fid in coupon.fixture_ids)),
        )
        for coupon in parsed.coupons
    )
    return Verdict("ok", "", parsed, accepted)


def _semantics(
    parsed: LlmDecision,
    playable: Sequence[PricedCandidate],
    open_fixture_ids: set[int],
    min_odd: Decimal,
    max_legs: int,
) -> str | None:
    priced = {item.fixture_id: item.odd for item in playable}
    seen: set[int] = set()
    for candidate in parsed.candidates:
        if candidate.fixture_id in seen:
            return "duplicate_candidate"
        seen.add(candidate.fixture_id)
    if seen != set(priced):
        return "candidate_set"
    used: set[int] = set()
    for coupon in parsed.coupons:
        ids = coupon.fixture_ids
        if len(ids) != len(set(ids)):
            return "duplicate_leg"
        if len(ids) > max_legs:
            return "too_many_legs"
        for fixture_id in ids:
            if fixture_id not in priced:
                return "unknown_fixture"
            if fixture_id in open_fixture_ids:
                return "open_coupon"
            if fixture_id in used:
                return "duplicate_leg"
            used.add(fixture_id)
        try:
            total = combined_odd(tuple(priced[fixture_id] for fixture_id in ids))
        except ValueError:
            return "invalid_odd"
        if total < min_odd:
            return "below_threshold"
        if len(ids) == 1:
            sole = ids[0]
            sole_decision = next(
                item for item in parsed.candidates if item.fixture_id == sole
            )
            # Only judge real singles. A reject/wait leg in a coupon falls
            # through to not_a_bet below instead of a misleading single status.
            if sole_decision.decision == "bet":
                if len(playable) >= 2:
                    return "single_with_partners"
                if sole_decision.estimated_probability * priced[
                    sole
                ] * PAYOUT_KEEP < Decimal(1):
                    return "single_negative_ev"
    for candidate in parsed.candidates:
        in_coupon = candidate.fixture_id in used
        if candidate.decision == "bet" and not in_coupon:
            return "bet_not_in_coupon"
        if candidate.decision != "bet" and in_coupon:
            return "not_a_bet"
    return None


def _semantics_v9(
    parsed: LlmDecision,
    playable: Sequence[PricedCandidate],
) -> str | None:
    """p9 scores matches. Coupons are assembled after this check."""
    priced = {item.fixture_id for item in playable}
    seen: set[int] = set()
    for candidate in parsed.candidates:
        if candidate.fixture_id in seen:
            return "duplicate_candidate"
        seen.add(candidate.fixture_id)
    if seen != priced:
        return "candidate_set"
    return None


def _ground_decision(
    parsed: LlmDecision, contexts: Mapping[int, Mapping[str, Any]]
) -> LlmDecision:
    """Drop reason codes the match input does not support. The cycle stays ok."""
    return parsed.model_copy(
        update={
            "candidates": [
                _ground_candidate(item, contexts.get(item.fixture_id))
                for item in parsed.candidates
            ]
        }
    )


def _ground_candidate(
    candidate: CandidateDecision, context: Mapping[str, Any] | None
) -> CandidateDecision:
    decision = candidate.decision
    kept: list[ReasonCode] = []
    for reason in candidate.reasons:
        if reason is ReasonCode.ODD_TOO_LOW and decision == "bet":
            decision = "wait"
            kept.append(reason)
            continue
        if _reason_allowed(reason, context):
            kept.append(reason)
    if context is not None and _reds(context) > 0 and ReasonCode.RED_CARD not in kept:
        kept.append(ReasonCode.RED_CARD)
    if decision == "bet" and not kept:
        decision = "wait"
    if not kept:
        return CandidateDecision.model_construct(
            fixture_id=candidate.fixture_id,
            decision=decision,
            estimated_probability=candidate.estimated_probability,
            confidence=candidate.confidence,
            reasons=[],
            rationale=candidate.rationale,
        )
    if decision == candidate.decision and kept == list(candidate.reasons):
        return candidate
    return candidate.model_copy(update={"decision": decision, "reasons": kept})


def _reason_allowed(reason: ReasonCode, context: Mapping[str, Any] | None) -> bool:
    if context is None:
        return True
    if reason in {ReasonCode.HIGH_SHOT_VOLUME, ReasonCode.LOW_TEMPO}:
        return _stats_present(context)
    if reason is ReasonCode.RED_CARD:
        return _reds(context) > 0
    odd = _favorite_odd(context)
    if reason is ReasonCode.SHORT_FAVORITE:
        return odd is not None and odd < LLM_SHORT_FAVORITE_ODD
    if reason is ReasonCode.WEAK_FAVORITE:
        return odd is not None and odd >= LLM_WEAK_FAVORITE_ODD
    return True


def _stats_present(context: Mapping[str, Any]) -> bool:
    if context.get("stats_available") is True:
        return True
    return bool(context.get("stats") or context.get("stats_2h"))


def _reds(context: Mapping[str, Any]) -> int:
    match = context.get("match")
    if isinstance(match, Mapping):
        nested = _count(match.get("home_reds")) + _count(match.get("away_reds"))
        if nested:
            return nested
    return _count(context.get("home_reds")) + _count(context.get("away_reds"))


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value > 0 else 0


def _favorite_odd(context: Mapping[str, Any]) -> Decimal | None:
    favorite = context.get("favorite")
    if not isinstance(favorite, Mapping):
        return None
    raw = favorite.get("prematch_odd")
    if raw is None:
        return None
    try:
        return Decimal(str(raw))
    except InvalidOperation:
        return None


def _invalid(detail: str) -> Verdict:
    return Verdict("invalid_output", detail, None, ())
