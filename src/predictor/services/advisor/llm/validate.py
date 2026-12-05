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
        detail = _semantics_v9(parsed, playable, contexts or {})
        if detail is None:
            return Verdict("ok", "", parsed, ())
        status = "invalid_output" if detail == "reason_grounding" else detail
        return Verdict(status, detail, parsed, ())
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
    contexts: Mapping[int, Mapping[str, Any]],
) -> str | None:
    """p9 scores matches. Coupons are assembled after this check."""
    priced = {item.fixture_id for item in playable}
    seen: set[int] = set()
    for candidate in parsed.candidates:
        if candidate.fixture_id in seen:
            return "duplicate_candidate"
        seen.add(candidate.fixture_id)
        if not _reasons_fit(candidate, contexts.get(candidate.fixture_id)):
            return "reason_grounding"
    if seen != priced:
        return "candidate_set"
    return None


def _reasons_fit(
    candidate: CandidateDecision, context: Mapping[str, Any] | None
) -> bool:
    reasons = {reason.value for reason in candidate.reasons}
    if candidate.decision == "bet" and ReasonCode.ODD_TOO_LOW.value in reasons:
        return False
    if context is None:
        return True
    tempo = {ReasonCode.HIGH_SHOT_VOLUME.value, ReasonCode.LOW_TEMPO.value}
    if reasons & tempo and not _stats_present(context):
        return False
    if ReasonCode.RED_CARD.value in reasons and _reds(context) <= 0:
        return False
    odd = _favorite_odd(context)
    short = ReasonCode.SHORT_FAVORITE.value in reasons
    weak = ReasonCode.WEAK_FAVORITE.value in reasons
    if short and (odd is None or odd >= LLM_SHORT_FAVORITE_ODD):
        return False
    return not (weak and (odd is None or odd < LLM_WEAK_FAVORITE_ODD))


def _stats_present(context: Mapping[str, Any]) -> bool:
    if context.get("stats_available") is True:
        return True
    return bool(context.get("stats") or context.get("stats_2h"))


def _reds(context: Mapping[str, Any]) -> int:
    match = context.get("match")
    if not isinstance(match, Mapping):
        return 0
    return _count(match.get("home_reds")) + _count(match.get("away_reds"))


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
