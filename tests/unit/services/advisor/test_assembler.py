"""Betclic 2.0 assembly: pairs, taxed singles, and the short hold."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from predictor.services.advisor.assembler import (
    KEEP_FULL,
    KEEP_TAXED,
    BetLeg,
    BookTax,
    StagedLeg,
    assemble_coupons,
)

_NOW = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)


def _leg(
    fixture_id: int,
    odd: str,
    probability: str,
    *,
    goals_home: int = 2,
    goals_away: int = 0,
) -> BetLeg:
    return BetLeg(
        fixture_id=fixture_id,
        odd=Decimal(odd),
        probability=Decimal(probability),
        goals_home=goals_home,
        goals_away=goals_away,
        period="regulation",
    )


def test_small_book_and_ako_share_keep_the_full_solo_payout() -> None:
    assert BookTax(Decimal("1000"), Decimal("0")).solo_keep() == KEEP_FULL
    assert BookTax(Decimal("0"), Decimal("0")).solo_keep() == KEEP_FULL
    assert BookTax(Decimal("2000"), Decimal("1000")).solo_keep() == KEEP_FULL
    assert BookTax(Decimal("2000"), Decimal("999")).solo_keep() == KEEP_TAXED


def test_two_strong_legs_become_one_untaxed_pair_without_a_weak_leg() -> None:
    strong = _leg(1, "1.50", "0.80")
    second = _leg(2, "1.40", "0.80")
    weak = _leg(3, "1.80", "0.57")
    short = _leg(4, "1.19", "0.85")
    assembly = assemble_coupons(
        (weak, short, second, strong),
        BookTax(Decimal("5000"), Decimal("1000")),
        now=_NOW,
    )
    assert len(assembly.slips) == 1
    assert assembly.slips[0].fixture_ids == (1, 2)
    assert assembly.slips[0].payout_keep == KEEP_FULL
    assert assembly.staged == ()


def test_three_strong_legs_pair_the_best_two_and_place_the_full_solo() -> None:
    legs = (
        _leg(1, "1.50", "0.90"),
        _leg(2, "1.40", "0.85"),
        _leg(3, "1.60", "0.75"),
    )
    assembly = assemble_coupons(legs, BookTax(Decimal("0"), Decimal("0")), now=_NOW)
    assert assembly.slips[0].fixture_ids == (1, 3)
    assert assembly.slips[0].payout_keep == KEEP_FULL
    assert assembly.slips[1].fixture_ids == (2,)
    assert assembly.slips[1].payout_keep == KEEP_FULL


def test_taxed_modest_single_waits_then_drops() -> None:
    modest = _leg(7, "1.40", "0.75")
    taxed = BookTax(Decimal("5000"), Decimal("1000"))
    first = assemble_coupons((modest,), taxed, now=_NOW)
    assert first.slips == ()
    assert first.staged[0].fixture_id == 7
    assert first.staged[0].staged_at == _NOW
    held = assemble_coupons(
        (modest,),
        taxed,
        now=_NOW + timedelta(minutes=2),
        staged=first.staged,
    )
    assert held.slips == ()
    assert held.staged[0].staged_at == _NOW
    dropped = assemble_coupons(
        (modest,),
        taxed,
        now=_NOW + timedelta(minutes=4),
        staged=first.staged,
    )
    assert dropped.slips == ()
    assert dropped.staged == ()


def test_taxed_extreme_single_is_placed_and_a_partner_makes_a_pair() -> None:
    extreme = _leg(8, "1.50", "0.80")
    taxed = BookTax(Decimal("5000"), Decimal("0"))
    placed = assemble_coupons((extreme,), taxed, now=_NOW)
    assert placed.slips[0].fixture_ids == (8,)
    assert placed.slips[0].payout_keep == KEEP_TAXED
    assert placed.staged == ()
    partner = _leg(9, "1.40", "0.80")
    waiting = assemble_coupons((_leg(7, "1.40", "0.75"),), taxed, now=_NOW)
    paired = assemble_coupons(
        (partner,),
        taxed,
        now=_NOW + timedelta(minutes=1),
        staged=waiting.staged,
    )
    assert paired.slips[0].fixture_ids == (9, 7)
    assert paired.slips[0].payout_keep == KEEP_FULL
    assert paired.staged == ()


def test_held_leg_survives_a_cycle_that_does_not_list_it() -> None:
    from predictor.services.advisor.cycle import (
        CycleCandidate,
        _slip_legs,
        _stage_still_valid,
    )

    held = StagedLeg(
        fixture_id=7,
        odd=Decimal("1.40"),
        probability=Decimal("0.75"),
        goals_home=2,
        goals_away=0,
        period="regulation",
        staged_at=_NOW,
        n=2,
    )
    assert _stage_still_valid(held, None) is True
    moved = CycleCandidate(
        fixture_id=7,
        period="regulation",
        goals_home=2,
        goals_away=0,
        ordinal=3,
        candidate_rule="diff2_league",
        odd=Decimal("1.70"),
        n=2,
    )
    assert _stage_still_valid(held, moved) is False
    partner = CycleCandidate(
        fixture_id=9,
        period="regulation",
        goals_home=0,
        goals_away=2,
        ordinal=3,
        candidate_rule="diff2_league",
        odd=Decimal("1.40"),
        n=2,
    )
    rows = _slip_legs((9, 7), {9: partner}, {9}, {7: held})
    assert rows is not None
    assert rows[0].fixture_id == 9
    assert rows[1].fixture_id == 7
    assert rows[1].odd == Decimal("1.40")
    assert rows[1].n == 2
    assert _slip_legs((7,), {}, set(), {}) is None


def test_staged_leg_with_a_changed_price_is_not_carried_by_the_assembler() -> None:
    """The caller drops a staged leg whose score or price changed."""
    stale = StagedLeg(
        fixture_id=7,
        odd=Decimal("1.40"),
        probability=Decimal("0.75"),
        goals_home=2,
        goals_away=0,
        period="regulation",
        staged_at=_NOW,
    )
    moved = _leg(7, "1.70", "0.75")
    assembly = assemble_coupons(
        (moved,),
        BookTax(Decimal("5000"), Decimal("0")),
        now=_NOW + timedelta(minutes=1),
        staged=(stale,),
    )
    assert assembly.slips[0].fixture_ids == (7,)
    assert assembly.staged == ()
