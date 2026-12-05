"""Betclic 2.0 coupons from calibrated leg probabilities. No I/O.

The model scores each match. This module decides which bets become an AKO
pair or a single, and which single waits for a partner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

from predictor.constants import PAYOUT_KEEP

MIN_LEG_EDGE = Decimal("0.04")
MIN_SOLO_EDGE = Decimal("0.04")
AKO_MIN_ODD = Decimal("1.200")
KEEP_FULL = Decimal("1.000")
KEEP_TAXED = Decimal("0.940")
FREE_TURNOVER = Decimal("1000")
AKO_SHARE = Decimal("0.50")
STAGE_FOR = timedelta(minutes=3)


@dataclass(frozen=True, slots=True)
class BookTax:
    """Stakes of recent open and settled sandbox coupons."""

    turnover: Decimal
    ako_stake: Decimal

    def solo_keep(self) -> Decimal:
        """1.000 while the book is small or half the stake is qualifying AKO."""
        if self.turnover <= FREE_TURNOVER:
            return KEEP_FULL
        if self.ako_stake / self.turnover >= AKO_SHARE:
            return KEEP_FULL
        return KEEP_TAXED


@dataclass(frozen=True, slots=True)
class BetLeg:
    fixture_id: int
    odd: Decimal
    probability: Decimal
    goals_home: int
    goals_away: int
    period: str
    n: int = 0

    def raw_edge(self) -> Decimal:
        return self.probability * self.odd - 1


@dataclass(frozen=True, slots=True)
class StagedLeg:
    """A single held for an AKO partner. Score and price must stay put."""

    fixture_id: int
    odd: Decimal
    probability: Decimal
    goals_home: int
    goals_away: int
    period: str
    staged_at: datetime
    n: int = 0

    def as_bet(self) -> BetLeg:
        return BetLeg(
            fixture_id=self.fixture_id,
            odd=self.odd,
            probability=self.probability,
            goals_home=self.goals_home,
            goals_away=self.goals_away,
            period=self.period,
            n=self.n,
        )


@dataclass(frozen=True, slots=True)
class AssembledSlip:
    fixture_ids: tuple[int, ...]
    payout_keep: Decimal


@dataclass(frozen=True, slots=True)
class Assembly:
    slips: tuple[AssembledSlip, ...]
    staged: tuple[StagedLeg, ...]


@dataclass
class LegStaging:
    """In-memory hold of singles waiting for a second leg."""

    _legs: dict[int, list[StagedLeg]] = field(default_factory=dict)

    def peek(self, strategy_id: int) -> tuple[StagedLeg, ...]:
        return tuple(self._legs.get(strategy_id, ()))

    def replace(self, strategy_id: int, legs: Sequence[StagedLeg]) -> None:
        if legs:
            self._legs[strategy_id] = list(legs)
        else:
            self._legs.pop(strategy_id, None)


def assemble_coupons(
    bets: Sequence[BetLeg],
    book: BookTax,
    *,
    now: datetime,
    staged: Sequence[StagedLeg] = (),
    tax_mode: str = "betclic_2_0",
) -> Assembly:
    """Pair strong legs into AKO 2. A taxed single needs a much larger edge.

    A leg below the untaxed edge is not glued onto a pair. A modest single
    is held for up to three minutes when the solo would be taxed, then dropped.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    pool = _pool(bets, staged, now)
    ready = [
        leg for leg in pool if leg.odd >= AKO_MIN_ODD and leg.raw_edge() >= MIN_LEG_EDGE
    ]
    ready.sort(key=lambda leg: (-leg.raw_edge(), leg.fixture_id))
    pair_keep = PAYOUT_KEEP if tax_mode == "pl_12" else KEEP_FULL
    slips: list[AssembledSlip] = []
    while len(ready) >= 2:
        first, second = ready[0], ready[1]
        slips.append(AssembledSlip((first.fixture_id, second.fixture_id), pair_keep))
        ready = ready[2:]
    used = {fixture_id for slip in slips for fixture_id in slip.fixture_ids}
    singles = [leg for leg in pool if leg.fixture_id not in used]
    held: list[StagedLeg] = []
    started = {leg.fixture_id: leg.staged_at for leg in staged}
    for leg in singles:
        if leg.raw_edge() < MIN_LEG_EDGE:
            continue
        keep = PAYOUT_KEEP if tax_mode == "pl_12" else book.solo_keep()
        net = leg.probability * leg.odd * keep - 1
        if net >= MIN_SOLO_EDGE:
            slips.append(AssembledSlip((leg.fixture_id,), keep))
            continue
        if keep == KEEP_FULL or tax_mode == "pl_12":
            continue
        began = started.get(leg.fixture_id, now)
        if now - began > STAGE_FOR:
            continue
        held.append(
            StagedLeg(
                fixture_id=leg.fixture_id,
                odd=leg.odd,
                probability=leg.probability,
                goals_home=leg.goals_home,
                goals_away=leg.goals_away,
                period=leg.period,
                staged_at=began,
                n=leg.n,
            )
        )
    return Assembly(tuple(slips), tuple(held))


def _pool(
    bets: Sequence[BetLeg], staged: Sequence[StagedLeg], now: datetime
) -> list[BetLeg]:
    current = {leg.fixture_id: leg for leg in bets}
    pool = list(bets)
    for leg in staged:
        if leg.fixture_id in current:
            continue
        if leg.staged_at.tzinfo is None or now - leg.staged_at > STAGE_FOR:
            continue
        pool.append(leg.as_bet())
    return pool
