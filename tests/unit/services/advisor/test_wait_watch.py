"""Wait re-entry: timer, price jump, red card, attacking substitute."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from predictor.services.advisor.domain import (
    WaitMark,
    wait_mark_from_detail,
    wait_reopen,
)
from predictor.services.advisor.tick import CandidateWindow

_AT = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)


def _mark(**overrides: object) -> WaitMark:
    values: dict[str, object] = {
        "evaluated_at": _AT,
        "odd": Decimal("1.400"),
        "reds": 0,
        "attack_subs": frozenset(),
    }
    values.update(overrides)
    return WaitMark(**values)  # type: ignore[arg-type]


def test_wait_reopen_after_the_timer_price_jump_red_or_sub() -> None:
    mark = _mark()
    quiet = wait_reopen(
        mark,
        now=_AT + timedelta(minutes=5),
        wait_minutes=6,
        odd=Decimal("1.500"),
        reds=0,
        attack_subs=frozenset(),
    )
    assert quiet is False
    assert (
        wait_reopen(
            mark,
            now=_AT + timedelta(minutes=6),
            wait_minutes=6,
            odd=Decimal("1.400"),
            reds=0,
            attack_subs=frozenset(),
        )
        is True
    )
    assert (
        wait_reopen(
            mark,
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.550"),
            reds=0,
            attack_subs=frozenset(),
        )
        is True
    )
    assert (
        wait_reopen(
            mark,
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.549"),
            reds=0,
            attack_subs=frozenset(),
        )
        is False
    )
    assert (
        wait_reopen(
            mark,
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.200"),
            reds=1,
            attack_subs=frozenset(),
        )
        is True
    )
    sub = frozenset({"70'|Home|wchodzi napastnik"})
    assert (
        wait_reopen(
            mark,
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.400"),
            reds=0,
            attack_subs=sub,
        )
        is True
    )
    assert (
        wait_reopen(
            _mark(attack_subs=sub),
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.400"),
            reds=0,
            attack_subs=sub,
        )
        is False
    )


def test_wait_mark_reads_reds_and_attacking_subs_from_detail() -> None:
    mark = wait_mark_from_detail(
        evaluated_at=_AT,
        odd=Decimal("1.420"),
        detail={
            "match": {"home_reds": 1, "away_reds": 0},
            "attack_subs": [
                {"clock": "62'", "team": "Home", "summary": "wchodzi napastnik"}
            ],
        },
    )
    assert mark.reds == 1
    assert mark.attack_subs == frozenset({"62'|Home|wchodzi napastnik"})
    assert mark.odd == Decimal("1.420")
    empty = wait_mark_from_detail(evaluated_at=_AT, odd=None, detail=None)
    assert empty.reds == 0
    assert empty.attack_subs == frozenset()
    assert empty.odd is None


def test_same_display_text_with_a_new_sub_id_reopens() -> None:
    aged = "50|0|1|10|21|0"
    arrived = "70|0|1|11|22|1"
    assert (
        wait_reopen(
            _mark(attack_subs=frozenset({aged})),
            now=_AT + timedelta(minutes=1),
            wait_minutes=6,
            odd=Decimal("1.400"),
            reds=0,
            attack_subs=frozenset({arrived}),
        )
        is True
    )
    mark = wait_mark_from_detail(
        evaluated_at=_AT,
        odd=Decimal("1.400"),
        detail={
            "attack_subs": [
                {"clock": "70'", "team": "Home", "summary": "wchodzi napastnik"},
                {"clock": "70'", "team": "Home", "summary": "wchodzi napastnik"},
            ],
            "attack_sub_ids": [aged, arrived],
        },
    )
    assert mark.attack_subs == frozenset({aged, arrived})


def test_fired_window_reopens_only_when_asked() -> None:
    window = CandidateWindow()
    signature = ((7, "regulation", 0, 2, 3),)
    wait = timedelta(seconds=20)
    assert window.ready(signature, _AT, wait) is False
    assert window.ready(signature, _AT + wait, wait) is True
    window.mark_fired()
    later = _AT + timedelta(minutes=6)
    assert window.ready(signature, later, wait) is False
    assert window.ready(signature, later, wait, reopen=True) is True
    soon = later + timedelta(seconds=19)
    assert window.ready(signature, soon, wait, reopen=True) is False
    assert window.ready(signature, later + wait, wait, reopen=True) is True
    assert window.ready((), later, wait, reopen=True) is False
