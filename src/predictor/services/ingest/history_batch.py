"""How many history calls may leave at once, and how their failures surface."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable

from predictor.client.errors import AuthBlockedError, SpendWindowClosed
from predictor.constants import lane_split


def history_batch_size(client: object, *, cap: int | None = None) -> int:
    """In-flight history calls: lane width, an optional cap, then ``history_room``."""
    raw = getattr(client, "history_concurrency", None)
    size = (
        raw if isinstance(raw, int) and raw > 0 else lane_split(0).history_concurrency
    )
    if cap is not None:
        size = min(size, cap)
    room = getattr(client, "history_room", None)
    if callable(room):
        available = room()
        if isinstance(available, int):
            size = min(size, available)
    return max(0, size)


async def gather_history(
    coros: Iterable[Awaitable[object]],
) -> list[object | BaseException]:
    """Run history calls together. Auth and a closed window stop the batch."""
    results: list[object | BaseException] = list(
        await asyncio.gather(*coros, return_exceptions=True)
    )
    for item in results:
        if isinstance(item, AuthBlockedError):
            raise item
    for item in results:
        if isinstance(item, SpendWindowClosed):
            raise item
    for item in results:
        if isinstance(item, asyncio.CancelledError):
            raise item
    return results
