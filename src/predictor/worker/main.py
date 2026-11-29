"""Worker process: lock, cursors, catalog, live, fixtures, enrichment, global."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncEngine

from predictor.client.errors import AuthBlockedError
from predictor.client.football import FootballClient
from predictor.logutil import configure_logging, log_json, log_startup
from predictor.postgres import make_async_engine, make_session_factory
from predictor.schemas.settings import Settings, SettingsError, load_settings
from predictor.services.ingest import (
    CatalogIngest,
    EnrichmentIngest,
    FixtureIngest,
    GlobalIngest,
    LiveContextIngest,
    LiveIngest,
    PrematchIngest,
)
from predictor.services.ingest.fixtures import forecast_day_load
from predictor.services.ingest.odds_refresh_drain import (
    OddsRefreshWake,
    drain_odds_refresh,
)
from predictor.services.lock import LockBusyError, WriterLock, lock_busy_message
from predictor.services.operator_bets import settle_open_from_engine
from predictor.services.queue import (
    close_unclaimable_tasks,
    complete_stored_player_profiles,
    complete_stored_venues,
    ensure_cursors,
    ensure_dictionary_tasks,
    record_run_end,
    record_run_start,
    requeue_orphans,
)
from predictor.services.quota import LiveSpendGate
from predictor.services.scheduler import Scheduler
from predictor.telemetry import configure_telemetry, instrument_engine

LockedLoop = Callable[[Settings, WriterLock, asyncio.Event], Awaitable[None]]


def configure_event_loop() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _install_stop_signals(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            break


async def run_locked_loop(
    settings: Settings,
    lock: WriterLock,
    stop: asyncio.Event,
    *,
    client: FootballClient | None = None,
    engine: AsyncEngine | None = None,
) -> None:
    owns_engine = engine is None
    owns_client = client is None
    engine = engine or make_async_engine(settings)
    instrument_engine(engine)
    session_factory = make_session_factory(engine)
    client = client or FootballClient(settings, locked=True)
    run_id: int | None = None
    wake = OddsRefreshWake(settings)
    try:
        await wake.start()
        async with session_factory() as session, session.begin():
            run_id = await record_run_start(session, settings, lock)
            await requeue_orphans(session)
            closed = await close_unclaimable_tasks(session)
            if closed:
                log_json(
                    logging.INFO,
                    service="worker",
                    event="unclaimable_tasks_closed",
                    count=closed,
                )
            await ensure_cursors(session)
            await ensure_dictionary_tasks(session)
            await complete_stored_player_profiles(session)
            await complete_stored_venues(session)
        catalog = CatalogIngest(
            client,
            session_factory,
            buffer_percent=settings.quota_safety_buffer_percent,
        )
        fixtures = FixtureIngest(client, session_factory)
        live = LiveIngest(
            client,
            session_factory,
            target_seconds=settings.live_poll_target_seconds,
        )
        enrichment = EnrichmentIngest(client, session_factory)
        prematch = PrematchIngest(client, session_factory)
        global_ingest = GlobalIngest(client, session_factory)
        live_context = LiveContextIngest(
            session_factory,
            enrichment=enrichment,
            prematch=prematch,
            global_ingest=global_ingest,
            fixtures=fixtures,
            target_seconds=settings.live_poll_target_seconds,
        )

        gate = LiveSpendGate()

        async def priority_three() -> None:
            tick = await live_context.refresh(
                live.last_live_fixture_ids,
                finishing_ids=live.finishing_fixture_ids,
                detail_refresh_seconds=gate.detail_refresh_seconds,
                relaxed_refresh_seconds=gate.relaxed_refresh_seconds,
                oneshot_calls=gate.oneshot_calls,
                max_context_calls=gate.max_context_calls,
            )
            live.finishing_fixture_ids = tick.finishing_ids
            gate.spent_calls = tick.calls

        async def priority_four() -> None:
            await live.refresh_next_goal_snapshots(
                min_gap_seconds=gate.odds_refresh_seconds
            )

        async def priority_nine() -> None:
            await prematch.refresh_pending()
            await global_ingest.refresh_pending()

        async def drain_pending() -> int:
            return await drain_odds_refresh(client, session_factory)

        scheduler = Scheduler(
            settings,
            client,
            session_factory,
            live_match_count=lambda: len(live.last_live_fixture_ids),
            finishing_match_count=lambda: len(live.finishing_fixture_ids),
            matches_left_today=lambda: forecast_day_load(
                session_factory, datetime.now(UTC)
            ),
            gate=gate,
            settle_open=lambda: settle_open_from_engine(engine),
            odds_refresh_wake=wake.event,
            drain_odds_refresh=drain_pending,
            handlers={
                1: catalog.refresh_priority_one,
                2: live.refresh_live_fixtures,
                3: priority_three,
                4: priority_four,
                5: enrichment.refresh_finalization,
                6: fixtures.refresh_forward,
                7: enrichment.refresh_pending,
                8: fixtures.refresh_backfill,
                9: priority_nine,
            },
        )
        await scheduler.run(stop)
    finally:
        await wake.close()
        if run_id is not None:
            async with session_factory() as session, session.begin():
                await record_run_end(session, run_id)
        if owns_client:
            await client.aclose()
        if owns_engine:
            await engine.dispose()


async def run_worker(
    settings: Settings | None = None,
    *,
    lock: WriterLock | None = None,
    stop: asyncio.Event | None = None,
    locked_loop: LockedLoop | None = None,
    client: FootballClient | None = None,
    engine: AsyncEngine | None = None,
) -> None:
    settings = settings or load_settings()
    configure_logging()
    configure_telemetry(settings, service="predictor-worker")
    log_startup(settings, service="worker")
    stop_event = stop if stop is not None else asyncio.Event()
    _install_stop_signals(stop_event)
    lock_obj = lock if lock is not None else WriterLock(settings)
    acquired = await lock_obj.try_acquire()
    if not acquired:
        info = await lock_obj.holder_info()
        await lock_obj.close()
        log_json(logging.WARNING, service="worker", event="lock_busy")
        raise LockBusyError(lock_busy_message(info))
    log_json(
        logging.INFO,
        service="worker",
        event="lock_acquired",
        backend_pid=lock_obj.backend_pid,
    )
    try:
        if locked_loop is not None:
            await locked_loop(settings, lock_obj, stop_event)
        else:
            await run_locked_loop(
                settings,
                lock_obj,
                stop_event,
                client=client,
                engine=engine,
            )
    except AuthBlockedError as exc:
        log_json(logging.ERROR, service="worker", event="auth_blocked")
        raise SystemExit(1) from exc
    finally:
        await lock_obj.release()
        await lock_obj.close()
        log_json(logging.INFO, service="worker", event="lock_released")


def main() -> None:
    configure_event_loop()
    try:
        asyncio.run(run_worker())
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except LockBusyError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
