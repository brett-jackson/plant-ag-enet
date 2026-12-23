"""Resilient multi-source Producer–Consumer harvest orchestrator for plant-ag-enet.

Architecture (SQLite WAL as durable queue — zero external broker):
  - **Producer (main thread):** Streams new plant observations from iNaturalist
    (default `per_page=200`), SEINet, BLM AIM, or USA-NPN across only *uncovered*
    date-range gaps (via `harvest_coverage` interval subtraction), never waiting
    on soils, GPU ML, or GRIB2 rainfall decoding.
  - **Consumer 1 (ML Worker):** Classifies habitat/observer notes (`BGE+TF-IDF`
    ML or regex) and iNat photos (`ConvNeXt+DINOv2`) in batches on MPS/CPU.
  - **Consumer 2 (Batched gNATSGO Worker):** Resolves 25 coordinates per NRCS
    SDA spatial SQL POST (~15× faster than per-point queries), running
    continuously in parallel with ingest and rainfall.
  - **Consumer 3 (Async Year-Batched Rainfall + Stats Worker):** Runs in its own
    background thread, decoding cached MRMS/Stage IV + GridMET rasters one
    calendar year at a time for thousands of observations per pass without ever
    stalling observation acquisition.

Handles SIGINT/SIGTERM gracefully, stops on `--hours` / `--max-cycles` /
`cursor_exhausted`, flushes pending enrichments & stats, and cleans up PID files.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from plant_ag_enet.config import INAT_PLANTAE_TAXON_ID, INAT_US_PLACE_ID
from plant_ag_enet.db.schema import Database
from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
from plant_ag_enet.enrich.radar_weather import RadarGridmetEnricher
from plant_ag_enet.ingest.blm_aim import BlmAimIngestor
from plant_ag_enet.ingest.coverage import (
    make_scope_key,
    record_covered_range,
    subtract_covered_ranges,
)
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.seinet import SEINetIngestor
from plant_ag_enet.ingest.usa_npn import UsaNpnIngestor
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import classify_photos_batch, get_photo_classifier

SUPPORTED_HARVEST_SOURCES: tuple[str, ...] = ("inaturalist", "seinet", "blm_aim", "usa_npn")

_CONNECTIVITY_PROBES: tuple[tuple[str, int], ...] = (
    ("1.1.1.1", 443),
    ("8.8.8.8", 443),
    ("api.inaturalist.org", 443),
)


def check_internet_reachable(timeout_s: float = 3.0) -> bool:
    """Fast, zero-API-budget TCP reachability check to distinguish local outages from single-API errors."""
    for host, port in _CONNECTIVITY_PROBES:
        try:
            with socket.create_connection((host, port), timeout=timeout_s):
                return True
        except OSError:
            continue
    return False


def pause_file_for_pid_file(pid_file: Path | None) -> Path | None:
    """Return the cooperative `.pause` sentinel path corresponding to a harvester `pid_file`."""
    return pid_file.with_suffix(".pause") if pid_file is not None else None


@contextmanager
def _try_file_lock(lock_path: Path) -> Iterator[bool]:
    """Acquire a non-blocking cross-process exclusive file lock; yields True if acquired."""
    if fcntl is None:  # pragma: no cover
        yield True
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


@dataclass(slots=True)
class OvernightSummary:
    cycles_completed: int
    total_obs_ingested: int
    total_notes_classified: int
    total_photos_classified: int
    total_gnatsgo_enriched: int
    total_rainfall_enriched: int
    elapsed_seconds: float
    stop_reason: str


def _configure_logger(log_file: Path | None) -> logging.Logger:
    logger = logging.getLogger("plant_ag_enet.overnight")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def _count_db_species_and_obs(db: Database) -> tuple[int, int]:
    with db.read_session() as conn:
        sp = int(
            conn.execute(
                "SELECT COUNT(DISTINCT species_symbol) FROM observations WHERE species_symbol IS NOT NULL"
            ).fetchone()[0]
        )
        ob = int(conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        return (sp, ob)


def _count_pending_backlogs(db: Database) -> dict[str, int]:
    """O(pending) SQLite counts of pending work per consumer queue via partial indexes."""
    with db.read_session() as conn:
        pending_gnatsgo = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM observations o
                WHERE o.pending_mask IS NOT NULL AND (o.pending_mask & 1) != 0
                  AND o.latitude IS NOT NULL AND o.longitude IS NOT NULL AND o.obscured = 0
                  AND NOT EXISTS (SELECT 1 FROM observation_gnatsgo g WHERE g.inat_id = o.inat_id)
                """
            ).fetchone()[0]
        )
        pending_rain = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM observations o
                WHERE o.pending_mask IS NOT NULL AND (o.pending_mask & 2) != 0
                  AND o.latitude IS NOT NULL AND o.longitude IS NOT NULL AND o.observed_on IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM observation_rainfall r WHERE r.inat_id = o.inat_id)
                """
            ).fetchone()[0]
        )
        pending_photos = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM observations o
                INNER JOIN observation_photos p ON p.inat_id = o.inat_id AND p.photo_index = 0
                WHERE o.pending_mask IS NOT NULL AND (o.pending_mask & 8) != 0
                  AND NOT EXISTS (
                      SELECT 1 FROM observation_substrates s
                      WHERE s.inat_id = p.inat_id AND s.source = 'photo_vision' AND s.photo_id = p.photo_id
                  )
                """
            ).fetchone()[0]
        )
        return {
            "gnatsgo": pending_gnatsgo,
            "rain": pending_rain,
            "photos": pending_photos,
        }


def run_overnight_batches(
    db: Database,
    *,
    source: str = "inaturalist",
    hours: float = 9.0,
    max_cycles: int | None = None,
    batch_size: int = 200,
    enrich_limit: int = 200,
    cycle_sleep_s: float = 2.0,
    place_id: int = INAT_US_PLACE_ID,
    state: str | None = None,
    taxon_id: int = INAT_PLANTAE_TAXON_ID,
    species_name: str | None = None,
    user_login: str | None = None,
    phenology_only: bool = False,
    order: str = "desc",
    d1: str | None = None,
    d2: str | None = None,
    cursor_key: str | None = None,
    seinet_collid: int = 102,
    npn_species_ids: list[int] | None = None,
    photo_provider: str = "skip",
    gnatsgo_interval_s: float = 0.45,
    rainfall_every_n_cycles: int = 10,
    stats_every_n_cycles: int = 2,
    log_file: Path | None = None,
    pid_file: Path | None = None,
    skip_covered_ranges: bool = True,
) -> OvernightSummary:
    """Run standardized Producer–Consumer multi-source harvest + async environmental enrichment."""
    src = source.strip().lower()
    if src not in SUPPORTED_HARVEST_SOURCES:
        raise ValueError(f"Unsupported harvest source: {source!r}")

    db.init_db()
    logger = _configure_logger(log_file)

    default_d1_map = {
        "inaturalist": d1 or "",
        "seinet": d1 or "2002-01-01",
        "blm_aim": d1 or "2011-01-01",
        "usa_npn": d1 or "2025-05-01",
    }
    effective_d1 = default_d1_map[src]
    effective_d2 = d2 or (date.today() - timedelta(days=2)).isoformat()
    rain_every = max(1, rainfall_every_n_cycles)
    rain_trigger_obs = max(enrich_limit * rain_every, 1000)
    rain_batch_limit = max(rain_trigger_obs * 2, 5000)

    scope_key = make_scope_key(
        src,
        state=state,
        phenology_only=phenology_only,
        user_login=user_login,
        seinet_collid=seinet_collid,
        npn_species_ids=npn_species_ids,
        species_name=species_name,
    )

    # Plan uncovered date gaps so we never waste API calls re-harvesting exhausted ranges
    if skip_covered_ranges and effective_d1 and effective_d2:
        date_gaps = subtract_covered_ranges(
            db,
            data_source=src,
            scope_key=scope_key,
            d1=effective_d1,
            d2=effective_d2,
        )
    else:
        date_gaps = [(effective_d1, effective_d2)]

    stop_event = threading.Event()
    producer_done = threading.Event()
    work_available = threading.Event()
    network_down_event = threading.Event()
    counters_lock = threading.Lock()
    stop_reason = "completed"
    pause_file = pause_file_for_pid_file(pid_file)
    if pause_file is not None and pause_file.exists():
        try:
            pause_file.unlink()
        except OSError:
            pass

    def _is_paused() -> bool:
        return pause_file is not None and pause_file.exists()

    def _wait_if_paused(who: str) -> None:
        if not _is_paused() or stop_event.is_set():
            return
        if who == "producer":
            logger.info("Graceful pause active — holding position at current cursor until resumed...")
        while _is_paused() and not stop_event.is_set():
            stop_event.wait(timeout=1.0)
        if not stop_event.is_set() and who == "producer":
            logger.info("Resumed from graceful pause.")
            work_available.set()

    def _wait_for_internet_recovery() -> None:
        network_down_event.set()
        backoff_s = 15.0
        logger.warning(
            "[Network] Internet connectivity lost; pausing in-place and probing every %.0f–120s until restored...",
            backoff_s,
        )
        while not stop_event.is_set():
            if hours > 0 and time.monotonic() >= deadline:
                break
            _wait_if_paused("network")
            if stop_event.is_set():
                break
            stop_event.wait(timeout=backoff_s)
            if stop_event.is_set():
                break
            if check_internet_reachable():
                network_down_event.clear()
                logger.info("[Network] Internet connectivity restored; resuming interrupted batch.")
                work_available.set()
                return
            backoff_s = min(120.0, backoff_s * 2.0)

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_reason
        sig_name = signal.Signals(signum).name
        logger.info("Received %s; shutting down producer & consumer workers cleanly...", sig_name)
        stop_reason = f"signal:{sig_name}"
        stop_event.set()
        work_available.set()

    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    if pid_file is not None:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    start_ts = time.monotonic()
    deadline = start_ts + max(0.0, hours * 3600.0)

    inat_ingestor = INatIngestor(db, stop_event=stop_event) if src == "inaturalist" else None
    seinet_ingestor = SEINetIngestor(db) if src == "seinet" else None
    aim_ingestor = BlmAimIngestor(db) if src == "blm_aim" else None
    npn_ingestor = UsaNpnIngestor(db) if src == "usa_npn" else None

    photo_clf = (
        None
        if (src != "inaturalist" or photo_provider == "skip")
        else get_photo_classifier(photo_provider)
    )

    baseline_species, _baseline_obs = _count_db_species_and_obs(db)

    totals = {
        "cycles": 0,
        "obs": 0,
        "notes": 0,
        "photos": 0,
        "gnatsgo": 0,
        "rain": 0,
    }

    logger.info(
        "Starting overnight batch runner (mode=producer-consumer, source=%s, pid=%d, hours=%.2f, "
        "batch_size=%d, enrich_limit=%d, rainfall_every=%d, rain_trigger=%d, order=%s, d1=%s, d2=%s, "
        "gaps=%d, state=%s, user=%s, collid=%d, phenology_only=%s, photo_provider=%s, baseline_species=%d, db=%s)",
        src,
        os.getpid(),
        hours,
        batch_size,
        enrich_limit,
        rain_every,
        rain_trigger_obs,
        order,
        effective_d1 or "*",
        effective_d2,
        len(date_gaps),
        state or "*",
        user_login or "*",
        seinet_collid,
        phenology_only,
        photo_provider if src == "inaturalist" else "n/a",
        baseline_species,
        db.path,
    )

    if not date_gaps:
        logger.info(
            "Requested range %s..%s for %s (%s) is already covered in DB; skipping redundant requests.",
            effective_d1,
            effective_d2,
            src,
            scope_key,
        )
        stop_reason = "cursor_exhausted"

    # ---------------- Consumer 1: ML Worker (Notes ML + Photo CNN) ----------------
    def _ml_consumer() -> None:
        ml_batch = max(200, enrich_limit)
        photo_fail_streak = 0
        while not stop_event.is_set():
            if _is_paused() or network_down_event.is_set():
                stop_event.wait(timeout=1.5)
                continue
            was_producer_done = producer_done.is_set()
            did_work = False
            try:
                n_proc, n_cls = classify_notes_batch(db, limit=ml_batch * 2)
                if n_cls > 0:
                    did_work = True
                    with counters_lock:
                        totals["notes"] += n_cls
                    logger.info("[Consumer:ML] Notes substrate: %d/%d classified", n_cls, n_proc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Consumer:ML] Notes error: %s", exc)

            if stop_event.is_set():
                break

            if photo_clf is not None and not (_is_paused() or network_down_event.is_set()):
                try:
                    p_att, p_ok = classify_photos_batch(db, photo_clf, limit=ml_batch)
                    if p_att > 0:
                        if p_ok > 0:
                            photo_fail_streak = 0
                            did_work = True
                            with counters_lock:
                                totals["photos"] += p_ok
                        else:
                            photo_fail_streak += 1
                        logger.info(
                            "[Consumer:ML] Photo substrate (%s): %d/%d classified",
                            photo_clf.model_name,
                            p_ok,
                            p_att,
                        )
                        if p_ok == 0:
                            stop_event.wait(timeout=min(60.0, 10.0 * photo_fail_streak))
                except Exception as exc:  # noqa: BLE001
                    photo_fail_streak += 1
                    logger.warning("[Consumer:ML] Photo error: %s", exc)
                    stop_event.wait(timeout=min(60.0, 10.0 * photo_fail_streak))

            if was_producer_done or (not did_work and producer_done.is_set()):
                break
            if not did_work:
                work_available.wait(timeout=3.0)

    # ---------------- Consumer 2: Batched NRCS gNATSGO Soil Worker ----------------
    def _gnatsgo_consumer() -> None:
        enricher = GnatsgoEnricher(db, min_interval_s=gnatsgo_interval_s)
        soil_batch = max(200, enrich_limit)
        err_streak = 0
        while not stop_event.is_set():
            if _is_paused() or network_down_event.is_set():
                stop_event.wait(timeout=1.5)
                continue
            was_producer_done = producer_done.is_set()
            did_work = False
            try:
                g_res = enricher.enrich_batch(limit=soil_batch, spatial_batch_size=25)
                if g_res.processed > 0:
                    if g_res.enriched > 0 or g_res.no_coverage > 0 or g_res.errors == 0:
                        err_streak = 0
                        did_work = True
                    else:
                        err_streak += 1
                    with counters_lock:
                        totals["gnatsgo"] += g_res.enriched
                    logger.info(
                        "[Consumer:gNATSGO] +%d enriched (%d cache, %d cog, %d sda_fallback, %d no_cov, %d errors)",
                        g_res.enriched,
                        g_res.cache_hits,
                        g_res.cog_hits,
                        g_res.cog_fallbacks,
                        g_res.no_coverage,
                        g_res.errors,
                    )
                    if g_res.errors > 0 and g_res.enriched == 0 and g_res.no_coverage == 0:
                        stop_event.wait(timeout=min(60.0, 10.0 * err_streak))
            except Exception as exc:  # noqa: BLE001
                err_streak += 1
                logger.warning("[Consumer:gNATSGO] Error: %s", exc)
                stop_event.wait(timeout=min(60.0, 10.0 * err_streak))

            if was_producer_done or (not did_work and producer_done.is_set()):
                break
            if not did_work:
                work_available.wait(timeout=3.0)

    # ---------------- Consumer 3: Async Year-Batched Rainfall + Stats Worker ----------------
    rain_lock_path = db.path.parent / "rainfall.lock"
    stats_lock_path = db.path.parent / "stats.lock"

    def _rainfall_and_stats_consumer() -> None:
        radar = RadarGridmetEnricher(db)
        last_rain_ts = time.monotonic()
        last_stats_ts = time.monotonic()
        stats_interval_s = max(25.0, float(stats_every_n_cycles) * 20.0)

        def _run_rain_pass(tag: str) -> int:
            with _try_file_lock(rain_lock_path) as got_lock:
                if not got_lock:
                    return 0
                try:
                    r_res = radar.enrich_batch(limit=rain_batch_limit, group_by_year=True)
                    added = r_res.conus_enriched + r_res.non_conus_enriched
                    if added > 0 or r_res.errors > 0:
                        with counters_lock:
                            totals["rain"] += added
                        logger.info(
                            "[%s] Radar+GridMET batch: +%d CONUS, +%d AK/HI/PR (radar dl=%d cached=%d, gridmet dl=%d, err=%d)",
                            tag,
                            r_res.conus_enriched,
                            r_res.non_conus_enriched,
                            r_res.radar_days_downloaded,
                            r_res.radar_days_cached,
                            r_res.gridmet_files_downloaded,
                            r_res.errors,
                        )
                    return added
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s] Radar+GridMET error: %s", tag, exc)
                    return 0

        while not stop_event.is_set():
            now_m = time.monotonic()
            pending = _count_pending_backlogs(db)
            pending_r = pending["rain"]

            # Check producer completion FIRST so a finished source does at most ONE final flush
            # and exits promptly even if other concurrent harvesters are still feeding the DB.
            if producer_done.is_set():
                if pending_r > 0 and not stop_event.is_set():
                    _run_rain_pass("Shutdown flush")
                break

            if pending_r >= rain_trigger_obs or (pending_r > 0 and (now_m - last_rain_ts) >= 180.0):
                _run_rain_pass("Consumer:Rainfall")
                last_rain_ts = time.monotonic()
                continue

            if (now_m - last_stats_ts) >= stats_interval_s:
                with _try_file_lock(stats_lock_path) as got_stats_lock:
                    if got_stats_lock:
                        try:
                            s_res = compute_all_stats(db)
                            logger.info(
                                "[Consumer:Stats] Stats refreshed: %d species substrate rows, %d rainfall×phenology rows",
                                s_res.species_substrate_rows,
                                s_res.species_rainfall_phenology_rows,
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("[Consumer:Stats] Error: %s", exc)
                last_stats_ts = time.monotonic()

            work_available.wait(timeout=5.0)

    workers: list[threading.Thread] = []
    if date_gaps:
        workers = [
            threading.Thread(target=_ml_consumer, name="ml-consumer", daemon=True),
            threading.Thread(target=_gnatsgo_consumer, name="gnatsgo-consumer", daemon=True),
            threading.Thread(target=_rainfall_and_stats_consumer, name="rain-stats-consumer", daemon=True),
        ]
        for w in workers:
            w.start()

    try:
        for gap_idx, (gap_d1, gap_d2) in enumerate(date_gaps):
            if stop_event.is_set():
                break
            if len(date_gaps) > 1:
                logger.info("Processing uncovered date gap %d/%d: %s..%s", gap_idx + 1, len(date_gaps), gap_d1, gap_d2)

            npn_cur_start: date | None = None
            npn_end: date | None = None
            if src == "usa_npn":
                npn_cur_start = date.fromisoformat(gap_d1)
                npn_end = date.fromisoformat(gap_d2)

            gap_obs_total = 0

            while not stop_event.is_set():
                _wait_if_paused("producer")
                if stop_event.is_set():
                    break
                if max_cycles is not None and totals["cycles"] >= max_cycles:
                    stop_reason = "max_cycles"
                    stop_event.set()
                    break
                if hours > 0 and time.monotonic() >= deadline:
                    stop_reason = "time_limit"
                    break

                # Gentle backpressure if consumers have >10k pending soil or photo rows
                backlog = _count_pending_backlogs(db)
                if backlog["gnatsgo"] > 10_000 or (photo_clf is not None and backlog["photos"] > 10_000):
                    work_available.set()
                    time.sleep(3.0)
                    continue

                with counters_lock:
                    totals["cycles"] += 1
                    cycle_num = totals["cycles"]

                logger.info("--- Cycle %d starting ---", cycle_num)

                ing_obs = 0
                ing_exhausted = False
                try:
                    if src == "inaturalist" and inat_ingestor is not None:
                        ing = inat_ingestor.ingest_batches(
                            batch_size=batch_size,
                            max_batches=1,
                            place_id=place_id,
                            state=state,
                            taxon_id=taxon_id,
                            species_name=species_name,
                            user_login=user_login,
                            d1=gap_d1 or None,
                            d2=gap_d2,
                            phenology_only=phenology_only,
                            order=order,
                            cursor_key=cursor_key if len(date_gaps) == 1 else None,
                        )
                        ing_obs = ing.observations_stored
                        ing_exhausted = ing.exhausted
                        logger.info(
                            "[Cycle %d] iNat: +%d obs (+%d photos, +%d phenology, last_id=%d, exhausted=%s)",
                            cycle_num,
                            ing.observations_stored,
                            ing.photos_stored,
                            ing.phenology_stored,
                            ing.last_inat_id,
                            ing.exhausted,
                        )
                    elif src == "seinet" and seinet_ingestor is not None:
                        ing_s = seinet_ingestor.ingest_collection(
                            collid=seinet_collid,
                            d1=gap_d1,
                            d2=gap_d2,
                            state=state,
                            page_size=min(300, max(1, batch_size)),
                            max_records=max(1, batch_size),
                        )
                        ing_obs = ing_s.observations_stored
                        ing_exhausted = ing_s.exhausted
                        logger.info(
                            "[Cycle %d] SEINet (collid=%d): +%d obs (%d USDA matched, +%d phenology, +%d habitat subs, offset=%d, exhausted=%s)",
                            cycle_num,
                            seinet_collid,
                            ing_s.observations_stored,
                            ing_s.species_matched,
                            ing_s.phenology_stored,
                            ing_s.substrates_stored,
                            ing_s.next_offset,
                            ing_s.exhausted,
                        )
                    elif src == "blm_aim" and aim_ingestor is not None:
                        ing_a = aim_ingestor.ingest_plots(
                            state=state,
                            d1=gap_d1,
                            d2=gap_d2,
                            page_size=min(50, max(1, batch_size)),
                            max_plots=max(1, batch_size),
                        )
                        ing_obs = ing_a.observations_stored
                        ing_exhausted = ing_a.exhausted
                        logger.info(
                            "[Cycle %d] BLM AIM: %d plots -> +%d obs (%d USDA matched, +%d field_measured subs, offset=%d, exhausted=%s)",
                            cycle_num,
                            ing_a.records_fetched,
                            ing_a.observations_stored,
                            ing_a.species_matched,
                            ing_a.substrates_stored,
                            ing_a.next_offset,
                            ing_a.exhausted,
                        )
                    elif src == "usa_npn" and npn_ingestor is not None and npn_cur_start is not None and npn_end is not None:
                        if npn_cur_start > npn_end:
                            ing_exhausted = True
                        else:
                            win_start = npn_cur_start
                            win_end = min(npn_end, win_start + timedelta(days=6))
                            ing_n = npn_ingestor.ingest_range(
                                d1=win_start.isoformat(),
                                d2=win_end.isoformat(),
                                state=state,
                                species_ids=npn_species_ids,
                                max_observations=max(1, batch_size),
                            )
                            ing_obs = ing_n.observations_stored
                            record_covered_range(
                                db,
                                data_source=src,
                                scope_key=scope_key,
                                d1=win_start.isoformat(),
                                d2=win_end.isoformat(),
                                obs_count=ing_obs,
                                status="exhausted",
                            )
                            npn_cur_start = win_end + timedelta(days=1)
                            ing_exhausted = npn_cur_start > npn_end
                            logger.info(
                                "[Cycle %d] USA-NPN (%s..%s): +%d obs (%d USDA matched, +%d phenology, exhausted=%s)",
                                cycle_num,
                                win_start.isoformat(),
                                win_end.isoformat(),
                                ing_n.observations_stored,
                                ing_n.species_matched,
                                ing_n.phenology_stored,
                                ing_exhausted,
                            )
                except InterruptedError:
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Cycle %d] %s ingest error: %s", cycle_num, src, exc)
                    if not check_internet_reachable():
                        with counters_lock:
                            totals["cycles"] = max(0, totals["cycles"] - 1)
                        _wait_for_internet_recovery()
                        continue

                with counters_lock:
                    totals["obs"] += ing_obs
                    tot_obs_now = totals["obs"]
                gap_obs_total += ing_obs

                # Wake all async consumers immediately
                work_available.set()

                # Standardized per-cycle progress telemetry for Web Explorer live charts
                try:
                    cur_species, cur_obs = _count_db_species_and_obs(db)
                    new_species_added = max(0, cur_species - baseline_species)
                    logger.info(
                        "[Cycle %d] Progress: total_obs_added=+%d, new_species_added=+%d, db_species=%d, db_obs=%d",
                        cycle_num,
                        tot_obs_now,
                        new_species_added,
                        cur_species,
                        cur_obs,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Cycle %d] Progress metric error: %s", cycle_num, exc)

                if ing_exhausted:
                    if gap_d1 and gap_d2 and src != "usa_npn":
                        record_covered_range(
                            db,
                            data_source=src,
                            scope_key=scope_key,
                            d1=gap_d1,
                            d2=gap_d2,
                            obs_count=gap_obs_total,
                            status="exhausted",
                        )
                    logger.info("Gap %s..%s exhausted for source '%s'.", gap_d1 or "*", gap_d2, src)
                    break

                if max_cycles is not None and cycle_num >= max_cycles:
                    stop_reason = "max_cycles"
                    break
                if hours > 0 and time.monotonic() >= deadline:
                    stop_reason = "time_limit"
                    break

                # Short polite pause between producer batches (consumers keep running!)
                if cycle_sleep_s > 0:
                    stop_event.wait(timeout=max(0.0, cycle_sleep_s))

            if hours > 0 and time.monotonic() >= deadline:
                stop_reason = "time_limit"
                break
            if max_cycles is not None and totals["cycles"] >= max_cycles:
                stop_reason = "max_cycles"
                break
        else:
            if date_gaps and not stop_event.is_set() and stop_reason == "completed":
                stop_reason = "cursor_exhausted"

        # Signal consumers that producer finished; let them finish draining cleanly
        producer_done.set()
        work_available.set()
        for w in workers:
            w.join(timeout=600.0 if not stop_event.is_set() else 30.0)

        # Final stats refresh on shutdown so DB & Explorer are 100% consistent
        if totals["cycles"] > 0:
            try:
                s_res = compute_all_stats(db)
                logger.info(
                    "[Shutdown flush] Stats refreshed: %d species substrate rows, %d rainfall×phenology rows",
                    s_res.species_substrate_rows,
                    s_res.species_rainfall_phenology_rows,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Final stats compute error: %s", exc)
    finally:
        stop_event.set()
        producer_done.set()
        work_available.set()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if pid_file is not None and pid_file.exists():
            try:
                pid_file.unlink()
            except OSError:
                pass
        if pause_file is not None and pause_file.exists():
            try:
                pause_file.unlink()
            except OSError:
                pass

    elapsed = time.monotonic() - start_ts
    logger.info(
        "Overnight runner stopped (%s): %d cycles in %.1f min | "
        "+%d obs, +%d notes, +%d photos, +%d gNATSGO, +%d rainfall",
        stop_reason,
        totals["cycles"],
        elapsed / 60.0,
        totals["obs"],
        totals["notes"],
        totals["photos"],
        totals["gnatsgo"],
        totals["rain"],
    )
    return OvernightSummary(
        cycles_completed=totals["cycles"],
        total_obs_ingested=totals["obs"],
        total_notes_classified=totals["notes"],
        total_photos_classified=totals["photos"],
        total_gnatsgo_enriched=totals["gnatsgo"],
        total_rainfall_enriched=totals["rain"],
        elapsed_seconds=round(elapsed, 2),
        stop_reason=stop_reason,
    )
