"""Resilient overnight / long-running batch orchestrator for plant-ag-enet.

Runs continuous resumable cycles of:
    iNaturalist batch ingest -> observer notes substrate extraction ->
    optional photo vision classification -> NRCS gNATSGO enrichment ->
    Open-Meteo preceding rainfall enrichment -> species statistics refresh

Designed to survive transient network/API errors, respect upstream rate limits,
handle SIGINT/SIGTERM cleanly, and stop automatically after `--hours`.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from plant_ag_enet.config import INAT_PLANTAE_TAXON_ID, INAT_US_PLACE_ID
from plant_ag_enet.db.schema import Database
from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
from plant_ag_enet.enrich.rainfall import ARCHIVE_LAG_DAYS, RainfallEnricher
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import classify_photos_batch, get_photo_classifier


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


def run_overnight_batches(
    db: Database,
    *,
    hours: float = 9.0,
    max_cycles: int | None = None,
    batch_size: int = 50,
    enrich_limit: int = 50,
    cycle_sleep_s: float = 15.0,
    place_id: int = INAT_US_PLACE_ID,
    state: str | None = None,
    taxon_id: int = INAT_PLANTAE_TAXON_ID,
    species_name: str | None = None,
    phenology_only: bool = False,
    order: str = "desc",
    d1: str | None = None,
    d2: str | None = None,
    cursor_key: str | None = None,
    photo_provider: str = "skip",
    weather_backend: str = "radar",
    gnatsgo_interval_s: float = 0.65,
    rainfall_interval_s: float = 1.5,
    stats_every_n_cycles: int = 1,
    log_file: Path | None = None,
    pid_file: Path | None = None,
) -> OvernightSummary:
    """Run incremental pipeline cycles until `hours` elapsed, `max_cycles` reached, or signalled."""
    db.init_db()
    logger = _configure_logger(log_file)

    # Default d2 to ARCHIVE_LAG_DAYS+1 days ago so every observation has full Open-Meteo archive data
    effective_d2 = d2 or (date.today() - timedelta(days=ARCHIVE_LAG_DAYS + 1)).isoformat()

    stop_requested = False
    stop_reason = "completed"

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested, stop_reason
        sig_name = signal.Signals(signum).name
        logger.info("Received %s; finishing current step cleanly before exiting...", sig_name)
        stop_requested = True
        stop_reason = f"signal:{sig_name}"

    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    if pid_file is not None:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    start_ts = time.monotonic()
    deadline = start_ts + max(0.0, hours * 3600.0)

    ingestor = INatIngestor(db)
    gnatsgo_enricher = GnatsgoEnricher(db, min_interval_s=gnatsgo_interval_s)
    radar_enricher = None
    rainfall_enricher = None
    if weather_backend == "radar":
        from plant_ag_enet.enrich.radar_weather import RadarGridmetEnricher

        radar_enricher = RadarGridmetEnricher(db)
    else:
        rainfall_enricher = RainfallEnricher(db, min_interval_s=rainfall_interval_s)
    photo_clf = None if photo_provider == "skip" else get_photo_classifier(photo_provider)

    cycles = 0
    tot_obs = 0
    tot_notes = 0
    tot_photos = 0
    tot_gnatsgo = 0
    tot_rain = 0
    rainfall_cooldown_until = 0.0

    logger.info(
        "Starting overnight batch runner (pid=%d, hours=%.2f, batch_size=%d, enrich_limit=%d, "
        "order=%s, d2=%s, phenology_only=%s, photo_provider=%s, db=%s)",
        os.getpid(),
        hours,
        batch_size,
        enrich_limit,
        order,
        effective_d2,
        phenology_only,
        photo_provider,
        db.path,
    )

    try:
        while not stop_requested:
            if max_cycles is not None and cycles >= max_cycles:
                stop_reason = "max_cycles"
                break
            if hours > 0 and time.monotonic() >= deadline:
                stop_reason = "time_limit"
                break

            cycles += 1
            cycle_start = time.monotonic()
            logger.info("--- Cycle %d starting ---", cycles)

            # 1. iNaturalist batch ingest
            ing_obs = 0
            try:
                ing = ingestor.ingest_batches(
                    batch_size=batch_size,
                    max_batches=1,
                    place_id=place_id,
                    state=state,
                    taxon_id=taxon_id,
                    species_name=species_name,
                    d1=d1,
                    d2=effective_d2,
                    phenology_only=phenology_only,
                    order=order,
                    cursor_key=cursor_key,
                )
                ing_obs = ing.observations_stored
                tot_obs += ing_obs
                logger.info(
                    "[Cycle %d] iNat: +%d obs (+%d photos, +%d phenology, last_id=%d, exhausted=%s)",
                    cycles,
                    ing.observations_stored,
                    ing.photos_stored,
                    ing.phenology_stored,
                    ing.last_inat_id,
                    ing.exhausted,
                )
                if ing.exhausted:
                    logger.info("iNaturalist cursor '%s' exhausted.", ing.cursor_key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] iNat ingest error: %s", cycles, exc)

            if stop_requested:
                break

            # 2. Observer notes substrate extraction (fast local SQL + regex)
            try:
                n_proc, n_cls = classify_notes_batch(db, limit=enrich_limit * 4)
                tot_notes += n_cls
                if n_proc > 0:
                    logger.info("[Cycle %d] Notes substrate: %d/%d classified", cycles, n_cls, n_proc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] Notes classification error: %s", cycles, exc)

            if stop_requested:
                break

            # 3. Optional photo vision classification
            if photo_clf is not None:
                try:
                    p_att, p_ok = classify_photos_batch(db, photo_clf, limit=enrich_limit)
                    tot_photos += p_ok
                    logger.info(
                        "[Cycle %d] Photo substrate (%s): %d/%d classified",
                        cycles,
                        photo_clf.model_name,
                        p_ok,
                        p_att,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Cycle %d] Photo classification error: %s", cycles, exc)

            if stop_requested:
                break

            # 4. NRCS gNATSGO soil enrichment
            try:
                g_res = gnatsgo_enricher.enrich_batch(limit=enrich_limit)
                tot_gnatsgo += g_res.enriched
                logger.info(
                    "[Cycle %d] gNATSGO: +%d enriched (%d cache hits, %d no_cov, %d errors)",
                    cycles,
                    g_res.enriched,
                    g_res.cache_hits,
                    g_res.no_coverage,
                    g_res.errors,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] gNATSGO enrichment error: %s", cycles, exc)

            if stop_requested:
                break

            # 5. Preceding rainfall & temperature enrichment (Radar+GridMET or Open-Meteo)
            if radar_enricher is not None:
                try:
                    r_res = radar_enricher.enrich_batch(limit=enrich_limit)
                    tot_rain += r_res.conus_enriched + r_res.non_conus_enriched
                    logger.info(
                        "[Cycle %d] Radar+GridMET: +%d CONUS, +%d non-CONUS (radar dl=%d cached=%d, gridmet dl=%d, err=%d)",
                        cycles,
                        r_res.conus_enriched,
                        r_res.non_conus_enriched,
                        r_res.radar_days_downloaded,
                        r_res.radar_days_cached,
                        r_res.gridmet_files_downloaded,
                        r_res.errors,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Cycle %d] Radar+GridMET enrichment error: %s", cycles, exc)
            elif rainfall_enricher is not None:
                if time.monotonic() >= rainfall_cooldown_until:
                    try:
                        r_res = rainfall_enricher.enrich_batch(limit=enrich_limit)
                        tot_rain += r_res.enriched
                        logger.info(
                            "[Cycle %d] Rainfall (Open-Meteo): +%d enriched (%d API calls, %d cache hits, %d errors)",
                            cycles,
                            r_res.enriched,
                            r_res.api_calls,
                            r_res.cache_hits,
                            r_res.errors,
                        )
                        if r_res.errors > 0 and r_res.enriched == 0:
                            rainfall_cooldown_until = time.monotonic() + 300.0
                            logger.warning(
                                "[Cycle %d] Rainfall hit errors/rate-limit; cooling down rainfall for 5 min.",
                                cycles,
                            )
                    except Exception as exc:  # noqa: BLE001
                        rainfall_cooldown_until = time.monotonic() + 300.0
                        logger.warning("[Cycle %d] Rainfall enrichment error: %s", cycles, exc)
                else:
                    rem = int(rainfall_cooldown_until - time.monotonic())
                    logger.info("[Cycle %d] Rainfall cooling down (%ds remaining)", cycles, max(0, rem))

            # 6. Refresh materialized species statistics
            if cycles % max(1, stats_every_n_cycles) == 0:
                try:
                    s_res = compute_all_stats(db)
                    logger.info(
                        "[Cycle %d] Stats refreshed: %d species substrate rows, %d rainfall×phenology rows (cycle %.1fs)",
                        cycles,
                        s_res.species_substrate_rows,
                        s_res.species_rainfall_phenology_rows,
                        time.monotonic() - cycle_start,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Cycle %d] Stats compute error: %s", cycles, exc)

            if stop_requested:
                break
            if max_cycles is not None and cycles >= max_cycles:
                stop_reason = "max_cycles"
                break
            if hours > 0 and time.monotonic() >= deadline:
                stop_reason = "time_limit"
                break

            # Interruptible sleep between cycles
            sleep_until = time.monotonic() + max(0.0, cycle_sleep_s)
            while not stop_requested and time.monotonic() < sleep_until:
                if hours > 0 and time.monotonic() >= deadline:
                    break
                time.sleep(min(1.0, max(0.0, sleep_until - time.monotonic())))

        # Final stats refresh on shutdown so DB is always completely consistent
        if cycles > 0 and (cycles % max(1, stats_every_n_cycles) != 0 or stop_requested):
            try:
                compute_all_stats(db)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Final stats compute error: %s", exc)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if pid_file is not None and pid_file.exists():
            try:
                pid_file.unlink()
            except OSError:
                pass

    elapsed = time.monotonic() - start_ts
    logger.info(
        "Overnight runner stopped (%s): %d cycles in %.1f min | "
        "+%d obs, +%d notes, +%d photos, +%d gNATSGO, +%d rainfall",
        stop_reason,
        cycles,
        elapsed / 60.0,
        tot_obs,
        tot_notes,
        tot_photos,
        tot_gnatsgo,
        tot_rain,
    )
    return OvernightSummary(
        cycles_completed=cycles,
        total_obs_ingested=tot_obs,
        total_notes_classified=tot_notes,
        total_photos_classified=tot_photos,
        total_gnatsgo_enriched=tot_gnatsgo,
        total_rainfall_enriched=tot_rain,
        elapsed_seconds=round(elapsed, 2),
        stop_reason=stop_reason,
    )
