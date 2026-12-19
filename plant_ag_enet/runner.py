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
from plant_ag_enet.enrich.radar_weather import RadarGridmetEnricher
from plant_ag_enet.ingest.blm_aim import BlmAimIngestor
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.seinet import SEINetIngestor
from plant_ag_enet.ingest.usa_npn import UsaNpnIngestor
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import classify_photos_batch, get_photo_classifier

SUPPORTED_HARVEST_SOURCES: tuple[str, ...] = ("inaturalist", "seinet", "blm_aim", "usa_npn")


def _count_db_species_and_obs(db: Database) -> tuple[int, int]:
    with db.session() as conn:
        sp = int(
            conn.execute(
                "SELECT COUNT(DISTINCT species_symbol) FROM observations WHERE species_symbol IS NOT NULL"
            ).fetchone()[0]
        )
        ob = int(conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        return (sp, ob)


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
    source: str = "inaturalist",
    hours: float = 9.0,
    max_cycles: int | None = None,
    batch_size: int = 50,
    enrich_limit: int = 50,
    cycle_sleep_s: float = 15.0,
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
    gnatsgo_interval_s: float = 0.65,
    rainfall_every_n_cycles: int = 10,
    stats_every_n_cycles: int = 2,
    log_file: Path | None = None,
    pid_file: Path | None = None,
) -> OvernightSummary:
    """Run standardized multi-source harvest + environmental enrichment cycles."""
    src = source.strip().lower()
    if src not in SUPPORTED_HARVEST_SOURCES:
        raise ValueError(f"Unsupported harvest source: {source!r}")

    db.init_db()
    logger = _configure_logger(log_file)

    # Default d2 to 2 days ago so MRMS AWS 24h and GridMET have full coverage
    effective_d2 = d2 or (date.today() - timedelta(days=2)).isoformat()
    rain_every = max(1, rainfall_every_n_cycles)
    rain_batch_limit = max(enrich_limit * rain_every * 2, 1000)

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

    inat_ingestor = INatIngestor(db) if src == "inaturalist" else None
    seinet_ingestor = SEINetIngestor(db) if src == "seinet" else None
    aim_ingestor = BlmAimIngestor(db) if src == "blm_aim" else None
    npn_ingestor = UsaNpnIngestor(db) if src == "usa_npn" else None

    gnatsgo_enricher = GnatsgoEnricher(db, min_interval_s=gnatsgo_interval_s)
    radar_enricher = RadarGridmetEnricher(db)
    photo_clf = (
        None
        if (src != "inaturalist" or photo_provider == "skip")
        else get_photo_classifier(photo_provider)
    )

    baseline_species, _baseline_obs = _count_db_species_and_obs(db)

    # For USA-NPN, walk the [d1, d2] date range in 7-day chunks per cycle
    npn_cur_start: date | None = None
    npn_end: date | None = None
    if src == "usa_npn":
        try:
            npn_cur_start = date.fromisoformat(d1 or "2025-05-01")
        except ValueError:
            npn_cur_start = date(2025, 5, 1)
        try:
            npn_end = date.fromisoformat(effective_d2)
        except ValueError:
            npn_end = date.today() - timedelta(days=2)

    cycles = 0
    tot_obs = 0
    tot_notes = 0
    tot_photos = 0
    tot_gnatsgo = 0
    tot_rain = 0
    cycles_since_rainfall = 0

    logger.info(
        "Starting overnight batch runner (source=%s, pid=%d, hours=%.2f, batch_size=%d, enrich_limit=%d, "
        "rainfall_every=%d, order=%s, d1=%s, d2=%s, state=%s, user=%s, collid=%d, phenology_only=%s, "
        "photo_provider=%s, baseline_species=%d, db=%s)",
        src,
        os.getpid(),
        hours,
        batch_size,
        enrich_limit,
        rain_every,
        order,
        d1 or "*",
        effective_d2,
        state or "*",
        user_login or "*",
        seinet_collid,
        phenology_only,
        photo_provider if src == "inaturalist" else "n/a",
        baseline_species,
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

            # 1. Source batch ingest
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
                        d1=d1,
                        d2=effective_d2,
                        phenology_only=phenology_only,
                        order=order,
                        cursor_key=cursor_key,
                    )
                    ing_obs = ing.observations_stored
                    ing_exhausted = ing.exhausted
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
                elif src == "seinet" and seinet_ingestor is not None:
                    ing_s = seinet_ingestor.ingest_collection(
                        collid=seinet_collid,
                        d1=d1 or "2002-01-01",
                        d2=effective_d2,
                        state=state,
                        page_size=min(300, max(1, batch_size)),
                        max_records=max(1, batch_size),
                    )
                    ing_obs = ing_s.observations_stored
                    ing_exhausted = ing_s.exhausted
                    tot_obs += ing_obs
                    logger.info(
                        "[Cycle %d] SEINet (collid=%d): +%d obs (%d USDA matched, +%d phenology, +%d habitat subs, offset=%d, exhausted=%s)",
                        cycles,
                        seinet_collid,
                        ing_s.observations_stored,
                        ing_s.species_matched,
                        ing_s.phenology_stored,
                        ing_s.substrates_stored,
                        ing_s.next_offset,
                        ing_s.exhausted,
                    )
                elif src == "blm_aim" and aim_ingestor is not None:
                    # For BLM AIM, batch_size = plots per cycle (each plot yields ~15-45 species obs)
                    ing_a = aim_ingestor.ingest_plots(
                        state=state,
                        d1=d1 or "2011-01-01",
                        d2=effective_d2,
                        page_size=min(50, max(1, batch_size)),
                        max_plots=max(1, batch_size),
                    )
                    ing_obs = ing_a.observations_stored
                    ing_exhausted = ing_a.exhausted
                    tot_obs += ing_obs
                    logger.info(
                        "[Cycle %d] BLM AIM: %d plots -> +%d obs (%d USDA matched, +%d field_measured subs, offset=%d, exhausted=%s)",
                        cycles,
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
                        win_end = min(npn_end, npn_cur_start + timedelta(days=6))
                        ing_n = npn_ingestor.ingest_range(
                            d1=npn_cur_start.isoformat(),
                            d2=win_end.isoformat(),
                            state=state,
                            species_ids=npn_species_ids,
                            max_observations=max(1, batch_size),
                        )
                        ing_obs = ing_n.observations_stored
                        tot_obs += ing_obs
                        npn_cur_start = win_end + timedelta(days=1)
                        ing_exhausted = npn_cur_start > npn_end
                        logger.info(
                            "[Cycle %d] USA-NPN (%s..%s): +%d obs (%d USDA matched, +%d phenology, exhausted=%s)",
                            cycles,
                            (win_end - timedelta(days=min(6, (win_end - date.fromisoformat(d1 or '2025-05-01')).days))).isoformat(),
                            win_end.isoformat(),
                            ing_n.observations_stored,
                            ing_n.species_matched,
                            ing_n.phenology_stored,
                            ing_exhausted,
                        )
                if ing_exhausted:
                    logger.info("Source '%s' cursor exhausted.", src)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] %s ingest error: %s", cycles, src, exc)

            if stop_requested:
                break

            cycle_enrich_limit = max(enrich_limit, ing_obs) if ing_obs > 0 else enrich_limit

            # 2. Observer / herbarium notes substrate extraction (fast local SQL + regex)
            try:
                n_proc, n_cls = classify_notes_batch(db, limit=cycle_enrich_limit * 4)
                tot_notes += n_cls
                if n_proc > 0:
                    logger.info("[Cycle %d] Notes substrate: %d/%d classified", cycles, n_cls, n_proc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] Notes classification error: %s", cycles, exc)

            if stop_requested:
                break

            # 3. Optional photo vision classification (iNaturalist)
            if photo_clf is not None:
                try:
                    p_att, p_ok = classify_photos_batch(db, photo_clf, limit=cycle_enrich_limit)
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

            # 4. NRCS gNATSGO soil enrichment (standardized across all sources)
            try:
                g_res = gnatsgo_enricher.enrich_batch(limit=cycle_enrich_limit)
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

            # 5. Preceding rainfall & temperature enrichment (batched every `rain_every` cycles)
            cycles_since_rainfall += 1
            if cycles_since_rainfall >= rain_every:
                try:
                    r_res = radar_enricher.enrich_batch(limit=max(rain_batch_limit, cycle_enrich_limit * rain_every))
                    tot_rain += r_res.conus_enriched + r_res.non_conus_enriched
                    cycles_since_rainfall = 0
                    logger.info(
                        "[Cycle %d] Radar+GridMET batch: +%d CONUS, +%d AK/HI/PR (radar dl=%d cached=%d, gridmet dl=%d, err=%d)",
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

            # 7. Standardized per-cycle progress telemetry (powers live charts in web explorer)
            try:
                cur_species, cur_obs = _count_db_species_and_obs(db)
                new_species_added = max(0, cur_species - baseline_species)
                logger.info(
                    "[Cycle %d] Progress: total_obs_added=+%d, new_species_added=+%d, db_species=%d, db_obs=%d",
                    cycles,
                    tot_obs,
                    new_species_added,
                    cur_species,
                    cur_obs,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Cycle %d] Progress metric error: %s", cycles, exc)

            if stop_requested:
                break
            if ing_exhausted and (src != "inaturalist" or user_login or ing_obs == 0):
                stop_reason = "cursor_exhausted"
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

        # Final rainfall flush + stats refresh on shutdown so nothing is left unenriched
        if cycles > 0 and cycles_since_rainfall > 0:
            try:
                r_res = radar_enricher.enrich_batch(limit=rain_batch_limit)
                tot_rain += r_res.conus_enriched + r_res.non_conus_enriched
                logger.info(
                    "[Shutdown flush] Radar+GridMET: +%d CONUS, +%d AK/HI/PR (err=%d)",
                    r_res.conus_enriched,
                    r_res.non_conus_enriched,
                    r_res.errors,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Final Radar+GridMET flush error: %s", exc)

        if cycles > 0:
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
