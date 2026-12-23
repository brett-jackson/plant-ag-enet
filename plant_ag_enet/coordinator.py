"""Spatio-temporal coordinated harvester (Region × Year) with rolling weather raster pruning.

Runs all selected observation sources (iNaturalist, SEINet, BLM AIM, USA-NPN)
together for each `(region/state, year)` window chronologically (`start_year ->
end_year`) so that:
  1. All 4 sources share the same local gNATSGO mapunit/point cache in each region.
  2. All 4 sources share a single year-targeted MRMS/Stage IV + GridMET rainfall
     decode pass per year (zero redundant GRIB2 decoding).
  3. An optional `max_obs_per_source_per_year` cap prevents mega-volume sources
     (iNat) from stalling faster sources for days while preserving exact cursors.
  4. Once year `Y` finishes rainfall enrichment (and 0 pending rainfall rows remain
     in `Y-1` or `Y`), year `Y-1`'s cached weather rasters can be pruned safely,
     capping disk usage at ~2 years of rasters (~5–7 GB) across multi-decade sweeps.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import signal
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from plant_ag_enet.config import INAT_PLANTAE_TAXON_ID, INAT_US_PLACE_ID, US_STATE_INAT_PLACE_IDS
from plant_ag_enet.db.schema import Database
from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
from plant_ag_enet.enrich.radar_weather import DEFAULT_RASTER_CACHE_DIR, RadarGridmetEnricher
from plant_ag_enet.ingest.blm_aim import BlmAimIngestor
from plant_ag_enet.ingest.coverage import (
    make_scope_key,
    record_covered_range,
    subtract_covered_ranges,
)
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.seinet import SEINetIngestor
from plant_ag_enet.ingest.usa_npn import UsaNpnIngestor
from plant_ag_enet.runner import (
    SUPPORTED_HARVEST_SOURCES,
    _count_db_species_and_obs,
    _try_file_lock,
    check_internet_reachable,
    pause_file_for_pid_file,
)
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import classify_photos_batch, get_photo_classifier


@dataclass(slots=True)
class CoordinatedSummary:
    years_completed: int
    cycles_completed: int
    total_obs_ingested: int
    total_notes_classified: int
    total_photos_classified: int
    total_gnatsgo_enriched: int
    total_rainfall_enriched: int
    files_pruned: int
    bytes_freed: int
    elapsed_seconds: float
    stop_reason: str


def _configure_coord_logger(log_file: Path | None) -> logging.Logger:
    logger = logging.getLogger("plant_ag_enet.coordinated")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def weather_cache_size_bytes(cache_dir: Path = DEFAULT_RASTER_CACHE_DIR) -> int:
    """Return total size in bytes of cached weather rasters."""
    if not cache_dir.exists():
        return 0
    total = 0
    for p in cache_dir.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def prune_weather_rasters_for_year(
    cache_dir: Path,
    year: int,
) -> tuple[int, int]:
    """Delete cached MRMS / Stage IV / GridMET raster files strictly belonging to `year`."""
    if not cache_dir.exists():
        return (0, 0)
    yr_s = str(year)
    # Match YYYYMMDD date stamps in radar filenames or _YYYY.nc in GridMET filenames
    radar_re = re.compile(rf"(?:^|[_\-\.]){yr_s}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")
    gridmet_re = re.compile(rf"_{yr_s}\.nc$")

    deleted = 0
    freed = 0
    for p in cache_dir.rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        if radar_re.search(name) or gridmet_re.search(name):
            try:
                sz = p.stat().st_size
                p.unlink()
                deleted += 1
                freed += sz
            except OSError:
                pass
    return (deleted, freed)


def enforce_weather_cache_cap(
    cache_dir: Path,
    *,
    max_gb: float = 8.0,
    keep_years: set[int] | None = None,
) -> tuple[int, int, list[int]]:
    """Prune oldest cached years until `weather_rasters/` is under `max_gb` (never pruning `keep_years`)."""
    if not cache_dir.exists() or max_gb <= 0:
        return (0, 0, [])
    limit_bytes = int(max_gb * (1024**3))
    cur_bytes = weather_cache_size_bytes(cache_dir)
    if cur_bytes <= limit_bytes:
        return (0, 0, [])

    protected = keep_years or set()
    yr_re = re.compile(r"(?:^|[_\-\./])((?:19|20)\d{2})(?:(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\.nc$|/)")
    years_present: set[int] = set()
    for p in cache_dir.rglob("*"):
        if not p.is_file():
            continue
        m = yr_re.search(str(p.relative_to(cache_dir)))
        if m:
            y = int(m.group(1))
            if 1979 <= y <= 2030 and y not in protected:
                years_present.add(y)

    total_del = 0
    total_freed = 0
    pruned_years: list[int] = []
    for y in sorted(years_present):
        if cur_bytes <= limit_bytes:
            break
        n_del, b_freed = prune_weather_rasters_for_year(cache_dir, y)
        if n_del > 0:
            total_del += n_del
            total_freed += b_freed
            cur_bytes = max(0, cur_bytes - b_freed)
            pruned_years.append(y)
    return (total_del, total_freed, pruned_years)


def _count_pending_rainfall_for_years(db: Database, years: list[int]) -> int:
    if not years:
        return 0
    yr_strs = [str(y) for y in years]
    qm = ",".join("?" for _ in yr_strs)
    # Pre-2021 non-CONUS (AK/HI/PR) has no AWS MRMS coverage; only require CONUS coverage for pre-2021 pruning
    conus_clause = (
        "AND o.latitude BETWEEN 24.0 AND 50.0 AND o.longitude BETWEEN -125.5 AND -66.5"
        if max(years) < 2021
        else ""
    )
    with db.read_session() as conn:
        return int(
            conn.execute(
                f"""
                SELECT COUNT(*) FROM observations o
                WHERE o.pending_mask IS NOT NULL AND (o.pending_mask & 2) != 0
                  AND o.latitude IS NOT NULL
                  AND o.longitude IS NOT NULL
                  AND o.observed_on IS NOT NULL
                  AND o.observed_on >= ?
                  AND o.observed_on <= ?
                  AND substr(o.observed_on, 1, 4) IN ({qm})
                  {conus_clause}
                  AND NOT EXISTS (
                      SELECT 1 FROM observation_rainfall r WHERE r.inat_id = o.inat_id
                  )
                """,
                [f"{min(years)}-01-01", f"{max(years)}-12-31", *yr_strs],
            ).fetchone()[0]
        )


def plan_auto_states(db: Database) -> list[str]:
    """Return all 51 US states (+DC) ordered from fewest to most observations in the DB."""
    if not db.path.exists():
        return sorted(US_STATE_INAT_PLACE_IDS.keys())
    try:
        with db.read_session() as conn:
            counts = dict(
                conn.execute(
                    """
                    SELECT state_code, COUNT(*)
                    FROM observations
                    WHERE state_code IS NOT NULL AND state_code != ''
                    GROUP BY state_code
                    """
                ).fetchall()
            )
    except sqlite3.OperationalError:
        counts = {}
    return sorted(
        US_STATE_INAT_PLACE_IDS.keys(),
        key=lambda st: (int(counts.get(st, 0)), st),
    )


def run_coordinated_sweep(
    db: Database,
    *,
    states: list[str] | None = None,
    auto_states: bool = True,
    start_year: int = 2018,
    end_year: int = 2025,
    sources: list[str] | None = None,
    hours: float = 720.0,
    max_obs_per_source_per_year: int = 5000,
    batch_size: int = 200,
    photo_provider: str = "cnn",
    phenology_only: bool = True,
    seinet_collid: int = 102,
    gnatsgo_interval_s: float = 0.45,
    prune_rasters: bool = True,
    weather_cache_dir: Path = DEFAULT_RASTER_CACHE_DIR,
    log_file: Path | None = None,
    pid_file: Path | None = None,
) -> CoordinatedSummary:
    """Run all selected harvesters in lockstep per `(Region, Year)` with rolling raster pruning."""
    db.init_db()
    logger = _configure_coord_logger(log_file)

    selected_sources = [
        s.strip().lower()
        for s in (sources or list(SUPPORTED_HARVEST_SOURCES))
        if s.strip().lower() in SUPPORTED_HARVEST_SOURCES
    ]
    if not selected_sources:
        raise ValueError("At least one valid source must be selected.")

    clean_states: list[str | None]
    state_mode = "explicit"
    if states:
        parsed = [
            st.strip().upper()[:2]
            for st in states
            if st.strip() and st.strip().upper()[:2] in US_STATE_INAT_PLACE_IDS
        ]
        if parsed:
            clean_states = parsed
        elif auto_states:
            clean_states = list(plan_auto_states(db))
            state_mode = "auto_least_sampled"
        else:
            clean_states = [None]
            state_mode = "all_us"
    elif auto_states:
        clean_states = list(plan_auto_states(db))
        state_mode = "auto_least_sampled"
    else:
        clean_states = [None]
        state_mode = "all_us"

    y0 = min(int(start_year), int(end_year))
    y1 = max(int(start_year), int(end_year))
    years = list(range(y0, y1 + 1))

    stop_event = threading.Event()
    sweep_done = threading.Event()
    work_available = threading.Event()
    network_down_event = threading.Event()
    network_probe_lock = threading.Lock()
    pause_log_lock = threading.Lock()
    pause_logged = False
    counters_lock = threading.Lock()
    stop_reason = "completed"
    pause_file = pause_file_for_pid_file(pid_file)
    if pause_file is not None and pause_file.exists():
        try:
            pause_file.unlink()
        except OSError:
            pass

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_reason
        sig_name = signal.Signals(signum).name
        logger.info("Received %s; stopping coordinated sweep cleanly...", sig_name)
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
    today_limit = date.today() - timedelta(days=2)

    photo_clf = (
        None
        if ("inaturalist" not in selected_sources or photo_provider == "skip")
        else get_photo_classifier(photo_provider)
    )
    baseline_species, baseline_obs = _count_db_species_and_obs(db)

    totals = {
        "years": 0,
        "cycles": 0,
        "obs": 0,
        "notes": 0,
        "photos": 0,
        "gnatsgo": 0,
        "rain": 0,
        "pruned_files": 0,
        "pruned_bytes": 0,
    }

    region_label = ",".join(s or "ALL_US" for s in clean_states)
    logger.info(
        "Starting overnight batch runner (mode=coordinated, source=coordinated, state_mode=%s, pid=%d, hours=%.2f, "
        "regions=%s, years=%d..%d, sources=%s, max_obs_per_year=%d, prune_rasters=%s, "
        "photo_provider=%s, baseline_species=%d, cache_gb=%.2f, db=%s)",
        state_mode,
        os.getpid(),
        hours,
        region_label,
        y0,
        y1,
        ",".join(selected_sources),
        max_obs_per_source_per_year,
        prune_rasters,
        photo_provider,
        baseline_species,
        weather_cache_size_bytes(weather_cache_dir) / (1024**3),
        db.path,
    )

    rain_lock_path = db.path.parent / "rainfall.lock"
    stats_lock_path = db.path.parent / "stats.lock"
    activity_path = db.path.parent / "harvester_coordinated_activity.json"
    activity_lock = threading.Lock()
    active_lanes: dict[str, dict[str, Any]] = {}
    my_pid = os.getpid()

    def _flush_activity() -> None:
        try:
            payload = {
                "pid": my_pid,
                "updated_at": round(time.time(), 3),
                "lanes": dict(active_lanes),
            }
            tmp = activity_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(activity_path)
        except OSError:
            pass

    def _set_lane_activity(
        lane: str,
        label: str | None,
        detail: str = "",
        *,
        kind: str = "active",
    ) -> None:
        with activity_lock:
            if label is None:
                if lane in active_lanes:
                    del active_lanes[lane]
                    _flush_activity()
            else:
                active_lanes[lane] = {
                    "lane": lane,
                    "label": label,
                    "detail": detail or label,
                    "kind": kind,  # "active" | "sleep"
                    "started_at": round(time.time(), 3),
                }
                _flush_activity()

    # Per-source circuit breaker so a single upstream API outage (e.g. USA-NPN timeout)
    # sleeps in its own worker thread (never stalling other sources and never skipping slices),
    # while total internet loss pauses all workers in-place until connectivity is restored.
    source_cooldown_until: dict[str, float] = {}
    cooldown_lock = threading.Lock()

    def _is_paused() -> bool:
        return pause_file is not None and pause_file.exists()

    def _wait_if_paused(lane: str | None = None, label_prefix: str = "Paused") -> bool:
        """Cooperatively pause when `.pause` sentinel exists. Returns True if it waited."""
        nonlocal pause_logged
        if not _is_paused() or stop_event.is_set():
            return False
        with pause_log_lock:
            if not pause_logged:
                pause_logged = True
                logger.info("Graceful pause active — holding position at current slices & cursors until resumed...")
        if lane is not None:
            _set_lane_activity(lane, label_prefix, "Gracefully paused by user — press Resume to continue", kind="sleep")
        try:
            while _is_paused() and not stop_event.is_set():
                stop_event.wait(timeout=1.0)
        finally:
            if lane is not None:
                _set_lane_activity(lane, None)
        with pause_log_lock:
            if pause_logged and not _is_paused() and not stop_event.is_set():
                pause_logged = False
                logger.info("Resumed from graceful pause.")
                work_available.set()
        return True

    def _wait_for_internet_recovery(lane: str, src_lbl: str) -> None:
        """Pause in-place across all workers during a local internet outage until connectivity returns."""
        first_to_detect = False
        with network_probe_lock:
            if not network_down_event.is_set():
                network_down_event.set()
                first_to_detect = True
        if first_to_detect:
            logger.warning(
                "[Network] Internet connectivity lost (%s); pausing all workers in-place until restored...",
                src_lbl,
            )
        _set_lane_activity(
            lane,
            "Offline · waiting",
            f"Internet unreachable — {src_lbl} waiting to resume exact slice...",
            kind="sleep",
        )
        backoff_s = 15.0
        try:
            while network_down_event.is_set() and not stop_event.is_set():
                if hours > 0 and time.monotonic() >= deadline:
                    break
                if _is_paused():
                    _wait_if_paused(lane, "Paused (offline)")
                    if stop_event.is_set():
                        break
                stop_event.wait(timeout=backoff_s if first_to_detect else min(10.0, backoff_s))
                if stop_event.is_set():
                    break
                if not network_down_event.is_set():
                    break
                # Only one thread probes at a time to avoid redundant sockets
                if network_probe_lock.acquire(blocking=False):
                    try:
                        if network_down_event.is_set() and check_internet_reachable():
                            network_down_event.clear()
                            logger.info(
                                "[Network] Internet connectivity restored; resuming interrupted slices."
                            )
                            work_available.set()
                            break
                    finally:
                        network_probe_lock.release()
                backoff_s = min(120.0, backoff_s * 2.0)
        finally:
            _set_lane_activity(lane, None)

    def _sleep_respecting_pause(seconds: float, lane: str | None = None, label: str = "Sleep", detail: str = "") -> None:
        end_m = time.monotonic() + max(0.0, seconds)
        if lane is not None:
            _set_lane_activity(lane, label, detail or label, kind="sleep")
        try:
            while not stop_event.is_set():
                if _is_paused():
                    _wait_if_paused(lane)
                    if stop_event.is_set():
                        break
                    if lane is not None:
                        _set_lane_activity(lane, label, detail or label, kind="sleep")
                rem_s = end_m - time.monotonic()
                if rem_s <= 0.0:
                    break
                if hours > 0 and time.monotonic() >= deadline:
                    break
                stop_event.wait(timeout=min(2.0, rem_s))
        finally:
            if lane is not None:
                _set_lane_activity(lane, None)

    # Background Consumer 1: ML Worker (Notes ML + Photo CNN)
    def _ml_consumer() -> None:
        ml_batch = max(256, batch_size)
        photo_fail_streak = 0
        while not stop_event.is_set():
            if _is_paused():
                _wait_if_paused()
                continue
            was_done = sweep_done.is_set()
            did = False
            try:
                _set_lane_activity("ml_notes", "Notes NLP", "Classifying observer/habitat notes...")
                n_proc, n_cls = classify_notes_batch(db, limit=ml_batch * 2)
                if n_cls > 0:
                    did = True
                    with counters_lock:
                        totals["notes"] += n_cls
                    logger.info("[Consumer:ML] Notes substrate: %d/%d classified", n_cls, n_proc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Consumer:ML] Notes error: %s", exc)
            finally:
                _set_lane_activity("ml_notes", None)
            if stop_event.is_set():
                break
            if photo_clf is not None and not (_is_paused() or network_down_event.is_set()):
                try:
                    _set_lane_activity(
                        "ml_gpu",
                        "Prefetch + MPS FP16",
                        f"Downloading photos & running {photo_clf.model_name} on MPS GPU...",
                    )
                    p_att, p_ok = classify_photos_batch(db, photo_clf, limit=ml_batch)
                    if p_att > 0:
                        if p_ok > 0:
                            photo_fail_streak = 0
                            did = True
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
                finally:
                    _set_lane_activity("ml_gpu", None)
            if was_done or (not did and sweep_done.is_set()):
                break
            if not did:
                work_available.wait(timeout=3.0)

    # Background Consumer 2: Hybrid 10m COG + 25-pt Batched gNATSGO Soil Worker
    def _gnatsgo_consumer() -> None:
        enricher = GnatsgoEnricher(db, min_interval_s=gnatsgo_interval_s)
        soil_batch = max(250, batch_size)
        err_streak = 0
        while not stop_event.is_set():
            if _is_paused() or network_down_event.is_set():
                stop_event.wait(timeout=1.5)
                continue
            was_done = sweep_done.is_set()
            did = False
            try:
                _set_lane_activity(
                    "gnatsgo_cog",
                    "10m COG + SDA",
                    "Sampling 10m gNATSGO COG (3×3 interior) + SDA fallback...",
                )
                g_res = enricher.enrich_batch(limit=soil_batch, spatial_batch_size=25)
                if g_res.processed > 0:
                    if g_res.enriched > 0 or g_res.no_coverage > 0 or g_res.errors == 0:
                        err_streak = 0
                        did = True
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
            finally:
                _set_lane_activity("gnatsgo_cog", None)
            if was_done or (not did and sweep_done.is_set()):
                break
            if not did:
                work_available.wait(timeout=3.0)

    progress_cache = {"ts": 0.0, "sp": baseline_species, "obs": baseline_obs}

    def _emit_progress(cycle_num: int) -> None:
        try:
            now_m = time.monotonic()
            with counters_lock:
                obs_tot = totals["obs"]
                need_refresh = (now_m - progress_cache["ts"]) >= 10.0
            if need_refresh:
                cur_sp, cur_obs = _count_db_species_and_obs(db)
                with counters_lock:
                    progress_cache["ts"] = now_m
                    progress_cache["sp"] = cur_sp
                    progress_cache["obs"] = cur_obs
            else:
                with counters_lock:
                    cur_sp = progress_cache["sp"]
                    cur_obs = max(progress_cache["obs"], baseline_obs + obs_tot)
            new_sp = max(0, cur_sp - baseline_species)
            logger.info(
                "[Cycle %d] Progress: total_obs_added=+%d, new_species_added=+%d, db_species=%d, db_obs=%d",
                cycle_num,
                obs_tot,
                new_sp,
                cur_sp,
                cur_obs,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Cycle %d] Progress metric error: %s", cycle_num, exc)

    # Persistent per-source ingestors (preserve HTTP keep-alive pools, genus->family cache,
    # and the rolling 9,000 req/24h iNat budget across all states & years).
    inat_fetch_detail = {"detail": "Fetching iNat..."}

    def _on_inat_wait(label: str | None, detail: str) -> None:
        if label is not None:
            _set_lane_activity("inat", label, detail, kind="sleep")
        else:
            _set_lane_activity("inat", "Fetch iNat", inat_fetch_detail["detail"], kind="active")

    source_ingestors: dict[str, Any] = {}
    if "inaturalist" in selected_sources:
        source_ingestors["inaturalist"] = INatIngestor(
            db,
            max_requests_per_day=9000,
            stop_event=stop_event,
            on_wait=_on_inat_wait,
        )
    if "seinet" in selected_sources:
        source_ingestors["seinet"] = SEINetIngestor(db)
    if "blm_aim" in selected_sources:
        source_ingestors["blm_aim"] = BlmAimIngestor(db)
    if "usa_npn" in selected_sources:
        source_ingestors["usa_npn"] = UsaNpnIngestor(db, timeout=20, max_retries=2)

    def _harvest_one_source_slice(src: str, state: str | None, yr_d1: str, yr_d2: str) -> int:
        slice_year = int(yr_d1[:4])
        scope = make_scope_key(
            src,
            state=state,
            phenology_only=phenology_only if src == "inaturalist" else False,
            seinet_collid=seinet_collid if src == "seinet" else None,
        )
        # Skip sources before their network launch years cleanly without wasted API calls
        if (src == "blm_aim" and slice_year < 2011) or (src == "usa_npn" and slice_year < 2009):
            record_covered_range(
                db, data_source=src, scope_key=scope, d1=yr_d1, d2=yr_d2, obs_count=0, status="exhausted"
            )
            return 0

        src_lane = {
            "inaturalist": "inat",
            "seinet": "seinet",
            "blm_aim": "blm_aim",
            "usa_npn": "usa_npn",
        }.get(src, "usa_npn")
        src_lbl = {"inaturalist": "iNat", "seinet": "SEINet", "blm_aim": "BLM AIM", "usa_npn": "USA-NPN"}.get(src, src)

        if _is_paused():
            _wait_if_paused(src_lane)
        if stop_event.is_set():
            return 0
        if network_down_event.is_set():
            _wait_for_internet_recovery(src_lane, src_lbl)
        if stop_event.is_set():
            return 0

        with cooldown_lock:
            cd_until = source_cooldown_until.get(src, 0.0)
        rem_cd = cd_until - time.monotonic()
        if rem_cd > 0.0:
            _sleep_respecting_pause(
                rem_cd,
                lane=src_lane,
                label=f"{src_lbl} cooldown",
                detail=f"{src_lbl} upstream API cooldown ({rem_cd / 60.0:.1f}m remaining; other sources unaffected)",
            )
            if stop_event.is_set() or (hours > 0 and time.monotonic() >= deadline):
                return 0

        gaps = subtract_covered_ranges(db, data_source=src, scope_key=scope, d1=yr_d1, d2=yr_d2)
        if not gaps:
            logger.info("[Coord %s %s %s..%s] Already covered in DB — skipping.", src, state or "US", yr_d1, yr_d2)
            return 0

        src_ingested_in_year = 0
        cap = max_obs_per_source_per_year if max_obs_per_source_per_year > 0 else None

        inat = source_ingestors.get("inaturalist") if src == "inaturalist" else None
        seinet = source_ingestors.get("seinet") if src == "seinet" else None
        aim = source_ingestors.get("blm_aim") if src == "blm_aim" else None
        npn = source_ingestors.get("usa_npn") if src == "usa_npn" else None

        for gap_d1, gap_d2 in gaps:
            if stop_event.is_set() or (hours > 0 and time.monotonic() >= deadline):
                break
            if cap is not None and src_ingested_in_year >= cap:
                break

            npn_cur = date.fromisoformat(gap_d1) if src == "usa_npn" else None
            npn_end = date.fromisoformat(gap_d2) if src == "usa_npn" else None
            # Adaptive USA-NPN window: full year pre-2009 (sparse historical data), 30d per-state 2009+, 7d nationwide
            npn_step_days = 365 if slice_year < 2009 else (30 if state else 7)
            gap_obs = 0
            consecutive_errors = 0

            while not stop_event.is_set():
                if _is_paused():
                    _wait_if_paused(src_lane)
                    if stop_event.is_set():
                        break
                if network_down_event.is_set():
                    _wait_for_internet_recovery(src_lane, src_lbl)
                    if stop_event.is_set():
                        break
                if hours > 0 and time.monotonic() >= deadline:
                    break
                if cap is not None and src_ingested_in_year >= cap:
                    logger.info(
                        "[Coord %s %s %s..%s] Reached per-year cap (%d obs); cursor saved.",
                        src, state or "US", yr_d1, yr_d2, cap,
                    )
                    break

                with counters_lock:
                    totals["cycles"] += 1
                    c_num = totals["cycles"]

                rem = (cap - src_ingested_in_year) if cap is not None else batch_size
                ing_obs = 0
                exhausted = False
                try:
                    fetch_detail = f"Fetching {src_lbl} ({state or 'US'} {slice_year})..."
                    if src == "inaturalist":
                        inat_fetch_detail["detail"] = fetch_detail
                    _set_lane_activity(
                        src_lane,
                        f"Fetch {src_lbl}",
                        fetch_detail,
                    )
                    if src == "inaturalist" and inat is not None:
                        take = min(200, max(1, min(batch_size, rem)))
                        r = inat.ingest_batches(
                            batch_size=take,
                            max_batches=1,
                            place_id=INAT_US_PLACE_ID,
                            state=state,
                            taxon_id=INAT_PLANTAE_TAXON_ID,
                            d1=gap_d1,
                            d2=gap_d2,
                            phenology_only=phenology_only,
                            order="desc",
                        )
                        ing_obs = r.observations_stored
                        exhausted = r.exhausted
                        logger.info(
                            "[Cycle %d] iNat (%s %s..%s): +%d obs (+%d photos, last_id=%d, exhausted=%s)",
                            c_num, state or "US", gap_d1, gap_d2, r.observations_stored, r.photos_stored, r.last_inat_id, r.exhausted,
                        )
                    elif src == "seinet" and seinet is not None:
                        take = min(300, max(1, min(batch_size, rem)))
                        r_s = seinet.ingest_collection(
                            collid=seinet_collid,
                            d1=gap_d1,
                            d2=gap_d2,
                            state=state,
                            page_size=take,
                            max_records=take,
                        )
                        ing_obs = r_s.observations_stored
                        exhausted = r_s.exhausted
                        logger.info(
                            "[Cycle %d] SEINet (collid=%d %s %s..%s): +%d obs (%d USDA, offset=%d, exhausted=%s)",
                            c_num, seinet_collid, state or "US", gap_d1, gap_d2, r_s.observations_stored, r_s.species_matched, r_s.next_offset, r_s.exhausted,
                        )
                    elif src == "blm_aim" and aim is not None:
                        plots_take = min(25, max(1, batch_size // 10))
                        r_a = aim.ingest_plots(
                            state=state,
                            d1=gap_d1,
                            d2=gap_d2,
                            page_size=plots_take,
                            max_plots=plots_take,
                        )
                        ing_obs = r_a.observations_stored
                        exhausted = r_a.exhausted
                        logger.info(
                            "[Cycle %d] BLM AIM (%s %s..%s): %d plots -> +%d obs (offset=%d, exhausted=%s)",
                            c_num, state or "US", gap_d1, gap_d2, r_a.records_fetched, r_a.observations_stored, r_a.next_offset, r_a.exhausted,
                        )
                    elif src == "usa_npn" and npn is not None and npn_cur is not None and npn_end is not None:
                        if npn_cur > npn_end:
                            exhausted = True
                        else:
                            w_start = npn_cur
                            w_end = min(npn_end, w_start + timedelta(days=npn_step_days - 1))
                            r_n = npn.ingest_range(
                                d1=w_start.isoformat(),
                                d2=w_end.isoformat(),
                                state=state,
                                max_observations=max(1, min(500, rem)),
                            )
                            ing_obs = r_n.observations_stored
                            if ing_obs == 0 and state and slice_year >= 2009:
                                npn_step_days = min(60, npn_step_days * 2)
                            elif ing_obs >= 200 and state and slice_year >= 2009:
                                npn_step_days = max(14, npn_step_days // 2)
                            record_covered_range(
                                db,
                                data_source=src,
                                scope_key=scope,
                                d1=w_start.isoformat(),
                                d2=w_end.isoformat(),
                                obs_count=ing_obs,
                                status="exhausted",
                            )
                            npn_cur = w_end + timedelta(days=1)
                            exhausted = npn_cur > npn_end
                            logger.info(
                                "[Cycle %d] USA-NPN (%s %s..%s): +%d obs (+%d phenology, exhausted=%s)",
                                c_num, state or "US", w_start.isoformat(), w_end.isoformat(), r_n.observations_stored, r_n.phenology_stored, exhausted,
                            )
                except InterruptedError:
                    break
                except Exception as exc:  # noqa: BLE001
                    consecutive_errors += 1
                    max_err = 2 if src == "usa_npn" else 3
                    logger.warning(
                        "[Cycle %d] %s error (%s %s..%s, attempt %d/%d): %s",
                        c_num, src, state or "US", gap_d1, gap_d2, consecutive_errors, max_err, exc,
                    )
                    if consecutive_errors >= max_err:
                        _set_lane_activity(src_lane, None)
                        if not check_internet_reachable():
                            # Total local internet outage: pause in-place until connectivity returns
                            # and retry the exact same (year, state, gap) slice without skipping!
                            _wait_for_internet_recovery(src_lane, src_lbl)
                            consecutive_errors = 0
                            continue
                        # Internet is up, so this single upstream API is unhealthy:
                        # sleep 15m inside this source's own thread (other 3 sources keep running!)
                        # and retry this slice instead of skipping the rest of the sweep.
                        with cooldown_lock:
                            source_cooldown_until[src] = time.monotonic() + 900.0
                        logger.warning(
                            "[CircuitBreaker] %s failed %d consecutive times (%s %s..%s) while internet is up; "
                            "sleeping 15 min in %s worker before retrying slice (other sources continue unobstructed).",
                            src, consecutive_errors, state or "US", gap_d1, gap_d2, src_lbl,
                        )
                        _sleep_respecting_pause(
                            900.0,
                            lane=src_lane,
                            label=f"{src_lbl} cooldown 15m",
                            detail=f"{src_lbl} upstream API cooldown (15m; retrying {state or 'US'} {slice_year})",
                        )
                        consecutive_errors = 0
                        continue
                    stop_event.wait(timeout=3.0)
                    continue

                finally:
                    _set_lane_activity(src_lane, None)

                consecutive_errors = 0
                with cooldown_lock:
                    source_cooldown_until.pop(src, None)
                src_ingested_in_year += ing_obs
                gap_obs += ing_obs
                with counters_lock:
                    totals["obs"] += ing_obs
                work_available.set()
                _emit_progress(c_num)

                if exhausted:
                    if src != "usa_npn":
                        record_covered_range(
                            db,
                            data_source=src,
                            scope_key=scope,
                            d1=gap_d1,
                            d2=gap_d2,
                            obs_count=gap_obs,
                            status="exhausted",
                        )
                    break
                # INatIngestor already enforces INAT_MIN_INTERVAL_S (1.05s) + 9,000 req/24h cap
                # internally; avoid redundant 1.2s post-batch double-sleeping on iNat!
                if src != "inaturalist":
                    _set_lane_activity(
                        src_lane,
                        "Sleep 1.2s",
                        f"{src_lbl} inter-batch rate-limit sleep (1.2s)",
                        kind="sleep",
                    )
                    stop_event.wait(timeout=1.2)
                    _set_lane_activity(src_lane, None)
        return src_ingested_in_year

    radar = RadarGridmetEnricher(db, cache_dir=weather_cache_dir)
    # Async Rainfall + Stats + Rolling Prune Consumer (runs in background so producers NEVER stall
    # during 2-minute MRMS/Stage IV + GridMET raster decoding or species stats recomputation!)
    rain_queue: queue.Queue[tuple[int, bool, int] | None] = queue.Queue()
    rain_queued_years: set[tuple[int, bool]] = set()
    rain_queue_lock = threading.Lock()

    def _enqueue_rainfall(target_yr: int, *, is_end_of_year: bool, limit: int = 50_000) -> bool:
        key = (target_yr, is_end_of_year)
        with rain_queue_lock:
            if key in rain_queued_years:
                return False
            rain_queued_years.add(key)
        rain_queue.put((target_yr, is_end_of_year, limit))
        return True

    def _rainfall_consumer() -> None:
        while True:
            try:
                job = rain_queue.get(timeout=1.5)
            except queue.Empty:
                if sweep_done.is_set() or stop_event.is_set():
                    break
                continue
            if job is None:
                rain_queue.task_done()
                break
            target_yr, is_eoy, job_limit = job
            try:
                if stop_event.is_set():
                    continue
                if _is_paused():
                    _wait_if_paused("rainfall", "Paused")
                if stop_event.is_set():
                    continue
                if network_down_event.is_set():
                    _wait_for_internet_recovery("rainfall", "Rainfall")
                if stop_event.is_set():
                    continue
                pend_cnt = _count_pending_rainfall_for_years(db, [target_yr])
                if pend_cnt > 0:
                    with _try_file_lock(rain_lock_path) as got_rain_lock:
                        if got_rain_lock:
                            try:
                                _set_lane_activity(
                                    "rainfall",
                                    f"Decoding {target_yr - 1}–{target_yr} rasters",
                                    f"Async decoding {target_yr - 1}–{target_yr} MRMS/Stage IV + GridMET rasters ({pend_cnt:,} pending obs)...",
                                )
                                r_res = radar.enrich_batch(limit=job_limit, target_year=target_yr, group_by_year=False)
                                added_r = r_res.conus_enriched + r_res.non_conus_enriched
                                with counters_lock:
                                    totals["rain"] += added_r
                                logger.info(
                                    "[Consumer:Rainfall] Radar+GridMET batch (year=%d): +%d CONUS, +%d AK/HI/PR (radar dl=%d cached=%d, gridmet dl=%d, err=%d)",
                                    target_yr,
                                    r_res.conus_enriched,
                                    r_res.non_conus_enriched,
                                    r_res.radar_days_downloaded,
                                    r_res.radar_days_cached,
                                    r_res.gridmet_files_downloaded,
                                    r_res.errors,
                                )
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("[Consumer:Rainfall] Year %d error: %s", target_yr, exc)
                            finally:
                                _set_lane_activity("rainfall", None)

                if stop_event.is_set():
                    continue

                with _try_file_lock(stats_lock_path) as got_stats_lock:
                    if got_stats_lock:
                        try:
                            # Incremental dirty-species refresh during active harvest (~50x faster than full DB scan!)
                            dirty_syms: set[str] | None = None
                            if not is_eoy:
                                with db.read_session() as dconn:
                                    drows = dconn.execute(
                                        """
                                        SELECT DISTINCT species_symbol
                                        FROM observations
                                        WHERE observed_on >= ? AND observed_on <= ?
                                          AND species_symbol IS NOT NULL
                                        """,
                                        (f"{target_yr}-01-01", f"{target_yr}-12-31"),
                                    ).fetchall()
                                    if 0 < len(drows) <= 4000:
                                        dirty_syms = {str(r[0]) for r in drows}
                            _set_lane_activity(
                                "rainfall",
                                "Refreshing stats",
                                (
                                    f"Incremental stats refresh ({len(dirty_syms):,} dirty species, year {target_yr})..."
                                    if dirty_syms is not None
                                    else f"Async recomputing site-deduplicated species stats (year {target_yr})..."
                                ),
                            )
                            s_res = compute_all_stats(db, species_symbols=dirty_syms)
                            logger.info(
                                "[Consumer:Stats] Stats refreshed (%s): %d species substrate rows, %d rainfall×phenology rows",
                                f"incremental {len(dirty_syms)} spp" if dirty_syms is not None else "full",
                                s_res.species_substrate_rows,
                                s_res.species_rainfall_phenology_rows,
                            )
                            # Prevent WAL starvation under continuous multi-thread writes/reads
                            with db.session() as ck_conn:
                                ck_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("[Consumer:Stats] Year %d error: %s", target_yr, exc)
                        finally:
                            _set_lane_activity("rainfall", None)

                # Safe rolling pruning + LRU cap after end-of-year rainfall completes:
                if is_eoy and prune_rasters and not stop_event.is_set():
                    if target_yr > y0:
                        prune_yr = target_yr - 1
                        pending_prev = _count_pending_rainfall_for_years(db, [prune_yr, target_yr])
                        if pending_prev == 0:
                            _set_lane_activity(
                                "rainfall",
                                f"Prune {prune_yr}",
                                f"Pruning completed {prune_yr} weather rasters...",
                            )
                            try:
                                n_del, b_freed = prune_weather_rasters_for_year(weather_cache_dir, prune_yr)
                                with counters_lock:
                                    totals["pruned_files"] += n_del
                                    totals["pruned_bytes"] += b_freed
                                rem_gb = weather_cache_size_bytes(weather_cache_dir) / (1024**3)
                                logger.info(
                                    "[Prune] Pruned year %d rasters: %d files, %.2f GB freed (weather cache now %.2f GB)",
                                    prune_yr,
                                    n_del,
                                    b_freed / (1024**3),
                                    rem_gb,
                                )
                            finally:
                                _set_lane_activity("rainfall", None)
                        else:
                            logger.info(
                                "[Prune] Kept year %d rasters (%d pending rainfall obs remain in %d/%d).",
                                prune_yr,
                                pending_prev,
                                prune_yr,
                                target_yr,
                            )
                    # Enforce LRU disk cap (8 GB) protecting only the active lookback pair [target_yr-1, target_yr]
                    c_del, c_freed, c_yrs = enforce_weather_cache_cap(
                        weather_cache_dir,
                        max_gb=8.0,
                        keep_years={target_yr - 1, target_yr, target_yr + 1},
                    )
                    if c_del > 0:
                        with counters_lock:
                            totals["pruned_files"] += c_del
                            totals["pruned_bytes"] += c_freed
                        logger.info(
                            "[Prune:LRU] Enforced 8.0 GB cap: pruned years %s (%d files, %.2f GB freed)",
                            c_yrs,
                            c_del,
                            c_freed / (1024**3),
                        )
            finally:
                with rain_queue_lock:
                    rain_queued_years.discard((target_yr, is_eoy))
                rain_queue.task_done()

    consumers = [
        threading.Thread(target=_ml_consumer, name="coord-ml-consumer", daemon=True),
        threading.Thread(target=_gnatsgo_consumer, name="coord-gnatsgo-consumer", daemon=True),
        threading.Thread(target=_rainfall_consumer, name="coord-rain-consumer", daemon=True),
    ]
    for w in consumers:
        w.start()

    # Decoupled per-source worker loops: each source walks (years × states) independently so
    # high-throughput iNat (up to 9,000 req/day) NEVER sits idle waiting on USA-NPN or rainfall!
    year_state_lock = threading.Lock()
    year_logged_started: set[int] = set()
    year_completed_sources: dict[int, set[str]] = {yr: set() for yr in years}
    year_obs_since_rain_chk: dict[int, int] = {yr: 0 for yr in years}

    def _source_worker(src: str) -> None:
        nonlocal stop_reason
        for yr in years:
            if stop_event.is_set():
                break
            if hours > 0 and time.monotonic() >= deadline:
                stop_reason = "time_limit"
                break

            yr_start_d = date(yr, 1, 1)
            yr_end_d = min(date(yr, 12, 31), today_limit)
            if yr_start_d > yr_end_d:
                continue
            yr_d1 = yr_start_d.isoformat()
            yr_d2 = yr_end_d.isoformat()

            with year_state_lock:
                if yr not in year_logged_started:
                    year_logged_started.add(yr)
                    logger.info(
                        "=== Coordinated Year %d (%s..%s) starting across regions=[%s] sources=[%s] ===",
                        yr, yr_d1, yr_d2, region_label, ",".join(selected_sources),
                    )

            for st in clean_states:
                if stop_event.is_set() or (hours > 0 and time.monotonic() >= deadline):
                    break
                if src == "inaturalist" or "inaturalist" not in selected_sources:
                    logger.info(
                        "=== Coordinated Slice region=%s year=%d (%s..%s) sources=[%s] ===",
                        st or "ALL_US",
                        yr,
                        yr_d1,
                        yr_d2,
                        ",".join(selected_sources),
                    )
                added_slice = _harvest_one_source_slice(src, st, yr_d1, yr_d2)
                if added_slice > 0 and not stop_event.is_set():
                    check_rain = False
                    with year_state_lock:
                        year_obs_since_rain_chk[yr] = year_obs_since_rain_chk.get(yr, 0) + added_slice
                        if year_obs_since_rain_chk[yr] >= 2500:
                            year_obs_since_rain_chk[yr] = 0
                            check_rain = True
                    if check_rain:
                        mid_pending = _count_pending_rainfall_for_years(db, [yr])
                        if mid_pending >= 15_000 and _enqueue_rainfall(yr, is_end_of_year=False, limit=50_000):
                            logger.info(
                                "[Consumer:Rainfall] Queued async mid-year %d pass (%d pending obs; producers continuing unobstructed).",
                                yr,
                                mid_pending,
                            )

            if stop_event.is_set():
                break

            all_done_for_yr = False
            with year_state_lock:
                year_completed_sources.setdefault(yr, set()).add(src)
                if len(year_completed_sources[yr]) >= len(selected_sources):
                    all_done_for_yr = True
            if all_done_for_yr:
                _enqueue_rainfall(yr, is_end_of_year=True, limit=100_000)
                with counters_lock:
                    totals["years"] += 1

    try:
        src_threads = [
            threading.Thread(target=_source_worker, args=(src,), name=f"coord-src-{src}")
            for src in selected_sources
        ]
        for st_t in src_threads:
            st_t.start()
        for st_t in src_threads:
            st_t.join()

        sweep_done.set()
        work_available.set()
        rain_queue.put(None)
        for w in consumers:
            w.join(timeout=180.0 if not stop_event.is_set() else 20.0)

        # Final stats refresh on exit
        if totals["cycles"] > 0:
            with _try_file_lock(stats_lock_path) as got_stats_lock:
                if got_stats_lock:
                    try:
                        s_res = compute_all_stats(db)
                        logger.info(
                            "[Shutdown flush] Stats refreshed: %d species substrate rows, %d rainfall×phenology rows",
                            s_res.species_substrate_rows,
                            s_res.species_rainfall_phenology_rows,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Final stats error: %s", exc)
    finally:
        stop_event.set()
        sweep_done.set()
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
        if activity_path.exists():
            try:
                activity_path.unlink()
            except OSError:
                pass

    elapsed = time.monotonic() - start_ts
    logger.info(
        "Overnight runner stopped (%s): %d cycles (%d years) in %.1f min | "
        "+%d obs, +%d notes, +%d photos, +%d gNATSGO, +%d rainfall | pruned %.2f GB",
        stop_reason,
        totals["cycles"],
        totals["years"],
        elapsed / 60.0,
        totals["obs"],
        totals["notes"],
        totals["photos"],
        totals["gnatsgo"],
        totals["rain"],
        totals["pruned_bytes"] / (1024**3),
    )
    return CoordinatedSummary(
        years_completed=totals["years"],
        cycles_completed=totals["cycles"],
        total_obs_ingested=totals["obs"],
        total_notes_classified=totals["notes"],
        total_photos_classified=totals["photos"],
        total_gnatsgo_enriched=totals["gnatsgo"],
        total_rainfall_enriched=totals["rain"],
        files_pruned=totals["pruned_files"],
        bytes_freed=totals["pruned_bytes"],
        elapsed_seconds=round(elapsed, 2),
        stop_reason=stop_reason,
    )
