"""Local web explorer & JSON API for browsing the plant-ag-enet SQLite database.

Zero external web-framework dependencies (uses Python stdlib `http.server` + SQLite).
Supports:
  - Database overview KPIs & hierarchical substrate breakdown
  - Searchable/filterable species directory with substrate, gNATSGO & rainfall details
  - Upper-level taxonomic aggregation (Family and Genus rollups with drill-down)
  - Observation & photo gallery browser with substrate, phenology, soil & rainfall metadata
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from plant_ag_enet.coordinator import plan_auto_states, weather_cache_size_bytes
from plant_ag_enet.db.schema import Database
from plant_ag_enet.ingest.coverage import get_db_date_coverage_summary
from plant_ag_enet.stats.outliers import compute_outliers, save_outlier_review
from plant_ag_enet.taxonomy import SUBSTRATE_SPECS
from plant_ag_enet.us_map import US_MAP_VIEWBOX, US_STATE_SVG

DEFAULT_HARVESTER_CONFIG: dict[str, Any] = {
    "source": "inaturalist",
    "hours": 720.0,  # 30 days (1 month)
    "max_cycles": None,
    "d1": "2025-05-01",
    "d2": "2025-09-30",
    "state": "",
    "user_login": "",
    "seinet_collid": 102,
    "npn_species_ids": "",
    "phenology_only": True,
    "order": "desc",
    "batch_size": 200,
    "enrich_limit": 200,
    "photo_provider": "cnn",
    "gnatsgo_interval": 0.45,
    "rainfall_every": 10,
    "stats_every": 2,
    "cycle_sleep": 2.0,
}

SOURCE_DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    "coordinated": {
        **DEFAULT_HARVESTER_CONFIG,
        "source": "coordinated",
        "hours": 720.0,
        "states": "",
        "auto_states": True,
        "start_year": 2018,
        "end_year": 2025,
        "sources": ["inaturalist", "seinet", "blm_aim", "usa_npn"],
        "max_obs_per_year": 5000,
        "batch_size": 200,
        "photo_provider": "cnn",
        "seinet_collid": 102,
        "phenology_only": True,
        "prune_rasters": True,
    },
    "inaturalist": dict(DEFAULT_HARVESTER_CONFIG),
    "seinet": {
        **DEFAULT_HARVESTER_CONFIG,
        "source": "seinet",
        "d1": "2002-01-01",
        "d2": "2026-12-31",
        "batch_size": 200,
        "enrich_limit": 200,
        "seinet_collid": 102,
        "photo_provider": "skip",
        "phenology_only": False,
        "cycle_sleep": 1.5,
    },
    "blm_aim": {
        **DEFAULT_HARVESTER_CONFIG,
        "source": "blm_aim",
        "d1": "2011-01-01",
        "d2": "2026-12-31",
        "batch_size": 20,  # plots per cycle (~300-600 species obs)
        "enrich_limit": 300,
        "photo_provider": "skip",
        "phenology_only": False,
        "cycle_sleep": 1.5,
    },
    "usa_npn": {
        **DEFAULT_HARVESTER_CONFIG,
        "source": "usa_npn",
        "d1": "2025-05-01",
        "d2": "2025-09-30",
        "batch_size": 500,
        "enrich_limit": 500,
        "npn_species_ids": "",
        "photo_provider": "skip",
        "phenology_only": False,
        "cycle_sleep": 1.5,
    },
}

HARVESTER_SOURCE_FILES: dict[str, tuple[str, str]] = {
    "coordinated": ("harvester_coordinated.log", "harvester_coordinated.pid"),
    "inaturalist": ("overnight_summer.log", "overnight_summer.pid"),
    "seinet": ("harvester_seinet.log", "harvester_seinet.pid"),
    "blm_aim": ("harvester_blm_aim.log", "harvester_blm_aim.pid"),
    "usa_npn": ("harvester_usa_npn.log", "harvester_usa_npn.pid"),
}

_RE_START = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] Starting overnight batch runner \((.+)\)$"
)
_RE_START_HOURS = re.compile(r"hours=([0-9.]+)")
_RE_START_BASE_SP = re.compile(r"baseline_species=(\d+)")
_RE_START_REGIONS = re.compile(r"regions=([A-Z_,]+)")
_RE_START_SOURCES = re.compile(r"sources=([a-z_,]+)")
_RE_START_YEARS = re.compile(r"years=(\d+)\.\.(\d+)")
_RE_CYCLE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] --- Cycle (\d+) starting ---")
_RE_COORD_YEAR = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] === Coordinated Year (\d+) ")
_RE_COORD_SLICE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[INFO\] === Coordinated Slice region=([A-Z_]+) year=(\d+) \(([^)]+)\) sources=\[([^\]]+)\] ==="
)
_RE_INGEST_OBS = re.compile(
    r"\[Cycle \d+\] (?:iNat(?: \([^)]+\))?|SEINet \([^)]+\)|BLM AIM(?: \([^)]+\))?: \d+ plots ->|USA-NPN \([^)]+\)): \+(\d+) obs"
)
_RE_INGEST_DETAIL = re.compile(
    r"\[Cycle \d+\] (iNat|SEINet|BLM AIM|USA-NPN)(?: \(([^)]+)\))?:"
)
_RE_NOTES = re.compile(r"\[(?:Cycle \d+|Consumer:ML)\] Notes substrate: (\d+)/")
_RE_PHOTOS = re.compile(r"\[(?:Cycle \d+|Consumer:ML)\] Photo substrate \([^)]+\): (\d+)/")
_RE_GNATSGO = re.compile(r"\[(?:Cycle \d+|Consumer:gNATSGO)\](?: gNATSGO:)? \+(\d+) enriched")
_RE_GNATSGO_HYBRID = re.compile(r"\((\d+) cache,\s*(\d+) cog,\s*(\d+) sda_fallback")
_RE_GNATSGO_LEGACY = re.compile(r"\((\d+) cache hits")
_RE_LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b")
_RE_PHOTOS_PAIR = re.compile(r"\[(?:Cycle \d+|Consumer:ML)\] Photo substrate \([^)]+\): (\d+)/(\d+)")
_RE_NOTES_PAIR = re.compile(r"\[(?:Cycle \d+|Consumer:ML)\] Notes substrate: (\d+)/(\d+)")
_RE_RAIN = re.compile(
    r"\[(?:Cycle \d+|Consumer:Rainfall|Shutdown flush)\] Radar\+GridMET(?: batch)?(?: \(year=\d+\))?: \+(\d+) CONUS, \+(\d+) AK/HI/PR"
)
_RE_STATS = re.compile(r"Stats refreshed: (\d+) species substrate rows, (\d+) rainfall×phenology rows")
_RE_PRUNE = re.compile(r"\[Prune\] Pruned year (\d+) rasters: (\d+) files, ([0-9.]+) GB freed")
_RE_PROGRESS = re.compile(
    r"\[Cycle (\d+)\] Progress: total_obs_added=\+(\d+), new_species_added=\+(\d+), db_species=(\d+), db_obs=(\d+)"
)
_RE_STOPPED = re.compile(r"Overnight runner stopped \(([^)]+)\): (.+)$")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _tail_lines(path: Path, max_lines: int = 160, max_bytes: int = 2_097_152) -> list[str]:
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        read_bytes = min(size, max_bytes)
        with path.open("rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            chunk = fh.read().decode("utf-8", errors="replace")
        lines = [ln.rstrip("\r") for ln in chunk.splitlines()]
        if size > read_bytes and lines:
            lines = lines[1:]  # drop partial first line
        return lines[-max(1, max_lines) :] if max_lines > 0 else lines
    except OSError:
        return []


def _downsample_series(points: list[dict[str, Any]], max_points: int = 120) -> list[dict[str, Any]]:
    if len(points) <= max_points:
        return points
    step = (len(points) - 1) / (max_points - 1)
    indices = sorted({round(i * step) for i in range(max_points - 1)} | {len(points) - 1})
    return [points[i] for i in indices]


def _is_flock_held(lock_path: Path) -> bool:
    """Return True if another process currently holds an exclusive flock on `lock_path`."""
    if not lock_path.exists():
        return False
    try:
        with lock_path.open("r+b") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
    except OSError:
        return False


def _parse_log_epoch(line: str) -> float | None:
    m = _RE_LOG_TS.match(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def _parse_run_metrics(lines: list[str]) -> dict[str, Any]:
    """Parse live counters and chart time-series from the most recent run inside the log."""
    start_idx = 0
    started_at_log: str | None = None
    planned_hours: float | None = None
    baseline_species: int | None = None
    planned_regions: list[str] = []
    active_sources: list[str] = []
    planned_years: str | None = None
    for idx, ln in enumerate(lines):
        m = _RE_START.match(ln)
        if m:
            start_idx = idx
            started_at_log = m.group(1)
            meta = m.group(2)
            mh = _RE_START_HOURS.search(meta)
            planned_hours = float(mh.group(1)) if mh else None
            mb = _RE_START_BASE_SP.search(meta)
            baseline_species = int(mb.group(1)) if mb else None
            mr = _RE_START_REGIONS.search(meta)
            planned_regions = [r.strip() for r in mr.group(1).split(",") if r.strip()] if mr else []
            ms = _RE_START_SOURCES.search(meta)
            active_sources = [s.strip() for s in ms.group(1).split(",") if s.strip()] if ms else []
            my = _RE_START_YEARS.search(meta)
            planned_years = f"{my.group(1)}–{my.group(2)}" if my else None

    run_lines = lines[start_idx:]
    cycles = 0
    obs_added = 0
    photos_classified = 0
    notes_classified = 0
    gnatsgo_enriched = 0
    rainfall_enriched = 0
    species_count: int | None = None
    first_seen_species: int | None = baseline_species
    new_species_added = 0
    rain_pheno_rows: int | None = None
    last_cycle_at: str | None = None
    stopped_summary: str | None = None
    current_year: int | None = None
    pruned_gb: float = 0.0
    active_region: str | None = planned_regions[0] if planned_regions else None
    active_data_label: str | None = None
    last_source_tag: str | None = None
    completed_regions_in_year: list[str] = []

    src_pretty = {
        "inaturalist": "iNat",
        "seinet": "SEINet",
        "blm_aim": "BLM AIM",
        "usa_npn": "USA-NPN",
    }

    series_by_cycle: dict[int, dict[str, Any]] = {}
    cur_cycle = 0
    cur_ts = started_at_log or ""
    has_explicit_progress = False
    raw_events: list[dict[str, Any]] = []
    last_ts_by_lane: dict[str, float] = {}
    last_ingest_by_src: dict[str, tuple[float, bool]] = {}
    slice_sources_expected: list[str] = []
    slice_sources_exhausted: set[str] = set()
    slice_started_epoch: float | None = None
    slice_all_done_epoch: float | None = None
    last_rain_epoch: float | None = None
    start_epoch = _parse_log_epoch(run_lines[0]) if run_lines else None
    last_epoch: float | None = start_epoch

    def _push_event(
        ts_val: float | None,
        lane: str,
        label: str,
        detail: str,
        *,
        default_dur: float = 2.0,
        exact_start: float | None = None,
        use_prev_delta: bool = False,
        max_dur: float = 55.0,
        obs_cnt: int = 0,
        source_tag: str = "",
        kind: str = "active",
    ) -> None:
        if ts_val is None:
            return
        dur = default_dur
        if exact_start is not None and 0.4 <= (ts_val - exact_start) <= max_dur:
            dur = ts_val - exact_start
        elif use_prev_delta:
            prev = last_ts_by_lane.get(lane)
            if prev is not None and 0.4 <= (ts_val - prev) <= max_dur:
                dur = ts_val - prev
        last_ts_by_lane[lane] = ts_val
        raw_events.append(
            {
                "ts": round(ts_val, 3),
                "dur": round(max(0.6, dur), 2),
                "lane": lane,
                "label": label,
                "detail": detail,
                "obs": obs_cnt,
                "src": source_tag,
                "kind": kind,
            }
        )

    for ln in run_lines:
        ln_epoch = _parse_log_epoch(ln)
        if ln_epoch is not None:
            last_epoch = ln_epoch
        if m := _RE_CYCLE.match(ln):
            cur_ts = m.group(1)
            last_cycle_at = cur_ts
            cur_cycle = int(m.group(2))
            cycles = max(cycles, cur_cycle)
        elif m := _RE_COORD_YEAR.match(ln):
            cur_ts = m.group(1)
            last_cycle_at = cur_ts
            current_year = int(m.group(2))
            completed_regions_in_year = []
            srcs_lbl = " + ".join(src_pretty.get(s, s) for s in active_sources) if active_sources else "All Sources"
            active_data_label = f"{current_year} · {srcs_lbl}"
        elif m := _RE_COORD_SLICE.match(ln):
            cur_ts = m.group(1)
            last_cycle_at = cur_ts
            prev_reg = active_region
            active_region = m.group(2)
            if prev_reg and prev_reg != active_region and prev_reg not in completed_regions_in_year:
                completed_regions_in_year.append(prev_reg)
            current_year = int(m.group(3))
            slice_srcs = [s.strip() for s in m.group(5).split(",") if s.strip()]
            slice_sources_expected = list(slice_srcs)
            slice_sources_exhausted = set()
            slice_started_epoch = ln_epoch
            slice_all_done_epoch = None
            srcs_lbl = " + ".join(src_pretty.get(s, s) for s in slice_srcs)
            active_data_label = f"{current_year} · {srcs_lbl}"
        elif m := _RE_INGEST_OBS.search(ln):
            n_ing = int(m.group(1))
            obs_added += n_ing
            md = _RE_INGEST_DETAIL.search(ln)
            if md:
                last_source_tag = md.group(1)
                detail_inner = md.group(2) or ""
                if detail_inner:
                    # Extract optional 2-letter state from detail string like "CO 2019-01-01..2019-12-31"
                    toks = detail_inner.split()
                    for tok in toks:
                        if len(tok) == 2 and tok.isalpha() and tok.isupper() and tok != "US":
                            active_region = tok
                            break
                yr_prefix = f"{current_year} · " if current_year else ""
                active_data_label = f"{yr_prefix}{last_source_tag} ({detail_inner})" if detail_inner else f"{yr_prefix}{last_source_tag}"
                lane_id = {
                    "iNat": "inat",
                    "SEINet": "seinet",
                    "BLM AIM": "blm_aim",
                    "USA-NPN": "usa_npn",
                }.get(last_source_tag, "usa_npn")
                ev_lbl = f"+{n_ing}"
                is_exh = "exhausted=True" in ln
                src_key_norm = {"iNat": "inaturalist", "SEINet": "seinet", "BLM AIM": "blm_aim", "USA-NPN": "usa_npn"}.get(last_source_tag, "")
                if is_exh and src_key_norm:
                    slice_sources_exhausted.add(src_key_norm)
                    if slice_sources_expected and all(s in slice_sources_exhausted for s in slice_sources_expected):
                        slice_all_done_epoch = ln_epoch
                # Insert explicit 1.2s rate-limit sleep block between rapid consecutive non-iNat producer cycles
                # (iNat enforces 1.05s politeness internally without an extra 1.2s post-batch sleep)
                prev_src = last_ingest_by_src.get(last_source_tag)
                ev_exact_start: float | None = None
                if (
                    last_source_tag != "iNat"
                    and ln_epoch is not None
                    and prev_src is not None
                    and not prev_src[1]
                    and 1.6 <= (ln_epoch - prev_src[0]) <= 60.0
                ):
                    sleep_end = prev_src[0] + 1.2
                    raw_events.append(
                        {
                            "ts": round(sleep_end, 3),
                            "dur": 1.2,
                            "lane": lane_id,
                            "label": "Sleep 1.2s",
                            "detail": f"{last_source_tag} inter-batch rate-limit sleep (1.2s)",
                            "obs": 0,
                            "src": last_source_tag,
                            "kind": "sleep",
                        }
                    )
                    ev_exact_start = sleep_end
                elif (
                    prev_src is not None
                    and ln_epoch is not None
                    and 0.4 <= (ln_epoch - prev_src[0]) <= 15.0
                ):
                    ev_exact_start = prev_src[0]
                elif slice_started_epoch is not None and ln_epoch is not None and 0.4 <= (ln_epoch - slice_started_epoch) <= 15.0:
                    ev_exact_start = slice_started_epoch
                if ln_epoch is not None:
                    last_ingest_by_src[last_source_tag] = (ln_epoch, is_exh)
                _push_event(
                    ln_epoch,
                    lane_id,
                    ev_lbl,
                    f"{last_source_tag} ({detail_inner}): +{n_ing} obs",
                    default_dur=2.6 if lane_id == "inat" else 2.2,
                    exact_start=ev_exact_start,
                    max_dur=55.0,
                    obs_cnt=n_ing,
                    source_tag=last_source_tag,
                )
            if cur_cycle > 0 and not has_explicit_progress:
                series_by_cycle[cur_cycle] = {
                    "cycle": cur_cycle,
                    "ts": cur_ts[11:16] if len(cur_ts) >= 16 else cur_ts,
                    "obs_added": obs_added,
                    "new_species_added": new_species_added,
                }
        elif m := _RE_NOTES.search(ln):
            n_notes = int(m.group(1))
            notes_classified += n_notes
            mp = _RE_NOTES_PAIR.search(ln)
            tot_n = int(mp.group(2)) if mp else n_notes
            _push_event(
                ln_epoch,
                "ml_notes",
                f"Notes {n_notes}/{tot_n}",
                f"Notes/Habitat ML classified {n_notes}/{tot_n} records",
                default_dur=1.4,
            )
        elif m := _RE_PHOTOS.search(ln):
            n_ph = int(m.group(1))
            photos_classified += n_ph
            mp = _RE_PHOTOS_PAIR.search(ln)
            tot_p = int(mp.group(2)) if mp else n_ph
            if tot_p > 0 and (n_ph > 0 or tot_p > 1):
                est_dur = max(1.0, min(14.0, tot_p / 32.0))
                _push_event(
                    ln_epoch,
                    "ml_gpu",
                    f"CNN {n_ph}/{tot_p}",
                    f"Photo Net + MPS GPU (ConvNeXt+DINOv2): {n_ph}/{tot_p} classified",
                    default_dur=est_dur,
                    max_dur=16.0,
                )
        elif m := _RE_GNATSGO.search(ln):
            n_soil = int(m.group(1))
            gnatsgo_enriched += n_soil
            mh = _RE_GNATSGO_HYBRID.search(ln)
            if mh:
                c_hit, cog_hit, sda_fb = int(mh.group(1)), int(mh.group(2)), int(mh.group(3))
                if cog_hit > 0 or c_hit > 0:
                    _push_event(
                        ln_epoch,
                        "gnatsgo_cog",
                        f"COG {cog_hit}" if cog_hit > 0 else f"Cache {c_hit}",
                        f"gNATSGO 10m COG/Cache: {cog_hit} COG interior, {c_hit} point-cache hits (+{n_soil} total)",
                        default_dur=1.0,
                    )
                if sda_fb > 0:
                    _push_event(
                        ln_epoch,
                        "gnatsgo_sda",
                        f"SDA {sda_fb}",
                        f"gNATSGO SDA Vector Fallback: {sda_fb} boundary/STATSGO2/retired points",
                        default_dur=max(1.0, min(6.0, sda_fb / 18.0)),
                    )
            else:
                ml = _RE_GNATSGO_LEGACY.search(ln)
                c_hit = int(ml.group(1)) if ml else 0
                uncached = max(0, n_soil - c_hit)
                if c_hit > 0 and uncached == 0:
                    _push_event(
                        ln_epoch,
                        "gnatsgo_cog",
                        f"Cache {c_hit}",
                        f"gNATSGO SQLite point cache: {c_hit}/{n_soil} hits",
                        default_dur=0.8,
                    )
                else:
                    if c_hit > 0:
                        _push_event(
                            ln_epoch,
                            "gnatsgo_cog",
                            f"Cache {c_hit}",
                            f"gNATSGO point cache hits: {c_hit}",
                            default_dur=0.8,
                        )
                    _push_event(
                        ln_epoch,
                        "gnatsgo_sda",
                        f"SDA +{uncached or n_soil}",
                        f"gNATSGO SDA batch: +{n_soil} enriched ({c_hit} cache hits, {uncached} SDA)",
                        default_dur=max(1.2, min(6.0, (uncached or n_soil) / 30.0)),
                    )
        elif m := _RE_RAIN.search(ln):
            n_rain = int(m.group(1)) + int(m.group(2))
            rainfall_enriched += n_rain
            last_rain_epoch = ln_epoch
            if len(planned_regions) > 1:
                active_region = ",".join(planned_regions)
            yr_prefix = f"{current_year} · " if current_year else ""
            active_data_label = f"{yr_prefix}Radar + GridMET Rainfall"
            _push_event(
                ln_epoch,
                "rainfall",
                f"Rain +{n_rain:,}",
                f"Radar+GridMET batch ({yr_prefix.strip(' ·')}): +{m.group(1)} CONUS, +{m.group(2)} AK/HI/PR",
                default_dur=4.5,
                exact_start=slice_all_done_epoch,
                max_dur=60.0,
            )
        elif m := _RE_PRUNE.search(ln):
            pruned_gb += float(m.group(3))
            active_data_label = f"Pruned {m.group(1)} Rasters ({m.group(3)} GB freed)"
            _push_event(
                ln_epoch,
                "rainfall",
                f"Prune {m.group(3)}GB",
                f"Pruned year {m.group(1)} rasters: {m.group(2)} files, {m.group(3)} GB freed",
                default_dur=2.0,
            )
        elif m := _RE_STATS.search(ln):
            species_count = int(m.group(1))
            rain_pheno_rows = int(m.group(2))
            _push_event(
                ln_epoch,
                "rainfall",
                "Stats",
                f"Species stats refreshed ({species_count:,} substrate rows, {rain_pheno_rows:,} rain×pheno rows)",
                default_dur=3.5,
                exact_start=last_rain_epoch,
                max_dur=60.0,
            )
            if first_seen_species is None:
                first_seen_species = species_count
            if not has_explicit_progress and first_seen_species is not None:
                new_species_added = max(0, species_count - first_seen_species)
                if cur_cycle > 0:
                    series_by_cycle[cur_cycle] = {
                        "cycle": cur_cycle,
                        "ts": cur_ts[11:16] if len(cur_ts) >= 16 else cur_ts,
                        "obs_added": obs_added,
                        "new_species_added": new_species_added,
                    }
        elif m := _RE_PROGRESS.search(ln):
            has_explicit_progress = True
            if len(ln) >= 19 and ln[4] == "-" and ln[7] == "-":
                cur_ts = ln[:19]
                last_cycle_at = cur_ts
            c_num = int(m.group(1))
            obs_added = int(m.group(2))
            new_species_added = int(m.group(3))
            species_count = int(m.group(4))
            cycles = max(cycles, c_num)
            series_by_cycle[c_num] = {
                "cycle": c_num,
                "ts": cur_ts[11:16] if len(cur_ts) >= 16 else cur_ts,
                "obs_added": obs_added,
                "new_species_added": new_species_added,
            }
        elif m := _RE_STOPPED.search(ln):
            stopped_summary = f"{m.group(1)}: {m.group(2)}"

    ordered_series = [series_by_cycle[k] for k in sorted(series_by_cycle)]
    if ordered_series:
        ordered_series = [
            {"cycle": 0, "ts": (started_at_log[11:16] if started_at_log and len(started_at_log) >= 16 else "0"), "obs_added": 0, "new_species_added": 0},
            *_downsample_series(ordered_series, max_points=120),
        ]

    now_epoch = time.time()
    ref_end = now_epoch if (last_epoch is None or (now_epoch - last_epoch) < 600) else last_epoch
    obs_60s = sum(int(e["obs"]) for e in raw_events if e["obs"] > 0 and (ref_end - e["ts"]) <= 60.0)
    obs_5m = sum(int(e["obs"]) for e in raw_events if e["obs"] > 0 and (ref_end - e["ts"]) <= 300.0)
    inat_5m = sum(
        int(e["obs"])
        for e in raw_events
        if e["obs"] > 0 and e["src"] == "iNat" and (ref_end - e["ts"]) <= 300.0
    )
    inat_req_5m = sum(
        1
        for e in raw_events
        if e["kind"] != "sleep" and e["src"] == "iNat" and (ref_end - e["ts"]) <= 300.0
    )
    run_span_s = max(1.0, (ref_end - start_epoch)) if start_epoch is not None else None
    rates = {
        "obs_per_s_60s": round(obs_60s / 60.0, 2),
        "obs_per_s_5m": round(obs_5m / 300.0, 2),
        "inat_per_s_5m": round(inat_5m / 300.0, 2),
        "inat_req_per_day_5m": round((inat_req_5m / 300.0) * 86400.0),
        "obs_per_s_run": round(obs_added / run_span_s, 2) if run_span_s is not None else None,
        "obs_60s": obs_60s,
        "obs_5m": obs_5m,
        "inat_5m": inat_5m,
    }
    ev_ref = last_epoch if last_epoch is not None else now_epoch
    recent_events = [
        e for e in raw_events[-140:] if (ev_ref - e["ts"]) <= 180.0
    ][-90:]

    all_slice_sources_done = bool(
        slice_sources_expected
        and all(s in slice_sources_exhausted for s in slice_sources_expected)
        and (last_rain_epoch is None or (slice_started_epoch is not None and last_rain_epoch < slice_started_epoch))
    )

    return {
        "started_at_log": started_at_log,
        "server_now_ts": round(now_epoch, 3),
        "last_event_ts": round(last_epoch, 3) if last_epoch is not None else None,
        "rates": rates,
        "recent_events": recent_events,
        "slice_all_exhausted": all_slice_sources_done,
        "last_ingest_sources": {
            k: {"ts": round(v[0], 3), "exhausted": v[1]} for k, v in last_ingest_by_src.items()
        },
        "planned_hours": planned_hours,
        "planned_regions": planned_regions,
        "planned_years": planned_years,
        "active_region": active_region,
        "completed_regions_in_year": completed_regions_in_year,
        "active_sources": active_sources,
        "active_data_label": active_data_label,
        "cycles": cycles,
        "obs_added": obs_added,
        "new_species_added": new_species_added,
        "notes_classified": notes_classified,
        "photos_classified": photos_classified,
        "gnatsgo_enriched": gnatsgo_enriched,
        "rainfall_enriched": rainfall_enriched,
        "species_count": species_count,
        "rain_pheno_rows": rain_pheno_rows,
        "current_year": current_year,
        "pruned_gb": round(pruned_gb, 2),
        "last_cycle_at": last_cycle_at,
        "stopped_summary": stopped_summary,
        "series": ordered_series,
    }


class HarvesterController:
    """Thread-safe controller for starting, stopping, and monitoring `run-overnight` for one source."""

    def __init__(
        self,
        db_path: Path,
        *,
        source: str = "inaturalist",
        log_file: Path | None = None,
        pid_file: Path | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.source = source if source in SOURCE_DEFAULT_CONFIGS else "inaturalist"
        self.db_path = Path(db_path).resolve()
        data_dir = self.db_path.parent
        default_log, default_pid = HARVESTER_SOURCE_FILES[self.source]
        self.log_file = (Path(log_file) if log_file else data_dir / default_log).resolve()
        self.pid_file = (Path(pid_file) if pid_file else data_dir / default_pid).resolve()
        self.pause_file = self.pid_file.with_suffix(".pause")
        self.cwd = Path(cwd).resolve() if cwd else self.db_path.parent.parent
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._started_mono: float | None = None
        self._started_iso: str | None = None
        self._stopping: bool = False
        self._config: dict[str, Any] = dict(SOURCE_DEFAULT_CONFIGS[self.source])
        self._log_stat_key: tuple[int, int] | None = None
        self._log_cached_lines: list[str] = []
        self._log_cached_metrics: dict[str, Any] | None = None
        self._inat_cap_cache: tuple[float, int, float | None] = (0.0, 0, None)

    def _check_inat_24h_cap(self, cap: int = 9000) -> tuple[int, float | None]:
        """Return `(count_last_24h, eta_seconds_until_below_cap)` cached for 10s."""
        now_m = time.monotonic()
        ts_c, cnt_c, eta_c = self._inat_cap_cache
        if (now_m - ts_c) < 10.0:
            return (cnt_c, eta_c)
        now_wall = time.time()
        cutoff = now_wall - 86400.0
        cnt = 0
        eta: float | None = None
        if self.db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=2.0)
                try:
                    rows = conn.execute(
                        """
                        SELECT requested_at
                        FROM api_request_log
                        WHERE api_name = 'inaturalist' AND requested_at >= ?
                        ORDER BY requested_at ASC
                        """,
                        (cutoff,),
                    ).fetchall()
                    cnt = len(rows)
                    if cnt >= cap:
                        excess_idx = min(cnt - 1, cnt - cap)
                        eta = max(1.0, (float(rows[excess_idx][0]) + 86400.0) - now_wall)
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
        self._inat_cap_cache = (now_m, cnt, eta)
        return (cnt, eta)

    def _read_pid_file(self) -> int | None:
        if not self.pid_file.exists():
            return None
        try:
            raw = self.pid_file.read_text(encoding="utf-8").strip()
            pid = int(raw)
            if _pid_alive(pid):
                return pid
            # Clean up stale PID file for already-exited run
            try:
                self.pid_file.unlink()
            except OSError:
                pass
            return None
        except (OSError, ValueError):
            return None

    def _live_pid(self) -> int | None:
        # Always reap our child Popen FIRST so exited runs never linger as zombies
        proc_alive = False
        if self._proc is not None:
            if self._proc.poll() is None:
                proc_alive = True
            else:
                self._proc = None

        pid = self._read_pid_file()
        if pid is not None:
            return pid
        if proc_alive and self._proc is not None:
            return self._proc.pid
        return None

    def _sanitize_config(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        cfg = dict(SOURCE_DEFAULT_CONFIGS[self.source])
        cfg["source"] = self.source
        if not raw:
            return cfg
        if "hours" in raw and raw["hours"] not in (None, ""):
            cfg["hours"] = max(0.01, min(2160.0, float(raw["hours"])))
        if "max_cycles" in raw and raw["max_cycles"] not in (None, ""):
            cfg["max_cycles"] = max(1, min(100_000, int(raw["max_cycles"])))
        if "d1" in raw:
            cfg["d1"] = str(raw["d1"] or "").strip()[:10]
        if "d2" in raw:
            cfg["d2"] = str(raw["d2"] or "").strip()[:10]
        if "state" in raw:
            cfg["state"] = str(raw["state"] or "").strip().upper()[:2]
        if "user_login" in raw:
            raw_u = str(raw["user_login"] or "").strip().lstrip("@")
            cfg["user_login"] = re.sub(r"[^A-Za-z0-9_.-]", "", raw_u)[:64]
        if "seinet_collid" in raw and raw["seinet_collid"] not in (None, ""):
            cfg["seinet_collid"] = max(1, min(100_000, int(raw["seinet_collid"])))
        if "npn_species_ids" in raw:
            raw_ids = str(raw["npn_species_ids"] or "")
            cleaned_ids = [tok for tok in re.split(r"[\s,]+", raw_ids.strip()) if tok.isdigit()]
            cfg["npn_species_ids"] = ",".join(cleaned_ids[:50])
        if "phenology_only" in raw:
            cfg["phenology_only"] = bool(raw["phenology_only"])
        if "order" in raw and str(raw["order"]) in ("asc", "desc"):
            cfg["order"] = str(raw["order"])
        if "batch_size" in raw and raw["batch_size"] not in (None, ""):
            cfg["batch_size"] = max(1, min(500, int(raw["batch_size"])))
        if "enrich_limit" in raw and raw["enrich_limit"] not in (None, ""):
            cfg["enrich_limit"] = max(1, min(1000, int(raw["enrich_limit"])))
        if "photo_provider" in raw and str(raw["photo_provider"]) in {
            "auto", "cnn", "gemini", "anthropic", "openai", "mlx", "heuristic", "skip"
        }:
            cfg["photo_provider"] = str(raw["photo_provider"])
        if "gnatsgo_interval" in raw and raw["gnatsgo_interval"] not in (None, ""):
            cfg["gnatsgo_interval"] = max(0.1, min(10.0, float(raw["gnatsgo_interval"])))
        if "rainfall_every" in raw and raw["rainfall_every"] not in (None, ""):
            cfg["rainfall_every"] = max(1, min(200, int(raw["rainfall_every"])))
        if "stats_every" in raw and raw["stats_every"] not in (None, ""):
            cfg["stats_every"] = max(1, min(100, int(raw["stats_every"])))
        if "cycle_sleep" in raw and raw["cycle_sleep"] not in (None, ""):
            cfg["cycle_sleep"] = max(0.5, min(300.0, float(raw["cycle_sleep"])))
        if "states" in raw:
            raw_st = str(raw["states"] or "")
            cleaned_st = [
                re.sub(r"[^A-Za-z]", "", tok).upper()[:2]
                for tok in re.split(r"[\s,]+", raw_st.strip())
                if tok.strip()
            ]
            cfg["states"] = ",".join(st for st in cleaned_st if len(st) == 2)
        if "start_year" in raw and raw["start_year"] not in (None, ""):
            cfg["start_year"] = max(1900, min(2026, int(raw["start_year"])))
        if "end_year" in raw and raw["end_year"] not in (None, ""):
            cfg["end_year"] = max(1900, min(2026, int(raw["end_year"])))
        if "max_obs_per_year" in raw and raw["max_obs_per_year"] not in (None, ""):
            cfg["max_obs_per_year"] = max(0, min(5_000_000, int(raw["max_obs_per_year"])))
        if "prune_rasters" in raw:
            cfg["prune_rasters"] = bool(raw["prune_rasters"])
        if "auto_states" in raw:
            cfg["auto_states"] = bool(raw["auto_states"])
        if raw.get("sources"):
            valid_src = {"inaturalist", "seinet", "blm_aim", "usa_npn"}
            if isinstance(raw["sources"], str):
                cand = [s.strip().lower() for s in raw["sources"].split(",")]
            elif isinstance(raw["sources"], list):
                cand = [str(s).strip().lower() for s in raw["sources"]]
            else:
                cand = []
            filtered = [s for s in cand if s in valid_src]
            if filtered:
                cfg["sources"] = filtered
        return cfg

    def build_command(self, cfg: dict[str, Any]) -> list[str]:
        if self.source == "coordinated":
            sources_list = cfg.get("sources") or ["inaturalist", "seinet", "blm_aim", "usa_npn"]
            cmd = [
                sys.executable,
                "-m",
                "plant_ag_enet.cli",
                "--db",
                str(self.db_path),
                "run-coordinated",
                "--hours",
                str(cfg["hours"]),
                "--start-year",
                str(cfg.get("start_year", 2018)),
                "--end-year",
                str(cfg.get("end_year", 2025)),
                "--sources",
                ",".join(sources_list) if isinstance(sources_list, list) else str(sources_list),
                "--max-obs-per-year",
                str(cfg.get("max_obs_per_year", 5000)),
                "--batch-size",
                str(cfg["batch_size"]),
                "--photo-provider",
                str(cfg.get("photo_provider", "cnn")),
                "--seinet-collid",
                str(cfg.get("seinet_collid", 102)),
                "--gnatsgo-interval",
                str(cfg["gnatsgo_interval"]),
                "--log-file",
                str(self.log_file),
                "--pid-file",
                str(self.pid_file),
            ]
            if cfg.get("states"):
                cmd.extend(["--states", str(cfg["states"])])
            elif not cfg.get("auto_states", True):
                cmd.append("--no-auto-states")
            if cfg.get("phenology_only"):
                cmd.append("--phenology-only")
            if not cfg.get("prune_rasters", True):
                cmd.append("--no-prune-rasters")
            caffeinate = shutil.which("caffeinate")
            if caffeinate:
                return [caffeinate, "-is", *cmd]
            return cmd

        cmd = [
            sys.executable,
            "-m",
            "plant_ag_enet.cli",
            "--db",
            str(self.db_path),
            "run-overnight",
            "--source",
            str(self.source),
            "--hours",
            str(cfg["hours"]),
            "--order",
            str(cfg["order"]),
            "--batch-size",
            str(cfg["batch_size"]),
            "--enrich-limit",
            str(cfg["enrich_limit"]),
            "--photo-provider",
            str(cfg["photo_provider"] if self.source == "inaturalist" else "skip"),
            "--gnatsgo-interval",
            str(cfg["gnatsgo_interval"]),
            "--rainfall-every",
            str(cfg["rainfall_every"]),
            "--stats-every",
            str(cfg["stats_every"]),
            "--cycle-sleep",
            str(cfg["cycle_sleep"]),
            "--log-file",
            str(self.log_file),
            "--pid-file",
            str(self.pid_file),
        ]
        if cfg.get("max_cycles") is not None:
            cmd.extend(["--max-cycles", str(cfg["max_cycles"])])
        if cfg.get("d1"):
            cmd.extend(["--d1", str(cfg["d1"])])
        if cfg.get("d2"):
            cmd.extend(["--d2", str(cfg["d2"])])
        if cfg.get("state"):
            cmd.extend(["--state", str(cfg["state"])])
        if self.source == "inaturalist" and cfg.get("user_login"):
            cmd.extend(["--user", str(cfg["user_login"])])
        if self.source == "inaturalist" and cfg.get("phenology_only"):
            cmd.append("--phenology-only")
        if self.source == "seinet" and cfg.get("seinet_collid"):
            cmd.extend(["--seinet-collid", str(cfg["seinet_collid"])])
        if self.source == "usa_npn" and cfg.get("npn_species_ids"):
            cmd.extend(["--npn-species-ids", str(cfg["npn_species_ids"])])

        caffeinate = shutil.which("caffeinate")
        if caffeinate:
            return [caffeinate, "-is", *cmd]
        return cmd

    def start(self, overrides: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            existing = self._live_pid()
            if existing is not None:
                return (False, self._status_unlocked(tail_lines=160))

            cfg = self._sanitize_config(overrides)
            cmd = self.build_command(cfg)
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            if self.pause_file.exists():
                try:
                    self.pause_file.unlink()
                except OSError:
                    pass
            log_fh = self.log_file.open("ab")
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.cwd) if self.cwd.exists() else None,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=log_fh,
                    start_new_session=True,
                )
            finally:
                log_fh.close()

            self._config = cfg
            self._started_mono = time.monotonic()
            self._started_iso = datetime.now(UTC).replace(microsecond=0).isoformat()
            self._stopping = False
            return (True, self._status_unlocked(tail_lines=160))

    def stop(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            pid = self._live_pid()
            if self.pause_file.exists():
                try:
                    self.pause_file.unlink()
                except OSError:
                    pass
            if pid is None:
                self._stopping = False
                return (False, self._status_unlocked(tail_lines=160))
            try:
                os.kill(pid, signal.SIGTERM)
                self._stopping = True
            except ProcessLookupError:
                self._stopping = False
                return (False, self._status_unlocked(tail_lines=160))
            return (True, self._status_unlocked(tail_lines=160))

    def pause(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            pid = self._live_pid()
            if pid is None or self._stopping:
                return (False, self._status_unlocked(tail_lines=160))
            self.pause_file.parent.mkdir(parents=True, exist_ok=True)
            self.pause_file.write_text(
                f"{pid}\n{datetime.now(UTC).replace(microsecond=0).isoformat()}\n",
                encoding="utf-8",
            )
            return (True, self._status_unlocked(tail_lines=160))

    def resume(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            pid = self._live_pid()
            was_paused = self.pause_file.exists()
            if was_paused:
                try:
                    self.pause_file.unlink()
                except OSError:
                    pass
            if pid is None:
                return (False, self._status_unlocked(tail_lines=160))
            return (was_paused, self._status_unlocked(tail_lines=160))

    def _status_unlocked(self, *, tail_lines: int = 160) -> dict[str, Any]:
        pid = self._live_pid()
        running = pid is not None
        if not running:
            self._stopping = False
            self._started_mono = None
            if self.pause_file.exists():
                try:
                    self.pause_file.unlink()
                except OSError:
                    pass
        paused = running and self.pause_file.exists()
        all_recent: list[str]
        metrics: dict[str, Any]
        try:
            st = self.log_file.stat()
            stat_key: tuple[int, int] | None = (st.st_size, st.st_mtime_ns)
        except OSError:
            stat_key = None
        if stat_key is not None and stat_key == self._log_stat_key and self._log_cached_metrics is not None:
            all_recent = self._log_cached_lines
            metrics = dict(self._log_cached_metrics)
        else:
            all_recent = _tail_lines(self.log_file, max_lines=0)
            parsed_metrics = _parse_run_metrics(all_recent)
            self._log_stat_key = stat_key
            self._log_cached_lines = all_recent
            self._log_cached_metrics = parsed_metrics
            metrics = dict(parsed_metrics)
        # Always stamp live wall-clock time even on log-cache hits so browser
        # clock-offset sync never drifts/snaps backward while the log is quiet.
        metrics["server_now_ts"] = round(time.time(), 3)
        lines = all_recent[-max(1, tail_lines) :] if all_recent else []
        elapsed: float | None = None
        started_at: str | None = self._started_iso if running else metrics.get("started_at_log")
        if running:
            if self._started_mono is not None:
                elapsed = max(0.0, time.monotonic() - self._started_mono)
            else:
                # Re-attached to an already-running harvester (e.g. after server reload
                # or CLI launch): derive start time from the log header or PID file mtime.
                now_wall = time.time()
                pid_mtime: float | None = None
                try:
                    if self.pid_file.exists():
                        pid_mtime = self.pid_file.stat().st_mtime
                except OSError:
                    pid_mtime = None
                log_start = metrics.get("started_at_log")
                if log_start:
                    try:
                        log_epoch = datetime.strptime(log_start, "%Y-%m-%d %H:%M:%S").timestamp()
                        # Ignore a stale log banner from a previous run if the PID file is much newer.
                        if pid_mtime is None or pid_mtime <= log_epoch + 60.0:
                            elapsed = max(0.0, now_wall - log_epoch)
                            started_at = log_start
                    except ValueError:
                        pass
                if elapsed is None and pid_mtime is not None:
                    elapsed = max(0.0, now_wall - pid_mtime)
                    started_at = datetime.fromtimestamp(pid_mtime).strftime("%Y-%m-%d %H:%M:%S")

        active_tasks: list[dict[str, Any]] = []
        if running and self.source == "coordinated":
            # 1. Prefer exact live per-lane heartbeat written by coordinator.py
            act_file = self.db_path.parent / "harvester_coordinated_activity.json"
            if act_file.exists():
                try:
                    act_data = json.loads(act_file.read_text(encoding="utf-8"))
                    if act_data.get("pid") == pid and isinstance(act_data.get("lanes"), dict):
                        active_tasks = list(act_data["lanes"].values())
                except Exception:  # noqa: BLE001
                    active_tasks = []

            # Enrich an apparently long-running "Fetch iNat" block if the persisted rolling 24h cap is full
            now_wall_chk = time.time()
            for tk in active_tasks:
                if (
                    tk.get("lane") == "inat"
                    and tk.get("kind") != "sleep"
                    and str(tk.get("label") or "").startswith("Fetch iNat")
                    and (now_wall_chk - float(tk.get("started_at") or now_wall_chk)) >= 15.0
                ):
                    n_24h, eta_s = self._check_inat_24h_cap(9000)
                    if n_24h >= 9000:
                        eta_txt = (
                            f"~{eta_s / 3600.0:.1f}h"
                            if eta_s and eta_s >= 3600.0
                            else (f"~{eta_s / 60.0:.0f}m" if eta_s and eta_s >= 60.0 else "<1m")
                        )
                        tk["label"] = f"24h cap ({n_24h:,}/9,000)"
                        tk["detail"] = f"iNat rolling 24h cap reached ({n_24h:,}/9,000 req); resumes in {eta_txt}"
                        tk["kind"] = "sleep"

            # 2. Fallback inference (e.g. live PID started before heartbeat file existed):
            #    always show the real active task (flock-verified raster decoding, stats, sleep, or fetch)
            if not active_tasks:
                now_ts = time.time()
                last_ev_ts = metrics.get("last_event_ts") or now_ts
                cur_yr = metrics.get("current_year")
                cur_reg = metrics.get("active_region") or "US"
                rain_locked = _is_flock_held(self.db_path.parent / "rainfall.lock")
                stats_locked = _is_flock_held(self.db_path.parent / "stats.lock")

                if rain_locked:
                    yr_rng = f"{cur_yr - 1}–{cur_yr}" if cur_yr else "cached"
                    active_tasks.append(
                        {
                            "lane": "rainfall",
                            "label": f"Decoding {yr_rng} rasters",
                            "detail": f"Decoding {yr_rng} MRMS/Stage IV + GridMET cached rasters & enriching rainfall...",
                            "kind": "active",
                            "started_at": last_ev_ts,
                        }
                    )
                elif stats_locked:
                    active_tasks.append(
                        {
                            "lane": "rainfall",
                            "label": "Refreshing stats",
                            "detail": "Recomputing site-deduplicated species soil, substrate & rainfall stats...",
                            "kind": "active",
                            "started_at": last_ev_ts,
                        }
                    )
                elif metrics.get("slice_all_exhausted") and (now_ts - last_ev_ts) >= 2.0:
                    yr_rng = f"{cur_yr - 1}–{cur_yr}" if cur_yr else "cached"
                    active_tasks.append(
                        {
                            "lane": "rainfall",
                            "label": f"Decoding {yr_rng} rasters",
                            "detail": f"Decoding {yr_rng} cached rasters / draining slice ({cur_reg})...",
                            "kind": "active",
                            "started_at": last_ev_ts,
                        }
                    )
                else:
                    # Check whichever producer source is still mid-slice (exhausted=False)
                    ing_map = metrics.get("last_ingest_sources") or {}
                    in_prog = [
                        (src_n, info)
                        for src_n, info in ing_map.items()
                        if not info.get("exhausted")
                    ]
                    if in_prog:
                        src_n, info = max(in_prog, key=lambda kv: kv[1].get("ts", 0))
                        lane_id = {
                            "iNat": "inat",
                            "SEINet": "seinet",
                            "BLM AIM": "blm_aim",
                            "USA-NPN": "usa_npn",
                        }.get(src_n, "usa_npn")
                        age = max(0.0, now_ts - float(info.get("ts") or last_ev_ts))
                        if src_n != "iNat" and age <= 1.35:
                            active_tasks.append(
                                {
                                    "lane": lane_id,
                                    "label": "Sleep 1.2s",
                                    "detail": f"{src_n} inter-batch rate-limit sleep (1.2s)",
                                    "kind": "sleep",
                                    "started_at": float(info.get("ts") or last_ev_ts),
                                }
                            )
                        else:
                            active_tasks.append(
                                {
                                    "lane": lane_id,
                                    "label": f"Fetch {src_n}",
                                    "detail": f"Fetching {src_n} ({cur_reg} {cur_yr or ''})...",
                                    "kind": "active",
                                    "started_at": float(info.get("ts") or last_ev_ts) + (0.0 if src_n == "iNat" else 1.2),
                                }
                            )
                    else:
                        active_tasks.append(
                            {
                                "lane": "inat",
                                "label": f"Slice {cur_reg}",
                                "detail": f"Coordinated slice active ({cur_reg} {cur_yr or ''})...",
                                "kind": "active",
                                "started_at": last_ev_ts,
                            }
                        )
        metrics["active_tasks"] = active_tasks
        return {
            "source": self.source,
            "running": running,
            "paused": paused,
            "stopping": self._stopping if running else False,
            "pid": pid,
            "started_at": started_at,
            "elapsed_seconds": round(elapsed, 1) if elapsed is not None else None,
            "config": dict(self._config),
            "log_file": str(self.log_file),
            "pid_file": str(self.pid_file),
            "metrics": metrics,
            "log_lines": lines,
        }

    def get_status(self, *, tail_lines: int = 160) -> dict[str, Any]:
        with self._lock:
            return self._status_unlocked(tail_lines=tail_lines)


class MultiSourceHarvesterManager:
    """Manages independent HarvesterController instances for iNat, SEINet, BLM AIM, and USA-NPN."""

    def __init__(
        self,
        db_path: Path,
        *,
        overrides: dict[str, HarvesterController] | None = None,
    ) -> None:
        self.controllers: dict[str, HarvesterController] = {
            src: HarvesterController(db_path, source=src)
            for src in HARVESTER_SOURCE_FILES
        }
        if overrides:
            self.controllers.update(overrides)
        self._aux_lock = threading.Lock()
        self._aux_cache: dict[str, Any] | None = None
        self._aux_cache_ts: float = 0.0
        self._aux_cache_ttl_s: float = 120.0
        self._aux_refreshing: bool = False
        self._aux_cache_file = Path(db_path).resolve().parent / "explorer_harvester_aux_cache.json"
        self._try_load_disk_aux_cache(Path(db_path).resolve())

    def _try_load_disk_aux_cache(self, db_path: Path) -> None:
        try:
            if db_path.exists() and db_path.stat().st_size >= 10_000_000 and self._aux_cache_file.exists():
                data = json.loads(self._aux_cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "coverage" in data:
                    self._aux_cache = data
                    # Mark stale immediately so the first poll returns in <1ms and triggers a background refresh
                    self._aux_cache_ts = 0.0
        except Exception:
            logging.getLogger(__name__).debug("Could not load disk aux cache", exc_info=True)

    def _save_disk_aux_cache(self, db: Database | None, payload: dict[str, Any]) -> None:
        if db is None:
            return
        try:
            if db.path.exists() and db.path.stat().st_size >= 10_000_000:
                tmp = self._aux_cache_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(self._aux_cache_file)
        except Exception:
            logging.getLogger(__name__).debug("Could not save disk aux cache", exc_info=True)

    def _compute_aux(self, db: Database | None) -> dict[str, Any]:
        # Guard against SQLite WAL starvation when a harvester writes continuously:
        # if the WAL exceeds 256 MB, run a quick TRUNCATE checkpoint in the background.
        if db is not None:
            wal_path = db.path.with_name(db.path.name + "-wal")
            try:
                if wal_path.exists() and wal_path.stat().st_size > 256 * 1024 * 1024:
                    ck_conn = sqlite3.connect(db.path, timeout=10.0)
                    try:
                        ck_conn.execute("PRAGMA busy_timeout = 10000;")
                        ck_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    finally:
                        ck_conn.close()
            except Exception:
                logging.getLogger(__name__).debug("Background WAL checkpoint skipped", exc_info=True)
        coverage = get_db_date_coverage_summary(db) if db is not None else {"by_source": {}, "exhausted_ranges": []}
        cache_dir = (db.path.parent / "weather_rasters") if db is not None else Path("data/weather_rasters")
        cache_gb = round(weather_cache_size_bytes(cache_dir) / (1024**3), 2)
        auto_order = plan_auto_states(db) if db is not None else []
        return {
            "coverage": coverage,
            "weather_cache_gb": cache_gb,
            "auto_state_order": auto_order,
        }

    def _get_aux_cached(self, db: Database | None) -> dict[str, Any]:
        now = time.monotonic()
        with self._aux_lock:
            cached = self._aux_cache
            age = now - self._aux_cache_ts
            if cached is not None and age < self._aux_cache_ttl_s:
                return cached
            if cached is not None and not self._aux_refreshing:
                self._aux_refreshing = True

                def _bg_refresh() -> None:
                    try:
                        fresh = self._compute_aux(db)
                        with self._aux_lock:
                            self._aux_cache = fresh
                            self._aux_cache_ts = time.monotonic()
                        self._save_disk_aux_cache(db, fresh)
                    except Exception:
                        logging.getLogger(__name__).debug("Harvester aux cache refresh failed", exc_info=True)
                    finally:
                        with self._aux_lock:
                            self._aux_refreshing = False

                threading.Thread(target=_bg_refresh, name="hv-aux-refresh", daemon=True).start()
                return cached
            if cached is not None:
                return cached

        fresh = self._compute_aux(db)
        with self._aux_lock:
            self._aux_cache = fresh
            self._aux_cache_ts = time.monotonic()
        self._save_disk_aux_cache(db, fresh)
        return fresh

    def get(self, source: str | None = None) -> HarvesterController:
        key = (source or "inaturalist").strip().lower()
        if key not in self.controllers:
            raise ValueError(f"Unknown harvester source: {source!r}")
        return self.controllers[key]

    def get_all_status(self, *, tail_lines: int = 120, db: Database | None = None) -> dict[str, Any]:
        statuses = {src: ctrl.get_status(tail_lines=tail_lines) for src, ctrl in self.controllers.items()}
        aux = self._get_aux_cached(db)
        cap_ctrl = self.controllers.get("coordinated") or self.controllers.get("inaturalist")
        inat_limit = 9000
        inat_n24, inat_eta_s = cap_ctrl._check_inat_24h_cap(inat_limit) if cap_ctrl is not None else (0, None)
        return {
            "sources": statuses,
            "coverage": aux["coverage"],
            "weather_cache_gb": aux["weather_cache_gb"],
            "auto_state_order": aux["auto_state_order"],
            "inat_24h": {
                "count": inat_n24,
                "limit": inat_limit,
                "remaining": max(0, inat_limit - inat_n24),
                "pct": round(100.0 * inat_n24 / float(inat_limit), 1),
                "eta_seconds": round(inat_eta_s, 1) if inat_eta_s is not None else None,
            },
            "any_running": any(s["running"] for s in statuses.values()),
            "any_paused": any(s.get("paused") for s in statuses.values()),
            "any_stopping": any(s["stopping"] for s in statuses.values()),
        }


def _med(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(statistics.median(clean), 2) if clean else None


def _mean(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(sum(clean) / len(clean), 2) if clean else None


class ExplorerQueries:
    """Read-only SQL query service backing the local HTTP explorer."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._overview_lock = threading.Lock()
        self._overview_cache: dict[str, Any] | None = None
        self._overview_cache_ts: float = 0.0
        self._overview_cache_ttl_s: float = 180.0
        self._overview_refreshing: bool = False
        self._overview_cache_file = self.db.path.resolve().parent / "explorer_overview_cache.json"
        self._ph_lock = threading.Lock()
        self._ph_cache: dict[tuple[int, int], tuple[float, dict[str, Any]]] = {}
        self._try_load_disk_overview_cache()

    def _try_load_disk_overview_cache(self) -> None:
        try:
            if self.db.path.exists() and self.db.path.stat().st_size >= 10_000_000 and self._overview_cache_file.exists():
                data = json.loads(self._overview_cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "observations" in data:
                    self._overview_cache = data
                    # Serve immediately (<1ms) on boot and trigger a non-blocking refresh in background
                    self._overview_cache_ts = 0.0
        except Exception:
            logging.getLogger(__name__).debug("Could not load disk overview cache", exc_info=True)

    def _save_disk_overview_cache(self, payload: dict[str, Any]) -> None:
        try:
            if self.db.path.exists() and self.db.path.stat().st_size >= 10_000_000:
                tmp = self._overview_cache_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(self._overview_cache_file)
        except Exception:
            logging.getLogger(__name__).debug("Could not save disk overview cache", exc_info=True)

    def _connect_ro(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db.path, timeout=45.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 45000;")
        conn.execute("PRAGMA cache_size = -65536;")
        conn.execute("PRAGMA mmap_size = 1073741824;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def _compute_overview(self) -> dict[str, Any]:
        conn = self._connect_ro()
        try:
            summary = self.db.get_status_summary(include_cursors=False)
            rain_sources = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT COALESCE(precip_source, 'open_meteo') AS source, COUNT(*) AS cnt
                    FROM observation_rainfall
                    GROUP BY COALESCE(precip_source, 'open_meteo')
                    ORDER BY cnt DESC
                    """
                ).fetchall()
            ]
            sub_groups = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT substrate_group, COUNT(*) AS cnt
                    FROM observation_substrates
                    WHERE substrate_code != 'UNKN'
                    GROUP BY substrate_group
                    ORDER BY cnt DESC
                    """
                ).fetchall()
            ]
            if summary.get("species_substrate_stats", 0) > 0:
                families_obs = conn.execute(
                    """
                    SELECT COUNT(DISTINCT s.family)
                    FROM species_substrate_stats st
                    INNER JOIN species s ON s.usda_symbol = st.species_symbol
                    WHERE s.family IS NOT NULL AND s.family != ''
                    """
                ).fetchone()[0]
                genera_obs = conn.execute(
                    """
                    SELECT COUNT(DISTINCT s.genus)
                    FROM species_substrate_stats st
                    INNER JOIN species s ON s.usda_symbol = st.species_symbol
                    WHERE s.genus IS NOT NULL AND s.genus != ''
                    """
                ).fetchone()[0]
            else:
                families_obs = conn.execute(
                    """
                    SELECT COUNT(DISTINCT s.family)
                    FROM observations o
                    INNER JOIN species s ON s.usda_symbol = o.species_symbol
                    WHERE s.family IS NOT NULL AND s.family != ''
                    """
                ).fetchone()[0]
                genera_obs = conn.execute(
                    """
                    SELECT COUNT(DISTINCT s.genus)
                    FROM observations o
                    INNER JOIN species s ON s.usda_symbol = o.species_symbol
                    WHERE s.genus IS NOT NULL AND s.genus != ''
                    """
                ).fetchone()[0]
            nwpl_by_status = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT modal_status AS status, COUNT(*) AS cnt
                    FROM species_nwpl
                    WHERE modal_status IS NOT NULL
                    GROUP BY modal_status
                    ORDER BY CASE modal_status
                        WHEN 'OBL' THEN 1 WHEN 'FACW' THEN 2 WHEN 'FAC' THEN 3
                        WHEN 'FACU' THEN 4 WHEN 'UPL' THEN 5 ELSE 6 END
                    """
                ).fetchall()
            ]
            yearly_stats = [
                {
                    "year": r["yr_bucket"],
                    "inaturalist": int(r["inat_n"] or 0),
                    "seinet": int(r["seinet_n"] or 0),
                    "blm_aim": int(r["blm_n"] or 0),
                    "usa_npn": int(r["npn_n"] or 0),
                    "total": int(r["tot_n"] or 0),
                    "species": int(r["spp_n"] or 0),
                }
                for r in conn.execute(
                    """
                    SELECT
                        CASE
                            WHEN observed_on IS NULL OR length(observed_on) < 4 THEN 'Unknown'
                            WHEN CAST(substr(observed_on, 1, 4) AS INT) < 2000 THEN '<2000'
                            WHEN CAST(substr(observed_on, 1, 4) AS INT) BETWEEN 2000 AND 2009 THEN '2000–2009'
                            WHEN CAST(substr(observed_on, 1, 4) AS INT) BETWEEN 2010 AND 2014 THEN '2010–2014'
                            ELSE substr(observed_on, 1, 4)
                        END AS yr_bucket,
                        SUM(CASE WHEN data_source = 'inaturalist' THEN 1 ELSE 0 END) AS inat_n,
                        SUM(CASE WHEN data_source = 'seinet' THEN 1 ELSE 0 END) AS seinet_n,
                        SUM(CASE WHEN data_source = 'blm_aim' THEN 1 ELSE 0 END) AS blm_n,
                        SUM(CASE WHEN data_source = 'usa_npn' THEN 1 ELSE 0 END) AS npn_n,
                        COUNT(*) AS tot_n,
                        COUNT(DISTINCT species_symbol) AS spp_n
                    FROM observations
                    GROUP BY yr_bucket
                    ORDER BY CASE yr_bucket
                        WHEN '<2000' THEN '0000'
                        WHEN '2000–2009' THEN '2000'
                        WHEN '2010–2014' THEN '2010'
                        WHEN 'Unknown' THEN '9999'
                        ELSE yr_bucket
                    END
                    """
                ).fetchall()
            ]
            summary["rainfall_by_source"] = rain_sources
            summary["substrate_groups"] = sub_groups
            summary["families_observed"] = families_obs
            summary["genera_observed"] = genera_obs
            summary["nwpl_by_status"] = nwpl_by_status
            summary["yearly_stats"] = yearly_stats
            summary["taxonomy"] = [
                {
                    "code": s.code.value,
                    "group": s.group.value,
                    "label": s.label,
                    "description": s.description,
                }
                for s in SUBSTRATE_SPECS.values()
            ]
            return summary
        finally:
            conn.close()

    def get_overview(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._overview_lock:
            cached = self._overview_cache
            age = now - self._overview_cache_ts
            if cached is not None and age < self._overview_cache_ttl_s:
                return cached
            if cached is not None and not self._overview_refreshing:
                self._overview_refreshing = True

                def _bg_refresh() -> None:
                    try:
                        fresh = self._compute_overview()
                        with self._overview_lock:
                            self._overview_cache = fresh
                            self._overview_cache_ts = time.monotonic()
                        self._save_disk_overview_cache(fresh)
                    except Exception:
                        logging.getLogger(__name__).debug("Overview cache refresh failed", exc_info=True)
                    finally:
                        with self._overview_lock:
                            self._overview_refreshing = False

                threading.Thread(target=_bg_refresh, name="overview-refresh", daemon=True).start()
                return cached
            if cached is not None:
                return cached

        fresh = self._compute_overview()
        with self._overview_lock:
            self._overview_cache = fresh
            self._overview_cache_ts = time.monotonic()
        self._save_disk_overview_cache(fresh)
        return fresh

    def get_ph_comparison(self, *, min_obs: int = 5, limit: int = 15) -> dict[str, Any]:
        """Compare USDA PLANTS [pH_min, pH_max] against observed gNATSGO median pH across species."""
        cache_key = (int(min_obs), int(limit))
        now = time.monotonic()
        with self._ph_lock:
            hit = self._ph_cache.get(cache_key)
            if hit is not None and (now - hit[0]) < 180.0:
                return hit[1]
        conn = self._connect_ro()
        try:
            rows = conn.execute(
                """
                SELECT
                    st.species_symbol, st.scientific_name, st.common_name,
                    sp.family, st.n_observations, st.n_with_gnatsgo,
                    st.gnatsgo_summary_json,
                    uc.ph_min, uc.ph_max,
                    nw.modal_status AS nwpl_status
                FROM species_usda_characteristics uc
                INNER JOIN species_substrate_stats st ON st.species_symbol = uc.species_symbol
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                LEFT JOIN species_nwpl nw ON nw.species_symbol = st.species_symbol
                WHERE uc.ph_min IS NOT NULL AND uc.ph_max IS NOT NULL
                """
            ).fetchall()

            min_g = max(1, min_obs)
            in_range = 0
            below = 0
            above = 0
            mids: list[float] = []
            obs_meds: list[float] = []
            excesses: list[float] = []
            below_list: list[dict[str, Any]] = []
            above_list: list[dict[str, Any]] = []

            for r in rows:
                gsum = json.loads(r["gnatsgo_summary_json"] or "{}")
                ph_info = (gsum.get("continuous") or {}).get("ph_h2o") or {}
                n_ph = int(ph_info.get("n") or 0)
                med = ph_info.get("median")
                if n_ph < min_g or med is None:
                    continue
                med_f = float(med)
                pmin = float(r["ph_min"])
                pmax = float(r["ph_max"])
                mids.append((pmin + pmax) / 2.0)
                obs_meds.append(med_f)

                item = {
                    "species_symbol": r["species_symbol"],
                    "scientific_name": r["scientific_name"],
                    "common_name": r["common_name"],
                    "family": r["family"],
                    "nwpl_status": r["nwpl_status"],
                    "n_sites": n_ph,
                    "n_gnatsgo_ph": n_ph,
                    "n_gnatsgo_obs": int(gsum.get("n_records") or r["n_with_gnatsgo"] or n_ph),
                    "obs_median_ph": round(med_f, 2),
                    "raw_median_ph": (gsum.get("raw_ph_h2o") or {}).get("median"),
                    "obs_p25_ph": ph_info.get("p25"),
                    "obs_p75_ph": ph_info.get("p75"),
                    "usda_ph_min": pmin,
                    "usda_ph_max": pmax,
                }
                if med_f < pmin:
                    below += 1
                    delta = round(med_f - pmin, 2)
                    excesses.append(abs(delta))
                    item["delta_ph"] = delta
                    below_list.append(item)
                elif med_f > pmax:
                    above += 1
                    delta = round(med_f - pmax, 2)
                    excesses.append(abs(delta))
                    item["delta_ph"] = delta
                    above_list.append(item)
                else:
                    in_range += 1

            total = in_range + below + above
            pearson_r: float | None = None
            mean_bias: float | None = None
            if len(mids) >= 2:
                mx = statistics.mean(mids)
                my = statistics.mean(obs_meds)
                cov = sum((x - mx) * (y - my) for x, y in zip(mids, obs_meds, strict=True))
                sx = math.sqrt(sum((x - mx) ** 2 for x in mids))
                sy = math.sqrt(sum((y - my) ** 2 for y in obs_meds))
                if sx > 0 and sy > 0:
                    pearson_r = round(cov / (sx * sy), 3)
                mean_bias = round(statistics.mean(y - x for x, y in zip(mids, obs_meds, strict=True)), 2)

            below_list.sort(key=lambda x: (x["delta_ph"], -x["n_gnatsgo_ph"]))
            above_list.sort(key=lambda x: (-x["delta_ph"], -x["n_gnatsgo_ph"]))
            cap = max(1, min(100, limit))
            res_ph = {
                "min_obs": min_g,
                "site_deduplicated": True,
                "n_species": total,
                "n_in_range": in_range,
                "n_below": below,
                "n_above": above,
                "pct_in_range": round(100.0 * in_range / total, 1) if total else None,
                "pct_below": round(100.0 * below / total, 1) if total else None,
                "pct_above": round(100.0 * above / total, 1) if total else None,
                "pearson_r": pearson_r,
                "mean_bias_ph": mean_bias,
                "mean_excess_when_outside_ph": round(statistics.mean(excesses), 2) if excesses else None,
                "top_below": below_list[:cap],
                "top_above": above_list[:cap],
            }
            with self._ph_lock:
                self._ph_cache[cache_key] = (time.monotonic(), res_ph)
            return res_ph
        finally:
            conn.close()

    def get_phenology_altitude(
        self,
        *,
        stage: str = "FLOWERING",
        direction: str = "all",
        family: str = "",
        q: str = "",
        min_obs: int = 30,
        min_span: float = 200.0,
        sig_only: bool = False,
        sort: str = "abs_slope",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return empirical Hopkins' Bioclimatic Law summary, family medians, and filterable species list."""
        stg = (stage or "FLOWERING").upper()
        if stg not in ("FLOWERING", "FRUITING", "BUDDING"):
            stg = "FLOWERING"
        conn = self._connect_ro()
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='species_phenology_altitude'"
            ).fetchone()
            if not has_tbl:
                return {"available": False, "stage": stg, "total": 0, "items": [], "families": [], "histogram": []}

            all_rows = conn.execute(
                """
                SELECT spa.species_symbol, s.scientific_name, s.common_name, s.family,
                       spa.n_obs, spa.elev_min_m, spa.elev_max_m, spa.elev_span_m, spa.elev_median_m,
                       spa.doy_mean, spa.doy_std,
                       spa.slope_days_per_100m, spa.r_value, spa.r2_univariate, spa.p_value,
                       spa.adj_slope_days_per_100m, spa.adj_slope_days_per_deg_lat,
                       spa.r2_multivariate, spa.adj_p_value_elev
                FROM species_phenology_altitude spa
                INNER JOIN species s ON s.usda_symbol = spa.species_symbol
                WHERE spa.phenology_stage = ?
                """,
                (stg,),
            ).fetchall()

            # Compute global empirical summary over well-sampled species (n>=30, span>=200m)
            well = [r for r in all_rows if r["n_obs"] >= 30 and r["elev_span_m"] >= 200.0 and r["adj_slope_days_per_100m"] is not None]
            adj_vals = [float(r["adj_slope_days_per_100m"]) for r in well]
            lat_vals = [float(r["adj_slope_days_per_deg_lat"]) for r in well if r["adj_slope_days_per_deg_lat"] is not None]
            spring_vals = [float(r["adj_slope_days_per_100m"]) for r in well if 60.0 <= float(r["doy_mean"]) <= 175.0]
            autumn_vals = [float(r["adj_slope_days_per_100m"]) for r in well if 210.0 <= float(r["doy_mean"]) <= 315.0]
            sig_pos = sum(1 for r in well if (r["adj_p_value_elev"] or 1.0) < 0.01 and float(r["adj_slope_days_per_100m"]) > 0)
            sig_neg = sum(1 for r in well if (r["adj_p_value_elev"] or 1.0) < 0.01 and float(r["adj_slope_days_per_100m"]) < 0)

            # Histogram bins from -8 to +10 days / +100m (step 1.0)
            hist_edges = list(range(-8, 11))
            hist_counts = [0] * (len(hist_edges) - 1)
            for v in adj_vals:
                if v < hist_edges[0]:
                    hist_counts[0] += 1
                elif v >= hist_edges[-1]:
                    hist_counts[-1] += 1
                else:
                    hist_counts[math.floor(v) - hist_edges[0]] += 1
            histogram = [
                {"lo": hist_edges[i], "hi": hist_edges[i + 1], "count": hist_counts[i]}
                for i in range(len(hist_counts))
            ]

            # Family-level median lapse rates (families with >= 8 modeled species)
            fam_map: dict[str, list[float]] = {}
            for r in well:
                fam = r["family"]
                if fam:
                    fam_map.setdefault(str(fam), []).append(float(r["adj_slope_days_per_100m"]))
            families = [
                {
                    "family": fam,
                    "n_species": len(vals),
                    "median_adj_slope": round(statistics.median(vals), 2),
                    "pct_positive": round(100.0 * sum(1 for v in vals if v > 0) / len(vals), 1),
                }
                for fam, vals in fam_map.items()
                if len(vals) >= 8
            ]
            families.sort(key=lambda x: -x["median_adj_slope"])

            # Filter rows for paginated table
            q_low = q.strip().lower()
            fam_low = family.strip().lower()
            filtered = []
            for r in all_rows:
                if r["n_obs"] < min_obs or r["elev_span_m"] < min_span:
                    continue
                adj = r["adj_slope_days_per_100m"]
                eff_slope = float(adj if adj is not None else r["slope_days_per_100m"])
                eff_p = float(r["adj_p_value_elev"] if r["adj_p_value_elev"] is not None else r["p_value"])
                if sig_only and eff_p >= 0.01:
                    continue
                if direction == "positive" and eff_slope <= 0:
                    continue
                if direction == "negative" and eff_slope >= 0:
                    continue
                if direction == "spring" and not (60.0 <= float(r["doy_mean"]) <= 175.0):
                    continue
                if direction == "autumn" and not (210.0 <= float(r["doy_mean"]) <= 315.0):
                    continue
                if fam_low and (r["family"] or "").lower() != fam_low:
                    continue
                if q_low and (
                    q_low not in (r["scientific_name"] or "").lower()
                    and q_low not in (r["common_name"] or "").lower()
                    and q_low not in (r["family"] or "").lower()
                    and q_low not in (r["species_symbol"] or "").lower()
                ):
                    continue
                d = dict(r)
                d["eff_slope"] = eff_slope
                d["eff_p"] = eff_p
                filtered.append(d)

            if sort == "pos_slope":
                filtered.sort(key=lambda x: (-x["eff_slope"], -x["n_obs"]))
            elif sort == "neg_slope":
                filtered.sort(key=lambda x: (x["eff_slope"], -x["n_obs"]))
            elif sort == "r2":
                filtered.sort(key=lambda x: (-(x["r2_multivariate"] or x["r2_univariate"] or 0.0), -x["n_obs"]))
            elif sort == "span":
                filtered.sort(key=lambda x: (-x["elev_span_m"], -x["n_obs"]))
            elif sort == "obs":
                filtered.sort(key=lambda x: (-x["n_obs"], -abs(x["eff_slope"])))
            else:
                filtered.sort(key=lambda x: (-abs(x["eff_slope"]), -x["n_obs"]))

            total = len(filtered)
            page = filtered[max(0, offset) : max(0, offset) + max(1, min(100, limit))]
            return {
                "available": True,
                "stage": stg,
                "summary": {
                    "n_species_total": len(all_rows),
                    "n_species_well_sampled": len(well),
                    "median_adj_days_per_100m": round(statistics.median(adj_vals), 2) if adj_vals else None,
                    "median_spring_days_per_100m": round(statistics.median(spring_vals), 2) if spring_vals else None,
                    "median_autumn_days_per_100m": round(statistics.median(autumn_vals), 2) if autumn_vals else None,
                    "median_days_per_deg_lat": round(statistics.median(lat_vals), 2) if lat_vals else None,
                    "n_sig_positive": sig_pos,
                    "n_sig_negative": sig_neg,
                    "pct_positive": round(100.0 * sum(1 for v in adj_vals if v > 0) / len(adj_vals), 1) if adj_vals else None,
                },
                "histogram": histogram,
                "families": families,
                "total": total,
                "items": page,
            }
        finally:
            conn.close()

    def list_species(
        self,
        *,
        q: str = "",
        family: str = "",
        genus: str = "",
        substrate: str = "",
        group: str = "",
        nwpl: str = "",
        usda_traits: str = "",
        min_obs: int = 1,
        sort: str = "obs",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        conn = self._connect_ro()
        try:
            clauses = ["st.n_observations >= ?"]
            params: list[Any] = [max(0, min_obs)]

            if q:
                clauses.append(
                    "(st.scientific_name LIKE ? OR COALESCE(st.common_name, '') LIKE ? "
                    "OR st.species_symbol LIKE ? OR COALESCE(sp.family, '') LIKE ?)"
                )
                like = f"%{q}%"
                params.extend([like, like, like, like])
            if family:
                clauses.append("sp.family = ? COLLATE NOCASE")
                params.append(family)
            if genus:
                clauses.append("sp.genus = ? COLLATE NOCASE")
                params.append(genus)
            if substrate:
                clauses.append("st.dominant_substrate_code = ?")
                params.append(substrate.upper())
            if group:
                clauses.append("st.dominant_substrate_group = ?")
                params.append(group.upper())
            if nwpl:
                nw_up = nwpl.upper()
                if nw_up == "ANY":
                    clauses.append("nw.modal_status IS NOT NULL")
                elif nw_up in ("OBL", "FACW", "FAC", "FACU", "UPL"):
                    clauses.append("nw.modal_status = ?")
                    params.append(nw_up)

            ph_expr = "CAST(json_extract(st.gnatsgo_summary_json, '$.continuous.ph_h2o.median') AS REAL)"
            if usda_traits == "has_usda":
                clauses.append("uc.species_symbol IS NOT NULL")
            elif usda_traits == "has_ph":
                clauses.append("uc.ph_min IS NOT NULL AND uc.ph_max IS NOT NULL")
            elif usda_traits == "ph_in_range":
                clauses.append(
                    f"uc.ph_min IS NOT NULL AND uc.ph_max IS NOT NULL AND {ph_expr} IS NOT NULL "
                    f"AND {ph_expr} >= uc.ph_min AND {ph_expr} <= uc.ph_max"
                )
            elif usda_traits == "ph_outside":
                clauses.append(
                    f"uc.ph_min IS NOT NULL AND uc.ph_max IS NOT NULL AND {ph_expr} IS NOT NULL "
                    f"AND ({ph_expr} < uc.ph_min OR {ph_expr} > uc.ph_max)"
                )
            elif usda_traits == "ph_below":
                clauses.append(
                    f"uc.ph_min IS NOT NULL AND {ph_expr} IS NOT NULL AND {ph_expr} < uc.ph_min"
                )
            elif usda_traits == "ph_above":
                clauses.append(
                    f"uc.ph_max IS NOT NULL AND {ph_expr} IS NOT NULL AND {ph_expr} > uc.ph_max"
                )

            where_sql = " AND ".join(clauses)
            ph_gap_expr = (
                f"CASE "
                f"WHEN uc.ph_min IS NOT NULL AND uc.ph_max IS NOT NULL AND {ph_expr} IS NOT NULL THEN "
                f"  CASE WHEN {ph_expr} < uc.ph_min THEN (uc.ph_min - {ph_expr}) "
                f"       WHEN {ph_expr} > uc.ph_max THEN ({ph_expr} - uc.ph_max) "
                f"       ELSE 0.0 END "
                f"ELSE -1.0 END"
            )
            order_map = {
                "obs": "st.n_observations DESC, st.scientific_name ASC",
                "name": "st.scientific_name ASC",
                "specialist": "COALESCE(st.substrate_specialist_score, -1) DESC, st.n_observations DESC",
                "rain365": "COALESCE(r.precip_365d_median_mm, -1) DESC, st.n_observations DESC",
                "rain30": "COALESCE(r.precip_30d_median_mm, -1) DESC, st.n_observations DESC",
                "ph_diff": f"{ph_gap_expr} DESC, st.n_with_gnatsgo DESC",
            }
            order_sql = order_map.get(sort, order_map["obs"])

            total = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM species_substrate_stats st
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                LEFT JOIN species_rainfall_phenology_stats r
                  ON r.species_symbol = st.species_symbol AND r.phenology_stage = 'ALL'
                LEFT JOIN species_usda_characteristics uc ON uc.species_symbol = st.species_symbol
                LEFT JOIN species_nwpl nw ON nw.species_symbol = st.species_symbol
                WHERE {where_sql}
                """,
                params,
            ).fetchone()[0]

            rows = conn.execute(
                f"""
                SELECT
                    st.species_symbol, st.scientific_name, st.common_name,
                    sp.family, sp.genus, sp.inat_taxon_id,
                    st.n_observations, st.n_exact_coord_obs,
                    st.n_with_notes_substrate, st.n_with_photo_substrate, st.n_with_gnatsgo,
                    st.dominant_substrate_code, st.dominant_substrate_group,
                    st.dominant_photo_code, st.dominant_notes_code, st.dominant_gnatsgo_code,
                    st.substrate_specialist_score, st.gnatsgo_summary_json,
                    r.n_observations AS n_rainfall,
                    r.precip_30d_median_mm, r.precip_365d_median_mm,
                    r.days_since_rain_1mm_median, r.mean_temp_30d_mean_c,
                    uc.ph_min AS usda_ph_min, uc.ph_max AS usda_ph_max,
                    uc.precip_min_mm AS usda_precip_min_mm, uc.precip_max_mm AS usda_precip_max_mm,
                    nw.modal_status AS nwpl_status, nw.wetland_index AS nwpl_index
                FROM species_substrate_stats st
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                LEFT JOIN species_rainfall_phenology_stats r
                  ON r.species_symbol = st.species_symbol AND r.phenology_stage = 'ALL'
                LEFT JOIN species_usda_characteristics uc ON uc.species_symbol = st.species_symbol
                LEFT JOIN species_nwpl nw ON nw.species_symbol = st.species_symbol
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(200, limit)), max(0, offset)],
            ).fetchall()

            items = []
            for row in rows:
                d = dict(row)
                gsum = json.loads(d.pop("gnatsgo_summary_json") or "{}")
                cat = gsum.get("categorical", {})
                cont = gsum.get("continuous", {})
                d["modal_texture"] = (cat.get("texture_desc") or {}).get("modal")
                d["modal_drainage"] = (cat.get("drclassdcd") or {}).get("modal")
                d["median_ph"] = (cont.get("ph_h2o") or {}).get("median")
                d["mean_sand_pct"] = (cont.get("sand_pct") or {}).get("mean")
                med_ph = d["median_ph"]
                pmin = d["usda_ph_min"]
                pmax = d["usda_ph_max"]
                if med_ph is not None and pmin is not None and pmax is not None:
                    if med_ph < pmin:
                        d["ph_vs_usda"] = "below"
                        d["ph_delta_from_range"] = round(float(med_ph) - float(pmin), 2)
                    elif med_ph > pmax:
                        d["ph_vs_usda"] = "above"
                        d["ph_delta_from_range"] = round(float(med_ph) - float(pmax), 2)
                    else:
                        d["ph_vs_usda"] = "in_range"
                        d["ph_delta_from_range"] = 0.0
                else:
                    d["ph_vs_usda"] = None
                    d["ph_delta_from_range"] = None
                items.append(d)

            return {"total": total, "items": items}
        finally:
            conn.close()

    def get_species_detail(self, symbol: str) -> dict[str, Any] | None:
        conn = self._connect_ro()
        try:
            st = conn.execute(
                """
                SELECT st.*, sp.family, sp.genus, sp.taxon_rank, sp.inat_taxon_id,
                       sp.scientific_name_with_author
                FROM species_substrate_stats st
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                WHERE st.species_symbol = ? COLLATE NOCASE
                """,
                (symbol,),
            ).fetchone()
            if not st:
                return None
            detail = dict(st)
            for key in (
                "code_distribution_json",
                "group_distribution_json",
                "source_breakdown_json",
                "gnatsgo_summary_json",
            ):
                detail[key.removesuffix("_json")] = json.loads(detail.pop(key) or "{}")

            rain = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM species_rainfall_phenology_stats
                    WHERE species_symbol = ?
                    ORDER BY CASE phenology_stage WHEN 'ALL' THEN 0 ELSE 1 END, n_observations DESC
                    """,
                    (detail["species_symbol"],),
                ).fetchall()
            ]
            detail["rainfall_by_phenology"] = rain

            # USDA PLANTS Characteristics & USACE NWPL reference traits
            uc_row = conn.execute(
                "SELECT * FROM species_usda_characteristics WHERE species_symbol = ?",
                (detail["species_symbol"],),
            ).fetchone()
            usda_chars: dict[str, Any] | None = None
            if uc_row:
                usda_chars = dict(uc_row)
                usda_chars["raw_characteristics"] = json.loads(
                    usda_chars.pop("raw_characteristics_json") or "{}"
                )
            detail["usda_characteristics"] = usda_chars

            nw_row = conn.execute(
                "SELECT * FROM species_nwpl WHERE species_symbol = ?",
                (detail["species_symbol"],),
            ).fetchone()
            nwpl_info: dict[str, Any] | None = None
            if nw_row:
                nwpl_info = dict(nw_row)
                nwpl_info["regions"] = json.loads(nwpl_info.pop("regions_json") or "{}")
            detail["nwpl"] = nwpl_info

            # Site-deduplicated (~100 m grid: 0.001 deg) exact-coord gNATSGO pH distribution vs USDA [ph_min, ph_max]
            ph_rows = conn.execute(
                """
                SELECT o.latitude, o.longitude, og.mukey, gm.ph_h2o
                FROM observations o
                INNER JOIN observation_gnatsgo og
                    ON og.inat_id = o.inat_id AND og.is_obscured_coord = 0
                INNER JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                WHERE o.species_symbol = ? AND gm.ph_h2o IS NOT NULL
                """,
                (detail["species_symbol"],),
            ).fetchall()
            raw_ph_vals = sorted(float(r["ph_h2o"]) for r in ph_rows)
            site_buckets: dict[Any, list[float]] = defaultdict(list)
            for idx, r in enumerate(ph_rows):
                lat, lon = r["latitude"], r["longitude"]
                s_key: Any = (
                    (round(float(lat), 3), round(float(lon), 3))
                    if lat is not None and lon is not None
                    else ("mukey", r["mukey"], idx)
                )
                site_buckets[s_key].append(float(r["ph_h2o"]))
            ph_vals = sorted(sum(v) / len(v) for v in site_buckets.values())

            def _pct(sorted_vals: list[float], q: float) -> float | None:
                if not sorted_vals:
                    return None
                idx = (len(sorted_vals) - 1) * q
                lo = math.floor(idx)
                hi = math.ceil(idx)
                if lo == hi:
                    return round(sorted_vals[lo], 2)
                return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo), 2)

            ph_comp: dict[str, Any] | None = None
            usda_pmin = usda_chars.get("ph_min") if usda_chars else None
            usda_pmax = usda_chars.get("ph_max") if usda_chars else None
            if ph_vals or (usda_pmin is not None and usda_pmax is not None):
                ph_comp = {
                    "site_deduplicated": True,
                    "n_sites_ph": len(ph_vals),
                    "n_exact_ph": len(raw_ph_vals),
                    "obs_min": round(ph_vals[0], 2) if ph_vals else None,
                    "obs_p10": _pct(ph_vals, 0.10),
                    "obs_p25": _pct(ph_vals, 0.25),
                    "obs_median": _pct(ph_vals, 0.50),
                    "raw_obs_median": _pct(raw_ph_vals, 0.50),
                    "obs_p75": _pct(ph_vals, 0.75),
                    "obs_p90": _pct(ph_vals, 0.90),
                    "obs_max": round(ph_vals[-1], 2) if ph_vals else None,
                    "usda_ph_min": usda_pmin,
                    "usda_ph_max": usda_pmax,
                }
                if not ph_vals:
                    # Fallback to precomputed summary when raw observations are absent
                    ph_sum = ((detail.get("gnatsgo_summary") or {}).get("continuous") or {}).get("ph_h2o") or {}
                    if ph_sum.get("median") is not None:
                        ph_comp["obs_median"] = ph_sum.get("median")
                        ph_comp["obs_p25"] = ph_sum.get("p25")
                        ph_comp["obs_p75"] = ph_sum.get("p75")
                        ph_comp["n_sites_ph"] = int(ph_sum.get("n") or 0)
                        ph_comp["n_exact_ph"] = int((detail.get("gnatsgo_summary") or {}).get("n_records") or ph_comp["n_sites_ph"])

                if usda_pmin is not None and usda_pmax is not None and ph_vals:
                    n_below = sum(1 for v in ph_vals if v < usda_pmin)
                    n_above = sum(1 for v in ph_vals if v > usda_pmax)
                    n_in = len(ph_vals) - n_below - n_above
                    ph_comp.update(
                        {
                            "n_below": n_below,
                            "n_in_range": n_in,
                            "n_above": n_above,
                            "pct_below": round(100.0 * n_below / len(ph_vals), 1),
                            "pct_in_range": round(100.0 * n_in / len(ph_vals), 1),
                            "pct_above": round(100.0 * n_above / len(ph_vals), 1),
                        }
                    )
                if usda_pmin is not None and usda_pmax is not None and ph_comp["obs_median"] is not None:
                    med = float(ph_comp["obs_median"])
                    if med < usda_pmin:
                        ph_comp["median_status"] = "below"
                        ph_comp["median_delta_from_range"] = round(med - usda_pmin, 2)
                    elif med > usda_pmax:
                        ph_comp["median_status"] = "above"
                        ph_comp["median_delta_from_range"] = round(med - usda_pmax, 2)
                    else:
                        ph_comp["median_status"] = "in_range"
                        ph_comp["median_delta_from_range"] = 0.0
            detail["ph_comparison"] = ph_comp

            # Intraspecies phenology timing vs. altitude (Hopkins' Law) + sampled scatter points
            pheno_alt: list[dict[str, Any]] = []
            has_pa = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='species_phenology_altitude'"
            ).fetchone()
            if has_pa:
                for pr in conn.execute(
                    """
                    SELECT phenology_stage, n_obs, elev_min_m, elev_max_m, elev_span_m, elev_median_m,
                           doy_mean, doy_std, slope_days_per_100m, intercept_doy, r_value,
                           r2_univariate, p_value, adj_slope_days_per_100m, adj_slope_days_per_deg_lat,
                           adj_intercept_doy, r2_multivariate, adj_t_stat_elev, adj_p_value_elev,
                           elev_bins_json
                    FROM species_phenology_altitude
                    WHERE species_symbol = ?
                    ORDER BY CASE phenology_stage WHEN 'FLOWERING' THEN 1 WHEN 'FRUITING' THEN 2 ELSE 3 END
                    """,
                    (detail["species_symbol"],),
                ).fetchall():
                    pd = dict(pr)
                    pd["elev_bins"] = json.loads(pd.pop("elev_bins_json") or "[]")
                    pheno_alt.append(pd)
            pheno_alt_points: dict[str, list[list[Any]]] = {}
            if pheno_alt:
                primary_stg = pheno_alt[0]["phenology_stage"]
                pts = conn.execute(
                    """
                    SELECT ROUND(ot.elev_m, 1), o.observed_doy, ROUND(o.latitude, 2), COALESCE(o.state_code, '')
                    FROM observations o
                    INNER JOIN observation_topography ot ON ot.inat_id = o.inat_id
                    INNER JOIN observation_phenology op ON op.inat_id = o.inat_id
                    WHERE o.species_symbol = ?
                      AND o.obscured = 0
                      AND ot.elev_m IS NOT NULL
                      AND o.observed_doy IS NOT NULL
                      AND op.phenology_stage = ?
                    ORDER BY (o.inat_id * 2654435761) % 4294967296
                    LIMIT 360
                    """,
                    (detail["species_symbol"], primary_stg),
                ).fetchall()
                pheno_alt_points[primary_stg] = [[r[0], r[1], r[2], r[3]] for r in pts]
            detail["phenology_altitude"] = pheno_alt
            detail["phenology_altitude_points"] = pheno_alt_points

            obs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        o.inat_id, o.url, o.observed_on, o.state_code, o.place_guess,
                        o.latitude, o.longitude, o.obscured, o.description,
                        o.data_source, o.source_collection, o.habitat_text,
                        (SELECT COALESCE(p.url_medium, p.url_square)
                         FROM observation_photos p
                         WHERE p.inat_id = o.inat_id
                         ORDER BY p.photo_index ASC LIMIT 1) AS photo_url,
                        (SELECT GROUP_CONCAT(ph.phenology_stage, ',')
                         FROM observation_phenology ph WHERE ph.inat_id = o.inat_id) AS phenology,
                        (SELECT s.substrate_code FROM observation_substrates s
                         WHERE s.inat_id = o.inat_id AND s.source = 'field_measured' LIMIT 1) AS field_sub,
                        (SELECT s.substrate_code FROM observation_substrates s
                         WHERE s.inat_id = o.inat_id AND s.source = 'photo_vision' LIMIT 1) AS photo_sub,
                        (SELECT s.substrate_code FROM observation_substrates s
                         WHERE s.inat_id = o.inat_id AND s.source = 'notes_nlp' LIMIT 1) AS notes_sub,
                        (SELECT s.substrate_code FROM observation_substrates s
                         WHERE s.inat_id = o.inat_id AND s.source = 'gnatsgo_inferred' LIMIT 1) AS gnatsgo_sub,
                        gm.muname, gm.texture_desc, gm.ph_h2o,
                        r.precip_7d_mm, r.precip_30d_mm, r.precip_365d_mm,
                        r.mean_temp_30d_c, r.precip_source
                    FROM observations o
                    LEFT JOIN observation_gnatsgo og ON og.inat_id = o.inat_id
                    LEFT JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                    LEFT JOIN observation_rainfall r ON r.inat_id = o.inat_id
                    WHERE o.species_symbol = ?
                    ORDER BY o.observed_on DESC, o.inat_id DESC
                    LIMIT 24
                    """,
                    (detail["species_symbol"],),
                ).fetchall()
            ]
            detail["observations"] = obs
            return detail
        finally:
            conn.close()

    def list_upper_taxa(
        self,
        *,
        rank: str = "family",
        q: str = "",
        min_obs: int = 1,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Aggregate observation, species, and dominant substrate stats by Family or Genus."""
        col = "family" if rank.lower() == "family" else "genus"
        conn = self._connect_ro()
        try:
            clauses = [f"sp.{col} IS NOT NULL", f"sp.{col} != ''"]
            params: list[Any] = []
            if q:
                clauses.append(f"sp.{col} LIKE ?")
                params.append(f"%{q}%")
            where_sql = " AND ".join(clauses)

            has_stats = int(conn.execute("SELECT COUNT(*) FROM species_substrate_stats").fetchone()[0]) > 0
            if has_stats:
                sp_rows = conn.execute(
                    f"""
                    SELECT
                        sp.{col} AS taxon_name,
                        st.n_observations,
                        st.n_with_gnatsgo,
                        st.dominant_substrate_code,
                        st.dominant_substrate_group,
                        st.gnatsgo_summary_json,
                        r.n_observations AS n_rainfall,
                        r.precip_30d_mean_mm,
                        r.precip_365d_mean_mm
                    FROM species_substrate_stats st
                    INNER JOIN species sp ON sp.usda_symbol = st.species_symbol
                    LEFT JOIN species_rainfall_phenology_stats r
                      ON r.species_symbol = st.species_symbol AND r.phenology_stage = 'ALL'
                    WHERE {where_sql}
                    """,
                    params,
                ).fetchall()

                agg: dict[str, dict[str, Any]] = {}
                for r in sp_rows:
                    tname = str(r["taxon_name"])
                    rec = agg.get(tname)
                    if rec is None:
                        rec = {
                            "taxon_name": tname,
                            "rank": col,
                            "n_species_observed": 0,
                            "n_observations": 0,
                            "n_gnatsgo": 0,
                            "n_rainfall": 0,
                            "ph_sum": 0.0,
                            "ph_w": 0,
                            "sand_sum": 0.0,
                            "sand_w": 0,
                            "p30_sum": 0.0,
                            "p30_w": 0,
                            "p365_sum": 0.0,
                            "p365_w": 0,
                            "sub_weights": Counter(),
                            "sub_groups": {},
                        }
                        agg[tname] = rec
                    n_obs = int(r["n_observations"] or 0)
                    n_gn = int(r["n_with_gnatsgo"] or 0)
                    n_rn = int(r["n_rainfall"] or 0)
                    rec["n_species_observed"] += 1
                    rec["n_observations"] += n_obs
                    rec["n_gnatsgo"] += n_gn
                    rec["n_rainfall"] += n_rn

                    code = r["dominant_substrate_code"]
                    grp = r["dominant_substrate_group"]
                    if code and code != "UNKN":
                        rec["sub_weights"][code] += max(1, n_obs)
                        if grp:
                            rec["sub_groups"][code] = grp

                    gsum_raw = r["gnatsgo_summary_json"]
                    if gsum_raw:
                        cont = json.loads(gsum_raw).get("continuous") or {}
                        ph_d = cont.get("ph_h2o") or {}
                        if ph_d.get("mean") is not None and (ph_d.get("n") or 0) > 0:
                            w = int(ph_d["n"])
                            rec["ph_sum"] += float(ph_d["mean"]) * w
                            rec["ph_w"] += w
                        sa_d = cont.get("sand_pct") or {}
                        if sa_d.get("mean") is not None and (sa_d.get("n") or 0) > 0:
                            w = int(sa_d["n"])
                            rec["sand_sum"] += float(sa_d["mean"]) * w
                            rec["sand_w"] += w

                    if n_rn > 0:
                        if r["precip_30d_mean_mm"] is not None:
                            rec["p30_sum"] += float(r["precip_30d_mean_mm"]) * n_rn
                            rec["p30_w"] += n_rn
                        if r["precip_365d_mean_mm"] is not None:
                            rec["p365_sum"] += float(r["precip_365d_mean_mm"]) * n_rn
                            rec["p365_w"] += n_rn

                min_o = max(1, min_obs)
                filtered = [v for v in agg.values() if v["n_observations"] >= min_o]
                filtered.sort(key=lambda v: (-v["n_observations"], v["taxon_name"]))
                total = len(filtered)
                page_raw = filtered[offset : offset + max(1, min(200, limit))]

                page: list[dict[str, Any]] = []
                for rec in page_raw:
                    tname = rec["taxon_name"]
                    dom_code = rec["sub_weights"].most_common(1)[0][0] if rec["sub_weights"] else None
                    total_us = conn.execute(
                        f"SELECT COUNT(*) FROM species WHERE {col} = ? COLLATE NOCASE",
                        (tname,),
                    ).fetchone()[0]
                    page.append(
                        {
                            "taxon_name": tname,
                            "rank": col,
                            "n_species_observed": rec["n_species_observed"],
                            "total_us_species": total_us,
                            "n_observations": rec["n_observations"],
                            "n_gnatsgo": rec["n_gnatsgo"],
                            "n_rainfall": rec["n_rainfall"],
                            "avg_ph": round(rec["ph_sum"] / rec["ph_w"], 2) if rec["ph_w"] > 0 else None,
                            "avg_sand_pct": round(rec["sand_sum"] / rec["sand_w"], 1) if rec["sand_w"] > 0 else None,
                            "avg_precip_30d_mm": round(rec["p30_sum"] / rec["p30_w"], 1) if rec["p30_w"] > 0 else None,
                            "avg_precip_365d_mm": round(rec["p365_sum"] / rec["p365_w"], 1) if rec["p365_w"] > 0 else None,
                            "dominant_substrate_code": dom_code,
                            "dominant_substrate_group": rec["sub_groups"].get(dom_code) if dom_code else None,
                        }
                    )
                return {"rank": col, "total": total, "items": page}

            rows = conn.execute(
                f"""
                SELECT
                    sp.{col} AS taxon_name,
                    COUNT(DISTINCT o.species_symbol) AS n_species_observed,
                    COUNT(o.inat_id) AS n_observations,
                    COUNT(og.mukey) AS n_gnatsgo,
                    COUNT(r.inat_id) AS n_rainfall,
                    ROUND(AVG(gm.ph_h2o), 2) AS avg_ph,
                    ROUND(AVG(gm.sand_pct), 1) AS avg_sand_pct,
                    ROUND(AVG(r.precip_30d_mm), 1) AS avg_precip_30d_mm,
                    ROUND(AVG(r.precip_365d_mm), 1) AS avg_precip_365d_mm
                FROM observations o
                INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                LEFT JOIN observation_gnatsgo og ON og.inat_id = o.inat_id AND og.is_obscured_coord = 0 AND og.status = 'ok'
                LEFT JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                LEFT JOIN observation_rainfall r ON r.inat_id = o.inat_id
                WHERE {where_sql}
                GROUP BY sp.{col}
                HAVING COUNT(o.inat_id) >= ?
                ORDER BY n_observations DESC, taxon_name ASC
                """,
                [*params, max(1, min_obs)],
            ).fetchall()

            total = len(rows)
            page = [dict(r) for r in rows[offset : offset + max(1, min(200, limit))]]

            # Attach dominant substrate + total US species count for the returned page
            for item in page:
                tname = item["taxon_name"]
                item["rank"] = col
                item["total_us_species"] = conn.execute(
                    f"SELECT COUNT(*) FROM species WHERE {col} = ? COLLATE NOCASE",
                    (tname,),
                ).fetchone()[0]
                dom = conn.execute(
                    f"""
                    SELECT sub.substrate_code, sub.substrate_group, COUNT(*) AS cnt
                    FROM observation_substrates sub
                    INNER JOIN observations o ON o.inat_id = sub.inat_id
                    INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                    WHERE sp.{col} = ? COLLATE NOCASE
                      AND sub.substrate_code != 'UNKN'
                    GROUP BY sub.substrate_code, sub.substrate_group
                    ORDER BY cnt DESC
                    LIMIT 1
                    """,
                    (tname,),
                ).fetchone()
                item["dominant_substrate_code"] = dom["substrate_code"] if dom else None
                item["dominant_substrate_group"] = dom["substrate_group"] if dom else None

            return {"rank": col, "total": total, "items": page}
        finally:
            conn.close()

    def get_upper_taxon_detail(self, rank: str, name: str) -> dict[str, Any] | None:
        """Compute full live aggregate substrate, gNATSGO, and rainfall×phenology stats for a Family or Genus."""
        col = "family" if rank.lower() == "family" else "genus"
        conn = self._connect_ro()
        try:
            obs_count = conn.execute(
                f"""
                SELECT COUNT(*), COUNT(DISTINCT o.species_symbol)
                FROM observations o
                INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                WHERE sp.{col} = ? COLLATE NOCASE
                """,
                (name,),
            ).fetchone()
            if not obs_count or obs_count[0] == 0:
                return None

            total_us_sp = conn.execute(
                f"SELECT COUNT(*) FROM species WHERE {col} = ? COLLATE NOCASE",
                (name,),
            ).fetchone()[0]

            # Substrate distribution across all observations in this taxon
            sub_rows = conn.execute(
                f"""
                SELECT sub.source, sub.substrate_code, sub.substrate_group, COUNT(*) AS cnt
                FROM observation_substrates sub
                INNER JOIN observations o ON o.inat_id = sub.inat_id
                INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                WHERE sp.{col} = ? COLLATE NOCASE AND sub.substrate_code != 'UNKN'
                GROUP BY sub.source, sub.substrate_code, sub.substrate_group
                """,
                (name,),
            ).fetchall()

            code_counts: Counter[str] = Counter()
            group_counts: Counter[str] = Counter()
            by_source: dict[str, dict[str, int]] = defaultdict(dict)
            for r in sub_rows:
                code_counts[r["substrate_code"]] += r["cnt"]
                group_counts[r["substrate_group"]] += r["cnt"]
                by_source[r["source"]][r["substrate_code"]] = r["cnt"]

            # gNATSGO summary across exact-coord observations in this taxon
            g_rows = conn.execute(
                f"""
                SELECT gm.sand_pct, gm.silt_pct, gm.clay_pct, gm.organic_matter_pct,
                       gm.ph_h2o, gm.slope_pct, gm.rock_frag_vol_pct,
                       gm.texture_desc, gm.drclassdcd, gm.taxorder, gm.pmkind
                FROM observation_gnatsgo og
                INNER JOIN observations o ON o.inat_id = og.inat_id
                INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                INNER JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                WHERE sp.{col} = ? COLLATE NOCASE AND og.is_obscured_coord = 0 AND og.status = 'ok'
                """,
                (name,),
            ).fetchall()

            gnatsgo_summary: dict[str, Any] = {"n_records": len(g_rows), "continuous": {}, "categorical": {}}
            if g_rows:
                for field in ("sand_pct", "silt_pct", "clay_pct", "organic_matter_pct", "ph_h2o", "slope_pct", "rock_frag_vol_pct"):
                    vals = [r[field] for r in g_rows if r[field] is not None]
                    if vals:
                        gnatsgo_summary["continuous"][field] = {"mean": _mean(vals), "median": _med(vals), "n": len(vals)}
                for field in ("texture_desc", "drclassdcd", "taxorder", "pmkind"):
                    vals = [str(r[field]) for r in g_rows if r[field]]
                    if vals:
                        c = Counter(vals)
                        gnatsgo_summary["categorical"][field] = {"modal": c.most_common(1)[0][0], "counts": dict(c.most_common(6))}

            # Rainfall by phenology across this taxon
            r_rows = conn.execute(
                f"""
                SELECT o.inat_id, o.observed_doy,
                       r.precip_7d_mm, r.precip_30d_mm, r.precip_90d_mm, r.precip_365d_mm,
                       r.water_balance_30d_mm, r.days_since_rain_1mm, r.mean_temp_30d_c
                FROM observation_rainfall r
                INNER JOIN observations o ON o.inat_id = r.inat_id
                INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                WHERE sp.{col} = ? COLLATE NOCASE
                """,
                (name,),
            ).fetchall()

            pheno_map: dict[int, list[str]] = defaultdict(list)
            if r_rows:
                ids = [r["inat_id"] for r in r_rows]
                # Query phenology for matching taxon directly via join
                for pr in conn.execute(
                    f"""
                    SELECT ph.inat_id, ph.phenology_stage
                    FROM observation_phenology ph
                    INNER JOIN observations o ON o.inat_id = ph.inat_id
                    INNER JOIN species sp ON sp.usda_symbol = o.species_symbol
                    WHERE sp.{col} = ? COLLATE NOCASE
                    """,
                    (name,),
                ).fetchall():
                    pheno_map[pr["inat_id"]].append(pr["phenology_stage"])
                _ = ids

            buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rr in r_rows:
                d = dict(rr)
                buckets["ALL"].append(d)
                stages = pheno_map.get(d["inat_id"])
                if stages:
                    for st in stages:
                        buckets[st].append(d)
                else:
                    buckets["UNANNOTATED"].append(d)

            rain_by_pheno = []
            for st, items in sorted(buckets.items(), key=lambda kv: (0 if kv[0] == "ALL" else 1, -len(kv[1]))):
                rain_by_pheno.append(
                    {
                        "phenology_stage": st,
                        "n_observations": len(items),
                        "doy_median": _med([x["observed_doy"] for x in items]),
                        "precip_7d_median_mm": _med([x["precip_7d_mm"] for x in items]),
                        "precip_30d_median_mm": _med([x["precip_30d_mm"] for x in items]),
                        "precip_90d_median_mm": _med([x["precip_90d_mm"] for x in items]),
                        "precip_365d_median_mm": _med([x["precip_365d_mm"] for x in items]),
                        "water_balance_30d_mean_mm": _mean([x["water_balance_30d_mm"] for x in items]),
                        "days_since_rain_1mm_median": _med([x["days_since_rain_1mm"] for x in items]),
                        "mean_temp_30d_mean_c": _mean([x["mean_temp_30d_c"] for x in items]),
                    }
                )

            top_species = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT st.species_symbol, st.scientific_name, st.common_name,
                           st.n_observations, st.dominant_substrate_code, st.dominant_substrate_group
                    FROM species_substrate_stats st
                    INNER JOIN species sp ON sp.usda_symbol = st.species_symbol
                    WHERE sp.{col} = ? COLLATE NOCASE
                    ORDER BY st.n_observations DESC
                    LIMIT 25
                    """,
                    (name,),
                ).fetchall()
            ]

            return {
                "rank": col,
                "taxon_name": name,
                "n_observations": obs_count[0],
                "n_species_observed": obs_count[1],
                "total_us_species": total_us_sp,
                "code_counts": dict(code_counts.most_common()),
                "group_counts": dict(group_counts.most_common()),
                "by_source": dict(by_source),
                "gnatsgo_summary": gnatsgo_summary,
                "rainfall_by_phenology": rain_by_pheno,
                "top_species": top_species,
            }
        finally:
            conn.close()

    def list_observations(
        self,
        *,
        q: str = "",
        species: str = "",
        substrate: str = "",
        phenology: str = "",
        state: str = "",
        has_notes: bool = False,
        limit: int = 36,
        offset: int = 0,
    ) -> dict[str, Any]:
        conn = self._connect_ro()
        try:
            clauses = ["1=1"]
            params: list[Any] = []
            if q:
                clauses.append(
                    "(o.scientific_name LIKE ? OR COALESCE(o.common_name,'') LIKE ? "
                    "OR COALESCE(o.description,'') LIKE ? OR COALESCE(o.place_guess,'') LIKE ?)"
                )
                like = f"%{q}%"
                params.extend([like, like, like, like])
            if species:
                clauses.append("(o.species_symbol = ? COLLATE NOCASE OR o.scientific_name LIKE ?)")
                params.extend([species, f"%{species}%"])
            if state:
                clauses.append("o.state_code = ?")
                params.append(state.upper())
            if has_notes:
                clauses.append("o.description IS NOT NULL AND o.description != ''")
            if substrate:
                clauses.append(
                    "EXISTS (SELECT 1 FROM observation_substrates s "
                    "WHERE s.inat_id = o.inat_id AND (s.substrate_code = ? OR s.substrate_group = ?))"
                )
                params.extend([substrate.upper(), substrate.upper()])
            if phenology:
                clauses.append(
                    "EXISTS (SELECT 1 FROM observation_phenology ph "
                    "WHERE ph.inat_id = o.inat_id AND ph.phenology_stage = ?)"
                )
                params.append(phenology.upper())

            where_sql = " AND ".join(clauses)
            total = conn.execute(
                f"SELECT COUNT(*) FROM observations o WHERE {where_sql}", params
            ).fetchone()[0]

            rows = conn.execute(
                f"""
                SELECT
                    o.inat_id, o.url, o.species_symbol, o.scientific_name, o.common_name,
                    o.observed_on, o.state_code, o.place_guess, o.latitude, o.longitude,
                    o.obscured, o.description, o.data_source, o.source_collection, o.habitat_text,
                    (SELECT COALESCE(p.url_medium, p.url_square)
                     FROM observation_photos p WHERE p.inat_id = o.inat_id
                     ORDER BY p.photo_index ASC LIMIT 1) AS photo_url,
                    (SELECT GROUP_CONCAT(ph.phenology_stage, ',')
                     FROM observation_phenology ph WHERE ph.inat_id = o.inat_id) AS phenology,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'field_measured' LIMIT 1) AS field_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'photo_vision' LIMIT 1) AS photo_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'notes_nlp' AND s.substrate_code != 'UNKN' LIMIT 1) AS notes_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'gnatsgo_inferred' LIMIT 1) AS gnatsgo_sub,
                    gm.muname, gm.texture_desc, gm.ph_h2o,
                    r.precip_7d_mm, r.precip_30d_mm, r.precip_365d_mm,
                    r.mean_temp_30d_c, r.precip_source
                FROM observations o
                LEFT JOIN observation_gnatsgo og ON og.inat_id = o.inat_id
                LEFT JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                LEFT JOIN observation_rainfall r ON r.inat_id = o.inat_id
                WHERE {where_sql}
                ORDER BY o.observed_on DESC, o.inat_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(100, limit)), max(0, offset)],
            ).fetchall()

            return {"total": total, "items": [dict(r) for r in rows]}
        finally:
            conn.close()

    def list_outliers(
        self,
        *,
        q: str = "",
        axis: str = "",
        review: str = "unreviewed",
        source: str = "",
        has_photo: bool = False,
        min_score: float = 0.0,
        limit: int = 24,
        offset: int = 0,
    ) -> dict[str, Any]:
        conn = self._connect_ro()
        try:
            # Summary stats across the full observation_outliers table
            axis_counts = dict(
                conn.execute(
                    "SELECT primary_axis, COUNT(*) FROM observation_outliers GROUP BY primary_axis"
                ).fetchall()
            )
            verdict_counts = dict(
                conn.execute(
                    """
                    SELECT r.verdict, COUNT(*)
                    FROM outlier_reviews r
                    INNER JOIN observation_outliers ou ON ou.inat_id = r.inat_id
                    GROUP BY r.verdict
                    """
                ).fetchall()
            )
            last_comp = conn.execute(
                "SELECT MAX(computed_at) FROM observation_outliers"
            ).fetchone()[0]

            clauses = ["ou.overall_score >= ?"]
            params: list[Any] = [max(0.0, min_score)]

            if q:
                clauses.append(
                    "(ou.scientific_name LIKE ? OR ou.species_symbol LIKE ? "
                    "OR COALESCE(o.state_code,'') LIKE ? OR COALESCE(o.place_guess,'') LIKE ? "
                    "OR COALESCE(ou.reasons_json,'') LIKE ? OR COALESCE(rv.notes,'') LIKE ?)"
                )
                like = f"%{q}%"
                params.extend([like, like, like, like, like, like])
            if axis in ("substrate", "soil", "weather", "phenology", "phenology_flw", "phenology_frt", "phenology_wx", "multi"):
                if axis == "multi":
                    clauses.append("ou.primary_axis = 'multi'")
                elif axis == "substrate":
                    clauses.append("ou.substrate_score > 0")
                elif axis == "soil":
                    clauses.append("ou.soil_score > 0")
                elif axis == "weather":
                    clauses.append("ou.weather_score > 0")
                elif axis == "phenology":
                    clauses.append("ou.phenology_score > 0")
                elif axis == "phenology_flw":
                    clauses.append("ou.phenology_score > 0 AND ou.reasons_json LIKE '%flowering_doy%'")
                elif axis == "phenology_frt":
                    clauses.append("ou.phenology_score > 0 AND ou.reasons_json LIKE '%fruiting_doy%'")
                elif axis == "phenology_wx":
                    clauses.append("ou.phenology_score > 0 AND ou.reasons_json LIKE '%phenology_co_weather%'")
            if source:
                clauses.append("o.data_source = ?")
                params.append(source)
            if has_photo:
                clauses.append("EXISTS (SELECT 1 FROM observation_photos p WHERE p.inat_id = o.inat_id)")

            if review == "unreviewed":
                clauses.append("rv.inat_id IS NULL")
            elif review == "reviewed":
                clauses.append("rv.inat_id IS NOT NULL")
            elif review and review != "all":
                clauses.append("rv.verdict = ?")
                params.append(review)

            where_sql = " AND ".join(clauses)
            needs_obs_join = bool(q or source or has_photo)
            if needs_obs_join:
                total = conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM observation_outliers ou
                    INNER JOIN observations o ON o.inat_id = ou.inat_id
                    LEFT JOIN outlier_reviews rv ON rv.inat_id = ou.inat_id
                    WHERE {where_sql}
                    """,
                    params,
                ).fetchone()[0]
            else:
                total = conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM observation_outliers ou
                    LEFT JOIN outlier_reviews rv ON rv.inat_id = ou.inat_id
                    WHERE {where_sql}
                    """,
                    params,
                ).fetchone()[0]

            rows = conn.execute(
                f"""
                SELECT
                    ou.inat_id, ou.species_symbol, ou.scientific_name, ou.n_species_obs,
                    ou.primary_axis, ou.overall_score, ou.substrate_score, ou.soil_score, ou.weather_score, ou.phenology_score,
                    ou.reasons_json,
                    COALESCE(NULLIF(ou.species_profile_json, ''), sop.profile_json, '{{}}') AS species_profile_json,
                    ou.computed_at,
                    o.url, o.common_name, o.observed_on, o.state_code, o.place_guess,
                    o.latitude, o.longitude, o.obscured, o.description,
                    o.data_source, o.source_collection, o.habitat_text,
                    rv.verdict AS review_verdict, rv.suggested_substrate_code AS review_substrate,
                    rv.notes AS review_notes, rv.reviewer AS review_reviewer, rv.reviewed_at AS review_at,
                    (SELECT COALESCE(p.url_medium, p.url_square)
                     FROM observation_photos p WHERE p.inat_id = o.inat_id
                     ORDER BY p.photo_index ASC LIMIT 1) AS photo_url,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'manual' LIMIT 1) AS manual_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'field_measured' LIMIT 1) AS field_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'photo_vision' LIMIT 1) AS photo_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'notes_nlp' AND s.substrate_code != 'UNKN' LIMIT 1) AS notes_sub,
                    (SELECT s.substrate_code FROM observation_substrates s
                     WHERE s.inat_id = o.inat_id AND s.source = 'gnatsgo_inferred' LIMIT 1) AS gnatsgo_sub,
                    gm.muname, gm.texture_desc, gm.ph_h2o, gm.sand_pct, gm.organic_matter_pct,
                    r.precip_30d_mm, r.precip_365d_mm, r.mean_temp_30d_c
                FROM observation_outliers ou
                INNER JOIN observations o ON o.inat_id = ou.inat_id
                LEFT JOIN species_outlier_profiles sop ON sop.species_symbol = ou.species_symbol
                LEFT JOIN outlier_reviews rv ON rv.inat_id = ou.inat_id
                LEFT JOIN observation_gnatsgo og ON og.inat_id = o.inat_id
                LEFT JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                LEFT JOIN observation_rainfall r ON r.inat_id = o.inat_id
                WHERE {where_sql}
                ORDER BY ou.overall_score DESC, ou.inat_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(100, limit)), max(0, offset)],
            ).fetchall()

            items = []
            for row in rows:
                d = dict(row)
                d["inat_id_str"] = str(d["inat_id"])
                d["reasons"] = json.loads(d.pop("reasons_json") or "[]")
                d["species_profile"] = json.loads(d.pop("species_profile_json") or "{}")
                items.append(d)

            total_all = sum(int(v) for v in axis_counts.values())
            total_reviewed = sum(int(v) for v in verdict_counts.values())
            return {
                "total": total,
                "summary": {
                    "total_all": total_all,
                    "multi": int(axis_counts.get("multi", 0)),
                    "substrate": int(axis_counts.get("substrate", 0)),
                    "soil": int(axis_counts.get("soil", 0)),
                    "weather": int(axis_counts.get("weather", 0)),
                    "phenology": int(axis_counts.get("phenology", 0)),
                    "reviewed": total_reviewed,
                    "verdict_counts": verdict_counts,
                    "computed_at": last_comp,
                },
                "items": items,
            }
        finally:
            conn.close()


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>plant-ag-enet — US Plant Ecology Explorer</title>
<style>
  :root {
    --bg: #0c1210; --panel: #131c19; --panel2: #192521; --border: #253630;
    --text: #e6efe9; --muted: #8ea398; --accent: #34d399; --accent2: #60a5fa;
    --rock: #94a3b8; --soil: #d97706; --dist: #f87171; --orgn: #34d399; --wetl: #38bdf8; --unkn: #64748b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 14px 24px;
           background: var(--panel); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; display: flex; align-items: center; gap: 10px; }
  header h1 span { color: var(--accent); font-weight: 700; }
  nav { display: flex; gap: 6px; }
  nav button { background: transparent; border: 1px solid var(--border); color: var(--muted); padding: 7px 14px;
               border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }
  nav button.active, nav button:hover { background: var(--panel2); color: var(--text); border-color: var(--accent); }
  main { max-width: 1440px; margin: 0 auto; padding: 20px 24px 60px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 20px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--text); }
  .kpi .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }
  input, select { background: var(--panel); border: 1px solid var(--border); color: var(--text);
                  padding: 8px 11px; border-radius: 8px; font-size: 13px; }
  input[type=search] { min-width: 240px; flex: 1; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase;
       letter-spacing: 0.4px; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  td { padding: 9px 10px; border-bottom: 1px solid rgba(37,54,48,0.55); vertical-align: middle; }
  tr.clickable:hover { background: var(--panel2); cursor: pointer; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700;
           letter-spacing: 0.3px; border: 1px solid transparent; }
  .g-ROCK { background: rgba(148,163,184,0.18); color: #cbd5e1; border-color: rgba(148,163,184,0.35); }
  .g-SOIL { background: rgba(217,119,6,0.18); color: #fbbf24; border-color: rgba(217,119,6,0.35); }
  .g-DIST { background: rgba(248,113,113,0.18); color: #fca5a5; border-color: rgba(248,113,113,0.35); }
  .g-ORGN { background: rgba(52,211,153,0.18); color: #6ee7b7; border-color: rgba(52,211,153,0.35); }
  .g-WETL { background: rgba(56,189,248,0.18); color: #7dd3fc; border-color: rgba(56,189,248,0.35); }
  .g-UNKN { background: rgba(100,116,139,0.2); color: #94a3b8; border-color: rgba(100,116,139,0.35); }
  .pill { display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; background: var(--panel2);
          color: var(--muted); border: 1px solid var(--border); margin-right: 4px; }
  .bar-row { display: grid; grid-template-columns: 78px 1fr 56px; gap: 10px; align-items: center; margin: 6px 0; font-size: 12px; }
  .bar-track { height: 9px; background: #0a0f0d; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 6px; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
  .obs-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 12px; }
  .obs-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }
  .obs-card img { width: 100%; height: 175px; object-fit: cover; background: #090e0c; }
  .obs-card .body { padding: 10px 12px; font-size: 12px; display: flex; flex-direction: column; gap: 5px; }
  .muted { color: var(--muted); }
  a { color: var(--accent2); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .pager { display: flex; gap: 10px; align-items: center; justify-content: flex-end; margin-top: 12px; font-size: 13px; }
  .pager button { background: var(--panel2); border: 1px solid var(--border); color: var(--text); padding: 5px 12px; border-radius: 6px; cursor: pointer; }
  .pager button:disabled { opacity: 0.4; cursor: default; }
  .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,0.72); display: none; justify-content: center;
              align-items: flex-start; overflow-y: auto; padding: 30px 16px; z-index: 50; }
  .modal-bg.open { display: flex; }
  .modal { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; max-width: 1120px; width: 100%; padding: 22px 24px; }
  .modal-hdr { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
  .close-btn { background: var(--panel2); border: 1px solid var(--border); color: var(--text); padding: 6px 12px; border-radius: 8px; cursor: pointer; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle; background: var(--muted); }
  .dot.running { background: var(--accent); box-shadow: 0 0 8px var(--accent); animation: pulse 1.6s infinite; }
  .dot.paused { background: #f59e0b; box-shadow: 0 0 6px rgba(245,158,11,0.55); }
  .dot.stopping { background: #fbbf24; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .btn-play { background: #10b981; color: #052e1c; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 700; font-size: 14px; cursor: pointer; display: inline-flex; align-items: center; gap: 8px; }
  .btn-play:hover:not(:disabled) { background: #34d399; }
  .btn-pause { background: #f59e0b; color: #1c1204; border: none; padding: 10px 16px; border-radius: 8px; font-weight: 700; font-size: 14px; cursor: pointer; display: inline-flex; align-items: center; gap: 8px; }
  .btn-pause:hover:not(:disabled) { background: #fbbf24; }
  .btn-pause.resuming { background: #38bdf8; color: #051c29; }
  .btn-pause.resuming:hover:not(:disabled) { background: #7dd3fc; }
  .btn-stop { background: #ef4444; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 700; font-size: 14px; cursor: pointer; display: inline-flex; align-items: center; gap: 8px; }
  .btn-stop:hover:not(:disabled) { background: #f87171; }
  .btn-play:disabled, .btn-pause:disabled, .btn-stop:disabled { opacity: 0.4; cursor: not-allowed; }
  .hv-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .hv-field { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  .hv-subnav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .hv-subnav button { background: var(--panel); border: 1px solid var(--border); color: var(--muted);
                      padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }
  .hv-subnav button.active, .hv-subnav button:hover { background: var(--panel2); color: var(--text); border-color: var(--accent); }
  .hv-split { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.9fr) minmax(0, 0.95fr); gap: 14px; }
  @media (max-width: 1200px) { .hv-split { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 820px) { .hv-split { grid-template-columns: 1fr; } }
  .hv-log { background: #070b09; border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px;
            line-height: 1.5; height: 360px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; color: #cde2d7; }
  .hv-chart-box { background: #070b09; border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px;
                  height: 360px; display: flex; flex-direction: column; justify-content: space-between; }
  .hv-map-box { background: #070b09; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
                height: 360px; display: flex; flex-direction: column; justify-content: space-between; }
  .hv-chart-legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; align-items: center; }
  .hv-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
  .hv-log .ln-cycle { color: #34d399; font-weight: 600; }
  .hv-log .ln-rain { color: #38bdf8; }
  .hv-log .ln-warn { color: #fbbf24; }
  .hv-log .ln-stop { color: #f87171; font-weight: 600; }
  .out-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }
  .out-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }
  .out-card img { width: 100%; height: 210px; object-fit: cover; background: #090e0c; cursor: pointer; }
  .out-card .body { padding: 12px 14px; font-size: 12px; display: flex; flex-direction: column; gap: 7px; flex: 1; }
  .out-reasons { background: #09120f; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; gap: 4px; }
  .out-reason { font-size: 12px; line-height: 1.35; }
  .ax-multi { background: rgba(244,63,94,0.2); color: #fda4af; border-color: rgba(244,63,94,0.4); }
  .ax-substrate { background: rgba(168,85,247,0.2); color: #d8b4fe; border-color: rgba(168,85,247,0.4); }
  .ax-soil { background: rgba(217,119,6,0.2); color: #fcd34d; border-color: rgba(217,119,6,0.4); }
  .ax-phenology { background: rgba(45,212,191,0.2); color: #5eead4; border-color: rgba(45,212,191,0.45); }
  .ax-weather { background: rgba(56,189,248,0.2); color: #7dd3fc; border-color: rgba(56,189,248,0.4); }
  .rv-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; margin-top: auto; display: flex; flex-direction: column; gap: 6px; }
  .rv-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .rv-row select, .rv-row input { padding: 5px 8px; font-size: 12px; }
  .rv-btn { background: var(--accent); color: #052e1c; border: none; padding: 6px 11px; border-radius: 6px; font-weight: 700; font-size: 12px; cursor: pointer; }
  .rv-btn:hover { background: #6ee7b7; }
  .nwpl-OBL { background: rgba(14,165,233,0.22); color: #7dd3fc; border-color: rgba(14,165,233,0.45); }
  .nwpl-FACW { background: rgba(45,212,191,0.2); color: #5eead4; border-color: rgba(45,212,191,0.42); }
  .nwpl-FAC { background: rgba(52,211,153,0.18); color: #6ee7b7; border-color: rgba(52,211,153,0.38); }
  .nwpl-FACU { background: rgba(251,191,36,0.18); color: #fcd34d; border-color: rgba(251,191,36,0.38); }
  .nwpl-UPL { background: rgba(249,115,22,0.18); color: #fdba74; border-color: rgba(249,115,22,0.4); }
  .ph-ok { background: rgba(52,211,153,0.15); color: #6ee7b7; border-color: rgba(52,211,153,0.35); }
  .ph-low { background: rgba(251,191,36,0.18); color: #fcd34d; border-color: rgba(251,191,36,0.4); }
  .ph-high { background: rgba(248,113,113,0.18); color: #fca5a5; border-color: rgba(248,113,113,0.4); }
  .trait-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-top: 10px; }
  .trait-item { background: #09120f; border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 12px; }
  .trait-item .tlbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.4px; color: var(--muted); }
  .trait-item .tval { font-weight: 600; margin-top: 2px; color: var(--text); }
  .hv-timing-wrap { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); }
  .hv-timing-hdr { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .hv-rate-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .hv-rate-pill { background: #09120f; border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .hv-rate-pill b { color: #6ee7b7; }
  .hv-timing-box { background: #070b09; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; overflow-x: auto; }
  .hv-timing-foot { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-top: 8px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1><span>plant-ag-enet</span> US Plant Ecology Explorer</h1>
  <nav>
    <button class="active" data-tab="overview">Overview</button>
    <button data-tab="species">Species</button>
    <button data-tab="taxa">Families &amp; Genera</button>
    <button data-tab="altitude">Altitude &times; Phenology</button>
    <button data-tab="observations">Observations &amp; Photos</button>
    <button data-tab="outliers">Outliers</button>
    <button data-tab="harvester" id="nav-harvester"><span class="dot" id="hv-nav-dot"></span>Harvester</button>
  </nav>
</header>
<main>
  <section id="tab-overview"></section>
  <section id="tab-species" style="display:none"></section>
  <section id="tab-taxa" style="display:none"></section>
  <section id="tab-altitude" style="display:none"></section>
  <section id="tab-observations" style="display:none"></section>
  <section id="tab-outliers" style="display:none"></section>
  <section id="tab-harvester" style="display:none"></section>
</main>
<div class="modal-bg" id="modal-bg" onclick="if(event.target===this) closeModal()">
  <div class="modal" id="modal-content"></div>
</div>
<script>
const GROUP_MAP = {
  CRAG:'ROCK',TALU:'ROCK',GRAV:'ROCK',PAVE:'ROCK',
  SAND:'SOIL',LOAM:'SOIL',CLAY:'SOIL',SILT:'SOIL',CALC:'SOIL',
  DIST:'DIST',ROAD:'DIST',URBN:'DIST',BURN:'DIST',
  DUFF:'ORGN',WOOD:'ORGN',BARK:'ORGN',MOSS:'ORGN',PEAT:'ORGN',
  MUDD:'WETL',WETB:'WETL',AQTQ:'WETL',UNKN:'UNKN'
};
const fmt = (n, d=1) => (n === null || n === undefined) ? '—' : Number(n).toLocaleString(undefined, {maximumFractionDigits: d});
const badge = (code, grp) => {
  if (!code) return '<span class="muted">—</span>';
  const g = grp || GROUP_MAP[code] || 'UNKN';
  return `<span class="badge g-${g}">${code}</span>`;
};
const nwplBadge = (status) => {
  if (!status) return '';
  return `<span class="badge nwpl-${esc(status)}" title="USACE 2022 NWPL Modal Wetland Status">${esc(status)}</span>`;
};
const phVsBadge = (s) => {
  if (s.usda_ph_min == null || s.usda_ph_max == null) return '';
  const rng = `USDA ${fmt(s.usda_ph_min,1)}–${fmt(s.usda_ph_max,1)}`;
  if (s.ph_vs_usda === 'in_range') return `<span class="pill ph-ok" title="Observed median pH is inside USDA range">${rng} ✓</span>`;
  if (s.ph_vs_usda === 'below') return `<span class="pill ph-low" title="Observed median pH is more acidic than USDA min">${rng} (${fmt(s.ph_delta_from_range,1)})</span>`;
  if (s.ph_vs_usda === 'above') return `<span class="pill ph-high" title="Observed median pH is more alkaline than USDA max">${rng} (+${fmt(s.ph_delta_from_range,1)})</span>`;
  return `<span class="pill">${rng}</span>`;
};
function renderPhComparisonSvg(pc) {
  if (!pc) return '';
  const minAxis = 3.0, maxAxis = 9.5;
  const W = 540, H = 92, padL = 24, padR = 24;
  const xOf = v => padL + Math.max(0, Math.min(1, (v - minAxis) / (maxAxis - minAxis))) * (W - padL - padR);
  const ticks = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
  const hasUsda = pc.usda_ph_min != null && pc.usda_ph_max != null;
  const hasObs = pc.obs_median != null;
  const uX1 = hasUsda ? xOf(pc.usda_ph_min) : 0;
  const uX2 = hasUsda ? xOf(pc.usda_ph_max) : 0;
  const medColor = pc.median_status === 'below' ? '#fbbf24' : (pc.median_status === 'above' ? '#f87171' : '#34d399');
  let obsMarkup = '';
  if (hasObs) {
    const p10 = pc.obs_p10 ?? pc.obs_p25 ?? pc.obs_median;
    const p90 = pc.obs_p90 ?? pc.obs_p75 ?? pc.obs_median;
    const p25 = pc.obs_p25 ?? pc.obs_median;
    const p75 = pc.obs_p75 ?? pc.obs_median;
    const xm = xOf(pc.obs_median);
    obsMarkup = `
      <line x1="${xOf(p10).toFixed(1)}" y1="44" x2="${xOf(p90).toFixed(1)}" y2="44" stroke="#94a3b8" stroke-width="2" />
      <line x1="${xOf(p10).toFixed(1)}" y1="38" x2="${xOf(p10).toFixed(1)}" y2="50" stroke="#94a3b8" stroke-width="1.5" />
      <line x1="${xOf(p90).toFixed(1)}" y1="38" x2="${xOf(p90).toFixed(1)}" y2="50" stroke="#94a3b8" stroke-width="1.5" />
      <rect x="${xOf(p25).toFixed(1)}" y="35" width="${Math.max(3, xOf(p75)-xOf(p25)).toFixed(1)}" height="18" rx="3" fill="${medColor}" fill-opacity="0.32" stroke="${medColor}" stroke-width="1.5" />
      <circle cx="${xm.toFixed(1)}" cy="44" r="5.5" fill="${medColor}" stroke="#070b09" stroke-width="1.5" />
      <text x="${xm.toFixed(1)}" y="27" text-anchor="middle" fill="${medColor}" font-size="11" font-weight="700">Obs ${fmt(pc.obs_median,2)}</text>
    `;
  }
  const usdaMarkup = hasUsda ? `
    <rect x="${uX1.toFixed(1)}" y="14" width="${Math.max(4, uX2-uX1).toFixed(1)}" height="52" rx="4" fill="#60a5fa" fill-opacity="0.16" stroke="#60a5fa" stroke-width="1.3" stroke-dasharray="4 3" />
    <text x="${((uX1+uX2)/2).toFixed(1)}" y="11" text-anchor="middle" fill="#93c5fd" font-size="10" font-weight="600">USDA [${fmt(pc.usda_ph_min,1)}–${fmt(pc.usda_ph_max,1)}]</text>
  ` : '';
  return `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:560px;height:auto;display:block;background:#09120f;border:1px solid var(--border);border-radius:8px;padding:4px 0">
      <line x1="${padL}" y1="68" x2="${W-padR}" y2="68" stroke="#253630" stroke-width="1" />
      ${ticks.map(t => {
        const x = xOf(t).toFixed(1);
        return `<line x1="${x}" y1="65" x2="${x}" y2="71" stroke="#475569" stroke-width="1" />
                <text x="${x}" y="84" text-anchor="middle" fill="#8ea398" font-size="10">${t.toFixed(1)}</text>`;
      }).join('')}
      ${usdaMarkup}
      ${obsMarkup}
    </svg>`;
}
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

let OVERVIEW = null;
let ACTIVE_TAB = 'overview';
let HV_AUTO_SCROLL = true;
let HV_LAST_STATUS = null;
let spState = { q:'', substrate:'', group:'', nwpl:'', usda_traits:'', sort:'obs', offset:0, limit:50 };
let txState = { rank:'family', q:'', offset:0, limit:50 };
let altState = { stage:'FLOWERING', direction:'all', family:'', q:'', min_obs:50, min_span:300, sig_only:true, sort:'abs_slope', offset:0, limit:50 };
let obState = { q:'', substrate:'', phenology:'', state:'', has_notes:false, offset:0, limit:36 };

function doyToMonthDay(doy) {
  const d = ((Math.round(doy) - 1) % 365 + 365) % 365;
  const ms = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const md = [31,28,31,30,31,30,31,31,30,31,30,31];
  let rem = d;
  for (let i = 0; i < 12; i++) {
    if (rem < md[i]) return ms[i] + ' ' + (rem + 1);
    rem -= md[i];
  }
  return 'Dec 31';
}

function renderPhenoAltitudeSvg(pa, pts) {
  if (!pa) return '';
  const W = 560, H = 220, padL = 48, padR = 16, padT = 16, padB = 34;
  const eMin = Math.floor(pa.elev_min_m / 100) * 100;
  const eMax = Math.max(eMin + 200, Math.ceil(pa.elev_max_m / 100) * 100);
  const allDoys = [];
  (pts || []).forEach(p => allDoys.push(p[1]));
  (pa.elev_bins || []).forEach(b => { allDoys.push(b.doy_q25, b.doy_q75); });
  const dMin = Math.max(1, Math.floor((Math.min(...allDoys, pa.doy_mean - 40)) / 15) * 15);
  const dMax = Math.min(366, Math.ceil((Math.max(...allDoys, pa.doy_mean + 40)) / 15) * 15);
  const xOf = e => padL + ((e - eMin) / Math.max(1, eMax - eMin)) * (W - padL - padR);
  const yOf = d => padT + (1 - (d - dMin) / Math.max(1, dMax - dMin)) * (H - padT - padB);

  const dots = (pts || []).map(p =>
    `<circle cx="${xOf(p[0]).toFixed(1)}" cy="${yOf(p[1]).toFixed(1)}" r="2.3" fill="#38bdf8" fill-opacity="0.32"><title>${p[0]} m · ${doyToMonthDay(p[1])} (DOY ${p[1]}) · ${p[2]}°N ${esc(p[3])}</title></circle>`
  ).join('');

  const bins = pa.elev_bins || [];
  let ribbon = '';
  let medLine = '';
  if (bins.length >= 2) {
    const upper = bins.map(b => `${xOf(b.elev_mid_m).toFixed(1)},${yOf(b.doy_q75).toFixed(1)}`).join(' ');
    const lower = bins.slice().reverse().map(b => `${xOf(b.elev_mid_m).toFixed(1)},${yOf(b.doy_q25).toFixed(1)}`).join(' ');
    ribbon = `<polygon points="${upper} ${lower}" fill="#34d399" fill-opacity="0.18" />`;
    const mpts = bins.map(b => `${xOf(b.elev_mid_m).toFixed(1)},${yOf(b.doy_median).toFixed(1)}`).join(' ');
    medLine = `<polyline points="${mpts}" fill="none" stroke="#34d399" stroke-width="2.3" />` +
      bins.map(b => `<circle cx="${xOf(b.elev_mid_m).toFixed(1)}" cy="${yOf(b.doy_median).toFixed(1)}" r="3.8" fill="#34d399" stroke="#070b09" stroke-width="1"><title>Elev ~${b.elev_mid_m} m (n=${b.n}): median ${doyToMonthDay(b.doy_median)} (IQR ${doyToMonthDay(b.doy_q25)}–${doyToMonthDay(b.doy_q75)})</title></circle>`).join('');
  }

  // Fitted univariate line across observed elevation span
  const y1 = pa.intercept_doy + pa.slope_days_per_100m * (pa.elev_min_m / 100);
  const y2 = pa.intercept_doy + pa.slope_days_per_100m * (pa.elev_max_m / 100);
  const fitLine = `<line x1="${xOf(pa.elev_min_m).toFixed(1)}" y1="${yOf(y1).toFixed(1)}" x2="${xOf(pa.elev_max_m).toFixed(1)}" y2="${yOf(y2).toFixed(1)}" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="5 3" />`;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map(f => Math.round(eMin + f * (eMax - eMin)));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(f => Math.round(dMin + f * (dMax - dMin)));

  return `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:600px;height:auto;display:block;background:#09120f;border:1px solid var(--border);border-radius:8px">
      ${yTicks.map(t => `<line x1="${padL}" y1="${yOf(t).toFixed(1)}" x2="${W-padR}" y2="${yOf(t).toFixed(1)}" stroke="#1b2b25" stroke-width="1" />
        <text x="${padL-6}" y="${(yOf(t)+3).toFixed(1)}" text-anchor="end" fill="#8ea398" font-size="10">${doyToMonthDay(t)}</text>`).join('')}
      ${xTicks.map(t => `<line x1="${xOf(t).toFixed(1)}" y1="${padT}" x2="${xOf(t).toFixed(1)}" y2="${H-padB}" stroke="#1b2b25" stroke-width="1" />
        <text x="${xOf(t).toFixed(1)}" y="${H-16}" text-anchor="middle" fill="#8ea398" font-size="10">${t} m</text>`).join('')}
      <text x="${(padL+W-padR)/2}" y="${H-3}" text-anchor="middle" fill="#6b8076" font-size="10">Elevation (3DEP 10 m DEM) · Green = band median/IQR · Gold dashed = OLS fit</text>
      ${ribbon}${dots}${fitLine}${medLine}
    </svg>`;
}

document.querySelectorAll('nav button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    ACTIVE_TAB = tab;
    ['overview','species','taxa','altitude','observations','outliers','harvester'].forEach(t => {
      document.getElementById('tab-'+t).style.display = (t === tab) ? '' : 'none';
    });
    if (tab === 'overview') loadOverview();
    if (tab === 'species') loadSpecies();
    if (tab === 'taxa') loadTaxa();
    if (tab === 'altitude') loadAltitude();
    if (tab === 'observations') loadObservations();
    if (tab === 'outliers') loadOutliers();
    if (tab === 'harvester') {
      loadHarvester();
      if (HV_FILTER === 'coordinated') ensureCoordTimingLoop();
    }
  });
});

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function closeModal() { document.getElementById('modal-bg').classList.remove('open'); }
function openModal(html) {
  document.getElementById('modal-content').innerHTML = html;
  document.getElementById('modal-bg').classList.add('open');
}

async function loadOverview() {
  const [o, phCmp] = await Promise.all([
    api('/api/overview'),
    api('/api/ph_comparison?min_obs=10&limit=6').catch(() => null),
  ]);
  OVERVIEW = o;
  const maxSub = Math.max(1, ...(o.top_substrates || []).map(x => x.cnt));
  const maxGrp = Math.max(1, ...(o.substrate_groups || []).map(x => x.cnt));
  const phSection = (phCmp && phCmp.n_species > 0) ? `
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px">
        <h3 style="margin:0">USDA PLANTS pH Range vs. Observed gNATSGO Soil pH <span class="muted" style="font-size:12px;font-weight:400">(site-deduped ~100 m cells, ≥${phCmp.min_obs} unique sites, N=${fmt(phCmp.n_species,0)})</span></h3>
        <div>
          <span class="pill ph-ok">In range: <b>${fmt(phCmp.pct_in_range,1)}%</b> (${fmt(phCmp.n_in_range,0)})</span>
          <span class="pill ph-low">More acidic: <b>${fmt(phCmp.pct_below,1)}%</b> (${fmt(phCmp.n_below,0)})</span>
          <span class="pill ph-high">More alkaline: <b>${fmt(phCmp.pct_above,1)}%</b> (${fmt(phCmp.n_above,0)})</span>
          ${phCmp.pearson_r!=null ? `<span class="pill">r = <b>${fmt(phCmp.pearson_r,3)}</b> · bias ${phCmp.mean_bias_ph>=0?'+':''}${fmt(phCmp.mean_bias_ph,2)} pH</span>` : ''}
        </div>
      </div>
      <div class="grid2">
        <div>
          <h4 style="margin:4px 0 8px;color:#fcd34d">Most Acidic vs. USDA Minimum</h4>
          <table>
            <thead><tr><th>Species</th><th>Obs Med (IQR)</th><th>USDA Range</th><th>Δ</th></tr></thead>
            <tbody>
              ${(phCmp.top_below||[]).map(r => `
                <tr class="clickable" onclick="showSpecies('${esc(r.species_symbol)}')">
                  <td><i>${esc(r.scientific_name)}</i> ${nwplBadge(r.nwpl_status)}<div class="muted" style="font-size:11px">${fmt(r.n_sites??r.n_gnatsgo_ph,0)} sites (${fmt(r.n_gnatsgo_obs??r.n_gnatsgo_ph,0)} obs)</div></td>
                  <td><b>${fmt(r.obs_median_ph,2)}</b> <span class="muted">(${fmt(r.obs_p25_ph,1)}–${fmt(r.obs_p75_ph,1)})</span></td>
                  <td>${fmt(r.usda_ph_min,1)}–${fmt(r.usda_ph_max,1)}</td>
                  <td><span class="pill ph-low">${fmt(r.delta_ph,2)}</span></td>
                </tr>`).join('')}
            </tbody>
          </table>
        </div>
        <div>
          <h4 style="margin:4px 0 8px;color:#fca5a5">Most Alkaline vs. USDA Maximum</h4>
          <table>
            <thead><tr><th>Species</th><th>Obs Med (IQR)</th><th>USDA Range</th><th>Δ</th></tr></thead>
            <tbody>
              ${(phCmp.top_above||[]).map(r => `
                <tr class="clickable" onclick="showSpecies('${esc(r.species_symbol)}')">
                  <td><i>${esc(r.scientific_name)}</i> ${nwplBadge(r.nwpl_status)}<div class="muted" style="font-size:11px">${fmt(r.n_sites??r.n_gnatsgo_ph,0)} sites (${fmt(r.n_gnatsgo_obs??r.n_gnatsgo_ph,0)} obs)</div></td>
                  <td><b>${fmt(r.obs_median_ph,2)}</b> <span class="muted">(${fmt(r.obs_p25_ph,1)}–${fmt(r.obs_p75_ph,1)})</span></td>
                  <td>${fmt(r.usda_ph_min,1)}–${fmt(r.usda_ph_max,1)}</td>
                  <td><span class="pill ph-high">+${fmt(r.delta_ph,2)}</span></td>
                </tr>`).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>` : '';
  const maxYr = Math.max(1, ...(o.yearly_stats || []).map(x => x.total || 0));
  const yearlySection = (o.yearly_stats && o.yearly_stats.length > 0) ? `
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px">
        <h3 style="margin:0">Yearly Observation &amp; Species Breakdown</h3>
        <span class="muted" style="font-size:12px">Grouped by observation year · cached 60s</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Year</th>
            <th style="text-align:right">iNat</th>
            <th style="text-align:right">SEINet</th>
            <th style="text-align:right">BLM AIM</th>
            <th style="text-align:right">USA-NPN</th>
            <th style="text-align:right">Total Obs</th>
            <th style="width:140px">Volume</th>
            <th style="text-align:right">Species</th>
          </tr>
        </thead>
        <tbody>
          ${o.yearly_stats.map(r => `
            <tr>
              <td><b>${esc(r.year)}</b></td>
              <td style="text-align:right">${fmt(r.inaturalist,0)}</td>
              <td style="text-align:right">${fmt(r.seinet,0)}</td>
              <td style="text-align:right">${fmt(r.blm_aim,0)}</td>
              <td style="text-align:right">${fmt(r.usa_npn,0)}</td>
              <td style="text-align:right"><b>${fmt(r.total,0)}</b></td>
              <td><div class="bar-track" style="height:8px"><div class="bar-fill" style="width:${(100*(r.total||0)/maxYr).toFixed(1)}%"></div></div></td>
              <td style="text-align:right">${fmt(r.species,0)}</td>
            </tr>`).join('')}
        </tbody>
      </table>
    </div>` : '';
  document.getElementById('tab-overview').innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="lbl">US Plant Species</div><div class="val">${fmt(o.species,0)}</div><div class="sub">${fmt(o.species_synonyms,0)} synonyms</div></div>
      <div class="kpi"><div class="lbl">Observed Taxa</div><div class="val">${fmt(o.species_with_observations,0)}</div><div class="sub">${fmt(o.families_observed,0)} families · ${fmt(o.genera_observed,0)} genera</div></div>
      <div class="kpi"><div class="lbl">Observations</div><div class="val">${fmt(o.observations,0)}</div><div class="sub">${fmt(o.observation_photos,0)} photos · ${fmt(o.observation_phenology,0)} phenology</div></div>
      <div class="kpi"><div class="lbl">gNATSGO Enriched</div><div class="val">${fmt(o.observation_gnatsgo,0)}</div><div class="sub">${fmt(o.gnatsgo_mapunits,0)} unique mapunits</div></div>
      <div class="kpi"><div class="lbl">Rainfall Enriched</div><div class="val">${fmt(o.observation_rainfall,0)}</div><div class="sub">${fmt(o.species_rainfall_phenology_stats,0)} species×pheno rows</div></div>
      <div class="kpi"><div class="lbl">Reference Traits</div><div class="val">${fmt(o.species_nwpl||0,0)}</div><div class="sub">USACE NWPL · ${fmt(o.species_usda_characteristics||0,0)} USDA Traits</div></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3 style="margin-top:0">Top Substrate Codes</h3>
        ${(o.top_substrates||[]).map(r => `
          <div class="bar-row">
            <div>${badge(r.substrate_code, r.substrate_group)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(100*r.cnt/maxSub).toFixed(1)}%"></div></div>
            <div style="text-align:right">${fmt(r.cnt,0)}</div>
          </div>`).join('')}
      </div>
      <div class="card">
        <h3 style="margin-top:0">Hierarchical Substrate Groups &amp; Sources</h3>
        ${(o.substrate_groups||[]).map(r => `
          <div class="bar-row">
            <div>${badge(r.substrate_group, r.substrate_group)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(100*r.cnt/maxGrp).toFixed(1)}%"></div></div>
            <div style="text-align:right">${fmt(r.cnt,0)}</div>
          </div>`).join('')}
        <h4 style="margin:18px 0 8px">Observation Data Sources</h4>
        <div style="margin-bottom:10px">${Object.entries(o.observations_by_source||{}).map(([k,v]) => `<span class="pill">${esc(k)}: <b>${fmt(v,0)}</b></span>`).join('')}</div>
        <h4 style="margin:14px 0 8px">Rainfall Provenance &amp; NWPL Breakdown</h4>
        <div style="margin-bottom:8px">${(o.rainfall_by_source||[]).map(r => `<span class="pill">${esc(r.source)}: <b>${fmt(r.cnt,0)}</b></span>`).join('')}</div>
        <div>${(o.nwpl_by_status||[]).map(r => `${nwplBadge(r.status)} <span class="muted" style="font-size:11px;margin-right:8px">${fmt(r.cnt,0)}</span>`).join('')}</div>
      </div>
    </div>
    ${yearlySection}
    ${phSection}`;
}

async function loadSpecies() {
  const el = document.getElementById('tab-species');
  if (!el.dataset.init) {
    el.dataset.init = '1';
    const codes = Object.keys(GROUP_MAP);
    el.innerHTML = `
      <div class="controls">
        <input id="sp-q" type="search" placeholder="Search scientific name, common name, family, or USDA symbol..." />
        <select id="sp-sub"><option value="">All substrates</option>${codes.map(c=>`<option value="${c}">${c}</option>`).join('')}</select>
        <select id="sp-grp"><option value="">All groups</option>${['ROCK','SOIL','DIST','ORGN','WETL'].map(g=>`<option value="${g}">${g}</option>`).join('')}</select>
        <select id="sp-nwpl">
          <option value="">All NWPL</option>
          <option value="ANY">Any NWPL listed</option>
          <option value="OBL">OBL (Obligate Wetland)</option>
          <option value="FACW">FACW (Facultative Wetland)</option>
          <option value="FAC">FAC (Facultative)</option>
          <option value="FACU">FACU (Facultative Upland)</option>
          <option value="UPL">UPL (Upland)</option>
        </select>
        <select id="sp-usda">
          <option value="">All USDA pH / Traits</option>
          <option value="has_usda">Has USDA Characteristics</option>
          <option value="ph_outside">Obs pH Outside USDA Range</option>
          <option value="ph_below">Obs pH Below USDA Min</option>
          <option value="ph_above">Obs pH Above USDA Max</option>
          <option value="ph_in_range">Obs pH Inside USDA Range</option>
        </select>
        <select id="sp-sort">
          <option value="obs">Sort: Most observations</option>
          <option value="ph_diff">Sort: Largest pH gap vs USDA</option>
          <option value="specialist">Sort: Substrate specialist</option>
          <option value="rain365">Sort: Wettest (365d)</option>
          <option value="name">Sort: Scientific name</option>
        </select>
      </div>
      <div class="card"><div id="sp-table">Loading...</div></div>`;
    let timer = null;
    document.getElementById('sp-q').oninput = e => { clearTimeout(timer); timer = setTimeout(() => { spState.q = e.target.value; spState.offset = 0; loadSpecies(); }, 220); };
    document.getElementById('sp-sub').onchange = e => { spState.substrate = e.target.value; spState.offset = 0; loadSpecies(); };
    document.getElementById('sp-grp').onchange = e => { spState.group = e.target.value; spState.offset = 0; loadSpecies(); };
    document.getElementById('sp-nwpl').onchange = e => { spState.nwpl = e.target.value; spState.offset = 0; loadSpecies(); };
    document.getElementById('sp-usda').onchange = e => { spState.usda_traits = e.target.value; spState.offset = 0; loadSpecies(); };
    document.getElementById('sp-sort').onchange = e => { spState.sort = e.target.value; spState.offset = 0; loadSpecies(); };
  }
  const qs = new URLSearchParams(spState);
  const data = await api('/api/species?' + qs.toString());
  document.getElementById('sp-table').innerHTML = `
    <div class="muted" style="margin-bottom:8px">${fmt(data.total,0)} species matched (click any row for full soil, USDA pH comparison, NWPL, rainfall &amp; photos)</div>
    <table>
      <thead><tr>
        <th>Species</th><th>Family / NWPL</th><th>Obs</th><th>Dominant Substrate</th>
        <th>Specialist</th><th>Obs Soil / pH vs. USDA</th><th>Med Rain 30d / 365d</th>
      </tr></thead>
      <tbody>
        ${data.items.map(s => `
          <tr class="clickable" onclick="showSpecies('${esc(s.species_symbol)}')">
            <td><b><i>${esc(s.scientific_name)}</i></b><div class="muted" style="font-size:11px">${esc(s.common_name||'')} [${esc(s.species_symbol)}]</div></td>
            <td>${esc(s.family||'—')} ${nwplBadge(s.nwpl_status)}</td>
            <td><b>${fmt(s.n_observations,0)}</b></td>
            <td>${badge(s.dominant_substrate_code, s.dominant_substrate_group)} <span class="muted" style="font-size:11px">${esc(s.dominant_substrate_group||'')}</span></td>
            <td>${fmt(s.substrate_specialist_score, 2)}</td>
            <td>
              <div>${esc(s.modal_texture||'—')} ${s.median_ph!=null ? `<span class="pill">pH ${fmt(s.median_ph,1)}</span>` : ''}</div>
              ${s.usda_ph_min!=null ? `<div style="margin-top:3px">${phVsBadge(s)}</div>` : ''}
            </td>
            <td>${s.precip_30d_median_mm!=null ? `${fmt(s.precip_30d_median_mm,1)} / ${fmt(s.precip_365d_median_mm,0)} mm` : '<span class="muted">—</span>'}</td>
          </tr>`).join('')}
      </tbody>
    </table>
    <div class="pager">
      <button ${spState.offset<=0?'disabled':''} onclick="spState.offset=Math.max(0,spState.offset-spState.limit);loadSpecies()">Prev</button>
      <span>${spState.offset+1}–${Math.min(data.total, spState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${spState.offset+spState.limit>=data.total?'disabled':''} onclick="spState.offset+=spState.limit;loadSpecies()">Next</button>
    </div>`;
}

async function showSpecies(symbol) {
  const d = await api('/api/species/' + encodeURIComponent(symbol));
  const codes = Object.entries(d.code_distribution || {});
  const cont = (d.gnatsgo_summary || {}).continuous || {};
  const cat = (d.gnatsgo_summary || {}).categorical || {};
  const uc = d.usda_characteristics;
  const nw = d.nwpl;
  const pc = d.ph_comparison;
  const allRain = (d.rainfall_by_phenology || []).find(r => r.phenology_stage === 'ALL');
  const paList = d.phenology_altitude || [];
  const paPts = d.phenology_altitude_points || {};

  let altCard = '';
  if (paList.length) {
    const p0 = paList[0];
    const pts0 = paPts[p0.phenology_stage] || [];
    const sgnColor = v => (v == null ? 'var(--muted)' : (v > 0 ? '#34d399' : '#f87171'));
    altCard = `
      <div class="card">
        <h4 style="margin-top:0">Intraspecies Phenology Timing vs. Altitude (Hopkins' Law)</h4>
        <div style="display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:14px;align-items:start">
          <div>
            <div style="font-size:12px;color:var(--muted);margin-bottom:6px">
              <b>${esc(p0.phenology_stage)}</b> · ${fmt(p0.n_obs,0)} exact-coord obs across ${fmt(p0.elev_min_m,0)}–${fmt(p0.elev_max_m,0)} m (span ${fmt(p0.elev_span_m,0)} m)
            </div>
            ${renderPhenoAltitudeSvg(p0, pts0)}
          </div>
          <div>
            <table>
              <thead><tr><th>Stage</th><th>n</th><th>Elev Span</th><th>Raw d/100m</th><th>Lat-Adj d/100m</th><th>d/°Lat</th><th>R²</th></tr></thead>
              <tbody>
                ${paList.map(r => `<tr>
                  <td><b>${esc(r.phenology_stage)}</b></td>
                  <td>${fmt(r.n_obs,0)}</td>
                  <td>${fmt(r.elev_min_m,0)}–${fmt(r.elev_max_m,0)}m</td>
                  <td style="color:${sgnColor(r.slope_days_per_100m)}">${r.slope_days_per_100m >= 0 ? '+' : ''}${fmt(r.slope_days_per_100m,2)}</td>
                  <td style="color:${sgnColor(r.adj_slope_days_per_100m)};font-weight:700">${r.adj_slope_days_per_100m != null ? ((r.adj_slope_days_per_100m >= 0 ? '+' : '') + fmt(r.adj_slope_days_per_100m,2)) : '—'}</td>
                  <td>${r.adj_slope_days_per_deg_lat != null ? ((r.adj_slope_days_per_deg_lat >= 0 ? '+' : '') + fmt(r.adj_slope_days_per_deg_lat,2)) : '—'}</td>
                  <td>${fmt(r.r2_multivariate ?? r.r2_univariate,2)}</td>
                </tr>`).join('')}
              </tbody>
            </table>
            <div class="muted" style="font-size:11px;margin-top:8px">
              Positive slope = later at higher elevation (spring cooling / Hopkins' Law). Negative slope = earlier at higher elevation (often autumn bloomers compressing before frost).
            </div>
          </div>
        </div>
      </div>`;
  }

  let traitsCard = '';
  if (uc || nw) {
    const texPills = uc ? [
      uc.adapted_coarse_soil === 1 ? '<span class="pill ph-ok">Coarse ✓</span>' : (uc.adapted_coarse_soil === 0 ? '<span class="pill">Coarse ✗</span>' : ''),
      uc.adapted_medium_soil === 1 ? '<span class="pill ph-ok">Medium ✓</span>' : (uc.adapted_medium_soil === 0 ? '<span class="pill">Medium ✗</span>' : ''),
      uc.adapted_fine_soil === 1 ? '<span class="pill ph-ok">Fine ✓</span>' : (uc.adapted_fine_soil === 0 ? '<span class="pill">Fine ✗</span>' : ''),
    ].filter(Boolean).join('') : '';

    const phSummaryLine = (pc && pc.usda_ph_min != null && (pc.n_sites_ph || pc.n_exact_ph) > 0) ? `
      <div style="font-size:12px;margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;align-items:center">
        <span class="pill">${fmt(pc.n_sites_ph ?? pc.n_exact_ph,0)} unique ~100m sites (${fmt(pc.n_exact_ph,0)} obs)</span>
        <span class="pill">p10–p90: ${fmt(pc.obs_p10,1)}–${fmt(pc.obs_p90,1)}</span>
        <span class="pill">IQR: ${fmt(pc.obs_p25,1)}–${fmt(pc.obs_p75,1)}</span>
        ${pc.pct_in_range != null ? `<span class="pill ph-ok">${fmt(pc.pct_in_range,1)}% of sites in USDA</span>` : ''}
        ${pc.pct_below > 0 ? `<span class="pill ph-low">${fmt(pc.pct_below,1)}% below</span>` : ''}
        ${pc.pct_above > 0 ? `<span class="pill ph-high">${fmt(pc.pct_above,1)}% above</span>` : ''}
        ${(pc.raw_obs_median != null && pc.obs_median != null && Math.abs(pc.raw_obs_median - pc.obs_median) >= 0.25) ? `<span class="pill" title="Unweighted observation median before ~100m site deduplication">raw obs med: ${fmt(pc.raw_obs_median,2)}</span>` : ''}
      </div>` : '';

    const traitItems = uc ? [
      (uc.precip_min_mm != null || uc.precip_max_mm != null)
        ? ['USDA Precip / yr', `${fmt(uc.precip_min_mm,0)}–${fmt(uc.precip_max_mm,0)} mm` + (allRain?.precip_365d_median_mm != null ? ` (obs med ${fmt(allRain.precip_365d_median_mm,0)})` : '')]
        : null,
      uc.temp_min_c != null ? ['Min Temp Tolerance', `${fmt(uc.temp_min_c,1)} °C`] : null,
      uc.frost_free_days_min != null ? ['Min Frost-Free Days', `${fmt(uc.frost_free_days_min,0)} d`] : null,
      uc.root_depth_min_cm != null ? ['Min Root Depth', `${fmt(uc.root_depth_min_cm,0)} cm`] : null,
      uc.drought_tolerance ? ['Drought Tolerance', uc.drought_tolerance] : null,
      uc.moisture_use ? ['Moisture Use', uc.moisture_use] : null,
      uc.salinity_tolerance ? ['Salinity Tolerance', uc.salinity_tolerance] : null,
      uc.caco3_tolerance ? ['CaCO₃ Tolerance', uc.caco3_tolerance] : null,
      uc.anaerobic_tolerance ? ['Anaerobic Tolerance', uc.anaerobic_tolerance] : null,
      uc.fertility_requirement ? ['Fertility Req.', uc.fertility_requirement] : null,
      uc.shade_tolerance ? ['Shade Tolerance', uc.shade_tolerance] : null,
      uc.fire_tolerance ? ['Fire Tolerance', uc.fire_tolerance] : null,
      uc.active_growth_period ? ['Active Growth', uc.active_growth_period] : null,
      uc.bloom_period ? ['USDA Bloom Period', uc.bloom_period] : null,
    ].filter(Boolean) : [];

    const nwplBlock = nw ? `
      <div style="margin-top:${uc ? '12px' : '0'};padding-top:${uc ? '10px' : '0'};border-top:${uc ? '1px solid var(--border)' : 'none'}">
        <div style="font-size:12px;margin-bottom:6px">
          <b>USACE ${esc(nw.nwpl_version||'2022')} NWPL Wetland Indicator:</b>
          ${nwplBadge(nw.modal_status)}
          ${nw.wetland_index != null ? `<span class="muted" style="margin-left:4px">Mean Index ${fmt(nw.wetland_index,2)} (1=OBL … 5=UPL)</span>` : ''}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:5px">
          ${Object.entries(nw.regions || {}).map(([reg, st]) => `<span class="pill">${esc(reg)}: <b>${esc(st)}</b></span>`).join('')}
        </div>
      </div>` : '';

    traitsCard = `
      <div class="card">
        <h4 style="margin-top:0">Reference Traits: USDA PLANTS Characteristics &amp; USACE NWPL</h4>
        ${(pc && (pc.usda_ph_min != null || pc.obs_median != null)) ? `
          <div style="margin-bottom:10px">
            <div style="font-size:12px;color:var(--muted);margin-bottom:5px">Site-Deduplicated (~100 m) gNATSGO Soil pH Distribution (p10–p90 whisker, p25–p75 box, median dot) vs. USDA PLANTS [pH min–max]</div>
            ${renderPhComparisonSvg(pc)}
            ${phSummaryLine}
          </div>` : ''}
        ${texPills ? `<div style="font-size:12px;margin-bottom:6px"><span class="muted" style="margin-right:6px">Soil Texture Adaptation:</span>${texPills}</div>` : ''}
        ${traitItems.length ? `<div class="trait-grid">${traitItems.map(([k,v]) => `<div class="trait-item"><div class="tlbl">${esc(k)}</div><div class="tval">${esc(v)}</div></div>`).join('')}</div>` : ''}
        ${nwplBlock}
      </div>`;
  }

  openModal(`
    <div class="modal-hdr">
      <div>
        <h2 style="margin:0"><i>${esc(d.scientific_name)}</i> <span class="muted" style="font-weight:400">${esc(d.common_name||'')}</span> ${nw ? nwplBadge(nw.modal_status) : ''}</h2>
        <div class="muted" style="margin-top:4px">
          USDA: <b>${esc(d.species_symbol)}</b> · Family: <b>${esc(d.family||'—')}</b> · Genus: <b>${esc(d.genus||'—')}</b>
          · ${fmt(d.n_observations,0)} obs (${fmt(d.n_with_gnatsgo,0)} gNATSGO, ${fmt(d.n_with_notes_substrate,0)} notes, ${fmt(d.n_with_photo_substrate,0)} photos)
        </div>
      </div>
      <button class="close-btn" onclick="closeModal()">Close</button>
    </div>
    ${traitsCard}
    ${altCard}
    <div class="grid2">
      <div class="card">
        <h4 style="margin-top:0">Substrate Distribution (specialist=${fmt(d.substrate_specialist_score,2)})</h4>
        ${codes.slice(0,8).map(([c, info]) => `
          <div class="bar-row">
            <div>${badge(c)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(100*info.share).toFixed(1)}%"></div></div>
            <div style="text-align:right">${(100*info.share).toFixed(0)}%</div>
          </div>`).join('') || '<span class="muted">No substrates classified yet</span>'}
      </div>
      <div class="card">
        <h4 style="margin-top:0">gNATSGO Soil Profile (${fmt((d.gnatsgo_summary||{}).n_sites||(d.gnatsgo_summary||{}).n_records||0,0)} sites · ${fmt((d.gnatsgo_summary||{}).n_records||0,0)} obs)</h4>
        <div style="font-size:12px;display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px">
          ${Object.entries(cat).map(([k,v]) => `<span class="pill">${esc(k)}: <b>${esc(v.modal)}</b></span>`).join('')}
        </div>
        <table>
          <thead><tr><th>Property</th><th>Median</th><th>Mean</th><th>IQR</th></tr></thead>
          <tbody>
            ${Object.entries(cont).map(([k,v]) => `<tr><td>${esc(k)}</td><td><b>${fmt(v.median,2)}</b></td><td>${fmt(v.mean,2)}</td><td>${fmt(v.p25,1)}–${fmt(v.p75,1)}</td></tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h4 style="margin-top:0">Preceding Rainfall by Phenology</h4>
      <table>
        <thead><tr><th>Phenology</th><th>n</th><th>Med DOY</th><th>7d (mm)</th><th>30d (mm)</th><th>90d (mm)</th><th>365d (mm)</th><th>Dry Spell</th><th>30d Temp</th></tr></thead>
        <tbody>
          ${(d.rainfall_by_phenology||[]).map(r => `
            <tr>
              <td><b>${esc(r.phenology_stage)}</b></td><td>${fmt(r.n_observations,0)}</td><td>${fmt(r.doy_median,0)}</td>
              <td>${fmt(r.precip_7d_median_mm,1)}</td><td><b>${fmt(r.precip_30d_median_mm,1)}</b></td>
              <td>${fmt(r.precip_90d_median_mm,1)}</td><td>${fmt(r.precip_365d_median_mm,0)}</td>
              <td>${r.days_since_rain_1mm_median!=null?fmt(r.days_since_rain_1mm_median,0)+'d':'—'}</td>
              <td>${r.mean_temp_30d_mean_c!=null?fmt(r.mean_temp_30d_mean_c,1)+'°C':'—'}</td>
            </tr>`).join('') || '<tr><td colspan="9" class="muted">No rainfall data yet</td></tr>'}
        </tbody>
      </table>
    </div>
    <div class="card">
      <h4 style="margin-top:0">Recent Observations (${(d.observations||[]).length} shown)</h4>
      <div class="obs-grid">
        ${(d.observations||[]).map(o => `
          <div class="obs-card">
            ${o.photo_url ? `<img src="${esc(o.photo_url)}" loading="lazy" />` : ''}
            <div class="body">
              <div>${o.data_source && o.data_source !== 'inaturalist' ? `<span class="pill">${esc(o.data_source)}</span>` : ''}<a href="${esc(o.url)}" target="_blank">#${o.inat_id}</a> · ${esc(o.observed_on||'')} · ${esc(o.state_code||'')}</div>
              <div>${o.field_sub?'Field:'+badge(o.field_sub)+' ':''}${o.photo_sub?'Photo:'+badge(o.photo_sub)+' ':''}${o.notes_sub?'Notes:'+badge(o.notes_sub)+' ':''}${o.gnatsgo_sub?'Soil:'+badge(o.gnatsgo_sub):''}</div>
              <div class="muted">${esc(o.phenology||'')}</div>
              ${o.muname?`<div class="muted">${esc(o.muname)}</div>`:''}
              ${o.precip_30d_mm!=null?`<div class="muted">Rain 7d/30d/365d: ${fmt(o.precip_7d_mm,1)} / ${fmt(o.precip_30d_mm,1)} / ${fmt(o.precip_365d_mm,0)} mm (${esc(o.precip_source||'open_meteo')})</div>`:''}
              ${o.description?`<div style="font-style:italic">"${esc(o.description.slice(0,110))}"</div>`:''}
            </div>
          </div>`).join('')}
      </div>
    </div>`);
}

async function loadTaxa() {
  const el = document.getElementById('tab-taxa');
  if (!el.dataset.init) {
    el.dataset.init = '1';
    el.innerHTML = `
      <div class="controls">
        <select id="tx-rank"><option value="family">Rank: Family</option><option value="genus">Rank: Genus</option></select>
        <input id="tx-q" type="search" placeholder="Search family or genus name (e.g. Asteraceae, Quercus, Eriogonum)..." />
      </div>
      <div class="card"><div id="tx-table">Loading...</div></div>`;
    let timer = null;
    document.getElementById('tx-rank').onchange = e => { txState.rank = e.target.value; txState.offset = 0; loadTaxa(); };
    document.getElementById('tx-q').oninput = e => { clearTimeout(timer); timer = setTimeout(() => { txState.q = e.target.value; txState.offset = 0; loadTaxa(); }, 220); };
  }
  const qs = new URLSearchParams(txState);
  const data = await api('/api/taxa?' + qs.toString());
  document.getElementById('tx-table').innerHTML = `
    <div class="muted" style="margin-bottom:8px">${fmt(data.total,0)} observed ${data.rank === 'family' ? 'families' : 'genera'} (click any row for live clade-level aggregate stats)</div>
    <table>
      <thead><tr>
        <th>${data.rank === 'family' ? 'Family' : 'Genus'}</th>
        <th>Observed / US Species</th><th>Observations</th><th>Dominant Substrate</th>
        <th>Avg pH / Sand%</th><th>Avg Rain 30d / 365d</th>
      </tr></thead>
      <tbody>
        ${data.items.map(t => `
          <tr class="clickable" onclick="showTaxon('${esc(t.rank)}','${esc(t.taxon_name)}')">
            <td><b>${esc(t.taxon_name)}</b></td>
            <td>${fmt(t.n_species_observed,0)} / ${fmt(t.total_us_species,0)}</td>
            <td><b>${fmt(t.n_observations,0)}</b></td>
            <td>${badge(t.dominant_substrate_code, t.dominant_substrate_group)}</td>
            <td>${t.avg_ph!=null ? `pH ${fmt(t.avg_ph,2)} · ${fmt(t.avg_sand_pct,0)}% sand` : '—'}</td>
            <td>${t.avg_precip_30d_mm!=null ? `${fmt(t.avg_precip_30d_mm,1)} / ${fmt(t.avg_precip_365d_mm,0)} mm` : '—'}</td>
          </tr>`).join('')}
      </tbody>
    </table>
    <div class="pager">
      <button ${txState.offset<=0?'disabled':''} onclick="txState.offset=Math.max(0,txState.offset-txState.limit);loadTaxa()">Prev</button>
      <span>${txState.offset+1}–${Math.min(data.total, txState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${txState.offset+txState.limit>=data.total?'disabled':''} onclick="txState.offset+=txState.limit;loadTaxa()">Next</button>
    </div>`;
}

async function showTaxon(rank, name) {
  const d = await api(`/api/taxa/${encodeURIComponent(rank)}/${encodeURIComponent(name)}`);
  const codes = Object.entries(d.code_counts || {});
  const totalSub = codes.reduce((a, [,v]) => a + v, 0) || 1;
  const cont = (d.gnatsgo_summary || {}).continuous || {};
  const cat = (d.gnatsgo_summary || {}).categorical || {};
  openModal(`
    <div class="modal-hdr">
      <div>
        <h2 style="margin:0">${esc(d.taxon_name)} <span class="pill">${esc(d.rank)}</span></h2>
        <div class="muted" style="margin-top:4px">${fmt(d.n_observations,0)} observations across ${fmt(d.n_species_observed,0)} of ${fmt(d.total_us_species,0)} US species</div>
      </div>
      <button class="close-btn" onclick="closeModal()">Close</button>
    </div>
    <div class="grid2">
      <div class="card">
        <h4 style="margin-top:0">Aggregate Substrate Distribution</h4>
        ${codes.slice(0,10).map(([c,v]) => `
          <div class="bar-row">
            <div>${badge(c)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(100*v/totalSub).toFixed(1)}%"></div></div>
            <div style="text-align:right">${(100*v/totalSub).toFixed(0)}%</div>
          </div>`).join('')}
      </div>
      <div class="card">
        <h4 style="margin-top:0">Aggregate gNATSGO Soil Profile (n=${fmt((d.gnatsgo_summary||{}).n_records||0,0)})</h4>
        <div style="margin-bottom:8px">${Object.entries(cat).map(([k,v]) => `<span class="pill">${esc(k)}: <b>${esc(v.modal)}</b></span>`).join('')}</div>
        <table>
          <thead><tr><th>Property</th><th>Median</th><th>Mean</th><th>n</th></tr></thead>
          <tbody>
            ${Object.entries(cont).map(([k,v]) => `<tr><td>${esc(k)}</td><td><b>${fmt(v.median,2)}</b></td><td>${fmt(v.mean,2)}</td><td>${fmt(v.n,0)}</td></tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h4 style="margin-top:0">Aggregate Preceding Rainfall by Phenology</h4>
      <table>
        <thead><tr><th>Phenology</th><th>n</th><th>Med DOY</th><th>7d</th><th>30d</th><th>90d</th><th>365d</th><th>Dry Spell</th><th>30d Temp</th></tr></thead>
        <tbody>
          ${(d.rainfall_by_phenology||[]).map(r => `
            <tr>
              <td><b>${esc(r.phenology_stage)}</b></td><td>${fmt(r.n_observations,0)}</td><td>${fmt(r.doy_median,0)}</td>
              <td>${fmt(r.precip_7d_median_mm,1)}</td><td><b>${fmt(r.precip_30d_median_mm,1)}</b></td>
              <td>${fmt(r.precip_90d_median_mm,1)}</td><td>${fmt(r.precip_365d_median_mm,0)}</td>
              <td>${r.days_since_rain_1mm_median!=null?fmt(r.days_since_rain_1mm_median,0)+'d':'—'}</td>
              <td>${r.mean_temp_30d_mean_c!=null?fmt(r.mean_temp_30d_mean_c,1)+'°C':'—'}</td>
            </tr>`).join('')}
        </tbody>
      </table>
    </div>
    <div class="card">
      <h4 style="margin-top:0">Top Species in ${esc(d.taxon_name)}</h4>
      <table>
        <thead><tr><th>Species</th><th>Obs</th><th>Dominant Substrate</th></tr></thead>
        <tbody>
          ${(d.top_species||[]).map(s => `
            <tr class="clickable" onclick="showSpecies('${esc(s.species_symbol)}')">
              <td><b><i>${esc(s.scientific_name)}</i></b> <span class="muted">${esc(s.common_name||'')}</span></td>
              <td>${fmt(s.n_observations,0)}</td>
              <td>${badge(s.dominant_substrate_code, s.dominant_substrate_group)}</td>
            </tr>`).join('')}
        </tbody>
      </table>
    </div>`);
}

async function loadObservations() {
  const el = document.getElementById('tab-observations');
  if (!el.dataset.init) {
    el.dataset.init = '1';
    const codes = Object.keys(GROUP_MAP);
    const phenos = ['FLOWERING','FRUITING','BUDDING','NO_FLOWERS_FRUITS','GREEN_LEAVES','COLORED_LEAVES','BREAKING_LEAF_BUDS','NO_LIVE_LEAVES'];
    el.innerHTML = `
      <div class="controls">
        <input id="ob-q" type="search" placeholder="Search species, observer notes, or place..." />
        <select id="ob-sub"><option value="">All substrates/groups</option>${['ROCK','SOIL','DIST','ORGN','WETL',...codes].map(c=>`<option value="${c}">${c}</option>`).join('')}</select>
        <select id="ob-ph"><option value="">All phenology</option>${phenos.map(p=>`<option value="${p}">${p}</option>`).join('')}</select>
        <input id="ob-st" style="width:90px" placeholder="State (CO)" maxlength="2" />
        <label style="font-size:13px;display:flex;align-items:center;gap:5px"><input id="ob-notes" type="checkbox" /> Notes only</label>
      </div>
      <div id="ob-grid">Loading...</div>`;
    let timer = null;
    document.getElementById('ob-q').oninput = e => { clearTimeout(timer); timer = setTimeout(() => { obState.q = e.target.value; obState.offset = 0; loadObservations(); }, 250); };
    document.getElementById('ob-sub').onchange = e => { obState.substrate = e.target.value; obState.offset = 0; loadObservations(); };
    document.getElementById('ob-ph').onchange = e => { obState.phenology = e.target.value; obState.offset = 0; loadObservations(); };
    document.getElementById('ob-st').oninput = e => { obState.state = e.target.value.trim().toUpperCase(); obState.offset = 0; loadObservations(); };
    document.getElementById('ob-notes').onchange = e => { obState.has_notes = e.target.checked; obState.offset = 0; loadObservations(); };
  }
  const qs = new URLSearchParams(obState);
  const data = await api('/api/observations?' + qs.toString());
  document.getElementById('ob-grid').innerHTML = `
    <div class="muted" style="margin-bottom:10px">${fmt(data.total,0)} observations matched</div>
    <div class="obs-grid">
      ${data.items.map(o => `
        <div class="obs-card">
          ${o.photo_url ? `<img src="${esc(o.photo_url)}" loading="lazy" />` : ''}
          <div class="body">
            <div><b style="cursor:pointer" onclick="showSpecies('${esc(o.species_symbol)}')"><i>${esc(o.scientific_name)}</i></b></div>
            <div class="muted">${o.data_source && o.data_source !== 'inaturalist' ? `<span class="pill">${esc(o.data_source)}</span>` : ''}<a href="${esc(o.url)}" target="_blank">#${o.inat_id}</a> · ${esc(o.observed_on||'')} · ${esc(o.state_code||'')}</div>
            <div>${o.field_sub?'Field:'+badge(o.field_sub)+' ':''}${o.photo_sub?'Photo:'+badge(o.photo_sub)+' ':''}${o.notes_sub?'Notes:'+badge(o.notes_sub)+' ':''}${o.gnatsgo_sub?'Soil:'+badge(o.gnatsgo_sub):''}</div>
            <div class="muted">${esc(o.phenology||'')}</div>
            ${o.muname?`<div class="muted">${esc(o.muname)}</div>`:''}
            ${o.precip_30d_mm!=null?`<div class="muted">Rain 30d/365d: ${fmt(o.precip_30d_mm,1)} / ${fmt(o.precip_365d_mm,0)} mm</div>`:''}
            ${(o.habitat_text||o.description)?`<div style="font-style:italic">"${esc((o.habitat_text||o.description).slice(0,120))}"</div>`:''}
          </div>
        </div>`).join('')}
    </div>
    <div class="pager">
      <button ${obState.offset<=0?'disabled':''} onclick="obState.offset=Math.max(0,obState.offset-obState.limit);loadObservations()">Prev</button>
      <span>${obState.offset+1}–${Math.min(data.total, obState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${obState.offset+obState.limit>=data.total?'disabled':''} onclick="obState.offset+=obState.limit;loadObservations()">Next</button>
    </div>`;
}

function fmtDuration(sec) {
  if (sec == null) return '—';
  const s = Math.max(0, Math.floor(sec));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m ${r}s`;
  return `${m}m ${r}s`;
}

function renderLogLine(ln) {
  let cls = '';
  if (ln.includes('--- Cycle ') || ln.includes('=== Coordinated Year ') || ln.includes('Starting overnight batch runner')) cls = 'ln-cycle';
  else if (ln.includes('Radar+GridMET') || ln.includes('Stats refreshed') || ln.includes('[Prune]')) cls = 'ln-rain';
  else if (ln.includes('[WARNING]') || ln.includes('error')) cls = 'ln-warn';
  else if (ln.includes('Overnight runner stopped') || ln.includes('Shutdown flush') || ln.includes('SIGTERM')) cls = 'ln-stop';
  return `<div class="${cls}">${esc(ln)}</div>`;
}

const HV_SOURCES = [
  {
    key: 'coordinated',
    label: 'Coordinated (Region × Year)',
    subtitle: 'Runs all selected sources in lockstep per (Region, Year) chronologically — shares gNATSGO & 1 Radar/GridMET pass per year, caps per-source/year volume, and safely prunes Y-1 rasters.',
    batchLabel: 'Obs / API Call',
    defaultBatch: 200,
    isCoordinated: true,
  },
  {
    key: 'inaturalist',
    label: 'iNaturalist',
    subtitle: 'Async Producer-Consumer: iNat (200/req) || MPS Photo CNN + Text ML || 25-pt Batched gNATSGO || Year-Batched Radar/GridMET',
    batchLabel: 'Obs / API Call',
    defaultBatch: 200,
    defaultD1: '2025-05-01',
    defaultD2: '2025-09-30',
  },
  {
    key: 'seinet',
    label: 'SEINet',
    subtitle: 'Async Producer-Consumer: Symbiota (200/req) || BGE+TF-IDF Habitat ML || 25-pt Batched gNATSGO || Year-Batched Stage IV/MRMS',
    batchLabel: 'Records / Call',
    defaultBatch: 200,
    defaultD1: '2002-01-01',
    defaultD2: '2026-12-31',
  },
  {
    key: 'blm_aim',
    label: 'BLM AIM',
    subtitle: 'Async Producer-Consumer: TerrADat Plots -> USDA Species + Field LPI || 25-pt Batched gNATSGO || Year-Batched Rainfall',
    batchLabel: 'Plots / Call',
    defaultBatch: 20,
    defaultD1: '2011-01-01',
    defaultD2: '2026-12-31',
  },
  {
    key: 'usa_npn',
    label: 'USA-NPN',
    subtitle: 'Async Producer-Consumer: CC0 Phenology (7d windows, auto-skips covered dates) || 25-pt Batched gNATSGO || Year-Batched Rainfall',
    batchLabel: 'Max Obs / 7d Window',
    defaultBatch: 500,
    defaultD1: '2025-05-01',
    defaultD2: '2025-09-30',
  },
];

let HV_FILTER = 'coordinated';
let US_MAP_DATA = null;
const HV_AUTO_SCROLL_MAP = { coordinated: true, inaturalist: true, seinet: true, blm_aim: true, usa_npn: true };
const HV_PREV_RUNNING = { coordinated: false, inaturalist: false, seinet: false, blm_aim: false, usa_npn: false };

async function ensureUsMapLoaded() {
  if (US_MAP_DATA) return US_MAP_DATA;
  try {
    US_MAP_DATA = await api('/api/us_map');
  } catch (err) {
    console.error('Failed to load US map:', err);
  }
  return US_MAP_DATA;
}

function getDesiredRegionInfo(srcKey, st) {
  const m = (st && st.metrics) || {};
  const isRunning = Boolean(st && st.running);
  const srcNames = { inaturalist: 'iNat', seinet: 'SEINet', blm_aim: 'BLM AIM', usa_npn: 'USA-NPN' };

  if (isRunning) {
    let active = [];
    let planned = [];
    let completed = [];
    if (srcKey === 'coordinated') {
      planned = (m.planned_regions || []).filter(r => r && r !== 'ALL_US');
      completed = (m.completed_regions_in_year || []).filter(r => r && r !== 'ALL_US');
      if (m.active_region && m.active_region !== 'ALL_US') {
        active = m.active_region.split(',').map(x => x.trim()).filter(Boolean);
      } else if (!planned.length) {
        active = ['ALL_US'];
      } else {
        active = [planned[0]];
      }
    } else {
      const stCode = (m.active_region && m.active_region !== 'ALL_US')
        ? m.active_region
        : ((st && st.config && st.config.state) || '').trim().toUpperCase();
      active = stCode ? [stCode] : ['ALL_US'];
    }
    const regionTitle = active[0] === 'ALL_US'
      ? 'All US'
      : active.map(c => (US_MAP_DATA?.states?.[c]?.name || c)).join(', ');
    let dataLbl = m.active_data_label || '';
    if (!dataLbl) {
      if (srcKey === 'coordinated') {
        const y = m.current_year || m.planned_years || '';
        const sl = (m.active_sources || []).map(k => srcNames[k] || k).join(' + ') || 'All Sources';
        dataLbl = y ? `${y} · ${sl}` : sl;
      } else {
        const d1 = st?.config?.d1 || '';
        const d2 = st?.config?.d2 || '';
        const dRange = (d1 || d2) ? ` (${d1}..${d2})` : '';
        dataLbl = `${srcNames[srcKey] || srcKey}${dRange}`;
      }
    }
    const statusTag = isRunning ? 'HARVESTING' : (m.stopped_summary ? 'LAST RUN' : 'READY');
    return { active, planned, completed, regionTitle, dataLbl, isRunning, statusTag };
  }

  // Idle preview directly from the form controls
  if (srcKey === 'coordinated') {
    const rawStates = (document.getElementById('hv-coordinated-states')?.value || '').trim().toUpperCase();
    const parsed = rawStates ? rawStates.split(/[\\s,]+/).map(s => s.replace(/[^A-Z]/g, '').slice(0, 2)).filter(s => s.length === 2) : [];
    const autoStates = document.getElementById('hv-coordinated-autostates')?.checked ?? true;
    const y0 = document.getElementById('hv-coordinated-y0')?.value || '2018';
    const y1 = document.getElementById('hv-coordinated-y1')?.value || '2025';
    const chosen = ['inaturalist', 'seinet', 'blm_aim', 'usa_npn']
      .filter(k => document.getElementById(`hv-coordinated-src-${k}`)?.checked)
      .map(k => srcNames[k]);
    const autoOrder = HV_LAST_STATUS?.auto_state_order || [];
    if (!parsed.length && autoStates && autoOrder.length) {
      const firstSt = autoOrder[0];
      const firstName = US_MAP_DATA?.states?.[firstSt]?.name || firstSt;
      return {
        active: [firstSt],
        planned: autoOrder.slice(1),
        completed: [],
        regionTitle: `Auto Next: ${firstName} (1/${autoOrder.length})`,
        dataLbl: `${y0}–${y1} · ${chosen.join(' + ') || 'No sources'}`,
        isRunning: false,
        statusTag: 'AUTO QUEUE',
      };
    }
    const active = parsed.length ? parsed : ['ALL_US'];
    const regionTitle = active[0] === 'ALL_US'
      ? 'All US'
      : (active.length <= 3 ? active.map(c => (US_MAP_DATA?.states?.[c]?.name || c)).join(', ') : `${active.length} States (${active.join(', ')})`);
    return {
      active,
      planned: [],
      completed: [],
      regionTitle,
      dataLbl: `${y0}–${y1} · ${chosen.join(' + ') || 'No sources'}`,
      isRunning: false,
      statusTag: 'TARGET',
    };
  }

  const stVal = (document.getElementById(`hv-${srcKey}-state`)?.value || '').trim().toUpperCase().replace(/[^A-Z]/g, '').slice(0, 2);
  const d1 = (document.getElementById(`hv-${srcKey}-d1`)?.value || '').trim();
  const d2 = (document.getElementById(`hv-${srcKey}-d2`)?.value || '').trim();
  const active = stVal.length === 2 ? [stVal] : ['ALL_US'];
  const regionTitle = active[0] === 'ALL_US' ? 'All US' : (US_MAP_DATA?.states?.[stVal]?.name || stVal);
  return {
    active,
    planned: [],
    completed: [],
    regionTitle,
    dataLbl: `${srcNames[srcKey] || srcKey}${(d1 || d2) ? ` · ${d1}..${d2}` : ''}`,
    isRunning: false,
    statusTag: 'TARGET',
  };
}

function renderHarvestMap(srcKey, st) {
  if (!US_MAP_DATA || !US_MAP_DATA.states) {
    return '<div class="muted" style="flex:1;display:flex;align-items:center;justify-content:center;font-size:12px">Loading US map...</div>';
  }
  const states = US_MAP_DATA.states;
  const [W, H] = US_MAP_DATA.viewBox || [960, 600];
  const info = getDesiredRegionInfo(srcKey, st);
  const isAllUs = info.active.includes('ALL_US');
  const activeSet = new Set(isAllUs ? Object.keys(states) : info.active.filter(c => states[c]));
  const plannedSet = new Set(info.planned.filter(c => states[c] && !activeSet.has(c)));
  const doneSet = new Set(info.completed.filter(c => states[c] && !activeSet.has(c)));

  const basePaths = [];
  const plannedPaths = [];
  const donePaths = [];
  const activePaths = [];

  for (const [code, s] of Object.entries(states)) {
    if (activeSet.has(code)) {
      activePaths.push(
        `<path d="${s.d}" fill="${isAllUs ? 'rgba(52,211,153,0.18)' : 'rgba(52,211,153,0.34)'}" stroke="#34d399" stroke-width="${isAllUs ? '1.6' : '3.2'}" stroke-linejoin="round" />`
      );
      if (!isAllUs && (s.bbox[2] - s.bbox[0] < 18 || s.bbox[3] - s.bbox[1] < 18)) {
        const sx = ((s.bbox[0] + s.bbox[2]) / 2).toFixed(1);
        const sy = ((s.bbox[1] + s.bbox[3]) / 2).toFixed(1);
        activePaths.push(
          `<circle cx="${sx}" cy="${sy}" r="11" fill="rgba(52,211,153,0.26)" stroke="#34d399" stroke-width="2.4" />`
        );
      }
    } else if (doneSet.has(code)) {
      donePaths.push(
        `<path d="${s.d}" fill="rgba(16,185,129,0.20)" stroke="#10b981" stroke-width="1.5" stroke-linejoin="round" />`
      );
    } else if (plannedSet.has(code)) {
      plannedPaths.push(
        `<path d="${s.d}" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round" />`
      );
    } else {
      basePaths.push(
        `<path d="${s.d}" fill="#111d18" stroke="#263932" stroke-width="1.1" stroke-linejoin="round" />`
      );
    }
  }

  // Compute anchor directly ABOVE the active region outline
  let minX = 125, minY = 75, maxX = 845, maxY = 520;
  if (!isAllUs && activeSet.size > 0) {
    minX = Infinity; minY = Infinity; maxX = -Infinity; maxY = -Infinity;
    for (const c of activeSet) {
      const [x0, y0, x1, y1] = states[c].bbox;
      minX = Math.min(minX, x0);
      minY = Math.min(minY, y0);
      maxX = Math.max(maxX, x1);
      maxY = Math.max(maxY, y1);
    }
  }
  const regionCx = (minX + maxX) / 2;
  const labelText = `${info.regionTitle} · ${info.dataLbl}`;
  const trimmedLabel = labelText.length > 56 ? (labelText.slice(0, 55) + '…') : labelText;
  const pillW = Math.min(W - 24, Math.max(190, trimmedLabel.length * 9.8 + 40));
  const pillH = 38;
  const pillX = Math.max(12, Math.min(W - pillW - 12, regionCx - pillW / 2));
  const pillY = Math.max(10, minY - pillH - 18);
  const pointerEndY = Math.max(pillY + pillH + 2, minY - 2);
  const pointerX = Math.max(pillX + 18, Math.min(pillX + pillW - 18, regionCx));

  const accentStroke = info.isRunning ? '#34d399' : '#60a5fa';
  const regionBoxSvg = isAllUs
    ? `<rect x="48" y="68" width="826" height="510" rx="14" fill="none" stroke="${accentStroke}" stroke-width="2.2" stroke-dasharray="8 5" opacity="0.7" />`
    : '';

  return `
    <div class="hv-chart-legend" style="font-size:11px">
      <span><span class="hv-swatch" style="background:#34d399"></span>Active: <b>${esc(info.regionTitle)}</b></span>
      ${plannedSet.size ? `<span><span class="hv-swatch" style="background:#38bdf8"></span>Queued (${plannedSet.size})</span>` : ''}
      ${doneSet.size ? `<span><span class="hv-swatch" style="background:#10b981"></span>Done (${doneSet.size})</span>` : ''}
      <span class="muted" style="margin-left:auto">${esc(info.statusTag)}</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;display:block">
      <defs>
        <filter id="glow-${srcKey}" x="-10%" y="-10%" width="120%" height="120%">
          <feGaussianBlur stdDeviation="3.5" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      <g>${basePaths.join('')}</g>
      <g>${donePaths.join('')}</g>
      <g>${plannedPaths.join('')}</g>
      <g ${info.isRunning ? `filter="url(#glow-${srcKey})"` : ''}>${activePaths.join('')}</g>
      ${regionBoxSvg}
      <line x1="${pointerX.toFixed(1)}" y1="${(pillY + pillH).toFixed(1)}" x2="${pointerX.toFixed(1)}" y2="${pointerEndY.toFixed(1)}"
            stroke="${accentStroke}" stroke-width="2" stroke-dasharray="${info.isRunning ? '' : '3 3'}" />
      <circle cx="${pointerX.toFixed(1)}" cy="${pointerEndY.toFixed(1)}" r="4" fill="${accentStroke}" />
      <rect x="${pillX.toFixed(1)}" y="${pillY.toFixed(1)}" width="${pillW.toFixed(1)}" height="${pillH}" rx="10"
            fill="#0a1612" stroke="${accentStroke}" stroke-width="2" />
      <text x="${(pillX + pillW / 2).toFixed(1)}" y="${(pillY + 24).toFixed(1)}"
            fill="#e6efe9" font-size="16" font-weight="700" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif">
        ${esc(trimmedLabel)}
      </text>
      <text x="155" y="575" fill="#64748b" font-size="12" text-anchor="middle">AK</text>
      <text x="290" y="585" fill="#64748b" font-size="12" text-anchor="middle">HI</text>
      <text x="818" y="582" fill="#64748b" font-size="12" text-anchor="middle">PR</text>
    </svg>
    <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted)">
      <span>Albers US Region View</span>
      <span>${esc(info.dataLbl)}</span>
    </div>`;
}

function renderProgressChart(srcKey, series, metrics) {
  const m = metrics || {};
  const pts = (series && series.length >= 2) ? series : [];
  if (!pts.length) {
    return `
      <div class="hv-chart-legend">
        <span><span class="hv-swatch" style="background:#34d399"></span>Total Obs Added: <b>+${fmt(m.obs_added || 0, 0)}</b></span>
        <span><span class="hv-swatch" style="background:#38bdf8"></span>New Species Added: <b>+${fmt(m.new_species_added || 0, 0)}</b></span>
      </div>
      <div class="muted" style="flex:1;display:flex;align-items:center;justify-content:center;font-size:12px">
        Graph populates automatically once Cycle 1 completes.
      </div>`;
  }

  const W = 540, H = 260, padL = 52, padR = 48, padT = 16, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxObs = Math.max(1, ...pts.map(p => p.obs_added || 0));
  const maxSpp = Math.max(1, ...pts.map(p => p.new_species_added || 0));
  const maxCycle = Math.max(1, ...pts.map(p => p.cycle || 0));

  const xAt = c => padL + (c / maxCycle) * plotW;
  const yObs = v => padT + plotH - (v / maxObs) * plotH;
  const ySpp = v => padT + plotH - (v / maxSpp) * plotH;

  const obsLine = pts.map(p => `${xAt(p.cycle).toFixed(1)},${yObs(p.obs_added || 0).toFixed(1)}`).join(' ');
  const sppLine = pts.map(p => `${xAt(p.cycle).toFixed(1)},${ySpp(p.new_species_added || 0).toFixed(1)}`).join(' ');
  const obsArea = `${padL},${padT + plotH} ${obsLine} ${xAt(pts[pts.length - 1].cycle).toFixed(1)},${padT + plotH}`;
  const sppArea = `${padL},${padT + plotH} ${sppLine} ${xAt(pts[pts.length - 1].cycle).toFixed(1)},${padT + plotH}`;

  const last = pts[pts.length - 1];
  const gridTicks = [0, 0.25, 0.5, 0.75, 1];
  const gridSvg = gridTicks.map(t => {
    const y = (padT + plotH * (1 - t)).toFixed(1);
    const oLbl = fmt(Math.round(maxObs * t), 0);
    const sLbl = fmt(Math.round(maxSpp * t), 0);
    return `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1c2a25" stroke-width="1" />
      <text x="${padL - 6}" y="${Number(y) + 3}" fill="#6ee7b7" font-size="10" text-anchor="end">${oLbl}</text>
      <text x="${W - padR + 6}" y="${Number(y) + 3}" fill="#7dd3fc" font-size="10" text-anchor="start">${sLbl}</text>`;
  }).join('');

  const xTicks = [0, Math.round(maxCycle / 2), maxCycle];
  const xSvg = xTicks.map(c => `<text x="${xAt(c).toFixed(1)}" y="${H - 7}" fill="#8ea398" font-size="10" text-anchor="middle">C${c}</text>`).join('');

  return `
    <div class="hv-chart-legend">
      <span><span class="hv-swatch" style="background:#34d399"></span>Total Obs Added: <b style="color:#6ee7b7">+${fmt(last.obs_added || 0, 0)}</b></span>
      <span><span class="hv-swatch" style="background:#38bdf8"></span>New Species Added: <b style="color:#7dd3fc">+${fmt(last.new_species_added || 0, 0)}</b></span>
      <span class="muted" style="margin-left:auto;font-size:11px">Cycles: ${fmt(maxCycle, 0)}</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;display:block">
      <defs>
        <linearGradient id="g-obs-${srcKey}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#34d399" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#34d399" stop-opacity="0.02"/>
        </linearGradient>
        <linearGradient id="g-spp-${srcKey}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.24"/>
          <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      ${gridSvg}
      ${xSvg}
      <polygon points="${obsArea}" fill="url(#g-obs-${srcKey})" />
      <polygon points="${sppArea}" fill="url(#g-spp-${srcKey})" />
      <polyline points="${obsLine}" fill="none" stroke="#34d399" stroke-width="2.2" stroke-linejoin="round" />
      <polyline points="${sppLine}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round" />
      <circle cx="${xAt(last.cycle).toFixed(1)}" cy="${yObs(last.obs_added || 0).toFixed(1)}" r="4" fill="#34d399" />
      <circle cx="${xAt(last.cycle).toFixed(1)}" cy="${ySpp(last.new_species_added || 0).toFixed(1)}" r="4" fill="#38bdf8" />
    </svg>
    <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted)">
      <span>Left axis: Total Obs Added</span>
      <span>X axis: Harvest Cycle</span>
      <span>Right axis: New Species Added</span>
    </div>`;
}

function sourceSpecificFieldsHtml(s) {
  if (s.key === 'inaturalist') {
    return `
      <label class="hv-field">iNat Username (blank=All)
        <input id="hv-${s.key}-user" type="text" maxlength="64" placeholder="All users" />
      </label>
      <label class="hv-field">Photo Classifier
        <select id="hv-${s.key}-photo">
          <option value="cnn" selected>cnn (ConvNeXt+DINOv2)</option>
          <option value="skip">skip</option>
          <option value="mlx">mlx (Qwen2.5-VL)</option>
          <option value="auto">auto</option>
        </select>
      </label>
      <label class="hv-field" style="justify-content:flex-end;padding-bottom:8px">
        <span style="display:flex;align-items:center;gap:6px;color:var(--text)">
          <input id="hv-${s.key}-pheno" type="checkbox" checked /> Phenology only
        </span>
      </label>`;
  }
  if (s.key === 'seinet') {
    return `
      <label class="hv-field">SEINet Collection
        <select id="hv-${s.key}-collid">
          <option value="102" selected>102 — SEINet GenObs (~97k)</option>
          <option value="1">1 — ASU Herbarium (~69k)</option>
          <option value="2">2 — ARIZ Herbarium (~55k)</option>
          <option value="357">357 — BLM New Mexico</option>
          <option value="480">480 — SW Seed Partnership</option>
        </select>
      </label>`;
  }
  if (s.key === 'usa_npn') {
    return `
      <label class="hv-field">NPN Species IDs (blank=All)
        <input id="hv-${s.key}-npnsp" type="text" placeholder="e.g. 3,12,61" />
      </label>`;
  }
  return '';
}

function setHarvesterFilter(key) {
  HV_FILTER = key;
  document.querySelectorAll('.hv-subnav button').forEach(b => {
    b.classList.toggle('active', b.dataset.src === key);
  });
  HV_SOURCES.forEach(s => {
    const panel = document.getElementById(`hv-panel-${s.key}`);
    if (panel) panel.style.display = (key === 'all' || key === s.key) ? '' : 'none';
  });
  const tWrap = document.getElementById('hv-coord-timing-wrap');
  if (tWrap) {
    tWrap.style.display = (key === 'coordinated') ? '' : 'none';
    if (key === 'coordinated') {
      ensureCoordTimingLoop();
      drawCoordTimingFrame();
    }
  }
}

const COORD_TIMING_LANES = [
  { id: 'inat',        label: 'iNat Producer',        sub: '200 obs/req · 9k/d', color: '#38bdf8' },
  { id: 'seinet',      label: 'SEINet Producer',      sub: 'Symbiota herbaria',  color: '#60a5fa' },
  { id: 'blm_aim',     label: 'BLM AIM Producer',     sub: 'TerrADat LPI plots', color: '#818cf8' },
  { id: 'usa_npn',     label: 'USA-NPN Producer',     sub: 'CC0 phenology',      color: '#6366f1' },
  { id: 'ml_gpu',      label: 'ML Photo CNN (MPS)',   sub: 'Net + ConvNeXt+DINO',color: '#a78bfa' },
  { id: 'ml_notes',    label: 'ML Notes / Habitat',   sub: 'BGE + TF-IDF NLP',   color: '#c084fc' },
  { id: 'gnatsgo_cog', label: 'gNATSGO 10m COG',      sub: '3×3 interior / cache',color: '#34d399' },
  { id: 'gnatsgo_sda', label: 'gNATSGO SDA Vector',   sub: 'Boundary / STATSGO2',color: '#fbbf24' },
  { id: 'rainfall',    label: 'Radar + GridMET',      sub: 'Async rain / stats', color: '#2dd4bf' },
];
function resolveTimingLane(rawLane, labelOrDetail) {
  if (rawLane && rawLane !== 'other_src') return rawLane;
  const txt = String(labelOrDetail || '').toUpperCase();
  if (txt.includes('SEINET')) return 'seinet';
  if (txt.includes('BLM') || txt.includes('AIM')) return 'blm_aim';
  if (txt.includes('NPN')) return 'usa_npn';
  return 'usa_npn';
}
function fitSvgLabel(text, blockWidthPx) {
  const avail = blockWidthPx - 12;
  if (avail < 16) return '';
  const maxChars = Math.floor(avail / 6.9);
  if (maxChars < 2) return '';
  const s = String(text || '');
  return s.length <= maxChars ? s : (s.slice(0, maxChars - 1) + '…');
}
let COORD_TIMING_STATE = {
  events: [],
  activeTasks: [],
  prevActiveByLane: {},
  seenEventKeys: new Set(),
  preservedSpan: {},
  rates: {},
  clockOffset: null,
  lastEventTs: 0,
  running: false,
  pinnedInfo: '',
};
let COORD_TIMING_RAF = null;
let COORD_LAST_DRAW_MS = 0;

function getSmoothNowTs() {
  const st = COORD_TIMING_STATE;
  const localNow = Date.now() / 1000.0;
  if (!st.running) return st.lastEventTs || (st.clockOffset != null ? localNow + st.clockOffset : localNow);
  return localNow + (st.clockOffset ?? 0);
}

function updateCoordTimingState(st) {
  if (!st) return;
  const m = st.metrics || {};
  const localNow = Date.now() / 1000.0;
  const srvNow = m.server_now_ts || localNow;
  const sampleOff = srvNow - localNow;
  // Smooth low-pass clock offset so 2s HTTP poll jitter never snaps the timeline horizontally
  if (COORD_TIMING_STATE.clockOffset === null || Math.abs(sampleOff - COORD_TIMING_STATE.clockOffset) > 2.5) {
    COORD_TIMING_STATE.clockOffset = sampleOff;
  } else {
    COORD_TIMING_STATE.clockOffset = 0.85 * COORD_TIMING_STATE.clockOffset + 0.15 * sampleOff;
  }
  const smoothNow = localNow + COORD_TIMING_STATE.clockOffset;

  const newEvents = (m.recent_events || []).map(ev => ({
    ...ev,
    lane: resolveTimingLane(ev.lane, (ev.label || '') + ' ' + (ev.detail || '')),
  }));
  const newActive = (m.active_tasks || []).map(tk => ({
    ...tk,
    lane: resolveTimingLane(tk.lane, (tk.label || '') + ' ' + (tk.detail || '')),
  }));
  const prevActive = COORD_TIMING_STATE.prevActiveByLane || {};
  const isFirstLoad = COORD_TIMING_STATE.seenEventKeys.size === 0;
  const nowPerf = performance.now();

  // Seamless zero-stutter detachment handoff + soft 220ms fade-in for fast <2s events
  for (const ev of newEvents) {
    if (ev.kind === 'sleep') continue;
    const evKey = `${ev.lane}:${ev.ts}:${ev.label}`;
    if (COORD_TIMING_STATE.preservedSpan[evKey]) {
      const sp = COORD_TIMING_STATE.preservedSpan[evKey];
      ev.ts = sp.ts;
      ev.dur = sp.dur;
      ev.fadeStartPerf = sp.fadeStartPerf;
      continue;
    }
    const isBrandNew = !isFirstLoad && !COORD_TIMING_STATE.seenEventKeys.has(evKey);
    COORD_TIMING_STATE.seenEventKeys.add(evKey);
    if (isBrandNew) {
      const prevTk = prevActive[ev.lane];
      const wasExtruded = Boolean(prevTk && prevTk.kind !== 'sleep' && prevTk.started_at != null);
      const snappedEnd = (smoothNow - ev.ts >= -0.2 && smoothNow - ev.ts <= 2.4) ? smoothNow : ev.ts;
      let snappedDur = ev.dur || 1.2;
      if (wasExtruded && snappedEnd > Number(prevTk.started_at)) {
        // Exact extruded span (never expands backward over idle space!)
        snappedDur = Math.min(60.0, Math.max(0.6, snappedEnd - Number(prevTk.started_at)));
      }
      const fadeStartPerf = wasExtruded ? 0 : nowPerf;
      ev.ts = Number(snappedEnd.toFixed(3));
      ev.dur = Number(snappedDur.toFixed(2));
      ev.fadeStartPerf = fadeStartPerf;
      COORD_TIMING_STATE.preservedSpan[evKey] = { ts: ev.ts, dur: ev.dur, fadeStartPerf };
    }
  }
  const pKeys = Object.keys(COORD_TIMING_STATE.preservedSpan);
  if (pKeys.length > 220) {
    pKeys.slice(0, pKeys.length - 140).forEach(k => delete COORD_TIMING_STATE.preservedSpan[k]);
  }
  if (COORD_TIMING_STATE.seenEventKeys.size > 400) {
    COORD_TIMING_STATE.seenEventKeys = new Set(Array.from(COORD_TIMING_STATE.seenEventKeys).slice(-200));
  }
  const nextActiveMap = {};
  for (const tk of newActive) nextActiveMap[tk.lane] = tk;
  COORD_TIMING_STATE.prevActiveByLane = nextActiveMap;

  COORD_TIMING_STATE.events = newEvents;
  COORD_TIMING_STATE.activeTasks = newActive;
  COORD_TIMING_STATE.rates = m.rates || {};
  COORD_TIMING_STATE.lastEventTs = m.last_event_ts || smoothNow;
  COORD_TIMING_STATE.running = Boolean(st.running);
  COORD_TIMING_STATE.paused = Boolean(st.paused);

  // Update empirical acquisition rate pills
  const r = COORD_TIMING_STATE.rates;
  const r60 = document.getElementById('hv-rate-60s');
  const r5m = document.getElementById('hv-rate-5m');
  const rRun = document.getElementById('hv-rate-run');
  if (r60) r60.innerHTML = `60s Live: <b>${fmt(r.obs_per_s_60s ?? 0, 1)} obs/s</b> <span class="muted">(+${fmt(r.obs_60s ?? 0, 0)})</span>`;
  if (r5m) {
    const pm = (r.obs_per_s_5m || 0) * 60;
    const reqDay = r.inat_req_per_day_5m ? ` · ~${fmt(r.inat_req_per_day_5m, 0)} iNat req/d` : '';
    r5m.innerHTML = `5m Rolling: <b>${fmt(r.obs_per_s_5m ?? 0, 1)} obs/s</b> <span class="muted">(${fmt(pm, 0)}/min · iNat ${fmt(r.inat_per_s_5m ?? 0, 1)}/s${reqDay})</span>`;
  }
  if (rRun) {
    const hr = (r.obs_per_s_run || 0) * 3600;
    rRun.innerHTML = `Run Avg: <b>${fmt(r.obs_per_s_run ?? 0, 1)} obs/s</b> <span class="muted">(${fmt(hr, 0)} obs/hr)</span>`;
  }
  const badge = document.getElementById('hv-timing-live-badge');
  if (badge) {
    if (COORD_TIMING_STATE.paused && COORD_TIMING_STATE.running) {
      badge.textContent = 'PAUSED';
      badge.className = 'badge g-SOIL';
    } else {
      badge.textContent = COORD_TIMING_STATE.running ? 'LIVE · 60s WINDOW' : 'LAST 60s TRACE';
      badge.className = COORD_TIMING_STATE.running ? 'badge g-ORGN' : 'badge g-UNKN';
    }
  }
  if (ACTIVE_TAB === 'harvester' && HV_FILTER === 'coordinated') {
    ensureCoordTimingLoop();
    drawCoordTimingFrame();
  }
}

function pinCoordTimingInfo(msg) {
  COORD_TIMING_STATE.pinnedInfo = msg;
  const el = document.getElementById('hv-timing-inspector');
  if (el) el.textContent = msg;
}

function drawCoordTimingFrame() {
  const svg = document.getElementById('hv-coord-timing-svg');
  if (!svg) return;
  const st = COORD_TIMING_STATE;
  const winSec = 60.0;
  const nowTs = getSmoothNowTs();
  const tMin = nowTs - winSec;

  const W = 1040, padL = 178, padR = 20, padT = 24, rowH = 33;
  const H = padT + COORD_TIMING_LANES.length * rowH + 12;
  const plotW = W - padL - padR;
  const xOf = t => padL + ((t - tMin) / winSec) * plotW;

  const laneMap = {};
  COORD_TIMING_LANES.forEach((l, i) => { laneMap[l.id] = { ...l, idx: i, hottestAge: 999, hasActive: false }; });

  const activeTasks = (st.running ? (st.activeTasks || []) : []).map(tk => ({
    ...tk,
    lane: resolveTimingLane(tk.lane, (tk.label || '') + ' ' + (tk.detail || '')),
  }));
  const activeStartByLane = {};
  for (const tk of activeTasks) {
    const lm = laneMap[tk.lane];
    if (lm) {
      lm.hottestAge = 0;
      lm.hasActive = true;
      const s = Number(tk.started_at) || nowTs;
      activeStartByLane[tk.lane] = activeStartByLane[tk.lane] != null ? Math.min(activeStartByLane[tk.lane], s) : s;
    }
  }

  // Keep any block whose right edge is still visible (> tMin); blocks scroll behind left edge unshrunk & derender once <= tMin!
  const visibleEvents = (st.events || [])
    .map(ev => ({ ...ev, lane: resolveTimingLane(ev.lane, (ev.label || '') + ' ' + (ev.detail || '')) }))
    .filter(ev => ev.ts > tMin && ev.ts <= nowTs + 2)
    .sort((a, b) => a.ts - b.ts);

  let latestEv = null;
  for (const ev of visibleEvents) {
    const lm = laneMap[ev.lane];
    if (!lm) continue;
    const age = Math.max(0, nowTs - ev.ts);
    if (age < lm.hottestAge) lm.hottestAge = age;
    if (!latestEv || ev.ts >= latestEv.ts) latestEv = ev;
  }

  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 260.0);
  const nowX = xOf(nowTs);
  let parts = [];
  parts.push(`
    <defs>
      <clipPath id="hv-plot-clip">
        <rect x="${padL}" y="${padT}" width="${plotW + 8}" height="${COORD_TIMING_LANES.length * rowH}" />
      </clipPath>
      <filter id="hv-neon-glow" x="-30%" y="-40%" width="160%" height="180%">
        <feGaussianBlur stdDeviation="3.8" result="blur" />
        <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
      </filter>
      <pattern id="hv-sleep-hatch" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
        <line x1="0" y1="0" x2="0" y2="8" stroke="#f59e0b" stroke-width="2.5" stroke-opacity="0.35" />
      </pattern>
    </defs>
  `);

  // Lane background bands + baselines (drawn first, behind blocks)
  COORD_TIMING_LANES.forEach((lane, idx) => {
    const y = padT + idx * rowH;
    const baseLineY = y + rowH - 6;
    parts.push(`<rect x="${padL}" y="${y}" width="${plotW}" height="${rowH}" fill="${idx % 2 === 0 ? '#0d1613' : 'transparent'}" />`);
    parts.push(`<line x1="${padL}" y1="${y + rowH}" x2="${W - padR}" y2="${y + rowH}" stroke="#192521" stroke-width="0.8" />`);
    parts.push(`<line x1="${padL}" y1="${baseLineY}" x2="${W - padR}" y2="${baseLineY}" stroke="#253630" stroke-width="1" />`);
  });

  // Shared X-axis grid (-60s ... NOW every 10s)
  for (let dt = -60; dt <= 0; dt += 10) {
    const x = xOf(nowTs + dt).toFixed(1);
    const isNow = dt === 0;
    parts.push(`<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + COORD_TIMING_LANES.length * rowH}" stroke="${isNow ? '#34d399' : '#1c2a25'}" stroke-width="${isNow ? '2.0' : '1'}" stroke-dasharray="${isNow ? '' : '3 3'}" />`);
    parts.push(`<text x="${x}" y="15" text-anchor="${isNow ? 'end' : 'middle'}" fill="${isNow ? '#6ee7b7' : '#8ea398'}" font-size="11" font-weight="${isNow ? '700' : '400'}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">${isNow ? 'NOW' : dt + 's'}</text>`);
  }

  // Clipped plot layer: blocks & labels glide behind the left -60s wall unshrunk (negative z) and derender once <= tMin!
  let blockParts = [];
  const lanePrevEnd = {};

  // 1. Completed event pulse blocks (strictly non-overlapping per lane!)
  for (const ev of visibleEvents) {
    const lm = laneMap[ev.lane];
    if (!lm) continue;
    const tEnd = Math.min(nowTs, ev.ts);
    if (tEnd <= tMin) continue;

    // Preserve true duration (NO left clamping to tMin!), only prevent overlap with preceding block on same lane
    let tStart = tEnd - Math.max(0.6, ev.dur || 1.8);
    if (lanePrevEnd[ev.lane] != null) {
      tStart = Math.max(tStart, lanePrevEnd[ev.lane] + 0.14);
    }
    if (tEnd - tStart < 0.35) {
      tStart = tEnd - 0.35;
    }
    lanePrevEnd[ev.lane] = tEnd;

    const x1 = xOf(tStart);
    const x2 = xOf(tEnd);
    const bw = Math.max(6, x2 - x1);
    const y = padT + lm.idx * rowH + 5;
    const h = rowH - 11;

    const isSleep = ev.kind === 'sleep';
    const age = Math.max(0, nowTs - ev.ts);
    const fadeIn = ev.fadeStartPerf ? Math.min(1.0, Math.max(0.05, (performance.now() - ev.fadeStartPerf) / 220.0)) : 1.0;
    const glow = age <= 3.5 ? 1.0 : Math.exp(-(age - 3.5) / 5.0);
    const baseCol = isSleep ? '#f59e0b' : lm.color;
    const fillOp = (fadeIn * (isSleep ? (0.14 + 0.24 * glow) : (0.26 + 0.72 * glow))).toFixed(2);
    const strokeCol = (!isSleep && glow > 0.55) ? '#ffffff' : baseCol;
    const strokeW = (0.9 + 1.0 * glow).toFixed(1);
    const useFilter = (glow > 0.48 && fadeIn > 0.6) ? 'filter="url(#hv-neon-glow)"' : '';
    const safeDetail = esc(`${ev.detail} (${age.toFixed(1)}s ago)`).replace(/'/g, '&#39;');
    const fittedLbl = fitSvgLabel(ev.label, bw);

    blockParts.push(`
      <g style="cursor:pointer" opacity="${fadeIn.toFixed(2)}" onmouseenter="pinCoordTimingInfo('${safeDetail}')" onclick="pinCoordTimingInfo('${safeDetail}')">
        <rect x="${x1.toFixed(1)}" y="${y}" width="${bw.toFixed(1)}" height="${h}" rx="4"
              fill="${isSleep ? 'url(#hv-sleep-hatch)' : baseCol}" fill-opacity="${isSleep ? '1' : fillOp}"
              stroke="${strokeCol}" stroke-width="${strokeW}" ${isSleep ? 'stroke-dasharray="4 2"' : ''} ${useFilter} />
        ${isSleep ? `<rect x="${x1.toFixed(1)}" y="${y}" width="${bw.toFixed(1)}" height="${h}" rx="4" fill="#f59e0b" fill-opacity="${fillOp}" pointer-events="none" />` : ''}
        ${fittedLbl ? `<text x="${(x1 + bw / 2).toFixed(1)}" y="${y + h / 2 + 4}" text-anchor="middle" fill="${(!isSleep && glow > 0.35) ? '#06100c' : '#e6efe9'}" font-size="11" font-weight="700" pointer-events="none">${esc(fittedLbl)}</text>` : ''}
      </g>
    `);
  }

  // 2. Live in-flight active blocks: extrude continuously leftward OUT OF the NOW line (and glide unshrunk past -60s!)
  for (const tk of activeTasks) {
    const lm = laneMap[tk.lane];
    if (!lm) continue;
    const started = Number(tk.started_at) || nowTs;
    const durLive = Math.max(0.4, nowTs - started);
    // Keep true unshrunk left edge (passes behind -60s smoothly via clipPath); avoid overlapping prior block on same lane
    let tStart = Math.min(nowTs - 0.8, started);
    if (lanePrevEnd[tk.lane] != null) {
      tStart = Math.max(tStart, lanePrevEnd[tk.lane] + 0.14);
    }
    const x1 = xOf(tStart);
    const x2 = nowX;
    const bw = Math.max(12, x2 - x1);
    const visibleLeft = Math.max(padL, x1);
    const visibleW = Math.max(0, x2 - visibleLeft);
    const y = padT + lm.idx * rowH + 4;
    const h = rowH - 9;
    const isSleep = tk.kind === 'sleep';
    const col = isSleep ? '#f59e0b' : lm.color;
    const durTxt = durLive >= 60 ? `${Math.floor(durLive / 60)}m ${Math.floor(durLive % 60)}s` : `${durLive.toFixed(1)}s`;
    const lblFull = `${tk.label} · ${durTxt}`;
    const safeDetail = esc(`LIVE: ${tk.detail} (${durTxt} elapsed)`).replace(/'/g, '&#39;');
    const rLeft = Math.min(4, bw / 2);
    const pathD = `M ${(x1 + rLeft).toFixed(1)},${y} L ${x2.toFixed(1)},${y} L ${x2.toFixed(1)},${y + h} L ${(x1 + rLeft).toFixed(1)},${y + h} Q ${x1.toFixed(1)},${y + h} ${x1.toFixed(1)},${y + h - rLeft} L ${x1.toFixed(1)},${y + rLeft} Q ${x1.toFixed(1)},${y} ${(x1 + rLeft).toFixed(1)},${y} Z`;
    const glowOp = (0.78 + 0.20 * pulse).toFixed(2);
    // For ultra-long (>60s) active blocks like raster decoding, center label in the visible window; otherwise center in true block width
    const labelCenterX = (x1 < padL) ? (visibleLeft + visibleW / 2) : (x1 + bw / 2);
    const labelAvailW = (x1 < padL) ? visibleW : bw;
    const fittedLbl = fitSvgLabel(lblFull, labelAvailW) || fitSvgLabel(durTxt, labelAvailW);

    blockParts.push(`
      <g style="cursor:pointer" onmouseenter="pinCoordTimingInfo('${safeDetail}')" onclick="pinCoordTimingInfo('${safeDetail}')">
        <path d="${pathD}" fill="${isSleep ? 'url(#hv-sleep-hatch)' : col}" fill-opacity="${isSleep ? '1' : glowOp}"
              stroke="${isSleep ? '#fbbf24' : '#ffffff'}" stroke-width="1.6" ${isSleep ? 'stroke-dasharray="4 2"' : ''}
              filter="url(#hv-neon-glow)" />
        ${isSleep ? `<path d="${pathD}" fill="#f59e0b" fill-opacity="${(0.28 + 0.14 * pulse).toFixed(2)}" pointer-events="none" />` : ''}
        <line x1="${x2.toFixed(1)}" y1="${y - 1}" x2="${x2.toFixed(1)}" y2="${y + h + 1}" stroke="#ffffff" stroke-width="2.6" filter="url(#hv-neon-glow)" />
        <circle cx="${x2.toFixed(1)}" cy="${(y + h / 2).toFixed(1)}" r="${(3.8 + 1.2 * pulse).toFixed(1)}" fill="#ffffff" filter="url(#hv-neon-glow)" />
        ${fittedLbl ? `<text x="${labelCenterX.toFixed(1)}" y="${y + h / 2 + 4}" text-anchor="middle" fill="${isSleep ? '#fef3c7' : '#05100b'}" font-size="11" font-weight="800" pointer-events="none">${esc(fittedLbl)}</text>` : ''}
      </g>
    `);
  }

  parts.push(`<g clip-path="url(#hv-plot-clip)">${blockParts.join('')}</g>`);

  // Opaque foreground left-header panel (higher z-index so blocks visibly pass behind it at -60s!)
  parts.push(`<rect x="0" y="${padT}" width="${padL}" height="${COORD_TIMING_LANES.length * rowH}" fill="#070b09" />`);
  parts.push(`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + COORD_TIMING_LANES.length * rowH}" stroke="#253630" stroke-width="1.2" />`);
  COORD_TIMING_LANES.forEach((lane, idx) => {
    const lm = laneMap[lane.id];
    const y = padT + idx * rowH;
    const hot = lm.hasActive || lm.hottestAge <= 4.0;
    const warm = lm.hottestAge <= 10.0;
    const ledOp = lm.hasActive ? (0.82 + 0.18 * pulse) : (hot ? 1.0 : (warm ? 0.55 : 0.18));
    const ledR = lm.hasActive ? (4.4 + 0.9 * pulse) : (hot ? 4.6 : 3.4);
    parts.push(`<circle cx="14" cy="${y + rowH / 2}" r="${ledR.toFixed(1)}" fill="${lane.color}" opacity="${ledOp.toFixed(2)}" ${hot ? 'filter="url(#hv-neon-glow)"' : ''} />`);
    parts.push(`<text x="26" y="${y + 15}" fill="${hot ? '#ffffff' : '#d5e4dc'}" font-size="12" font-weight="${hot ? '700' : '600'}">${esc(lane.label)}</text>`);
    parts.push(`<text x="26" y="${y + 27}" fill="#8ea398" font-size="10">${esc(lane.sub)}</text>`);
  });

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = parts.join('');

  if (!st.pinnedInfo) {
    const insp = document.getElementById('hv-timing-inspector');
    if (insp) {
      if (activeTasks.length > 0) {
        const tk = activeTasks[0];
        const durLive = Math.max(0, nowTs - (Number(tk.started_at) || nowTs));
        const durTxt = durLive >= 60 ? `${Math.floor(durLive / 60)}m ${Math.floor(durLive % 60)}s` : `${durLive.toFixed(1)}s`;
        insp.textContent = `ACTIVE: ${tk.detail} (${durTxt} elapsed)`;
      } else {
        insp.textContent = latestEv
          ? `Latest: ${latestEv.detail} (${Math.max(0, nowTs - latestEv.ts).toFixed(1)}s ago)`
          : 'Waiting for Coordinated harvester events...';
      }
    }
  }
}

function ensureCoordTimingLoop() {
  if (COORD_TIMING_RAF !== null) return;
  const tick = (nowMs) => {
    if (ACTIVE_TAB !== 'harvester' || HV_FILTER !== 'coordinated') {
      COORD_TIMING_RAF = null;
      return;
    }
    if (nowMs - COORD_LAST_DRAW_MS >= 33) { // ~30 fps silky-smooth scrolling & detachment
      COORD_LAST_DRAW_MS = nowMs;
      drawCoordTimingFrame();
    }
    COORD_TIMING_RAF = requestAnimationFrame(tick);
  };
  COORD_TIMING_RAF = requestAnimationFrame(tick);
}

function harvesterFieldsHtml(s) {
  if (s.isCoordinated) {
    return `
      <div class="hv-grid">
        <label class="hv-field">Duration (hours)
          <input id="hv-${s.key}-hours" type="number" min="0.05" max="2160" step="1" value="720" />
        </label>
        <label class="hv-field">Start Year
          <input id="hv-${s.key}-y0" type="number" min="1900" max="2026" step="1" value="2018" />
        </label>
        <label class="hv-field">End Year
          <input id="hv-${s.key}-y1" type="number" min="1900" max="2026" step="1" value="2025" />
        </label>
        <label class="hv-field">States (blank=Auto)
          <input id="hv-${s.key}-states" type="text" placeholder="Auto or CO,NM,UT,AZ" />
        </label>
        <label class="hv-field">Max Obs / Source / Year (0=unlim)
          <input id="hv-${s.key}-maxobs" type="number" min="0" max="5000000" step="500" value="5000" />
        </label>
        <label class="hv-field">Photo Classifier
          <select id="hv-${s.key}-photo">
            <option value="cnn" selected>cnn (ConvNeXt+DINOv2)</option>
            <option value="skip">skip</option>
            <option value="mlx">mlx (Qwen2.5-VL)</option>
            <option value="auto">auto</option>
          </select>
        </label>
        <label class="hv-field">SEINet Collection
          <select id="hv-${s.key}-collid">
            <option value="102" selected>102 — SEINet GenObs (~97k)</option>
            <option value="1">1 — ASU Herbarium (~69k)</option>
            <option value="2">2 — ARIZ Herbarium (~55k)</option>
            <option value="357">357 — BLM New Mexico</option>
            <option value="480">480 — SW Seed Partnership</option>
          </select>
        </label>
        <label class="hv-field">Obs / API Call
          <input id="hv-${s.key}-batch" type="number" min="1" max="500" step="10" value="200" />
        </label>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:12px;margin:4px 0 12px;color:var(--text)">
        <span class="muted" style="font-weight:600">Sources:</span>
        <label style="display:inline-flex;align-items:center;gap:5px"><input id="hv-${s.key}-src-inaturalist" type="checkbox" checked /> iNaturalist</label>
        <label style="display:inline-flex;align-items:center;gap:5px"><input id="hv-${s.key}-src-seinet" type="checkbox" checked /> SEINet</label>
        <label style="display:inline-flex;align-items:center;gap:5px"><input id="hv-${s.key}-src-blm_aim" type="checkbox" checked /> BLM AIM</label>
        <label style="display:inline-flex;align-items:center;gap:5px"><input id="hv-${s.key}-src-usa_npn" type="checkbox" checked /> USA-NPN</label>
        <span class="muted">|</span>
        <label style="display:inline-flex;align-items:center;gap:5px" title="When States is blank, automatically steps through all 51 US states (least-sampled in DB first) so all sources share the same state and year"><input id="hv-${s.key}-autostates" type="checkbox" checked /> Auto state-by-state</label>
        <label style="display:inline-flex;align-items:center;gap:5px"><input id="hv-${s.key}-pheno" type="checkbox" checked /> iNat Phenology only</label>
        <label style="display:inline-flex;align-items:center;gap:5px" title="Deletes Y-1 MRMS/Stage IV/GridMET rasters once Y completes with 0 pending rainfall rows in Y-1 and Y"><input id="hv-${s.key}-prune" type="checkbox" checked /> Prune completed Y-1 weather rasters</label>
      </div>`;
  }
  return `
    <div class="hv-grid">
      <label class="hv-field">Duration (hours)
        <input id="hv-${s.key}-hours" type="number" min="0.05" max="2160" step="1" value="720" />
      </label>
      <label class="hv-field">Start Date (d1)
        <input id="hv-${s.key}-d1" type="text" value="${s.defaultD1}" placeholder="YYYY-MM-DD" />
      </label>
      <label class="hv-field">End Date (d2)
        <input id="hv-${s.key}-d2" type="text" value="${s.defaultD2}" placeholder="YYYY-MM-DD" />
      </label>
      <label class="hv-field">US State (blank=All)
        <input id="hv-${s.key}-state" type="text" maxlength="2" placeholder="All US" />
      </label>
      ${sourceSpecificFieldsHtml(s)}
      <label class="hv-field">${s.batchLabel}
        <input id="hv-${s.key}-batch" type="number" min="1" max="500" step="5" value="${s.defaultBatch}" />
      </label>
      <label class="hv-field">Rainfall Every N Cycles
        <input id="hv-${s.key}-rain-every" type="number" min="1" max="100" step="1" value="10" />
      </label>
    </div>`;
}

function initHarvesterDom() {
  const el = document.getElementById('tab-harvester');
  if (el.dataset.init) return;
  el.dataset.init = '1';
  el.innerHTML = `
    <div class="hv-subnav">
      <button class="${HV_FILTER === 'all' ? 'active' : ''}" data-src="all" onclick="setHarvesterFilter('all')">All Sources</button>
      ${HV_SOURCES.map(s => `<button class="${HV_FILTER === s.key ? 'active' : ''}" data-src="${s.key}" onclick="setHarvesterFilter('${s.key}')"><span class="dot" id="hv-subdot-${s.key}"></span>${s.label}</button>`).join('')}
    </div>
    ${HV_SOURCES.map(s => `
      <div class="card" id="hv-panel-${s.key}" style="margin-bottom:22px">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px">
          <div>
            <h2 style="margin:0;display:flex;align-items:center;gap:10px;flex-wrap:wrap">
              ${s.label} Harvester
              <span id="hv-${s.key}-badge" class="badge g-UNKN">IDLE</span>
              <span id="hv-${s.key}-cov" class="pill" style="font-weight:400">DB: —</span>
            </h2>
            <div id="hv-${s.key}-subtitle" class="muted" style="font-size:12px;margin-top:4px">${s.subtitle}</div>
          </div>
          <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
            <button id="hv-${s.key}-play" class="btn-play" onclick="startHarvester('${s.key}')">&#9654; ${s.isCoordinated ? 'Start Coordinated Sweep' : 'Start 1-Month Run'}</button>
            <button id="hv-${s.key}-pause" class="btn-pause" onclick="togglePauseHarvester('${s.key}')" disabled>&#10074;&#10074; Pause Gracefully</button>
            <button id="hv-${s.key}-stop" class="btn-stop" onclick="stopHarvester('${s.key}')" disabled>&#9632; Stop Gracefully</button>
          </div>
        </div>
        ${harvesterFieldsHtml(s)}
        <div id="hv-${s.key}-error" style="color:#f87171;font-size:12px;margin-bottom:8px;display:none"></div>

        <div class="kpis" style="margin-bottom:14px">
          <div class="kpi"><div class="lbl">Status / Elapsed</div><div class="val" id="hv-${s.key}-k-elapsed">—</div><div class="sub" id="hv-${s.key}-k-pid">No active PID</div></div>
          <div class="kpi"><div class="lbl">Cycles</div><div class="val" id="hv-${s.key}-k-cycles">0</div><div class="sub" id="hv-${s.key}-k-last">—</div></div>
          <div class="kpi"><div class="lbl">Total Obs Added</div><div class="val" style="color:#6ee7b7" id="hv-${s.key}-k-obs">+0</div><div class="sub" id="hv-${s.key}-k-notes">0 notes</div></div>
          <div class="kpi"><div class="lbl">New Species Added</div><div class="val" style="color:#7dd3fc" id="hv-${s.key}-k-newspp">+0</div><div class="sub" id="hv-${s.key}-k-species">—</div></div>
          <div class="kpi"><div class="lbl">gNATSGO Soil</div><div class="val" id="hv-${s.key}-k-soil">+0</div><div class="sub" id="hv-${s.key}-k-photos">NRCS SDA</div></div>
          <div class="kpi"><div class="lbl">Rainfall Enriched</div><div class="val" id="hv-${s.key}-k-rain">+0</div><div class="sub" id="hv-${s.key}-k-rainsub">MRMS/Stage IV + GridMET</div></div>
          ${(s.key === 'coordinated' || s.key === 'inaturalist') ? `<div class="kpi"><div class="lbl">iNat 24h Requests</div><div class="val" id="hv-${s.key}-k-inat24">—</div><div class="sub" id="hv-${s.key}-k-inat24sub">Rolling 24h cap: 9,000</div></div>` : ''}
        </div>

        <div class="hv-split">
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;flex-wrap:wrap">
              <div>
                <h4 style="margin:0;font-size:14px">Live Harvester Output</h4>
                <div class="muted" style="font-size:11px" id="hv-${s.key}-logfile">—</div>
              </div>
              <label style="display:flex;align-items:center;gap:5px;font-size:12px">
                <input id="hv-${s.key}-autoscroll" type="checkbox" checked /> Auto-scroll
              </label>
            </div>
            <div id="hv-${s.key}-log" class="hv-log">Waiting for log output...</div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
              <div>
                <h4 style="margin:0;font-size:14px">Run Progress Graph</h4>
                <div class="muted" style="font-size:11px">Live cumulative observations &amp; new species added</div>
              </div>
            </div>
            <div id="hv-${s.key}-chart" class="hv-chart-box"></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
              <div>
                <h4 style="margin:0;font-size:14px">Harvest Region Map</h4>
                <div class="muted" style="font-size:11px">Active region outlined with current data label</div>
              </div>
            </div>
            <div id="hv-${s.key}-map" class="hv-map-box"></div>
          </div>
        </div>
        ${s.isCoordinated ? `
          <div id="hv-coord-timing-wrap" class="hv-timing-wrap" style="display:none">
            <div class="hv-timing-hdr">
              <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
                <h4 style="margin:0;font-size:14px">Real-Time Pipeline Timing Diagram</h4>
                <span id="hv-timing-live-badge" class="badge g-UNKN">IDLE</span>
                <span class="muted" style="font-size:11px">Active blocks extrude live from the NOW line (incl. raster decoding &amp; 1.2s rate sleeps) and dim as they scroll left</span>
              </div>
              <div class="hv-rate-strip">
                <span id="hv-rate-60s" class="hv-rate-pill">60s Live: <b>0.0 obs/s</b></span>
                <span id="hv-rate-5m" class="hv-rate-pill">5m Rolling: <b>0.0 obs/s</b></span>
                <span id="hv-rate-run" class="hv-rate-pill">Run Avg: <b>0.0 obs/s</b></span>
                <span id="hv-rate-inat24" class="hv-rate-pill">iNat 24h: <b>—</b></span>
              </div>
            </div>
            <div class="hv-timing-box">
              <svg id="hv-coord-timing-svg" viewBox="0 0 1040 290" style="width:100%;min-width:740px;height:auto;display:block;user-select:none"></svg>
            </div>
            <div class="hv-timing-foot">
              <div id="hv-timing-inspector" class="muted" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace">Waiting for Coordinated harvester events...</div>
              <button class="close-btn" style="padding:3px 9px;font-size:11px" onclick="COORD_TIMING_STATE.pinnedInfo='';drawCoordTimingFrame()">Follow Latest</button>
            </div>
          </div>` : ''}
      </div>
    `).join('')}`;

  HV_SOURCES.forEach(s => {
    const chk = document.getElementById(`hv-${s.key}-autoscroll`);
    if (chk) chk.onchange = e => { HV_AUTO_SCROLL_MAP[s.key] = e.target.checked; };
    const previewInputs = s.isCoordinated
      ? ['states', 'autostates', 'y0', 'y1', 'src-inaturalist', 'src-seinet', 'src-blm_aim', 'src-usa_npn']
      : ['state', 'd1', 'd2'];
    previewInputs.forEach(sfx => {
      const inp = document.getElementById(`hv-${s.key}-${sfx}`);
      if (inp) {
        const rerender = () => {
          const mapEl = document.getElementById(`hv-${s.key}-map`);
          if (mapEl) mapEl.innerHTML = renderHarvestMap(s.key, HV_LAST_STATUS?.sources?.[s.key]);
        };
        inp.addEventListener('input', rerender);
        inp.addEventListener('change', rerender);
      }
    });
  });
  setHarvesterFilter(HV_FILTER);
}

function updateNavDots(allPayload) {
  const navDot = document.getElementById('hv-nav-dot');
  if (navDot) {
    navDot.className = 'dot' + (allPayload.any_stopping ? ' stopping' : allPayload.any_paused ? ' paused' : allPayload.any_running ? ' running' : '');
  }
  const srcs = allPayload.sources || {};
  HV_SOURCES.forEach(s => {
    const sd = document.getElementById(`hv-subdot-${s.key}`);
    const st = srcs[s.key];
    if (sd && st) {
      sd.className = 'dot' + (st.stopping ? ' stopping' : st.paused ? ' paused' : st.running ? ' running' : '');
    }
  });
}

function renderOneHarvester(srcKey, st) {
  if (!document.getElementById('tab-harvester').dataset.init || !st) return;

  const wasRunning = Boolean(HV_PREV_RUNNING[srcKey]);
  const isRunning = Boolean(st.running);
  const isPaused = Boolean(st.paused) && isRunning;
  HV_PREV_RUNNING[srcKey] = isRunning;

  const badgeEl = document.getElementById(`hv-${srcKey}-badge`);
  const playBtn = document.getElementById(`hv-${srcKey}-play`);
  const pauseBtn = document.getElementById(`hv-${srcKey}-pause`);
  const stopBtn = document.getElementById(`hv-${srcKey}-stop`);
  const subEl = document.getElementById(`hv-${srcKey}-subtitle`);
  const m = st.metrics || {};
  const meta = HV_SOURCES.find(x => x.key === srcKey);

  if (st.stopping && isRunning) {
    badgeEl.className = 'badge g-SOIL';
    badgeEl.textContent = 'STOPPING...';
    subEl.textContent = `Sent SIGTERM to PID ${st.pid} — finishing current step, flushing rainfall & refreshing species stats...`;
  } else if (isPaused) {
    badgeEl.className = 'badge g-SOIL';
    badgeEl.textContent = 'PAUSED';
    subEl.textContent = `Gracefully paused (PID ${st.pid}) — holding current slice & cursors with SQLite locks released. Press Resume to continue.`;
  } else if (isRunning) {
    badgeEl.className = 'badge g-ORGN';
    badgeEl.textContent = 'RUNNING';
    subEl.textContent = `Harvesting continuously (PID ${st.pid}, planned ${fmt(m.planned_hours ?? st.config?.hours, 1)}h). Wrapped in caffeinate on macOS.`;
  } else {
    badgeEl.className = 'badge g-UNKN';
    badgeEl.textContent = m.stopped_summary ? 'COMPLETED' : 'IDLE';
    subEl.textContent = m.stopped_summary
      ? `Last run finished — ${m.stopped_summary}`
      : (meta ? meta.subtitle : '');
  }

  // Always reset Start / Pause / Stop buttons and inputs cleanly whenever a run completes or stops
  playBtn.disabled = isRunning;
  if (pauseBtn) {
    pauseBtn.disabled = !isRunning || Boolean(st.stopping);
    pauseBtn.dataset.paused = isPaused ? '1' : '0';
    pauseBtn.className = isPaused ? 'btn-pause resuming' : 'btn-pause';
    pauseBtn.innerHTML = isPaused ? '&#9654; Resume' : '&#10074;&#10074; Pause Gracefully';
  }
  stopBtn.disabled = !isRunning || Boolean(st.stopping);
  [
    'hours','d1','d2','state','user','photo','pheno','collid','npnsp','batch','rain-every',
    'y0','y1','states','autostates','maxobs','prune','src-inaturalist','src-seinet','src-blm_aim','src-usa_npn'
  ].forEach(sfx => {
    const inp = document.getElementById(`hv-${srcKey}-${sfx}`);
    if (inp) inp.disabled = isRunning;
  });

  if (wasRunning && !isRunning) {
    loadOverview();
  }

  document.getElementById(`hv-${srcKey}-k-elapsed`).textContent = isRunning ? (st.elapsed_seconds != null ? fmtDuration(st.elapsed_seconds) : 'Running') : (m.stopped_summary ? 'Finished' : 'Idle');
  document.getElementById(`hv-${srcKey}-k-pid`).textContent = st.pid ? `PID ${st.pid}` : (st.started_at ? `Last: ${st.started_at}` : 'No active PID');
  document.getElementById(`hv-${srcKey}-k-cycles`).textContent = fmt(m.cycles || 0, 0);
  document.getElementById(`hv-${srcKey}-k-last`).textContent = m.current_year
    ? `Year ${m.current_year}${m.last_cycle_at ? ' · ' + m.last_cycle_at.slice(11) : ''}`
    : (m.last_cycle_at ? `Last cycle: ${m.last_cycle_at}` : '—');
  document.getElementById(`hv-${srcKey}-k-obs`).textContent = '+' + fmt(m.obs_added || 0, 0);
  document.getElementById(`hv-${srcKey}-k-notes`).textContent = `${fmt(m.notes_classified || 0, 0)} notes classified`;
  document.getElementById(`hv-${srcKey}-k-newspp`).textContent = '+' + fmt(m.new_species_added || 0, 0);
  document.getElementById(`hv-${srcKey}-k-species`).textContent = m.species_count ? `${fmt(m.species_count,0)} DB species` : '—';
  document.getElementById(`hv-${srcKey}-k-soil`).textContent = '+' + fmt(m.gnatsgo_enriched || 0, 0);
  document.getElementById(`hv-${srcKey}-k-photos`).textContent = (srcKey === 'inaturalist' || srcKey === 'coordinated')
    ? `+${fmt(m.photos_classified || 0, 0)} CNN photos`
    : 'NRCS SDA enriched';
  document.getElementById(`hv-${srcKey}-k-rain`).textContent = '+' + fmt(m.rainfall_enriched || 0, 0);
  const rainSubEl = document.getElementById(`hv-${srcKey}-k-rainsub`);
  if (rainSubEl) {
    rainSubEl.textContent = (srcKey === 'coordinated' && m.pruned_gb > 0)
      ? `Pruned ${fmt(m.pruned_gb, 2)} GB rasters`
      : 'MRMS/Stage IV + GridMET';
  }
  document.getElementById(`hv-${srcKey}-logfile`).textContent = st.log_file || '—';

  const logEl = document.getElementById(`hv-${srcKey}-log`);
  const lines = st.log_lines || [];
  logEl.innerHTML = lines.length ? lines.map(renderLogLine).join('') : '<span class="muted">No log lines yet. Press Play to begin.</span>';
  if (HV_AUTO_SCROLL_MAP[srcKey]) logEl.scrollTop = logEl.scrollHeight;

  const chartEl = document.getElementById(`hv-${srcKey}-chart`);
  chartEl.innerHTML = renderProgressChart(srcKey, m.series || [], m);

  const mapEl = document.getElementById(`hv-${srcKey}-map`);
  if (mapEl) mapEl.innerHTML = renderHarvestMap(srcKey, st);
  if (srcKey === 'coordinated') updateCoordTimingState(st);
}

function formatInatQuota(q) {
  if (!q || q.count == null) return { html: '—', sub: 'Rolling 24h cap: 9,000', color: 'var(--text)', pillHtml: 'iNat 24h: <b>—</b>' };
  const cnt = Number(q.count) || 0;
  const lim = Number(q.limit) || 9000;
  const rem = Math.max(0, lim - cnt);
  const pct = q.pct != null ? Number(q.pct) : (100 * cnt / lim);
  const col = (rem === 0 || pct >= 95) ? '#f87171' : (pct >= 75 ? '#fbbf24' : '#38bdf8');
  let sub = `${fmt(pct, 1)}% · ${fmt(rem, 0)} remaining`;
  if (rem === 0 && q.eta_seconds != null) {
    const s = Number(q.eta_seconds);
    const etaTxt = s >= 3600 ? `~${(s / 3600).toFixed(1)}h` : (s >= 60 ? `~${Math.round(s / 60)}m` : '<1m');
    sub = `${fmt(pct, 1)}% · Cap hit (slot in ${etaTxt})`;
  }
  const html = `<span style="color:${col}">${fmt(cnt, 0)}</span><span class="muted" style="font-size:14px;font-weight:500"> / ${fmt(lim, 0)}</span>`;
  const pillHtml = `iNat 24h: <b style="color:${col}">${fmt(cnt, 0)} / ${fmt(lim, 0)}</b> <span class="muted">(${fmt(pct, 1)}%)</span>`;
  return { html, sub, color: col, pillHtml };
}

function renderAllHarvesters(allPayload) {
  HV_LAST_STATUS = allPayload;
  updateNavDots(allPayload);
  const srcs = allPayload.sources || {};
  const covBySrc = (allPayload.coverage || {}).by_source || {};
  const cacheGb = allPayload.weather_cache_gb;
  const inatQ = formatInatQuota(allPayload.inat_24h);
  const rateInat = document.getElementById('hv-rate-inat24');
  if (rateInat) rateInat.innerHTML = inatQ.pillHtml;
  HV_SOURCES.forEach(s => {
    renderOneHarvester(s.key, srcs[s.key]);
    if (s.key === 'coordinated' || s.key === 'inaturalist') {
      const qVal = document.getElementById(`hv-${s.key}-k-inat24`);
      const qSub = document.getElementById(`hv-${s.key}-k-inat24sub`);
      if (qVal) qVal.innerHTML = inatQ.html;
      if (qSub) qSub.textContent = inatQ.sub;
    }
    const covEl = document.getElementById(`hv-${s.key}-cov`);
    if (!covEl) return;
    if (s.key === 'coordinated') {
      const m = (srcs[s.key] || {}).metrics || {};
      const yrTxt = m.current_year ? `Active Year: ${m.current_year} · ` : '';
      covEl.textContent = `${yrTxt}Weather Cache: ${cacheGb != null ? fmt(cacheGb, 2) + ' GB' : '—'}`;
    } else {
      const c = covBySrc[s.key];
      covEl.textContent = c && c.n_obs
        ? `In DB: ${c.min_date || '?'} .. ${c.max_date || '?'} (${fmt(c.n_obs, 0)} obs)`
        : 'In DB: 0 obs';
    }
  });
}

async function loadHarvester() {
  initHarvesterDom();
  try {
    const [_, all] = await Promise.all([ensureUsMapLoaded(), api('/api/harvester/all?lines=160')]);
    renderAllHarvesters(all);
  } catch (err) {
    console.error(err);
  }
}

async function startHarvester(srcKey) {
  const errEl = document.getElementById(`hv-${srcKey}-error`);
  if (errEl) errEl.style.display = 'none';
  const batchVal = parseInt(document.getElementById(`hv-${srcKey}-batch`).value, 10) || 200;
  let payload;
  if (srcKey === 'coordinated') {
    const chosenSources = ['inaturalist', 'seinet', 'blm_aim', 'usa_npn'].filter(
      k => document.getElementById(`hv-${srcKey}-src-${k}`)?.checked
    );
    if (!chosenSources.length) {
      if (errEl) { errEl.style.display = ''; errEl.textContent = 'Select at least one data source.'; }
      return;
    }
    payload = {
      source: 'coordinated',
      hours: parseFloat(document.getElementById(`hv-${srcKey}-hours`).value) || 720,
      start_year: parseInt(document.getElementById(`hv-${srcKey}-y0`).value, 10) || 2018,
      end_year: parseInt(document.getElementById(`hv-${srcKey}-y1`).value, 10) || 2025,
      states: document.getElementById(`hv-${srcKey}-states`).value.trim().toUpperCase(),
      auto_states: document.getElementById(`hv-${srcKey}-autostates`).checked,
      max_obs_per_year: Math.max(0, parseInt(document.getElementById(`hv-${srcKey}-maxobs`).value, 10) || 0),
      batch_size: batchVal,
      photo_provider: document.getElementById(`hv-${srcKey}-photo`).value,
      seinet_collid: parseInt(document.getElementById(`hv-${srcKey}-collid`).value, 10) || 102,
      sources: chosenSources,
      phenology_only: document.getElementById(`hv-${srcKey}-pheno`).checked,
      prune_rasters: document.getElementById(`hv-${srcKey}-prune`).checked,
    };
  } else {
    payload = {
      source: srcKey,
      hours: parseFloat(document.getElementById(`hv-${srcKey}-hours`).value) || 720,
      d1: document.getElementById(`hv-${srcKey}-d1`).value.trim(),
      d2: document.getElementById(`hv-${srcKey}-d2`).value.trim(),
      state: document.getElementById(`hv-${srcKey}-state`).value.trim().toUpperCase(),
      batch_size: batchVal,
      enrich_limit: srcKey === 'blm_aim' ? Math.max(150, batchVal * 20) : batchVal,
      rainfall_every: parseInt(document.getElementById(`hv-${srcKey}-rain-every`).value, 10) || 10,
    };
    if (srcKey === 'inaturalist') {
      payload.user_login = document.getElementById(`hv-${srcKey}-user`).value.trim().replace(/^@+/, '');
      payload.photo_provider = document.getElementById(`hv-${srcKey}-photo`).value;
      payload.phenology_only = document.getElementById(`hv-${srcKey}-pheno`).checked;
    } else if (srcKey === 'seinet') {
      payload.seinet_collid = parseInt(document.getElementById(`hv-${srcKey}-collid`).value, 10) || 102;
    } else if (srcKey === 'usa_npn') {
      payload.npn_species_ids = document.getElementById(`hv-${srcKey}-npnsp`).value.trim();
    }
  }
  try {
    const st = await api('/api/harvester/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    renderOneHarvester(srcKey, st);
    loadHarvester();
  } catch (err) {
    if (errEl) { errEl.style.display = ''; errEl.textContent = 'Start failed: ' + err.message; }
  }
}

async function togglePauseHarvester(srcKey) {
  const errEl = document.getElementById(`hv-${srcKey}-error`);
  if (errEl) errEl.style.display = 'none';
  const pauseBtn = document.getElementById(`hv-${srcKey}-pause`);
  const isPaused = pauseBtn && pauseBtn.dataset.paused === '1';
  const endpoint = isPaused ? '/api/harvester/resume' : '/api/harvester/pause';
  try {
    const st = await api(endpoint, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ source: srcKey }),
    });
    renderOneHarvester(srcKey, st);
    loadHarvester();
  } catch (err) {
    if (errEl) { errEl.style.display = ''; errEl.textContent = (isPaused ? 'Resume' : 'Pause') + ' failed: ' + err.message; }
  }
}

async function stopHarvester(srcKey) {
  const errEl = document.getElementById(`hv-${srcKey}-error`);
  if (errEl) errEl.style.display = 'none';
  try {
    const st = await api('/api/harvester/stop', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ source: srcKey }),
    });
    renderOneHarvester(srcKey, st);
    loadHarvester();
  } catch (err) {
    if (errEl) { errEl.style.display = ''; errEl.textContent = 'Stop failed: ' + err.message; }
  }
}

const outState = { q:'', axis:'', review:'unreviewed', source:'', has_photo:false, offset:0, limit:24 };
const VERDICT_LABELS = {
  valid_ecology: 'Valid ecology',
  bad_substrate: 'Bad substrate',
  bad_location_or_date: 'Bad location / date',
  bad_species_id: 'Bad species ID',
  bad_weather_or_soil: 'Bad soil / weather',
  needs_review: 'Needs review',
};
const VERDICT_BADGE_CLS = {
  valid_ecology: 'g-ORGN',
  bad_substrate: 'ax-substrate',
  bad_location_or_date: 'g-DIST',
  bad_species_id: 'ax-multi',
  bad_weather_or_soil: 'ax-soil',
  needs_review: 'g-UNKN',
};
const ALL_SUB_CODES = Object.keys(GROUP_MAP);

async function recomputeOutliers() {
  const btn = document.getElementById('out-recompute');
  if (btn) { btn.disabled = true; btn.textContent = 'Recomputing...'; }
  try {
    await api('/api/outliers/recompute', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    outState.offset = 0;
    await loadOutliers();
  } catch (err) {
    alert('Outlier recompute failed: ' + err.message);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Recompute Outliers'; }
  }
}

async function submitOutlierReview(inatIdStr) {
  const verdict = document.getElementById(`rv-verdict-${inatIdStr}`)?.value || 'valid_ecology';
  const subCode = document.getElementById(`rv-sub-${inatIdStr}`)?.value || '';
  const applyFix = Boolean(document.getElementById(`rv-apply-${inatIdStr}`)?.checked);
  const notes = (document.getElementById(`rv-notes-${inatIdStr}`)?.value || '').trim();
  const btn = document.getElementById(`rv-btn-${inatIdStr}`);
  if (btn) { btn.disabled = true; btn.textContent = 'Saving...'; }
  try {
    await api('/api/outliers/review', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        inat_id: inatIdStr,
        verdict,
        suggested_substrate_code: subCode || null,
        apply_substrate_fix: applyFix,
        notes,
        reviewer: 'human',
      }),
    });
    await loadOutliers();
  } catch (err) {
    alert('Save review failed: ' + err.message);
    if (btn) { btn.disabled = false; btn.textContent = 'Save'; }
  }
}

async function loadOutliers() {
  const el = document.getElementById('tab-outliers');
  if (!el.dataset.init) {
    el.dataset.init = '1';
    el.innerHTML = `
      <div id="out-kpis" class="kpis"></div>
      <div class="controls">
        <input id="out-q" type="search" placeholder="Search species, state, place, reason, or review notes..." />
        <select id="out-axis">
          <option value="">All Axes</option>
          <option value="multi">Multi-Axis (Highest Signal)</option>
          <option value="substrate">Substrate Mismatch</option>
          <option value="soil">Soil / gNATSGO Outlier</option>
          <option value="phenology">Phenology (All Flower / Fruit)</option>
          <option value="phenology_flw">Phenology: Flowering Only (Highest Precision)</option>
          <option value="phenology_frt">Phenology: Fruiting Only</option>
          <option value="phenology_wx">Phenology + Co-occurring Weather</option>
        </select>
        <select id="out-review">
          <option value="unreviewed" selected>Unreviewed</option>
          <option value="all">All (incl. Reviewed)</option>
          <option value="reviewed">Reviewed Only</option>
          <option value="valid_ecology">Verdict: Valid ecology</option>
          <option value="bad_substrate">Verdict: Bad substrate</option>
          <option value="bad_location_or_date">Verdict: Bad location/date</option>
          <option value="bad_species_id">Verdict: Bad species ID</option>
          <option value="bad_weather_or_soil">Verdict: Bad soil/weather</option>
        </select>
        <select id="out-source">
          <option value="">All Sources</option>
          <option value="inaturalist">iNaturalist</option>
          <option value="seinet">SEINet</option>
          <option value="blm_aim">BLM AIM</option>
          <option value="usa_npn">USA-NPN</option>
        </select>
        <label style="display:flex;align-items:center;gap:5px;font-size:13px"><input id="out-photo" type="checkbox" /> Photos only</label>
        <button id="out-recompute" class="close-btn" onclick="recomputeOutliers()" style="margin-left:auto">Recompute Outliers</button>
      </div>
      <div id="out-body"></div>`;
    let tm;
    document.getElementById('out-q').oninput = e => { clearTimeout(tm); tm=setTimeout(()=>{ outState.q=e.target.value; outState.offset=0; loadOutliers(); }, 250); };
    document.getElementById('out-axis').onchange = e => { outState.axis=e.target.value; outState.offset=0; loadOutliers(); };
    document.getElementById('out-review').onchange = e => { outState.review=e.target.value; outState.offset=0; loadOutliers(); };
    document.getElementById('out-source').onchange = e => { outState.source=e.target.value; outState.offset=0; loadOutliers(); };
    document.getElementById('out-photo').onchange = e => { outState.has_photo=e.target.checked; outState.offset=0; loadOutliers(); };
  }
  const p = new URLSearchParams({
    q: outState.q,
    axis: outState.axis,
    review: outState.review,
    source: outState.source,
    has_photo: outState.has_photo ? '1' : '0',
    limit: outState.limit,
    offset: outState.offset,
  });
  const data = await api('/api/outliers?' + p);
  const s = data.summary || {};
  document.getElementById('out-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Total Flagged Outliers</div><div class="val">${fmt(s.total_all,0)}</div><div class="sub">${s.computed_at ? 'Updated ' + esc(s.computed_at.slice(0,16).replace('T',' ')) : 'Click Recompute'}</div></div>
    <div class="kpi"><div class="lbl">Multi-Axis Anomalies</div><div class="val" style="color:#fda4af">${fmt(s.multi,0)}</div><div class="sub">2+ axes deviate sharply</div></div>
    <div class="kpi"><div class="lbl">Substrate Outliers</div><div class="val" style="color:#d8b4fe">${fmt(s.substrate,0)}</div><div class="sub">Rare group / source conflict</div></div>
    <div class="kpi"><div class="lbl">Soil / gNATSGO</div><div class="val" style="color:#fcd34d">${fmt(s.soil,0)}</div><div class="sub">Robust |z| ≥ 3.8σ</div></div>
    <div class="kpi"><div class="lbl">Phenology (Flw/Frt)</div><div class="val" style="color:#5eead4">${fmt(s.phenology||0,0)}</div><div class="sub">Lat-adjusted DOY |z| ≥ 3.8σ</div></div>
    <div class="kpi"><div class="lbl">Reviewed</div><div class="val" style="color:#6ee7b7">${fmt(s.reviewed,0)}</div><div class="sub">${Object.entries(s.verdict_counts||{}).map(([k,v])=>`${VERDICT_LABELS[k]||k}: ${v}`).join(' · ') || 'None yet'}</div></div>`;

  const subOpts = '<option value="">Keep substrate</option>' + ALL_SUB_CODES.map(c => `<option value="${c}">${c}</option>`).join('');
  document.getElementById('out-body').innerHTML = `
    <div class="muted" style="margin-bottom:10px">${fmt(data.total,0)} outliers matching filter (ranked by anomaly score)</div>
    <div class="out-grid">
      ${data.items.map(o => {
        const axCls = 'ax-' + (o.primary_axis || 'multi');
        const prof = o.species_profile || {};
        const profParts = [prof.dominant_substrate, prof.typical_soil, prof.typical_phenology, prof.typical_weather].filter(Boolean);
        const revBadge = o.review_verdict
          ? `<span class="badge ${VERDICT_BADGE_CLS[o.review_verdict] || 'g-UNKN'}">${esc(VERDICT_LABELS[o.review_verdict] || o.review_verdict)}</span> <span class="pill">by ${esc(o.review_reviewer || 'human')}</span>`
          : '';
        return `
        <div class="out-card">
          ${o.photo_url ? `<a href="${esc(o.url)}" target="_blank"><img src="${esc(o.photo_url)}" loading="lazy" /></a>` : ''}
          <div class="body">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
              <div>
                <b style="cursor:pointer;font-size:14px" onclick="showSpecies('${esc(o.species_symbol)}')"><i>${esc(o.scientific_name)}</i></b>
                <span class="muted">(${fmt(o.n_species_obs,0)} obs)</span>
              </div>
              <span class="badge ${axCls}">${esc((o.primary_axis||'').toUpperCase())} ${fmt(o.overall_score,1)}</span>
            </div>
            <div class="muted">
              <span class="pill">${esc(o.data_source||'inaturalist')}</span>
              <a href="${esc(o.url)}" target="_blank">#${o.inat_id}</a> · ${esc(o.observed_on||'')} · ${esc(o.state_code||'')} ${o.place_guess ? '· ' + esc(o.place_guess.slice(0,42)) : ''}
            </div>
            <div class="out-reasons">
              ${(o.reasons||[]).map(r => `<div class="out-reason"><span class="badge ax-${esc(r.axis)}" style="font-size:10px;margin-right:5px">${esc((r.axis||'').toUpperCase())}</span>${esc(r.detail)}</div>`).join('')}
            </div>
            ${profParts.length ? `<div class="muted" style="font-size:11px"><b>Species typical:</b> ${esc(profParts.join(' · '))}</div>` : ''}
            <div>
              ${o.manual_sub?'Manual:'+badge(o.manual_sub)+' ':''}${o.field_sub?'Field:'+badge(o.field_sub)+' ':''}${o.photo_sub?'Photo:'+badge(o.photo_sub)+' ':''}${o.notes_sub?'Notes:'+badge(o.notes_sub)+' ':''}${o.gnatsgo_sub?'Soil:'+badge(o.gnatsgo_sub):''}
            </div>
            ${(o.habitat_text||o.description)?`<div style="font-style:italic;color:#cbd5e1">"${esc((o.habitat_text||o.description).slice(0,160))}"</div>`:''}
            <div class="rv-box">
              ${revBadge ? `<div>${revBadge}${o.review_substrate ? ' → ' + badge(o.review_substrate) : ''}${o.review_notes ? `<div style="margin-top:4px;color:#e6efe9">${esc(o.review_notes)}</div>` : ''}</div>` : ''}
              <div class="rv-row">
                <select id="rv-verdict-${esc(o.inat_id_str)}">
                  ${Object.entries(VERDICT_LABELS).map(([k,v]) => `<option value="${k}" ${(o.review_verdict||'valid_ecology')===k?'selected':''}>${v}</option>`).join('')}
                </select>
                <select id="rv-sub-${esc(o.inat_id_str)}">${subOpts}</select>
                <label style="display:inline-flex;align-items:center;gap:4px;font-size:11px"><input id="rv-apply-${esc(o.inat_id_str)}" type="checkbox" /> Apply fix</label>
              </div>
              <div class="rv-row">
                <input id="rv-notes-${esc(o.inat_id_str)}" type="text" style="flex:1" placeholder="Review note (e.g. cultivated, wrong CNN label, real seep)..." value="${esc(o.review_notes||'')}" />
                <button id="rv-btn-${esc(o.inat_id_str)}" class="rv-btn" onclick="submitOutlierReview('${esc(o.inat_id_str)}')">Save</button>
              </div>
            </div>
          </div>
        </div>`;
      }).join('')}
    </div>
    <div class="pager">
      <button ${outState.offset<=0?'disabled':''} onclick="outState.offset=Math.max(0,outState.offset-outState.limit);loadOutliers()">Prev</button>
      <span>${data.total ? (outState.offset+1) : 0}–${Math.min(data.total, outState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${outState.offset+outState.limit>=data.total?'disabled':''} onclick="outState.offset+=outState.limit;loadOutliers()">Next</button>
    </div>`;
}

async function loadAltitude() {
  const qs = new URLSearchParams({
    stage: altState.stage, direction: altState.direction, family: altState.family, q: altState.q,
    min_obs: altState.min_obs, min_span: altState.min_span, sig_only: altState.sig_only ? '1' : '0',
    sort: altState.sort, limit: altState.limit, offset: altState.offset,
  });
  const data = await api('/api/phenology-altitude?' + qs.toString());
  const el = document.getElementById('tab-altitude');
  if (!data.available) {
    el.innerHTML = `<div class="card">No phenology-altitude stats computed yet. Run <code>plant-ag-enet compute-phenology-altitude</code>.</div>`;
    return;
  }
  const s = data.summary || {};
  const hist = data.histogram || [];
  const maxC = Math.max(1, ...hist.map(b => b.count));
  const fams = data.families || [];
  const sgnFmt = v => v == null ? '—' : ((v >= 0 ? '+' : '') + fmt(v, 2));
  const sgnCol = v => v == null ? 'var(--muted)' : (v > 0 ? '#34d399' : '#f87171');

  el.innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="label">Modeled Species (${esc(data.stage)})</div><div class="val">${fmt(s.n_species_well_sampled,0)}</div><div class="sub">${fmt(s.n_species_total,0)} total (&ge;20 obs, &ge;150 m span)</div></div>
      <div class="kpi"><div class="label">Median Lat-Adj Lapse Rate</div><div class="val" style="color:${sgnCol(s.median_adj_days_per_100m)}">${sgnFmt(s.median_adj_days_per_100m)}</div><div class="sub">days / +100 m · ${fmt(s.pct_positive,1)}% positive</div></div>
      <div class="kpi"><div class="label">Spring Bloomers (Mar–Jun)</div><div class="val" style="color:${sgnCol(s.median_spring_days_per_100m)}">${sgnFmt(s.median_spring_days_per_100m)}</div><div class="sub">days / +100 m (later at altitude)</div></div>
      <div class="kpi"><div class="label">Autumn Bloomers (Aug–Nov)</div><div class="val" style="color:${sgnCol(s.median_autumn_days_per_100m)}">${sgnFmt(s.median_autumn_days_per_100m)}</div><div class="sub">days / +100 m (season compression)</div></div>
      <div class="kpi"><div class="label">Median Latitude Shift</div><div class="val" style="color:#38bdf8">${sgnFmt(s.median_days_per_deg_lat)}</div><div class="sub">days / +1&deg; N (controlled for elev)</div></div>
      <div class="kpi"><div class="label">Significant Gradients (p&lt;0.01)</div><div class="val">${fmt(s.n_sig_positive,0)} / ${fmt(s.n_sig_negative,0)}</div><div class="sub">+delay / &minus;advance at altitude</div></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3 style="margin-top:0">US Flora Elevation Lapse-Rate Distribution (days / +100 m, Lat-Adjusted)</h3>
        <div style="display:flex;align-items:flex-end;gap:4px;height:130px;padding:10px 4px 2px;background:#09120f;border:1px solid var(--border);border-radius:8px">
          ${hist.map(b => {
            const hPct = Math.max(2, Math.round(100 * b.count / maxC));
            const col = b.lo >= 0 ? '#34d399' : '#f87171';
            return `<div style="flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%" title="${b.lo} to ${b.hi} days/+100m: ${b.count} species">
              <div style="width:100%;height:${hPct}%;background:${col};opacity:0.8;border-radius:3px 3px 0 0"></div>
            </div>`;
          }).join('')}
        </div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:4px">
          <span>&le; &minus;8 d/100m (earlier high)</span><span>0</span><span>&ge; +10 d/100m (later high)</span>
        </div>
      </div>
      <div class="card">
        <h3 style="margin-top:0">Family Median Lapse Rates (&ge;8 species)</h3>
        <div style="max-height:165px;overflow-y:auto">
          <table>
            <thead><tr><th>Family</th><th>Species</th><th>Med d/100m</th><th>% Positive</th></tr></thead>
            <tbody>
              ${fams.slice(0, 25).map(f => `<tr class="clickable" onclick="altState.family='${esc(f.family)}';altState.offset=0;loadAltitude()">
                <td><b>${esc(f.family)}</b></td><td>${f.n_species}</td>
                <td style="color:${sgnCol(f.median_adj_slope)};font-weight:700">${sgnFmt(f.median_adj_slope)}</td>
                <td>${fmt(f.pct_positive,0)}%</td>
              </tr>`).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>
    <div class="controls">
      <input type="search" placeholder="Search species or family..." value="${esc(altState.q)}"
             onkeydown="if(event.key==='Enter'){altState.q=this.value;altState.offset=0;loadAltitude()}" />
      <select onchange="altState.stage=this.value;altState.offset=0;loadAltitude()">
        <option value="FLOWERING" ${altState.stage==='FLOWERING'?'selected':''}>Flowering</option>
        <option value="FRUITING" ${altState.stage==='FRUITING'?'selected':''}>Fruiting</option>
        <option value="BUDDING" ${altState.stage==='BUDDING'?'selected':''}>Flower Budding</option>
      </select>
      <select onchange="altState.direction=this.value;altState.offset=0;loadAltitude()">
        <option value="all" ${altState.direction==='all'?'selected':''}>All Directions</option>
        <option value="positive" ${altState.direction==='positive'?'selected':''}>Positive (Later at Altitude)</option>
        <option value="negative" ${altState.direction==='negative'?'selected':''}>Inverse (Earlier at Altitude)</option>
        <option value="spring" ${altState.direction==='spring'?'selected':''}>Spring Bloomers (Mar–Jun)</option>
        <option value="autumn" ${altState.direction==='autumn'?'selected':''}>Autumn Bloomers (Aug–Nov)</option>
      </select>
      <select onchange="altState.sort=this.value;altState.offset=0;loadAltitude()">
        <option value="abs_slope" ${altState.sort==='abs_slope'?'selected':''}>Sort: Steepest |Slope|</option>
        <option value="pos_slope" ${altState.sort==='pos_slope'?'selected':''}>Sort: Most Positive (+d/100m)</option>
        <option value="neg_slope" ${altState.sort==='neg_slope'?'selected':''}>Sort: Most Negative (&minus;d/100m)</option>
        <option value="r2" ${altState.sort==='r2'?'selected':''}>Sort: Highest R&sup2;</option>
        <option value="span" ${altState.sort==='span'?'selected':''}>Sort: Widest Elev Span</option>
        <option value="obs" ${altState.sort==='obs'?'selected':''}>Sort: Most Obs</option>
      </select>
      <select onchange="altState.min_obs=parseInt(this.value,10);altState.offset=0;loadAltitude()">
        <option value="20" ${altState.min_obs===20?'selected':''}>&ge;20 obs</option>
        <option value="50" ${altState.min_obs===50?'selected':''}>&ge;50 obs</option>
        <option value="100" ${altState.min_obs===100?'selected':''}>&ge;100 obs</option>
        <option value="250" ${altState.min_obs===250?'selected':''}>&ge;250 obs</option>
      </select>
      <label style="display:flex;align-items:center;gap:5px;font-size:12px;color:var(--muted)">
        <input type="checkbox" ${altState.sig_only?'checked':''} onchange="altState.sig_only=this.checked;altState.offset=0;loadAltitude()" />
        p &lt; 0.01 only
      </label>
      ${altState.family ? `<button class="close-btn" onclick="altState.family='';altState.offset=0;loadAltitude()">Family: ${esc(altState.family)} &times;</button>` : ''}
      <span class="muted">${fmt(data.total,0)} species</span>
    </div>
    <div class="card" style="overflow-x:auto">
      <table>
        <thead><tr><th>Species</th><th>Family</th><th>n</th><th>Mean Timing</th><th>Elev Range (m)</th><th>Raw d/100m</th><th>Lat-Adj d/100m</th><th>d/&deg;Lat</th><th>R&sup2;</th><th>p</th></tr></thead>
        <tbody>
          ${data.items.map(r => `<tr class="clickable" onclick="showSpecies('${esc(r.species_symbol)}')">
            <td><b><i>${esc(r.scientific_name)}</i></b> <span class="muted">${esc(r.common_name||'')}</span></td>
            <td>${esc(r.family||'—')}</td>
            <td>${fmt(r.n_obs,0)}</td>
            <td>${doyToMonthDay(r.doy_mean)}</td>
            <td>${fmt(r.elev_min_m,0)}–${fmt(r.elev_max_m,0)} <span class="muted">(&Delta;${fmt(r.elev_span_m,0)})</span></td>
            <td style="color:${sgnCol(r.slope_days_per_100m)}">${sgnFmt(r.slope_days_per_100m)}</td>
            <td style="color:${sgnCol(r.adj_slope_days_per_100m)};font-weight:700">${sgnFmt(r.adj_slope_days_per_100m)}</td>
            <td>${sgnFmt(r.adj_slope_days_per_deg_lat)}</td>
            <td>${fmt(r.r2_multivariate ?? r.r2_univariate, 2)}</td>
            <td class="muted">${r.eff_p < 0.0001 ? '&lt;1e-4' : fmt(r.eff_p, 4)}</td>
          </tr>`).join('')}
        </tbody>
      </table>
    </div>
    <div class="pager">
      <button ${altState.offset<=0?'disabled':''} onclick="altState.offset=Math.max(0,altState.offset-altState.limit);loadAltitude()">Prev</button>
      <span>${data.total ? altState.offset+1 : 0}–${Math.min(data.total, altState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${altState.offset+altState.limit>=data.total?'disabled':''} onclick="altState.offset+=altState.limit;loadAltitude()">Next</button>
    </div>`;
}

async function pollHarvesterLoop() {
  try {
    const lines = ACTIVE_TAB === 'harvester' ? 160 : 5;
    const all = await api('/api/harvester/all?lines=' + lines);
    if (ACTIVE_TAB === 'harvester') {
      renderAllHarvesters(all);
    } else {
      HV_LAST_STATUS = all;
      updateNavDots(all);
    }
  } catch (_) {}
  const delay = (ACTIVE_TAB === 'harvester' || HV_LAST_STATUS?.any_running) ? 2000 : 6000;
  setTimeout(pollHarvesterLoop, delay);
}

loadOverview();
pollHarvesterLoop();
</script>
</body>
</html>
"""


def make_handler(
    queries: ExplorerQueries,
    harvester: HarvesterController | MultiSourceHarvesterManager | None = None,
) -> type[BaseHTTPRequestHandler]:
    if isinstance(harvester, MultiSourceHarvesterManager):
        manager = harvester
    elif isinstance(harvester, HarvesterController):
        manager = MultiSourceHarvesterManager(
            queries.db.path, overrides={harvester.source: harvester}
        )
    else:
        manager = MultiSourceHarvesterManager(queries.db.path)

    class ExplorerHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 65_536))
            if not raw.strip():
                return {}
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/harvester/start":
                    body = self._read_json_body()
                    ctrl = manager.get(body.get("source"))
                    started, st = ctrl.start(body)
                    self._send_json(st, HTTPStatus.OK if started else HTTPStatus.CONFLICT)
                    return
                if path == "/api/harvester/stop":
                    body = self._read_json_body()
                    ctrl = manager.get(body.get("source"))
                    stopped, st = ctrl.stop()
                    self._send_json(st, HTTPStatus.OK if stopped else HTTPStatus.CONFLICT)
                    return
                if path == "/api/harvester/pause":
                    body = self._read_json_body()
                    ctrl = manager.get(body.get("source"))
                    paused_ok, st = ctrl.pause()
                    self._send_json(st, HTTPStatus.OK if paused_ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/harvester/resume":
                    body = self._read_json_body()
                    ctrl = manager.get(body.get("source"))
                    resumed_ok, st = ctrl.resume()
                    self._send_json(st, HTTPStatus.OK if resumed_ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/outliers/review":
                    body = self._read_json_body()
                    if "inat_id" not in body or "verdict" not in body:
                        raise ValueError("inat_id and verdict are required")
                    saved = save_outlier_review(
                        queries.db,
                        int(body["inat_id"]),
                        verdict=str(body["verdict"]),
                        suggested_substrate_code=body.get("suggested_substrate_code"),
                        notes=body.get("notes"),
                        reviewer=str(body.get("reviewer") or "human"),
                        apply_substrate_fix=bool(body.get("apply_substrate_fix", False)),
                    )
                    self._send_json(saved)
                    return
                if path == "/api/outliers/recompute":
                    res = compute_outliers(queries.db)
                    self._send_json(
                        {
                            "species_evaluated": res.species_evaluated,
                            "total_outliers": res.total_outliers,
                            "multi": res.multi_axis_outliers,
                            "substrate": res.substrate_outliers,
                            "soil": res.soil_outliers,
                            "weather": res.weather_outliers,
                            "elapsed_seconds": res.elapsed_seconds,
                        }
                    )
                    return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            def _str(key: str, default: str = "") -> str:
                return qs.get(key, [default])[0]

            def _int(key: str, default: int) -> int:
                try:
                    return int(qs.get(key, [str(default)])[0])
                except ValueError:
                    return default

            try:
                if path in ("/", "/index.html"):
                    self._send_html(INDEX_HTML)
                    return
                if path == "/api/us_map":
                    self._send_json({"viewBox": list(US_MAP_VIEWBOX), "states": US_STATE_SVG})
                    return
                if path == "/api/harvester/all":
                    lines = max(1, min(1000, _int("lines", 120)))
                    self._send_json(manager.get_all_status(tail_lines=lines, db=queries.db))
                    return
                if path == "/api/harvester/status":
                    lines = max(1, min(1000, _int("lines", 160)))
                    ctrl = manager.get(_str("source", "inaturalist"))
                    self._send_json(ctrl.get_status(tail_lines=lines))
                    return
                if path == "/api/overview":
                    self._send_json(queries.get_overview())
                    return
                if path == "/api/ph_comparison":
                    self._send_json(
                        queries.get_ph_comparison(
                            min_obs=_int("min_obs", 5),
                            limit=_int("limit", 15),
                        )
                    )
                    return
                if path == "/api/phenology-altitude":
                    self._send_json(
                        queries.get_phenology_altitude(
                            stage=_str("stage", "FLOWERING"),
                            direction=_str("direction", "all"),
                            family=_str("family"),
                            q=_str("q"),
                            min_obs=_int("min_obs", 30),
                            min_span=float(_str("min_span", "200") or "200"),
                            sig_only=_str("sig_only").lower() in ("1", "true", "yes"),
                            sort=_str("sort", "abs_slope"),
                            limit=_int("limit", 50),
                            offset=_int("offset", 0),
                        )
                    )
                    return
                if path == "/api/species":
                    self._send_json(
                        queries.list_species(
                            q=_str("q"),
                            family=_str("family"),
                            genus=_str("genus"),
                            substrate=_str("substrate"),
                            group=_str("group"),
                            nwpl=_str("nwpl"),
                            usda_traits=_str("usda_traits"),
                            min_obs=_int("min_obs", 1),
                            sort=_str("sort", "obs"),
                            limit=_int("limit", 50),
                            offset=_int("offset", 0),
                        )
                    )
                    return
                if path.startswith("/api/species/"):
                    symbol = unquote(path[len("/api/species/") :])
                    detail = queries.get_species_detail(symbol)
                    if detail is None:
                        self._send_json({"error": "Species not found"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_json(detail)
                    return
                if path == "/api/taxa":
                    self._send_json(
                        queries.list_upper_taxa(
                            rank=_str("rank", "family"),
                            q=_str("q"),
                            min_obs=_int("min_obs", 1),
                            limit=_int("limit", 50),
                            offset=_int("offset", 0),
                        )
                    )
                    return
                if path.startswith("/api/taxa/"):
                    parts = path[len("/api/taxa/") :].split("/", 1)
                    if len(parts) != 2:
                        self._send_json({"error": "Expected /api/taxa/<rank>/<name>"}, HTTPStatus.BAD_REQUEST)
                        return
                    rank, name = unquote(parts[0]), unquote(parts[1])
                    detail = queries.get_upper_taxon_detail(rank, name)
                    if detail is None:
                        self._send_json({"error": "Taxon not found"}, HTTPStatus.NOT_FOUND)
                    else:
                        self._send_json(detail)
                    return
                if path == "/api/observations":
                    self._send_json(
                        queries.list_observations(
                            q=_str("q"),
                            species=_str("species"),
                            substrate=_str("substrate"),
                            phenology=_str("phenology"),
                            state=_str("state"),
                            has_notes=_str("has_notes").lower() in ("1", "true", "yes"),
                            limit=_int("limit", 36),
                            offset=_int("offset", 0),
                        )
                    )
                    return
                if path == "/api/outliers":
                    try:
                        min_sc = float(_str("min_score", "0") or "0")
                    except ValueError:
                        min_sc = 0.0
                    self._send_json(
                        queries.list_outliers(
                            q=_str("q"),
                            axis=_str("axis"),
                            review=_str("review", "unreviewed"),
                            source=_str("source"),
                            has_photo=_str("has_photo").lower() in ("1", "true", "yes"),
                            min_score=min_sc,
                            limit=_int("limit", 24),
                            offset=_int("offset", 0),
                        )
                    )
                    return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ExplorerHandler


def serve_explorer(db: Database, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local web explorer server (including multi-source harvester control)."""
    db.init_db()
    queries = ExplorerQueries(db)
    manager = MultiSourceHarvesterManager(db.path)
    server = ThreadingHTTPServer((host, port), make_handler(queries, manager))
    print(f"plant-ag-enet explorer running at http://{host}:{port} (db={db.path})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down explorer server.", flush=True)
    finally:
        server.server_close()
