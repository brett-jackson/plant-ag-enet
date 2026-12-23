"""High-throughput CONUS radar-gauge precipitation + GridMET temperature/ET0 enricher.

Combines three operational NOAA radar-gauge precipitation datasets with GridMET:
  - **MRMS AWS 24h Pass2** (`2020-10-14` -> present, 1 km CONUS, public AWS S3)
  - **MRMS IEM 24h GaugeCorr** (`2015-05-01` -> `2020-10-13`, 1 km CONUS, IEM MTArchive)
  - **NCEP Stage IV 24h** (`2002-01-01` -> `2015-04-30`, 4 km CONUS, IEM archive)
  - **GridMET** (`1979` -> present, 4 km CONUS NetCDF): daily `tmmx`, `tmmn`, `pet` (ET0),
    and `pr` as an automatic gap-fill for radar beam-blockage pixels or pre-2002 dates.
  - **Open-Meteo** automatic fallback for non-CONUS observations (AK, HI, PR, territories).

Uses an inverted date-first extraction loop: each needed daily GRIB file or annual
GridMET NetCDF is decoded once and vectorized-sampled across all observations in the
batch, enabling tens of thousands of observations to be enriched locally in seconds.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import PENDING_RAIN, Database, clear_pending_bits, utc_now_iso
from plant_ag_enet.enrich.grib_reader import EcCodesReader

logger = logging.getLogger(__name__)

_WORKER_ECCODES_READER: EcCodesReader | None = None


def _decode_and_sample_grib_worker(
    task: tuple[str, np.ndarray, np.ndarray],
) -> tuple[np.ndarray | None, str | None]:
    """Decode one daily GRIB1/GRIB2 file and sample target points in an isolated worker process."""
    global _WORKER_ECCODES_READER
    grib_path_str, lats_arr, lons_arr = task
    try:
        if _WORKER_ECCODES_READER is None:
            _WORKER_ECCODES_READER = EcCodesReader()
        grid = _WORKER_ECCODES_READER.decode_file(grib_path_str)
        vals = _WORKER_ECCODES_READER.sample_points(grid, lats_arr, lons_arr)
        return (vals.astype(np.float32, copy=False), None)
    except Exception as exc:  # noqa: BLE001
        return (None, str(exc))

# Dataset operational boundaries (matching open-ppr-tile/src/clients/radar_precip.py)
STAGE_FOUR_START_DATE = date(2002, 1, 1)
MRMS_IEM_START_DATE = date(2015, 5, 1)
MRMS_IEM_END_DATE = date(2020, 10, 13)
MRMS_AWS_START_DATE = date(2020, 10, 14)
GRIDMET_START_YEAR = 1979

# Spatial bounds for CONUS (GridMET/Stage IV/MRMS CONUS) and non-contiguous MRMS AWS domains
CONUS_MIN_LAT = 25.0
CONUS_MAX_LAT = 49.45
CONUS_MIN_LON = -124.8
CONUS_MAX_LON = -67.0

MRMS_REGION_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "CONUS": (CONUS_MIN_LAT, CONUS_MAX_LAT, CONUS_MIN_LON, CONUS_MAX_LON),
    "ALASKA": (51.0, 72.0, -179.9, -129.0),
    "HAWAII": (18.5, 22.8, -161.0, -154.5),
    "CARIB": (17.0, 19.5, -68.5, -64.0),
}

# Remote endpoints
AWS_MRMS_BASE_URL = "https://noaa-mrms-pds.s3.amazonaws.com"
AWS_MRMS_24H_PRODUCT = "MultiSensor_QPE_24H_Pass2_00.00"
IEM_MRMS_BASE_URL = "https://mtarchive.geol.iastate.edu"
IEM_STAGE_FOUR_BASE_URL = "https://mesonet.agron.iastate.edu/archive/data"
GRIDMET_BASE_URL = "https://www.northwestknowledge.net/metdata/data"

AWS_S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_HTML_GRIB_GZ_RE = re.compile(r'href="([^"]+\.grib2\.gz)"')
_MRMS_HOUR_RE = re.compile(r"_(\d{8})-(\d{2})\d{4}\.grib2\.gz$")

DEFAULT_RASTER_CACHE_DIR = Path(
    os.environ.get("PLANT_AG_ENET_WEATHER_CACHE", "data/weather_rasters")
)


def is_conus(lat: float, lon: float) -> bool:
    return CONUS_MIN_LAT <= lat <= CONUS_MAX_LAT and CONUS_MIN_LON <= lon <= CONUS_MAX_LON


def detect_mrms_region(lat: float, lon: float) -> str | None:
    """Map WGS84 (lat, lon) to its NOAA MRMS AWS domain: CONUS, ALASKA, HAWAII, or CARIB."""
    for region, (min_lat, max_lat, min_lon, max_lon) in MRMS_REGION_BOUNDS.items():
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            return region
    return None


def select_radar_source_for_date(target_date: date) -> str | None:
    """Choose the highest-resolution radar-gauge precipitation dataset covering `target_date`."""
    if target_date >= MRMS_AWS_START_DATE:
        return "mrms_aws_24h"
    if target_date >= MRMS_IEM_START_DATE:
        return "mrms_iem_24h"
    if target_date >= STAGE_FOUR_START_DATE:
        return "stage4_24h"
    return None


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter for polite IEM access."""

    def __init__(self, rps: float) -> None:
        self._min_interval = (1.0 / rps) if rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                delay = self._next_ts - now
                self._next_ts += self._min_interval
            else:
                delay = 0.0
                self._next_ts = now + self._min_interval
        if delay > 0:
            time.sleep(delay)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".part.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_bytes(data)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _download_stream_atomic(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    timeout: int = 120,
    max_retries: int = 4,
) -> bool:
    """Stream a large file (e.g. GridMET annual NetCDF) to disk atomically."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".part.{os.getpid()}")

    for attempt in range(max_retries):
        try:
            with session.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code == 404:
                    return False
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 2.0)
                    continue
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dest)
            return True
        except requests.RequestException as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == max_retries - 1:
                logger.warning("Failed downloading %s: %s", url, exc)
                return False
            time.sleep((2 ** attempt) * 2.0)
    return False


def _pick_closest_12z(keys: list[str]) -> str | None:
    """From a day's 24h MRMS files, pick 12:00Z (matching Stage IV's 12Z hydrologic day)."""
    if not keys:
        return None
    best_key: str | None = None
    best_dist = 999
    for key in sorted(keys):
        fname = key.rsplit("/", 1)[-1]
        m = _MRMS_HOUR_RE.search(fname)
        if not m:
            continue
        hr = int(m.group(2))
        dist = abs(hr - 12)
        if dist < best_dist or (dist == best_dist and fname.endswith(f"-{hr:02d}0000.grib2.gz")):
            best_dist = dist
            best_key = key
    return best_key or keys[0]


@dataclass(slots=True)
class RadarWeatherEnrichResult:
    processed: int
    conus_enriched: int
    non_conus_enriched: int
    radar_days_downloaded: int
    radar_days_cached: int
    gridmet_files_downloaded: int
    errors: int


class RadarGridmetEnricher:
    """Batch enriches US observations using MRMS 24h (CONUS/AK/HI/CARIB) + Stage IV 24h + GridMET."""

    def __init__(
        self,
        db: Database,
        *,
        cache_dir: str | Path = DEFAULT_RASTER_CACHE_DIR,
        aws_workers: int = 8,
        iem_workers: int = 2,
        iem_rps: float = 2.5,
        timeout: int = 45,
        decode_workers: int | None = None,
    ) -> None:
        self.db = db
        self.cache_dir = Path(cache_dir)
        self.aws_workers = max(1, aws_workers)
        self.iem_workers = max(1, iem_workers)
        self.decode_workers = (
            max(1, decode_workers)
            if decode_workers is not None
            else min(6, max(1, (os.cpu_count() or 4) // 2))
        )
        self.iem_limiter = _RateLimiter(iem_rps)
        self.timeout = timeout
        self._reader: EcCodesReader | None = None

    def _get_reader(self) -> EcCodesReader:
        if self._reader is None:
            self._reader = EcCodesReader()
        return self._reader

    def _make_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        return s

    def _radar_cache_path(self, source: str, d: date, region: str = "CONUS") -> Path:
        compact = d.strftime("%Y%m%d")
        if source == "mrms_aws_24h":
            subdir = "mrms_aws_24h" if region == "CONUS" else f"mrms_aws_{region.lower()}_24h"
            return self.cache_dir / subdir / f"{d:%Y}" / f"{d:%m}" / f"{subdir}_{compact}_12z.grib2.gz"
        if source == "mrms_iem_24h":
            return self.cache_dir / "mrms_iem_24h" / f"{d:%Y}" / f"{d:%m}" / f"mrms_iem_24h_{compact}_12z.grib2.gz"
        if source == "stage4_24h":
            return self.cache_dir / "stage4_24h" / f"{d:%Y}" / f"ST4.{compact}12.24h.grib"
        raise ValueError(f"Unknown radar source: {source}")

    def _missing_marker_path(self, cache_path: Path) -> Path:
        return cache_path.with_suffix(cache_path.suffix + ".missing")

    def _fetch_one_radar_day(
        self, source: str, d: date, *, region: str = "CONUS"
    ) -> tuple[str, Path | None]:
        """Ensure one radar daily file is cached locally. Returns ('cached'|'downloaded'|'missing', path)."""
        dest = self._radar_cache_path(source, d, region=region)
        if dest.exists() and dest.stat().st_size > 128:
            return ("cached", dest)
        marker = self._missing_marker_path(dest)
        if marker.exists():
            return ("missing", None)

        session = self._make_session()
        compact = d.strftime("%Y%m%d")

        if source == "mrms_aws_24h":
            aws_prefix = f"{region}/{AWS_MRMS_24H_PRODUCT}"
            direct_url = (
                f"{AWS_MRMS_BASE_URL}/{aws_prefix}/{compact}/"
                f"MRMS_{AWS_MRMS_24H_PRODUCT}_{compact}-120000.grib2.gz"
            )
            data = self._http_get_with_retries(session, direct_url, use_iem_limiter=False)
            if data is None:
                prefix = f"{aws_prefix}/{compact}/"
                list_url = (
                    f"{AWS_MRMS_BASE_URL}/?list-type=2"
                    f"&prefix={urllib.parse.quote(prefix)}&max-keys=100"
                )
                xml_bytes = self._http_get_with_retries(session, list_url, use_iem_limiter=False)
                if xml_bytes:
                    root = ET.fromstring(xml_bytes)
                    keys = [
                        el.text
                        for el in root.findall(".//s3:Contents/s3:Key", AWS_S3_XML_NS)
                        if el.text and el.text.endswith(".grib2.gz")
                    ]
                    chosen = _pick_closest_12z(keys)
                    if chosen:
                        data = self._http_get_with_retries(
                            session, f"{AWS_MRMS_BASE_URL}/{chosen}", use_iem_limiter=False
                        )
            if data and len(data) > 128:
                _atomic_write_bytes(dest, data)
                return ("downloaded", dest)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            return ("missing", None)

        if source == "mrms_iem_24h":
            dir_url = f"{IEM_MRMS_BASE_URL}/{d:%Y/%m/%d}/mrms/ncep/GaugeCorr_QPE_24H/"
            html_bytes = self._http_get_with_retries(session, dir_url, use_iem_limiter=True)
            if html_bytes:
                fnames = sorted(set(_HTML_GRIB_GZ_RE.findall(html_bytes.decode("utf-8", errors="ignore"))))
                chosen = _pick_closest_12z(fnames)
                if chosen:
                    data = self._http_get_with_retries(session, dir_url + chosen, use_iem_limiter=True)
                    if data and len(data) > 128:
                        _atomic_write_bytes(dest, data)
                        return ("downloaded", dest)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            return ("missing", None)

        if source == "stage4_24h":
            url = f"{IEM_STAGE_FOUR_BASE_URL}/{d:%Y/%m/%d}/stage4/ST4.{compact}12.24h.grib"
            data = self._http_get_with_retries(session, url, use_iem_limiter=True)
            if data and len(data) > 128:
                _atomic_write_bytes(dest, data)
                return ("downloaded", dest)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            return ("missing", None)

        return ("missing", None)

    def _http_get_with_retries(
        self,
        session: requests.Session,
        url: str,
        *,
        use_iem_limiter: bool,
        max_retries: int = 4,
    ) -> bytes | None:
        for attempt in range(max_retries):
            if use_iem_limiter:
                self.iem_limiter.wait()
            try:
                resp = session.get(url, timeout=self.timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                    continue
                resp.raise_for_status()
                return resp.content
            except requests.RequestException:
                if attempt == max_retries - 1:
                    return None
                time.sleep(min(15.0, 1.0 * (2 ** attempt)))
        return None

    def _ensure_gridmet_year(self, var: str, year: int, session: requests.Session) -> tuple[bool, Path | None]:
        """Download annual GridMET NetCDF if absent. Returns (downloaded_now, path)."""
        if year < GRIDMET_START_YEAR:
            return (False, None)
        dest = self.cache_dir / "gridmet" / f"{var}_{year}.nc"
        if dest.exists() and dest.stat().st_size > 1024:
            # Refresh current year if file is older than 24h so latest days are included
            if year < date.today().year or (time.time() - dest.stat().st_mtime) < 86400:
                return (False, dest)
            dest.unlink(missing_ok=True)
        url = f"{GRIDMET_BASE_URL}/{var}_{year}.nc"
        ok = _download_stream_atomic(session, url, dest)
        return (ok, dest if ok else None)

    def enrich_batch(
        self,
        *,
        limit: int = 5000,
        lookback_days: int = 365,
        re_enrich: bool = False,
        only_open_meteo: bool = False,
        target_year: int | None = None,
        group_by_year: bool = True,
    ) -> RadarWeatherEnrichResult:
        """Enrich up to `limit` observations with MRMS/Stage IV precip + GridMET temp & ET0.

        When `group_by_year=True` (default), selects the single calendar year with
        the most pending observations so each GRIB2/NetCDF decode pass serves up to
        `limit` observations from the same ~365-day raster set instead of decoding
        multiple decades in one pass.
        """
        self.db.init_db()
        if only_open_meteo:
            where_extra = (
                "AND EXISTS (SELECT 1 FROM observation_rainfall r "
                "WHERE r.inat_id = o.inat_id AND (r.precip_source IS NULL OR r.precip_source = 'open_meteo'))"
            )
        elif re_enrich:
            where_extra = ""
        else:
            where_extra = (
                "AND o.pending_mask IS NOT NULL AND (o.pending_mask & 2) != 0 "
                "AND NOT EXISTS (SELECT 1 FROM observation_rainfall r WHERE r.inat_id = o.inat_id)"
            )

        today_str = date.today().isoformat()
        selected_year = target_year
        with self.db.read_session() as conn:
            if selected_year is None and group_by_year and not only_open_meteo and not re_enrich:
                yr_row = conn.execute(
                    f"""
                    SELECT CAST(substr(o.observed_on, 1, 4) AS INTEGER) AS yr, COUNT(*) AS cnt
                    FROM observations o
                    WHERE o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      AND o.observed_on IS NOT NULL
                      AND o.observed_on >= ?
                      AND o.observed_on <= ?
                      {where_extra}
                    GROUP BY yr
                    ORDER BY cnt DESC, yr DESC
                    LIMIT 1
                    """,
                    (f"{GRIDMET_START_YEAR + 1}-01-01", today_str),
                ).fetchone()
                if yr_row and yr_row["yr"]:
                    selected_year = int(yr_row["yr"])

            if selected_year is not None:
                yr_start = f"{selected_year}-01-01"
                yr_end = min(today_str, f"{selected_year}-12-31")
                rows = conn.execute(
                    f"""
                    SELECT o.inat_id, o.latitude, o.longitude, o.observed_on
                    FROM observations o
                    WHERE o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      AND o.observed_on IS NOT NULL
                      AND o.observed_on >= ?
                      AND o.observed_on <= ?
                      {where_extra}
                    ORDER BY o.observed_on DESC, o.inat_id ASC
                    LIMIT ?
                    """,
                    (yr_start, yr_end, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT o.inat_id, o.latitude, o.longitude, o.observed_on
                    FROM observations o
                    WHERE o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      AND o.observed_on IS NOT NULL
                      {where_extra}
                    ORDER BY o.observed_on DESC, o.inat_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        conus_obs: list[tuple[int, float, float, date]] = []
        non_conus_by_region: dict[str, list[tuple[int, float, float, date]]] = defaultdict(list)
        no_cov_obs: list[tuple[int, float, float]] = []
        today = date.today()

        for r in rows:
            try:
                obs_d = date.fromisoformat(str(r["observed_on"])[:10])
            except ValueError:
                continue
            if obs_d > today:
                continue
            lat, lon = float(r["latitude"]), float(r["longitude"])
            region = detect_mrms_region(lat, lon)
            if region == "CONUS" and obs_d.year >= GRIDMET_START_YEAR + 1:
                conus_obs.append((int(r["inat_id"]), lat, lon, obs_d))
            elif region in ("ALASKA", "HAWAII", "CARIB") and obs_d >= MRMS_AWS_START_DATE + timedelta(days=7):
                non_conus_by_region[region].append((int(r["inat_id"]), lat, lon, obs_d))
            else:
                no_cov_obs.append((int(r["inat_id"]), lat, lon))

        processed = len(conus_obs) + sum(len(v) for v in non_conus_by_region.values())
        radar_downloaded = 0
        radar_cached = 0
        gridmet_downloaded = 0
        conus_enriched = 0
        errors = 0

        if conus_obs:
            n_obs = len(conus_obs)
            # Allocate compact float32 matrices: [obs_idx, delta_idx] where delta_idx = 0..(lookback_days-1)
            # corresponds to obs_date - (delta_idx + 1) days.
            precip_mat = np.full((n_obs, lookback_days), np.nan, dtype=np.float32)
            precip_src_flags = np.zeros(n_obs, dtype=np.uint8)  # bitmask: 1=mrms_aws, 2=mrms_iem, 4=stage4, 8=gridmet
            temp_mat = np.full((n_obs, 30), np.nan, dtype=np.float32)
            et0_mat = np.full((n_obs, 30), np.nan, dtype=np.float32)
            gridmet_pr_mat = np.full((n_obs, lookback_days), np.nan, dtype=np.float32)

            lats_all = np.array([o[1] for o in conus_obs], dtype=np.float64)
            lons_all = np.array([o[2] for o in conus_obs], dtype=np.float64)

            # Build inverted date index: calendar_date -> list of (obs_idx, delta_idx)
            date_to_obs: dict[date, list[tuple[int, int]]] = defaultdict(list)
            years_needed_all: set[int] = set()
            years_needed_30d: set[int] = set()

            for obs_idx, (_, _, _, obs_d) in enumerate(conus_obs):
                for delta_idx in range(lookback_days):
                    d = obs_d - timedelta(days=delta_idx + 1)
                    date_to_obs[d].append((obs_idx, delta_idx))
                    years_needed_all.add(d.year)
                    if delta_idx < 30:
                        years_needed_30d.add(d.year)

            # 1. Fetch & extract GridMET (tmmx, tmmn, pet for 30d window; pr for all years as gap-fill)
            session = self._make_session()
            logger.info(
                "GridMET: loading %d year(s) for %d CONUS observations...",
                len(years_needed_all),
                n_obs,
            )
            for yr in sorted(years_needed_all):
                dl_pr, pr_path = self._ensure_gridmet_year("pr", yr, session)
                gridmet_downloaded += int(dl_pr)
                if pr_path is not None:
                    self._extract_gridmet_var(
                        pr_path, "precipitation_amount", yr, lats_all, lons_all, date_to_obs, gridmet_pr_mat, max_delta=lookback_days
                    )

                if yr in years_needed_30d:
                    dl_tx, tx_path = self._ensure_gridmet_year("tmmx", yr, session)
                    dl_tn, tn_path = self._ensure_gridmet_year("tmmn", yr, session)
                    dl_pet, pet_path = self._ensure_gridmet_year("pet", yr, session)
                    gridmet_downloaded += int(dl_tx) + int(dl_tn) + int(dl_pet)

                    if tx_path is not None and tn_path is not None:
                        tx_tmp = np.full((n_obs, 30), np.nan, dtype=np.float32)
                        tn_tmp = np.full((n_obs, 30), np.nan, dtype=np.float32)
                        self._extract_gridmet_var(
                            tx_path, "air_temperature", yr, lats_all, lons_all, date_to_obs, tx_tmp, max_delta=30
                        )
                        self._extract_gridmet_var(
                            tn_path, "air_temperature", yr, lats_all, lons_all, date_to_obs, tn_tmp, max_delta=30
                        )
                        both = np.isfinite(tx_tmp) & np.isfinite(tn_tmp)
                        temp_mat[both] = ((tx_tmp[both] + tn_tmp[both]) * 0.5) - 273.15

                    if pet_path is not None:
                        self._extract_gridmet_var(
                            pet_path, "potential_evapotranspiration", yr, lats_all, lons_all, date_to_obs, et0_mat, max_delta=30
                        )

            # 2. Download needed MRMS & Stage IV daily GRIB files in parallel
            aws_dates: list[date] = []
            iem_tasks: list[tuple[str, date]] = []
            for d in sorted(date_to_obs.keys()):
                src = select_radar_source_for_date(d)
                if src == "mrms_aws_24h":
                    aws_dates.append(d)
                elif src in ("mrms_iem_24h", "stage4_24h"):
                    iem_tasks.append((src, d))

            radar_files: dict[date, tuple[str, Path]] = {}

            if aws_dates:
                logger.info("MRMS AWS 24h: ensuring %d daily GRIB files...", len(aws_dates))
                with ThreadPoolExecutor(max_workers=self.aws_workers) as pool:
                    futs = {pool.submit(self._fetch_one_radar_day, "mrms_aws_24h", d): d for d in aws_dates}
                    for fut in as_completed(futs):
                        d = futs[fut]
                        try:
                            st, p = fut.result()
                            if st == "downloaded" and p:
                                radar_downloaded += 1
                                radar_files[d] = ("mrms_aws_24h", p)
                            elif st == "cached" and p:
                                radar_cached += 1
                                radar_files[d] = ("mrms_aws_24h", p)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("MRMS AWS fetch failed for %s: %s", d, exc)

            if iem_tasks:
                logger.info("Stage IV / MRMS IEM 24h: ensuring %d daily GRIB files...", len(iem_tasks))
                with ThreadPoolExecutor(max_workers=self.iem_workers) as pool:
                    futs = {pool.submit(self._fetch_one_radar_day, src, d): (src, d) for src, d in iem_tasks}
                    for fut in as_completed(futs):
                        src, d = futs[fut]
                        try:
                            st, p = fut.result()
                            if st == "downloaded" and p:
                                radar_downloaded += 1
                                radar_files[d] = (src, p)
                            elif st == "cached" and p:
                                radar_cached += 1
                                radar_files[d] = (src, p)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("%s fetch failed for %s: %s", src, d, exc)

            # 3. Decode each daily GRIB file ONCE and sample all observations needing that date
            src_bit = {"mrms_aws_24h": 1, "mrms_iem_24h": 2, "stage4_24h": 4}
            sorted_radar = sorted(radar_files.items())
            use_mp = (
                self.decode_workers > 1
                and len(sorted_radar) >= 6
                and (self._reader is None or type(self._reader) is EcCodesReader)
            )
            logger.info(
                "Sampling %d decoded radar daily grids across %d CONUS observations (%s)...",
                len(sorted_radar),
                n_obs,
                f"{self.decode_workers} workers" if use_mp else "serial",
            )

            if use_mp:
                work_items: list[tuple[date, str, Path, np.ndarray, np.ndarray]] = []
                for d, (src, grib_path) in sorted_radar:
                    pairs = date_to_obs[d]
                    obs_indices = np.array([p[0] for p in pairs], dtype=np.int64)
                    delta_indices = np.array([p[1] for p in pairs], dtype=np.int64)
                    work_items.append((d, src, grib_path, obs_indices, delta_indices))

                with ProcessPoolExecutor(max_workers=self.decode_workers) as pool:
                    fut_map = {
                        pool.submit(
                            _decode_and_sample_grib_worker,
                            (str(grib_path), lats_all[obs_indices], lons_all[obs_indices]),
                        ): (src, grib_path, obs_indices, delta_indices)
                        for _d, src, grib_path, obs_indices, delta_indices in work_items
                    }
                    for fut in as_completed(fut_map):
                        src, grib_path, obs_indices, delta_indices = fut_map[fut]
                        try:
                            vals, err_msg = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Failed decoding %s: %s", grib_path.name, exc)
                            continue
                        if err_msg or vals is None:
                            logger.warning("Failed decoding %s: %s", grib_path.name, err_msg)
                            continue
                        valid = np.isfinite(vals)
                        if np.any(valid):
                            v_obs = obs_indices[valid]
                            v_del = delta_indices[valid]
                            precip_mat[v_obs, v_del] = vals[valid]
                            precip_src_flags[v_obs] |= src_bit[src]
            else:
                reader = self._get_reader()
                for d, (src, grib_path) in sorted_radar:
                    pairs = date_to_obs[d]
                    obs_indices = np.array([p[0] for p in pairs], dtype=np.int64)
                    delta_indices = np.array([p[1] for p in pairs], dtype=np.int64)
                    try:
                        grid = reader.decode_file(grib_path)
                        vals = reader.sample_points(grid, lats_all[obs_indices], lons_all[obs_indices])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed decoding %s: %s", grib_path.name, exc)
                        continue

                    valid = np.isfinite(vals)
                    if np.any(valid):
                        v_obs = obs_indices[valid]
                        v_del = delta_indices[valid]
                        precip_mat[v_obs, v_del] = vals[valid].astype(np.float32)
                        precip_src_flags[v_obs] |= src_bit[src]

            # 4. Gap-fill any missing radar cells (beam blockage / pre-2002 / missing file) with GridMET pr
            missing_radar = np.isnan(precip_mat) & np.isfinite(gridmet_pr_mat)
            if np.any(missing_radar):
                precip_mat[missing_radar] = gridmet_pr_mat[missing_radar]
                filled_obs = np.any(missing_radar, axis=1)
                precip_src_flags[filled_obs] |= 8

            # 5. Compute metrics per observation and bulk upsert into SQLite
            now = utc_now_iso()
            db_rows: list[dict[str, Any]] = []
            for obs_idx, (inat_id, lat, lon, _) in enumerate(conus_obs):
                p_row = precip_mat[obs_idx]
                t_row = temp_mat[obs_idx]
                e_row = et0_mat[obs_idx]

                days_cov = int(np.sum(np.isfinite(p_row)))
                if days_cov == 0:
                    # Only tombstone as no_coverage if radar/gridmet files were actually available
                    # (i.e. ocean/coastal mask like FL Keys, NOT a transient network outage).
                    if radar_files or len(years_needed_all) > 0:
                        no_cov_obs.append((inat_id, lat, lon))
                    errors += 1
                    continue

                def _wsum(arr: np.ndarray, n: int) -> float | None:
                    sl = arr[:n]
                    ok = sl[np.isfinite(sl)]
                    return round(float(np.sum(ok)), 3) if ok.size > 0 else None

                p30 = _wsum(p_row, 30)
                e30 = _wsum(e_row, 30)
                wb30 = round(p30 - e30, 3) if (p30 is not None and e30 is not None) else None

                p30_valid = p_row[:30][np.isfinite(p_row[:30])]
                wet30 = int(np.sum(p30_valid >= 1.0)) if p30_valid.size > 0 else None
                max30 = round(float(np.max(p30_valid)), 3) if p30_valid.size > 0 else None

                t30_valid = t_row[np.isfinite(t_row)]
                t30_mean = round(float(np.mean(t30_valid)), 2) if t30_valid.size > 0 else None

                # Days since >=1mm and >=5mm rain
                ge1 = np.flatnonzero(np.isfinite(p_row) & (p_row >= 1.0))
                ge5 = np.flatnonzero(np.isfinite(p_row) & (p_row >= 5.0))
                dsr1 = int(ge1[0] + 1) if ge1.size > 0 else None
                dsr5 = int(ge5[0] + 1) if ge5.size > 0 else None

                flags = int(precip_src_flags[obs_idx])
                p_sources: list[str] = []
                if flags & 1:
                    p_sources.append("mrms_aws_24h")
                if flags & 2:
                    p_sources.append("mrms_iem_24h")
                if flags & 4:
                    p_sources.append("stage4_24h")
                if flags & 8:
                    p_sources.append("gridmet")
                precip_src_str = "+".join(p_sources) if p_sources else "unknown"
                temp_src_str = "gridmet" if t30_mean is not None else None

                db_rows.append(
                    {
                        "inat_id": inat_id,
                        "grid_lat": round(lat, 2),
                        "grid_lon": round(lon, 2),
                        "precip_7d_mm": _wsum(p_row, 7),
                        "precip_14d_mm": _wsum(p_row, 14),
                        "precip_30d_mm": p30,
                        "precip_60d_mm": _wsum(p_row, 60),
                        "precip_90d_mm": _wsum(p_row, 90),
                        "precip_180d_mm": _wsum(p_row, 180),
                        "precip_365d_mm": _wsum(p_row, 365),
                        "rain_30d_mm": None,
                        "snow_30d_cm": None,
                        "et0_30d_mm": e30,
                        "water_balance_30d_mm": wb30,
                        "wet_days_30d": wet30,
                        "days_since_rain_1mm": dsr1,
                        "days_since_rain_5mm": dsr5,
                        "max_daily_precip_30d_mm": max30,
                        "mean_temp_30d_c": t30_mean,
                        "days_covered_365d": days_cov,
                        "precip_source": precip_src_str,
                        "temp_source": temp_src_str,
                        "enriched_at": now,
                    }
                )

            with self.db.session() as conn:
                conn.executemany(
                    """
                    INSERT INTO observation_rainfall (
                        inat_id, grid_lat, grid_lon,
                        precip_7d_mm, precip_14d_mm, precip_30d_mm,
                        precip_60d_mm, precip_90d_mm, precip_180d_mm, precip_365d_mm,
                        rain_30d_mm, snow_30d_cm, et0_30d_mm, water_balance_30d_mm,
                        wet_days_30d, days_since_rain_1mm, days_since_rain_5mm,
                        max_daily_precip_30d_mm, mean_temp_30d_c,
                        days_covered_365d, precip_source, temp_source, enriched_at
                    )
                    VALUES (
                        :inat_id, :grid_lat, :grid_lon,
                        :precip_7d_mm, :precip_14d_mm, :precip_30d_mm,
                        :precip_60d_mm, :precip_90d_mm, :precip_180d_mm, :precip_365d_mm,
                        :rain_30d_mm, :snow_30d_cm, :et0_30d_mm, :water_balance_30d_mm,
                        :wet_days_30d, :days_since_rain_1mm, :days_since_rain_5mm,
                        :max_daily_precip_30d_mm, :mean_temp_30d_c,
                        :days_covered_365d, :precip_source, :temp_source, :enriched_at
                    )
                    ON CONFLICT(inat_id) DO UPDATE SET
                        grid_lat = excluded.grid_lat,
                        grid_lon = excluded.grid_lon,
                        precip_7d_mm = excluded.precip_7d_mm,
                        precip_14d_mm = excluded.precip_14d_mm,
                        precip_30d_mm = excluded.precip_30d_mm,
                        precip_60d_mm = excluded.precip_60d_mm,
                        precip_90d_mm = excluded.precip_90d_mm,
                        precip_180d_mm = excluded.precip_180d_mm,
                        precip_365d_mm = excluded.precip_365d_mm,
                        et0_30d_mm = excluded.et0_30d_mm,
                        water_balance_30d_mm = excluded.water_balance_30d_mm,
                        wet_days_30d = excluded.wet_days_30d,
                        days_since_rain_1mm = excluded.days_since_rain_1mm,
                        days_since_rain_5mm = excluded.days_since_rain_5mm,
                        max_daily_precip_30d_mm = excluded.max_daily_precip_30d_mm,
                        mean_temp_30d_c = excluded.mean_temp_30d_c,
                        days_covered_365d = excluded.days_covered_365d,
                        precip_source = excluded.precip_source,
                        temp_source = excluded.temp_source,
                        enriched_at = excluded.enriched_at
                    """,
                    db_rows,
                )
                clear_pending_bits(conn, [int(r["inat_id"]) for r in db_rows], PENDING_RAIN)
            conus_enriched = len(db_rows)

        # 6. Non-contiguous US domains (ALASKA, HAWAII, CARIB) via AWS S3 MRMS 24h Pass2
        non_conus_enriched = 0
        for region, reg_obs in non_conus_by_region.items():
            if not reg_obs:
                continue
            n_reg = len(reg_obs)
            p_mat = np.full((n_reg, lookback_days), np.nan, dtype=np.float32)
            lats_r = np.array([o[1] for o in reg_obs], dtype=np.float64)
            lons_r = np.array([o[2] for o in reg_obs], dtype=np.float64)

            reg_date_map: dict[date, list[tuple[int, int]]] = defaultdict(list)
            for oi, (_, _, _, obs_d) in enumerate(reg_obs):
                for di in range(lookback_days):
                    d = obs_d - timedelta(days=di + 1)
                    if d >= MRMS_AWS_START_DATE:
                        reg_date_map[d].append((oi, di))

            reg_files: dict[date, Path] = {}
            logger.info("MRMS AWS %s 24h: ensuring %d daily files for %d obs...", region, len(reg_date_map), n_reg)
            with ThreadPoolExecutor(max_workers=self.aws_workers) as pool:
                futs = {
                    pool.submit(self._fetch_one_radar_day, "mrms_aws_24h", d, region=region): d
                    for d in sorted(reg_date_map.keys())
                }
                for fut in as_completed(futs):
                    d = futs[fut]
                    try:
                        st, p = fut.result()
                        if st == "downloaded" and p:
                            radar_downloaded += 1
                            reg_files[d] = p
                        elif st == "cached" and p:
                            radar_cached += 1
                            reg_files[d] = p
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("MRMS AWS %s fetch failed for %s: %s", region, d, exc)

            sorted_reg = sorted(reg_files.items())
            use_mp_reg = (
                self.decode_workers > 1
                and len(sorted_reg) >= 6
                and (self._reader is None or type(self._reader) is EcCodesReader)
            )
            if use_mp_reg:
                reg_work = [
                    (
                        grib_path,
                        np.array([p[0] for p in reg_date_map[d]], dtype=np.int64),
                        np.array([p[1] for p in reg_date_map[d]], dtype=np.int64),
                    )
                    for d, grib_path in sorted_reg
                ]
                with ProcessPoolExecutor(max_workers=self.decode_workers) as pool:
                    fut_map_r = {
                        pool.submit(
                            _decode_and_sample_grib_worker,
                            (str(grib_path), lats_r[oi_arr], lons_r[oi_arr]),
                        ): (grib_path, oi_arr, di_arr)
                        for grib_path, oi_arr, di_arr in reg_work
                    }
                    for fut in as_completed(fut_map_r):
                        grib_path, oi_arr, di_arr = fut_map_r[fut]
                        try:
                            vals, err_msg = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Failed decoding %s: %s", grib_path.name, exc)
                            continue
                        if err_msg or vals is None:
                            logger.warning("Failed decoding %s: %s", grib_path.name, err_msg)
                            continue
                        valid = np.isfinite(vals)
                        if np.any(valid):
                            p_mat[oi_arr[valid], di_arr[valid]] = vals[valid]
            else:
                reader = self._get_reader()
                for d, grib_path in sorted_reg:
                    pairs = reg_date_map[d]
                    oi_arr = np.array([p[0] for p in pairs], dtype=np.int64)
                    di_arr = np.array([p[1] for p in pairs], dtype=np.int64)
                    try:
                        grid = reader.decode_file(grib_path)
                        vals = reader.sample_points(grid, lats_r[oi_arr], lons_r[oi_arr])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed decoding %s: %s", grib_path.name, exc)
                        continue
                    valid = np.isfinite(vals)
                    if np.any(valid):
                        p_mat[oi_arr[valid], di_arr[valid]] = vals[valid].astype(np.float32)

            now = utc_now_iso()
            reg_rows: list[dict[str, Any]] = []
            src_label = f"mrms_aws_{region.lower()}_24h"
            for oi, (inat_id, lat, lon, _) in enumerate(reg_obs):
                p_row = p_mat[oi]
                days_cov = int(np.sum(np.isfinite(p_row)))
                if days_cov == 0:
                    # Only tombstone as no_coverage if radar/gridmet files were actually available
                    # (i.e. ocean/coastal mask like FL Keys, NOT a transient network outage).
                    if radar_files or len(years_needed_all) > 0:
                        no_cov_obs.append((inat_id, lat, lon))
                    errors += 1
                    continue

                def _wsum_r(arr: np.ndarray, n: int) -> float | None:
                    sl = arr[:n]
                    ok = sl[np.isfinite(sl)]
                    return round(float(np.sum(ok)), 3) if ok.size > 0 else None

                p30_valid = p_row[:30][np.isfinite(p_row[:30])]
                ge1 = np.flatnonzero(np.isfinite(p_row) & (p_row >= 1.0))
                ge5 = np.flatnonzero(np.isfinite(p_row) & (p_row >= 5.0))
                reg_rows.append(
                    {
                        "inat_id": inat_id,
                        "grid_lat": round(lat, 2),
                        "grid_lon": round(lon, 2),
                        "precip_7d_mm": _wsum_r(p_row, 7),
                        "precip_14d_mm": _wsum_r(p_row, 14),
                        "precip_30d_mm": _wsum_r(p_row, 30),
                        "precip_60d_mm": _wsum_r(p_row, 60),
                        "precip_90d_mm": _wsum_r(p_row, 90),
                        "precip_180d_mm": _wsum_r(p_row, 180),
                        "precip_365d_mm": _wsum_r(p_row, 365),
                        "rain_30d_mm": None,
                        "snow_30d_cm": None,
                        "et0_30d_mm": None,
                        "water_balance_30d_mm": None,
                        "wet_days_30d": int(np.sum(p30_valid >= 1.0)) if p30_valid.size > 0 else None,
                        "days_since_rain_1mm": int(ge1[0] + 1) if ge1.size > 0 else None,
                        "days_since_rain_5mm": int(ge5[0] + 1) if ge5.size > 0 else None,
                        "max_daily_precip_30d_mm": round(float(np.max(p30_valid)), 3) if p30_valid.size > 0 else None,
                        "mean_temp_30d_c": None,
                        "days_covered_365d": days_cov,
                        "precip_source": src_label,
                        "temp_source": None,
                        "enriched_at": now,
                    }
                )

            with self.db.session() as conn:
                conn.executemany(
                    """
                    INSERT INTO observation_rainfall (
                        inat_id, grid_lat, grid_lon,
                        precip_7d_mm, precip_14d_mm, precip_30d_mm,
                        precip_60d_mm, precip_90d_mm, precip_180d_mm, precip_365d_mm,
                        rain_30d_mm, snow_30d_cm, et0_30d_mm, water_balance_30d_mm,
                        wet_days_30d, days_since_rain_1mm, days_since_rain_5mm,
                        max_daily_precip_30d_mm, mean_temp_30d_c,
                        days_covered_365d, precip_source, temp_source, enriched_at
                    )
                    VALUES (
                        :inat_id, :grid_lat, :grid_lon,
                        :precip_7d_mm, :precip_14d_mm, :precip_30d_mm,
                        :precip_60d_mm, :precip_90d_mm, :precip_180d_mm, :precip_365d_mm,
                        :rain_30d_mm, :snow_30d_cm, :et0_30d_mm, :water_balance_30d_mm,
                        :wet_days_30d, :days_since_rain_1mm, :days_since_rain_5mm,
                        :max_daily_precip_30d_mm, :mean_temp_30d_c,
                        :days_covered_365d, :precip_source, :temp_source, :enriched_at
                    )
                    ON CONFLICT(inat_id) DO UPDATE SET
                        precip_7d_mm = excluded.precip_7d_mm,
                        precip_14d_mm = excluded.precip_14d_mm,
                        precip_30d_mm = excluded.precip_30d_mm,
                        precip_60d_mm = excluded.precip_60d_mm,
                        precip_90d_mm = excluded.precip_90d_mm,
                        precip_180d_mm = excluded.precip_180d_mm,
                        precip_365d_mm = excluded.precip_365d_mm,
                        wet_days_30d = excluded.wet_days_30d,
                        days_since_rain_1mm = excluded.days_since_rain_1mm,
                        days_since_rain_5mm = excluded.days_since_rain_5mm,
                        max_daily_precip_30d_mm = excluded.max_daily_precip_30d_mm,
                        days_covered_365d = excluded.days_covered_365d,
                        precip_source = excluded.precip_source,
                        temp_source = excluded.temp_source,
                        enriched_at = excluded.enriched_at
                    """,
                    reg_rows,
                )
                clear_pending_bits(conn, [int(r["inat_id"]) for r in reg_rows], PENDING_RAIN)
            non_conus_enriched += len(reg_rows)

        # Persist lightweight `no_coverage` tombstones for permanently out-of-grid/date observations
        # (e.g. pre-2020 HI/AK, pre-1980 CONUS, ocean-masked coastal pixels) so completed years
        # reach 0 pending and weather raster pruning works reliably.
        if no_cov_obs and not only_open_meteo and not re_enrich:
            now_nc = utc_now_iso()
            nc_rows = [
                (oid, round(lat, 2), round(lon, 2), 0, "no_coverage", None, now_nc)
                for oid, lat, lon in no_cov_obs
            ]
            with self.db.session() as conn:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO observation_rainfall (
                        inat_id, grid_lat, grid_lon, days_covered_365d,
                        precip_source, temp_source, enriched_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    nc_rows,
                )
                clear_pending_bits(conn, [oid for oid, _, _ in no_cov_obs], PENDING_RAIN)

        return RadarWeatherEnrichResult(
            processed=processed,
            conus_enriched=conus_enriched,
            non_conus_enriched=non_conus_enriched,
            radar_days_downloaded=radar_downloaded,
            radar_days_cached=radar_cached,
            gridmet_files_downloaded=gridmet_downloaded,
            errors=errors,
        )

    @staticmethod
    def _extract_gridmet_var(
        nc_path: Path,
        var_name: str,
        year: int,
        lats_all: np.ndarray,
        lons_all: np.ndarray,
        date_to_obs: dict[date, list[tuple[int, int]]],
        target_mat: np.ndarray,
        *,
        max_delta: int,
    ) -> None:
        """Open one annual GridMET NetCDF and extract all needed days into `target_mat`."""
        with netCDF4.Dataset(nc_path, "r") as ds:
            nc_lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
            nc_lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            nc_days = np.asarray(ds.variables["day"][:], dtype=np.int64)
            var = ds.variables[var_name]

            # GridMET lat is descending; compute nearest (row, col) for every observation
            lat_step = abs(float(nc_lats[1] - nc_lats[0]))
            lon_step = abs(float(nc_lons[1] - nc_lons[0]))
            if nc_lats[0] > nc_lats[-1]:
                rows_all = np.rint((nc_lats[0] - lats_all) / lat_step).astype(np.int64)
            else:
                rows_all = np.rint((lats_all - nc_lats[0]) / lat_step).astype(np.int64)
            cols_all = np.rint((lons_all - nc_lons[0]) / lon_step).astype(np.int64)
            in_grid = (
                (rows_all >= 0)
                & (rows_all < nc_lats.size)
                & (cols_all >= 0)
                & (cols_all < nc_lons.size)
            )

            epoch = date(1900, 1, 1)
            day_to_tidx = {epoch + timedelta(days=int(d)): idx for idx, d in enumerate(nc_days)}

            for d, pairs in date_to_obs.items():
                if d.year != year:
                    continue
                tidx = day_to_tidx.get(d)
                if tidx is None:
                    continue
                filtered = [(oi, di) for oi, di in pairs if di < max_delta and in_grid[oi]]
                if not filtered:
                    continue
                obs_idx = np.array([p[0] for p in filtered], dtype=np.int64)
                del_idx = np.array([p[1] for p in filtered], dtype=np.int64)

                day_slice = np.ma.filled(var[tidx, :, :], np.nan).astype(np.float32)
                vals = day_slice[rows_all[obs_idx], cols_all[obs_idx]]
                ok = np.isfinite(vals)
                if np.any(ok):
                    target_mat[obs_idx[ok], del_idx[ok]] = vals[ok]
