"""Open-Meteo Historical Weather enrichment for preceding rainfall around observations.

Fetches daily precipitation, rain, snowfall, mean temperature, and reference
evapotranspiration (ET0) for up to 365 days strictly preceding each observation date,
caching daily series by a 0.1-degree (~11 km) spatial grid in `weather_daily_cache`.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import requests

from plant_ag_enet.config import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_MIN_INTERVAL_S,
    USER_AGENT,
    WEATHER_GRID_DECIMALS,
)
from plant_ag_enet.db.schema import PENDING_RAIN, Database, clear_pending_bits, utc_now_iso

logger = logging.getLogger(__name__)

# Open-Meteo ERA5-Land historical archive lags live UTC date by ~5 days.
ARCHIVE_LAG_DAYS = 6


class RainfallRateLimitError(RuntimeError):
    """Raised when Open-Meteo returns HTTP 429 after retries."""


@dataclass(slots=True)
class DailyWeatherRow:
    obs_date: date
    precip_mm: float | None
    rain_mm: float | None
    snowfall_cm: float | None
    temp_mean_c: float | None
    et0_mm: float | None


def compute_preceding_rainfall_metrics(
    obs_date: date,
    daily_by_date: dict[date, DailyWeatherRow],
) -> dict[str, Any]:
    """Compute multi-window antecedent rainfall metrics strictly preceding `obs_date`.

    Window `N` covers `[obs_date - N days, obs_date - 1 day]` (inclusive).
    """
    def window_rows(days: int) -> list[DailyWeatherRow]:
        rows: list[DailyWeatherRow] = []
        for delta in range(1, days + 1):
            d = obs_date - timedelta(days=delta)
            if d in daily_by_date:
                rows.append(daily_by_date[d])
        return rows

    def sum_attr(rows: list[DailyWeatherRow], attr: str) -> float | None:
        vals = [getattr(r, attr) for r in rows if getattr(r, attr) is not None]
        if not vals:
            return None
        return round(sum(vals), 3)

    r7 = window_rows(7)
    r14 = window_rows(14)
    r30 = window_rows(30)
    r60 = window_rows(60)
    r90 = window_rows(90)
    r180 = window_rows(180)
    r365 = window_rows(365)

    p30 = sum_attr(r30, "precip_mm")
    et0_30 = sum_attr(r30, "et0_mm")
    water_bal_30 = round(p30 - et0_30, 3) if (p30 is not None and et0_30 is not None) else None

    p30_vals = [r.precip_mm for r in r30 if r.precip_mm is not None]
    wet_days_30 = sum(1 for v in p30_vals if v >= 1.0) if p30_vals else None
    max_daily_30 = round(max(p30_vals), 3) if p30_vals else None

    t30_vals = [r.temp_mean_c for r in r30 if r.temp_mean_c is not None]
    mean_temp_30 = round(sum(t30_vals) / len(t30_vals), 2) if t30_vals else None

    days_since_1mm: int | None = None
    days_since_5mm: int | None = None
    for delta in range(1, 366):
        row = daily_by_date.get(obs_date - timedelta(days=delta))
        if row is None or row.precip_mm is None:
            continue
        if days_since_1mm is None and row.precip_mm >= 1.0:
            days_since_1mm = delta
        if days_since_5mm is None and row.precip_mm >= 5.0:
            days_since_5mm = delta
        if days_since_1mm is not None and days_since_5mm is not None:
            break

    return {
        "precip_7d_mm": sum_attr(r7, "precip_mm"),
        "precip_14d_mm": sum_attr(r14, "precip_mm"),
        "precip_30d_mm": p30,
        "precip_60d_mm": sum_attr(r60, "precip_mm"),
        "precip_90d_mm": sum_attr(r90, "precip_mm"),
        "precip_180d_mm": sum_attr(r180, "precip_mm"),
        "precip_365d_mm": sum_attr(r365, "precip_mm"),
        "rain_30d_mm": sum_attr(r30, "rain_mm"),
        "snow_30d_cm": sum_attr(r30, "snowfall_cm"),
        "et0_30d_mm": et0_30,
        "water_balance_30d_mm": water_bal_30,
        "wet_days_30d": wet_days_30,
        "days_since_rain_1mm": days_since_1mm,
        "days_since_rain_5mm": days_since_5mm,
        "max_daily_precip_30d_mm": max_daily_30,
        "mean_temp_30d_c": mean_temp_30,
        "days_covered_365d": len(r365),
    }


@dataclass(slots=True)
class RainfallEnrichResult:
    processed: int
    enriched: int
    api_calls: int
    cache_hits: int
    errors: int


class RainfallEnricher:
    """Batch enriches observations with preceding daily rainfall via Open-Meteo Archive."""

    def __init__(
        self,
        db: Database,
        *,
        archive_url: str = OPEN_METEO_ARCHIVE_URL,
        min_interval_s: float = OPEN_METEO_MIN_INTERVAL_S,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.archive_url = archive_url
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        self._last_req_ts = 0.0

    def fetch_daily_range(
        self,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
    ) -> list[DailyWeatherRow]:
        """Fetch daily historical weather series from Open-Meteo Archive."""
        params = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": (
                "precipitation_sum,rain_sum,snowfall_sum,"
                "temperature_2m_mean,et0_fao_evapotranspiration"
            ),
            "timezone": "UTC",
        }
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()

            try:
                resp = self._session.get(self.archive_url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    reason = ""
                    try:
                        reason = str(resp.json().get("reason", ""))
                    except ValueError:
                        reason = resp.text[:200]
                    if "minutely" in reason.lower() and attempt < self.max_retries - 1:
                        logger.info("Open-Meteo minutely limit hit (%s); sleeping 62s...", reason)
                        time.sleep(62.0)
                        continue
                    if attempt == self.max_retries - 1 or any(
                        k in reason.lower() for k in ("daily", "hourly")
                    ):
                        raise RainfallRateLimitError(
                            f"Open-Meteo HTTP 429 rate limit exceeded: {reason or 'quota reached'}"
                        )
                    time.sleep((2 ** attempt) * 5.0)
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 2.0)
                    continue
                resp.raise_for_status()
                daily = resp.json().get("daily") or {}
                times = daily.get("time") or []
                precips = daily.get("precipitation_sum") or []
                rains = daily.get("rain_sum") or []
                snows = daily.get("snowfall_sum") or []
                temps = daily.get("temperature_2m_mean") or []
                et0s = daily.get("et0_fao_evapotranspiration") or []

                out: list[DailyWeatherRow] = []
                for i, t_str in enumerate(times):
                    out.append(
                        DailyWeatherRow(
                            obs_date=date.fromisoformat(t_str),
                            precip_mm=float(precips[i]) if i < len(precips) and precips[i] is not None else None,
                            rain_mm=float(rains[i]) if i < len(rains) and rains[i] is not None else None,
                            snowfall_cm=float(snows[i]) if i < len(snows) and snows[i] is not None else None,
                            temp_mean_c=float(temps[i]) if i < len(temps) and temps[i] is not None else None,
                            et0_mm=float(et0s[i]) if i < len(et0s) and et0s[i] is not None else None,
                        )
                    )
                return out
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        return []

    def enrich_batch(
        self,
        *,
        limit: int = 100,
        lookback_days: int = 365,
        inat_ids: list[int] | None = None,
    ) -> RainfallEnrichResult:
        """Enrich up to `limit` observations with preceding rainfall metrics."""
        self.db.init_db()
        max_archive_date = date.today() - timedelta(days=ARCHIVE_LAG_DAYS)

        with self.db.session() as conn:
            if inat_ids is not None:
                if not inat_ids:
                    return RainfallEnrichResult(0, 0, 0, 0, 0)
                placeholders = ",".join("?" for _ in inat_ids)
                rows = conn.execute(
                    f"""
                    SELECT o.inat_id, o.latitude, o.longitude, o.observed_on
                    FROM observations o
                    WHERE o.inat_id IN ({placeholders})
                      AND o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      AND o.observed_on IS NOT NULL
                    ORDER BY o.inat_id ASC
                    LIMIT ?
                    """,
                    (*inat_ids, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT o.inat_id, o.latitude, o.longitude, o.observed_on
                    FROM observations o
                    WHERE o.latitude IS NOT NULL
                      AND o.longitude IS NOT NULL
                      AND o.observed_on IS NOT NULL
                      AND NOT EXISTS (
                          SELECT 1 FROM observation_rainfall r WHERE r.inat_id = o.inat_id
                      )
                    ORDER BY o.inat_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        # Group by spatial weather grid cell to maximize cache reuse and minimize API calls
        grouped: dict[tuple[float, float], list[tuple[int, date]]] = defaultdict(list)
        processed = 0
        for row in rows:
            try:
                obs_date = date.fromisoformat(str(row["observed_on"])[:10])
            except ValueError:
                continue
            if obs_date < date(1941, 1, 1):
                continue
            processed += 1
            grid_lat = round(float(row["latitude"]), WEATHER_GRID_DECIMALS)
            grid_lon = round(float(row["longitude"]), WEATHER_GRID_DECIMALS)
            grouped[(grid_lat, grid_lon)].append((int(row["inat_id"]), obs_date))

        enriched = 0
        api_calls = 0
        cache_hits = 0
        errors = 0

        for (grid_lat, grid_lon), items in grouped.items():
            # Fetch per observation cluster; split spans > 10 years so requests stay light
            items.sort(key=lambda x: x[1])
            clusters: list[list[tuple[int, date]]] = []
            for item in items:
                if not clusters or (item[1] - clusters[-1][0][1]).days > 3650:
                    clusters.append([item])
                else:
                    clusters[-1].append(item)

            for cluster in clusters:
                min_date = cluster[0][1] - timedelta(days=lookback_days)
                max_date = min(cluster[-1][1] - timedelta(days=1), max_archive_date)
                if max_date < min_date:
                    continue

                # Load existing cached days for this grid cell + range
                with self.db.session() as conn:
                    cached_rows = conn.execute(
                        """
                        SELECT obs_date, precip_mm, rain_mm, snowfall_cm, temp_mean_c, et0_mm
                        FROM weather_daily_cache
                        WHERE lat_grid = ? AND lon_grid = ?
                          AND obs_date BETWEEN ? AND ?
                        """,
                        (grid_lat, grid_lon, min_date.isoformat(), max_date.isoformat()),
                    ).fetchall()

                daily_map: dict[date, DailyWeatherRow] = {
                    date.fromisoformat(r["obs_date"]): DailyWeatherRow(
                        obs_date=date.fromisoformat(r["obs_date"]),
                        precip_mm=r["precip_mm"],
                        rain_mm=r["rain_mm"],
                        snowfall_cm=r["snowfall_cm"],
                        temp_mean_c=r["temp_mean_c"],
                        et0_mm=r["et0_mm"],
                    )
                    for r in cached_rows
                }

                expected_days = (max_date - min_date).days + 1
                if len(daily_map) < expected_days:
                    try:
                        fetched = self.fetch_daily_range(grid_lat, grid_lon, min_date, max_date)
                        api_calls += 1
                    except RainfallRateLimitError:
                        logger.warning(
                            "Open-Meteo rate limit hit; stopping rainfall batch early after %d enriched.",
                            enriched,
                        )
                        return RainfallEnrichResult(
                            processed=processed,
                            enriched=enriched,
                            api_calls=api_calls,
                            cache_hits=cache_hits,
                            errors=errors + len(cluster),
                        )
                    except (requests.RequestException, ValueError, KeyError) as exc:
                        logger.warning(
                            "Open-Meteo lookup failed for grid (%s, %s): %s",
                            grid_lat,
                            grid_lon,
                            exc,
                        )
                        errors += len(cluster)
                        continue

                    with self.db.session() as conn:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO weather_daily_cache (
                                lat_grid, lon_grid, obs_date,
                                precip_mm, rain_mm, snowfall_cm, temp_mean_c, et0_mm
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                (
                                    grid_lat,
                                    grid_lon,
                                    d.obs_date.isoformat(),
                                    d.precip_mm,
                                    d.rain_mm,
                                    d.snowfall_cm,
                                    d.temp_mean_c,
                                    d.et0_mm,
                                )
                                for d in fetched
                            ],
                        )
                    for d in fetched:
                        daily_map[d.obs_date] = d
                else:
                    cache_hits += len(cluster)

                now = utc_now_iso()
                with self.db.session() as conn:
                    for inat_id, obs_date in cluster:
                        metrics = compute_preceding_rainfall_metrics(obs_date, daily_map)
                        conn.execute(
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
                                :days_covered_365d, 'open_meteo', 'open_meteo', :enriched_at
                            )
                            ON CONFLICT(inat_id) DO UPDATE SET
                                precip_7d_mm = excluded.precip_7d_mm,
                                precip_14d_mm = excluded.precip_14d_mm,
                                precip_30d_mm = excluded.precip_30d_mm,
                                precip_60d_mm = excluded.precip_60d_mm,
                                precip_90d_mm = excluded.precip_90d_mm,
                                precip_180d_mm = excluded.precip_180d_mm,
                                precip_365d_mm = excluded.precip_365d_mm,
                                water_balance_30d_mm = excluded.water_balance_30d_mm,
                                days_since_rain_1mm = excluded.days_since_rain_1mm,
                                days_since_rain_5mm = excluded.days_since_rain_5mm,
                                mean_temp_30d_c = excluded.mean_temp_30d_c,
                                precip_source = excluded.precip_source,
                                temp_source = excluded.temp_source,
                                enriched_at = excluded.enriched_at
                            """,
                            {
                                "inat_id": inat_id,
                                "grid_lat": grid_lat,
                                "grid_lon": grid_lon,
                                **metrics,
                                "enriched_at": now,
                            },
                        )
                        enriched += 1
                    clear_pending_bits(conn, [int(oid) for oid, _ in cluster], PENDING_RAIN)

        return RainfallEnrichResult(
            processed=processed,
            enriched=enriched,
            api_calls=api_calls,
            cache_hits=cache_hits,
            errors=errors,
        )
