"""Intraspecies phenology timing vs. altitude (Hopkins' Bioclimatic Law) analytics."""

from __future__ import annotations

import json
import logging
import math
import time
from array import array
from dataclasses import dataclass
from typing import Any

import numpy as np

from plant_ag_enet.db.schema import Database, utc_now_iso

logger = logging.getLogger(__name__)

TARGET_STAGES: tuple[str, ...] = ("FLOWERING", "FRUITING", "BUDDING")


@dataclass(slots=True)
class PhenologyAltitudeResult:
    species_stage_rows: int
    distinct_species: int
    observations_used: int
    median_raw_days_per_100m: float | None
    median_adj_days_per_100m: float | None
    elapsed_seconds: float


def _circular_unwrap_doy(doys: np.ndarray) -> tuple[np.ndarray, float]:
    """Unwrap Day-Of-Year values around their circular mean to prevent Dec/Jan wrap discontinuities."""
    angles = doys * (2.0 * math.pi / 365.25)
    mean_ang = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    if mean_ang < 0:
        mean_ang += 2.0 * math.pi
    circ_mean_doy = mean_ang * (365.25 / (2.0 * math.pi))
    # Signed circular offset in [-182.625, +182.625], shifted back around circ_mean_doy
    diff = ((doys - circ_mean_doy + 182.625) % 365.25) - 182.625
    unwrapped = circ_mean_doy + diff
    return (unwrapped, circ_mean_doy)


def _two_tailed_p_from_t(t_val: float, df: int) -> float:
    """Fast, dependency-free two-tailed p-value approximation for Student-t (exact normal for large df)."""
    if df <= 0 or not math.isfinite(t_val):
        return 1.0
    z = abs(t_val)
    # Cornish-Fisher / Wallace approximation for Student-t -> standard normal Z
    if df < 200:
        z = math.sqrt(df * math.log1p((z * z) / df)) * (1.0 - 1.0 / (4.0 * df))
    return float(max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0)))))


def _fit_species_stage(
    elevs: np.ndarray,
    doys: np.ndarray,
    lats: np.ndarray,
    *,
    min_obs: int = 20,
    min_elev_span_m: float = 150.0,
    min_elev_std_m: float = 40.0,
) -> dict[str, Any] | None:
    """Fit univariate (`DOY ~ elev/100`) and latitude-controlled (`DOY ~ elev/100 + lat`) OLS."""
    n = int(elevs.size)
    if n < min_obs:
        return None
    e_min = float(np.min(elevs))
    e_max = float(np.max(elevs))
    e_span = e_max - e_min
    if e_span < min_elev_span_m:
        return None
    e_std = float(np.std(elevs))
    if e_std < min_elev_std_m:
        return None

    y, circ_mean = _circular_unwrap_doy(doys.astype(np.float64))
    y_std = float(np.std(y))
    if y_std < 1e-6:
        return None

    x = elevs.astype(np.float64) / 100.0  # units: +100 m
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    if sxx <= 1e-9 or syy <= 1e-9:
        return None

    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    r_val = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    r2_uni = r_val * r_val
    df_uni = n - 2
    t_uni = r_val * math.sqrt(df_uni / max(1e-12, 1.0 - r2_uni)) if df_uni > 0 else 0.0
    p_uni = _two_tailed_p_from_t(t_uni, df_uni)

    # Multivariate OLS: y = b0 + b1 * (elev/100) + b2 * lat
    adj_slope_elev: float | None = None
    adj_slope_lat: float | None = None
    adj_intercept: float | None = None
    r2_multi: float | None = None
    adj_t_elev: float | None = None
    adj_p_elev: float | None = None

    lat_f = lats.astype(np.float64)
    if n >= 25 and float(np.std(lat_f)) >= 0.25:
        X = np.column_stack([np.ones(n, dtype=np.float64), x, lat_f])
        XtX = X.T @ X
        try:
            XtX_inv = np.linalg.inv(XtX)
            beta = XtX_inv @ (X.T @ y)
            resid = y - X @ beta
            sse = float(np.dot(resid, resid))
            df_m = n - 3
            if df_m > 0:
                mse = sse / df_m
                se_elev = math.sqrt(max(1e-15, mse * float(XtX_inv[1, 1])))
                t_e = float(beta[1]) / se_elev
                adj_intercept = round(float(beta[0]), 2)
                adj_slope_elev = round(float(beta[1]), 4)
                adj_slope_lat = round(float(beta[2]), 4)
                r2_multi = round(max(0.0, min(1.0, 1.0 - sse / syy)), 4)
                adj_t_elev = round(t_e, 3)
                adj_p_elev = round(_two_tailed_p_from_t(t_e, df_m), 6)
        except np.linalg.LinAlgError:
            pass

    # Binned elevation profile (5–7 quantile bands for clean UI plotting)
    n_bins = 6 if n >= 60 else (5 if n >= 35 else 4)
    q_edges = np.unique(np.quantile(elevs, np.linspace(0.0, 1.0, n_bins + 1)))
    bins: list[dict[str, Any]] = []
    if q_edges.size >= 3:
        for i in range(len(q_edges) - 1):
            lo, hi = float(q_edges[i]), float(q_edges[i + 1])
            mask = (elevs >= lo) & (elevs <= hi if i == len(q_edges) - 2 else elevs < hi)
            cnt = int(np.sum(mask))
            if cnt < 3:
                continue
            sub_y = y[mask]
            sub_e = elevs[mask]
            bins.append(
                {
                    "elev_min_m": round(lo, 1),
                    "elev_max_m": round(hi, 1),
                    "elev_mid_m": round(float(np.median(sub_e)), 1),
                    "doy_median": round(float(np.median(sub_y)), 1),
                    "doy_q25": round(float(np.quantile(sub_y, 0.25)), 1),
                    "doy_q75": round(float(np.quantile(sub_y, 0.75)), 1),
                    "n": cnt,
                }
            )

    return {
        "n_obs": n,
        "elev_min_m": round(e_min, 1),
        "elev_max_m": round(e_max, 1),
        "elev_span_m": round(e_span, 1),
        "elev_median_m": round(float(np.median(elevs)), 1),
        "doy_mean": round(circ_mean, 1),
        "doy_std": round(y_std, 1),
        "slope_days_per_100m": round(slope, 4),
        "intercept_doy": round(intercept, 2),
        "r_value": round(r_val, 4),
        "r2_univariate": round(r2_uni, 4),
        "p_value": round(p_uni, 6),
        "adj_slope_days_per_100m": adj_slope_elev,
        "adj_slope_days_per_deg_lat": adj_slope_lat,
        "adj_intercept_doy": adj_intercept,
        "r2_multivariate": r2_multi,
        "adj_t_stat_elev": adj_t_elev,
        "adj_p_value_elev": adj_p_elev,
        "elev_bins": bins,
    }


def compute_phenology_altitude_stats(
    db: Database,
    *,
    min_obs: int = 20,
    min_elev_span_m: float = 150.0,
) -> PhenologyAltitudeResult:
    """Stream exact-coordinate elevation × phenology rows and populate `species_phenology_altitude`."""
    t0 = time.monotonic()
    db.init_db()

    # Stream (species_symbol, stage) -> compact float arrays (elev_m, doy, lat)
    buckets: dict[tuple[str, str], tuple[array[float], array[float], array[float]]] = {}
    obs_used = 0
    with db.session() as conn:
        cur = conn.execute(
            """
            SELECT o.species_symbol, op.phenology_stage, ot.elev_m, o.observed_doy, o.latitude
            FROM observation_topography ot
            INNER JOIN observations o ON o.inat_id = ot.inat_id
            INNER JOIN observation_phenology op ON op.inat_id = ot.inat_id
            WHERE ot.elev_m IS NOT NULL
              AND o.obscured = 0
              AND o.species_symbol IS NOT NULL
              AND o.observed_doy IS NOT NULL
              AND o.latitude IS NOT NULL
              AND op.phenology_stage IN ('FLOWERING', 'FRUITING', 'BUDDING')
            """
        )
        for sym, stg, elev, doy, lat in cur:
            key = (str(sym), str(stg))
            entry = buckets.get(key)
            if entry is None:
                entry = (array("f"), array("f"), array("f"))
                buckets[key] = entry
            entry[0].append(float(elev))
            entry[1].append(float(doy))
            entry[2].append(float(lat))
            obs_used += 1

    logger.info(
        "Streamed %d exact-coord elevation×phenology records across %d (species, stage) buckets in %.1fs",
        obs_used,
        len(buckets),
        time.monotonic() - t0,
    )

    now = utc_now_iso()
    rows_out: list[tuple[Any, ...]] = []
    spp_seen: set[str] = set()
    raw_slopes_fl: list[float] = []
    adj_slopes_fl: list[float] = []

    for (sym, stg), (e_arr, d_arr, l_arr) in buckets.items():
        if len(e_arr) < min_obs:
            continue
        fit = _fit_species_stage(
            np.frombuffer(e_arr, dtype=np.float32),
            np.frombuffer(d_arr, dtype=np.float32),
            np.frombuffer(l_arr, dtype=np.float32),
            min_obs=min_obs,
            min_elev_span_m=min_elev_span_m,
        )
        if fit is None:
            continue
        spp_seen.add(sym)
        if stg == "FLOWERING":
            raw_slopes_fl.append(float(fit["slope_days_per_100m"]))
            if fit["adj_slope_days_per_100m"] is not None:
                adj_slopes_fl.append(float(fit["adj_slope_days_per_100m"]))
        rows_out.append(
            (
                sym,
                stg,
                fit["n_obs"],
                fit["elev_min_m"],
                fit["elev_max_m"],
                fit["elev_span_m"],
                fit["elev_median_m"],
                fit["doy_mean"],
                fit["doy_std"],
                fit["slope_days_per_100m"],
                fit["intercept_doy"],
                fit["r_value"],
                fit["r2_univariate"],
                fit["p_value"],
                fit["adj_slope_days_per_100m"],
                fit["adj_slope_days_per_deg_lat"],
                fit["adj_intercept_doy"],
                fit["r2_multivariate"],
                fit["adj_t_stat_elev"],
                fit["adj_p_value_elev"],
                json.dumps(fit["elev_bins"], separators=(",", ":")),
                now,
            )
        )

    with db.session() as conn:
        conn.execute("DELETE FROM species_phenology_altitude")
        conn.executemany(
            """
            INSERT INTO species_phenology_altitude (
                species_symbol, phenology_stage, n_obs,
                elev_min_m, elev_max_m, elev_span_m, elev_median_m,
                doy_mean, doy_std,
                slope_days_per_100m, intercept_doy, r_value, r2_univariate, p_value,
                adj_slope_days_per_100m, adj_slope_days_per_deg_lat, adj_intercept_doy,
                r2_multivariate, adj_t_stat_elev, adj_p_value_elev,
                elev_bins_json, computed_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            rows_out,
        )

    med_raw = round(float(np.median(raw_slopes_fl)), 3) if raw_slopes_fl else None
    med_adj = round(float(np.median(adj_slopes_fl)), 3) if adj_slopes_fl else None
    elapsed = round(time.monotonic() - t0, 1)
    logger.info(
        "Computed %d species×stage phenology-altitude profiles (%d species, flowering median raw=%s, lat-adj=%s days/+100m) in %.1fs",
        len(rows_out),
        len(spp_seen),
        med_raw,
        med_adj,
        elapsed,
    )
    return PhenologyAltitudeResult(
        species_stage_rows=len(rows_out),
        distinct_species=len(spp_seen),
        observations_used=obs_used,
        median_raw_days_per_100m=med_raw,
        median_adj_days_per_100m=med_adj,
        elapsed_seconds=elapsed,
    )
