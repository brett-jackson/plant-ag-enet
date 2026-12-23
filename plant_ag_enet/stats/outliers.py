"""Ecological outlier detection across substrate, gNATSGO soil, and weather axes.

Flags observations whose observed substrate, gNATSGO soil properties, or preceding
rainfall/temperature deviate sharply from their species' typical distribution using
robust MAD-based Z-scores and rare-substrate log-surprise scoring.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.taxonomy import SUBSTRATE_SPECS, SubstrateCode

VALID_REVIEW_VERDICTS: tuple[str, ...] = (
    "valid_ecology",
    "bad_substrate",
    "bad_location_or_date",
    "bad_species_id",
    "bad_weather_or_soil",
    "needs_review",
)

# Priority order when picking an observation's primary substrate assertion
_SUBSTRATE_SOURCE_PRIORITY: dict[str, int] = {
    "manual": 5,
    "field_measured": 4,
    "photo_vision": 3,
    "notes_nlp": 2,
    "gnatsgo_inferred": 1,
}

# (column, label, unit, min_robust_scale, use_log1p)
_SOIL_METRICS: tuple[tuple[str, str, str, float, bool], ...] = (
    ("ph_h2o", "Soil pH", "", 0.45, False),
    ("sand_pct", "Sand %", "%", 10.0, False),
    ("clay_pct", "Clay %", "%", 7.5, False),
    ("organic_matter_pct", "Organic matter", "%", 0.55, True),
    ("rock_frag_vol_pct", "Rock fragments", "%", 10.0, False),
    ("slope_pct", "Slope", "%", 6.0, False),
)

# Weather σ metrics (rainfall and 30d temperature) are intentionally disabled for
# outlier detection: transient storms, unmodeled topography/hydrology, and seasonal
# sampling of perennial/woody plants dominate short-window weather variance without
# indicating site unsuitability. Contextual species weather medians are still loaded
# from `species_rainfall_phenology_stats` for display on outlier cards.
_WEATHER_METRICS: tuple[tuple[str, str, str, float, bool], ...] = ()


@dataclass(slots=True)
class OutlierComputeSummary:
    species_evaluated: int
    total_outliers: int
    substrate_outliers: int
    soil_outliers: int
    weather_outliers: int
    multi_axis_outliers: int
    elapsed_seconds: float
    phenology_outliers: int = 0


def _robust_center_scale(
    values: list[float],
    *,
    min_scale: float,
    use_log1p: bool = False,
) -> tuple[float, float, float]:
    """Return `(raw_median, transformed_median, robust_scale)` using 1.4826 * MAD."""
    raw_med = float(statistics.median(values))
    if use_log1p:
        t_vals = [math.log1p(max(0.0, v)) for v in values]
        t_med = float(statistics.median(t_vals))
        mad = float(statistics.median([abs(v - t_med) for v in t_vals]))
        scale = max(1.4826 * mad, min_scale)
        return (raw_med, t_med, scale)
    mad = float(statistics.median([abs(v - raw_med) for v in values]))
    scale = max(1.4826 * mad, min_scale)
    return (raw_med, raw_med, scale)


def _robust_z(
    val: float,
    t_med: float,
    scale: float,
    *,
    use_log1p: bool = False,
) -> float:
    tv = math.log1p(max(0.0, val)) if use_log1p else val
    return (tv - t_med) / scale


def _cell_key(lat: Any, lon: Any, oid: int) -> tuple[Any, ...]:
    """~1 km spatial deduplication key so repeated USA-NPN site visits don't bias species baselines."""
    if lat is None or lon is None:
        return ("id", oid)
    return (round(float(lat), 2), round(float(lon), 2))


def _circ_stats(doys: np.ndarray) -> tuple[float, float]:
    """Return `(circular_mean_doy in [0, 365.25), mean_resultant_length R in [0, 1])`."""
    ang = doys * (2.0 * math.pi / 365.25)
    s = float(np.mean(np.sin(ang)))
    c = float(np.mean(np.cos(ang)))
    r_len = math.hypot(s, c)
    mean_ang = math.atan2(s, c) % (2.0 * math.pi)
    return (mean_ang * (365.25 / (2.0 * math.pi)), r_len)


def _signed_circ_diff(vals: np.ndarray, ref: float | np.ndarray) -> np.ndarray:
    """Signed circular difference wrapped cleanly into `[-182.625, +182.625]` days."""
    return ((vals - ref + 182.625) % 365.25) - 182.625


def _doy_to_month_day(doy: float) -> str:
    """Convert DOY (1..365) to concise month-day string like 'May 14'."""
    d_int = max(1, min(365, round(doy) or 1))
    mdays = (
        ("Jan", 31), ("Feb", 28), ("Mar", 31), ("Apr", 30),
        ("May", 31), ("Jun", 30), ("Jul", 31), ("Aug", 31),
        ("Sep", 30), ("Oct", 31), ("Nov", 30), ("Dec", 31),
    )
    rem = d_int
    for m_name, m_len in mdays:
        if rem <= m_len:
            return f"{m_name} {rem}"
        rem -= m_len
    return "Dec 31"


def _compute_phenology_axis(
    conn: Any,
    eligible_species: dict[str, tuple[str, int]],
    species_profiles: dict[str, dict[str, Any]],
    *,
    min_species_cells: int = 20,
    min_r_len: float = 0.55,
    phenology_z_threshold: float = 3.8,
    min_resid_days: float = 50.0,
    fruiting_z_threshold: float = 4.4,
    fruiting_min_resid_days: float = 60.0,
    stage_swap_window_days: float = 15.0,
    max_per_site_species: int = 2,
) -> tuple[dict[int, str], dict[int, float], dict[int, list[dict[str, Any]]]]:
    """Detect latitude-conditioned FLOWERING & FRUITING anomalies + co-occurring weather signals.

    Precision hardening (calibrated by Helium visual + metadata audits):
      1. Prioritizes FLOWERING over FRUITING (77% vs 20% genuine off-season rate) via a
         stricter threshold & 0.78× ranking weight on FRUITING, and suppresses FRUITING when
         `NO_LIVE_LEAVES` or freezing temperatures co-occur (dead winter stalks / seedheads).
      2. Respects USA-NPN strict phenophase categories: excludes ambiguous legacy USA-NPN
         `FLOWERING+BUDDING` ("Flowers or flower buds") unless `phenology_category='open_flowers'`,
         and requires `phenology_category='ripe_fruits'` for USA-NPN `FRUITING`.
      3. Flags `YYYY-01-01` placeholder dates (`jan1_default_date`) and cross-checks stage swaps
         (`likely_stage_swap` when a flagged FLOWERING date lands within ±15d of the species'
         expected FRUITING peak at that latitude, or vice versa).
      4. Caps output to at most `max_per_site_species` (default 2) hits per `(species, stage, site)`
         so single winter monitoring stations cannot flood the outlier queue.
    """
    prev_rf = conn.row_factory
    conn.row_factory = None
    try:
        no_live_leaves_ids: set[int] = {
            int(r[0])
            for r in conn.execute(
                "SELECT inat_id FROM observation_phenology WHERE phenology_stage = 'NO_LIVE_LEAVES'"
            )
        }
        npn_budding_ids: set[int] = {
            int(r[0])
            for r in conn.execute(
                """
                SELECT op.inat_id
                FROM observation_phenology op
                INNER JOIN observations o ON o.inat_id = op.inat_id
                WHERE op.phenology_stage = 'BUDDING' AND o.data_source = 'usa_npn'
                """
            )
        }
        # Stream phenology rows directly into per-(species, stage) buckets (no multi-million .fetchall())
        by_sp_stage: dict[tuple[str, str], list[tuple[Any, ...]]] = defaultdict(list)
        pheno_cur = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.observed_on,
                   o.observed_doy, o.latitude, o.longitude, p.phenology_stage,
                   COALESCE(p.phenology_category, ''), COALESCE(o.data_source, ''),
                   COALESCE(o.place_guess, '')
            FROM observation_phenology p
            INNER JOIN observations o ON o.inat_id = p.inat_id
            WHERE p.phenology_stage IN ('FLOWERING', 'FRUITING')
              AND o.species_symbol IS NOT NULL
              AND o.observed_doy IS NOT NULL
              AND o.latitude IS NOT NULL AND o.longitude IS NOT NULL
            """
        )
        for r in pheno_cur:
            sym = r[1]
            if sym not in eligible_species:
                continue
            oid = int(r[0])
            stage = str(r[6])
            cat = str(r[7])
            src = str(r[8])
            # Strict USA-NPN phenophase gating: ignore dormant flower buds & unripe/persistent winter fruits
            if src == "usa_npn":
                if stage == "FLOWERING" and cat != "open_flowers" and oid in npn_budding_ids:
                    continue
                if stage == "FRUITING" and cat != "ripe_fruits":
                    continue
            # Keep only the 6 fields needed downstream (drops stage, cat, src)
            by_sp_stage[(sym, stage)].append((oid, r[2], int(r[3]), float(r[4]), float(r[5]), r[9]))
        npn_budding_ids.clear()
    finally:
        conn.row_factory = prev_rf

    # Pass 1: Fit latitude-conditioned circular baselines for every eligible (species, stage)
    # so Pass 2 can cross-check FLOWERING <-> FRUITING annotator stage swaps!
    stage_models: dict[tuple[str, str], tuple[float, float, float, float, float]] = {}
    for (sym, stage), items in by_sp_stage.items():
        cell_buckets: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
        for r in items:
            ck = (round(r[3] * 20), round(r[4] * 20))
            cell_buckets[ck].append((float(r[2]), r[3]))
        if len(cell_buckets) < min_species_cells:
            continue

        base_doys = np.array(
            [_circ_stats(np.array([x[0] for x in v], dtype=np.float64))[0] for v in cell_buckets.values()],
            dtype=np.float64,
        )
        base_lats = np.array(
            [float(np.median([x[1] for x in v])) for v in cell_buckets.values()],
            dtype=np.float64,
        )
        mean_doy, r_len = _circ_stats(base_doys)
        if r_len < min_r_len:
            continue

        base_deltas = _signed_circ_diff(base_doys, mean_doy)
        lat_med = float(np.median(base_lats))
        lat_span = float(np.percentile(base_lats, 90) - np.percentile(base_lats, 10))

        slope = 0.0
        intercept = float(np.median(base_deltas))
        if lat_span >= 2.0:
            dx = base_lats - lat_med
            denom = float(np.dot(dx, dx))
            if denom > 1e-6:
                raw_slope = float(np.dot(dx, base_deltas - np.mean(base_deltas)) / denom)
                slope = max(-7.0, min(7.0, raw_slope))
                intercept = float(np.median(base_deltas - slope * dx))

        base_exp = intercept + slope * (base_lats - lat_med)
        base_resids = _signed_circ_diff(base_deltas, base_exp)
        mad_r = float(np.median(np.abs(base_resids - float(np.median(base_resids)))))
        resid_scale = max(1.4826 * mad_r, 18.0)

        stage_models[(sym, stage)] = (mean_doy, intercept, slope, lat_med, resid_scale)

        stage_lbl = "flowering" if stage == "FLOWERING" else "fruiting"
        peak_str = _doy_to_month_day((mean_doy + intercept) % 365.25)
        slope_str = f", {slope:+.1f}d/°N" if abs(slope) >= 0.5 else ""
        prev_prof = species_profiles[sym].get("typical_phenology")
        entry_prof = f"{stage_lbl} ~{peak_str} (lat {lat_med:.0f}°N{slope_str})"
        species_profiles[sym]["typical_phenology"] = f"{prev_prof}; {entry_prof}" if prev_prof else entry_prof

    # Pass 2: Score anomalies with stage prioritization, NO_LIVE_LEAVES suppression,
    # stage-swap cross-checking, Jan 1 artifact flagging, and per-(site, species) capping.
    raw_hits: list[dict[str, Any]] = []
    for (sym, stage), model in stage_models.items():
        items = by_sp_stage[(sym, stage)]
        mean_doy, intercept, slope, lat_med, resid_scale = model
        stage_lbl = "flowering" if stage == "FLOWERING" else "fruiting"
        other_stage = "FRUITING" if stage == "FLOWERING" else "FLOWERING"
        other_lbl = "fruiting" if other_stage == "FRUITING" else "flowering"
        other_model = stage_models.get((sym, other_stage))

        z_thr = phenology_z_threshold if stage == "FLOWERING" else max(phenology_z_threshold, fruiting_z_threshold)
        d_thr = min_resid_days if stage == "FLOWERING" else max(min_resid_days, fruiting_min_resid_days)
        stage_wt = 1.0 if stage == "FLOWERING" else 0.78

        all_doys = np.array([float(r[2]) for r in items], dtype=np.float64)
        all_lats = np.array([r[3] for r in items], dtype=np.float64)
        all_deltas = _signed_circ_diff(all_doys, mean_doy)
        all_exp = intercept + slope * (all_lats - lat_med)
        all_resids = _signed_circ_diff(all_deltas, all_exp)
        all_z = np.abs(all_resids) / resid_scale

        hit_idxs = np.flatnonzero((all_z >= z_thr) & (np.abs(all_resids) >= d_thr))
        for idx in hit_idxs:
            r = items[int(idx)]
            oid = r[0]
            # Suppress dead winter stalks / standing seedheads when NO_LIVE_LEAVES co-occurs with FRUITING
            if stage == "FRUITING" and oid in no_live_leaves_ids:
                continue

            res_d = float(all_resids[idx])
            z_d = float(all_z[idx])
            lat_f = r[3]
            lon_f = r[4]
            obs_on = str(r[1] or "")
            place_g = str(r[5] or "")
            exp_doy = (mean_doy + float(all_exp[idx])) % 365.25
            obs_doy = r[2]
            direction = "late" if res_d > 0 else "early"

            base_score = min(12.0, z_d) * stage_wt
            extra_reasons: list[dict[str, Any]] = []

            # Cross-check against the opposite stage's expected peak at this latitude (annotator swap detector)
            is_swap = False
            if other_model is not None:
                o_mean, o_int, o_slp, o_lmed, _o_sc = other_model
                o_exp_doy = (o_mean + o_int + o_slp * (lat_f - o_lmed)) % 365.25
                diff_other = abs(float(_signed_circ_diff(np.array([float(obs_doy)]), o_exp_doy)[0]))
                if diff_other <= stage_swap_window_days:
                    is_swap = True
                    extra_reasons.append(
                        {
                            "axis": "phenology",
                            "metric": "likely_stage_swap",
                            "obs": f"{stage_lbl} on {_doy_to_month_day(obs_doy)}",
                            "expected": f"typical {other_lbl} ~{_doy_to_month_day(o_exp_doy)}",
                            "score": 1.0,
                            "detail": (
                                f"Likely stage swap: date lands within {diff_other:.0f}d of typical "
                                f"{other_lbl} peak (~{_doy_to_month_day(o_exp_doy)} at {lat_f:.1f}°N)"
                            ),
                        }
                    )

            # Flag YYYY-01-01 placeholder/default dates (unless Jan 1 is near the species' expected season)
            is_jan1 = False
            if obs_on.endswith("-01-01") and abs(float(_signed_circ_diff(np.array([1.0]), exp_doy)[0])) > 25.0:
                is_jan1 = True
                extra_reasons.append(
                    {
                        "axis": "phenology",
                        "metric": "jan1_default_date",
                        "obs": obs_on,
                        "expected": f"~{_doy_to_month_day(exp_doy)}",
                        "score": 1.0,
                        "detail": f"Possible Jan 1 default/placeholder date ({obs_on})",
                    }
                )

            # Mildly demote probable data-quality artifacts below genuine anomalies while keeping them visible
            if is_swap or is_jan1:
                base_score = max(phenology_z_threshold, base_score * 0.72)

            score = round(base_score, 2)
            site_key = (
                place_g
                if place_g.startswith("USA-NPN Site #")
                else f"{round(lat_f * 100)},{round(lon_f * 100)}"
            )
            primary_reason = {
                "axis": "phenology",
                "metric": f"{stage_lbl}_doy",
                "obs": _doy_to_month_day(obs_doy),
                "expected": _doy_to_month_day(exp_doy),
                "score": score,
                "detail": (
                    f"{stage.title()} on {_doy_to_month_day(obs_doy)} (DOY {obs_doy}) vs "
                    f"expected ~{_doy_to_month_day(exp_doy)} at {lat_f:.1f}°N "
                    f"({abs(res_d):.0f}d {direction}, {z_d:.1f}σ)"
                ),
            }
            raw_hits.append(
                {
                    "oid": oid,
                    "sym": sym,
                    "stage": stage,
                    "lat": lat_f,
                    "lon": lon_f,
                    "obs_on": obs_on,
                    "score": score,
                    "site_key": site_key,
                    "reasons": [primary_reason, *extra_reasons],
                }
            )

    by_sp_stage.clear()
    no_live_leaves_ids.clear()
    if not raw_hits:
        return ({}, {}, defaultdict(list))

    # Fetch weather ONLY for candidate hits so we can suppress freezing winter FRUITING
    # and attach co-occurring warm-spell / wet-pulse / drought context.
    conn.row_factory = None
    try:
        cand_ids = sorted({int(h["oid"]) for h in raw_hits})
        anom_wx: dict[int, tuple[float | None, float | None, float | None]] = {}
        for i in range(0, len(cand_ids), 500):
            ch = cand_ids[i : i + 500]
            qm = ",".join("?" for _ in ch)
            for oid, t30, p30, p90 in conn.execute(
                f"SELECT inat_id, mean_temp_30d_c, precip_30d_mm, precip_90d_mm "
                f"FROM observation_rainfall WHERE inat_id IN ({qm})",
                ch,
            ).fetchall():
                anom_wx[int(oid)] = (t30, p30, p90)

        sp_stage_temp: dict[tuple[str, str], float] = {
            (sym, st): float(t)
            for sym, st, t in conn.execute(
                "SELECT species_symbol, phenology_stage, mean_temp_30d_mean_c "
                "FROM species_rainfall_phenology_stats "
                "WHERE phenology_stage IN ('FLOWERING', 'FRUITING') AND mean_temp_30d_mean_c IS NOT NULL"
            ).fetchall()
        }

        n_rain_tot = int(conn.execute("SELECT COUNT(*) FROM observation_rainfall").fetchone()[0])
        stride_clause = "AND (r.inat_id % 15) = 0" if n_rain_tot > 250_000 else ""
        local_wx: dict[tuple[int, int, int], list[tuple[float | None, float | None, float | None]]] = defaultdict(list)
        for lat, lon, obs_on, t30, p30, p90 in conn.execute(
            f"""
            SELECT o.latitude, o.longitude, o.observed_on,
                   r.mean_temp_30d_c, r.precip_30d_mm, r.precip_90d_mm
            FROM observation_rainfall r
            INNER JOIN observations o ON o.inat_id = r.inat_id
            WHERE o.latitude IS NOT NULL AND o.longitude IS NOT NULL AND o.observed_on IS NOT NULL
              AND COALESCE(r.precip_source, '') != 'no_coverage'
              {stride_clause}
            """
        ):
            if len(obs_on) >= 7:
                try:
                    mo = int(obs_on[5:7])
                    key = (round(float(lat) / 2.0) * 2, round(float(lon) / 4.0) * 4, mo)
                    local_wx[key].append((t30, p30, p90))
                except ValueError:
                    pass
    finally:
        conn.row_factory = prev_rf

    min_cell_n = 12 if n_rain_tot > 5000 else 5
    local_wx_stats: dict[tuple[int, int, int], dict[str, tuple[float, float]]] = {}
    for key, vals in local_wx.items():
        if len(vals) < min_cell_n:
            continue
        st_d: dict[str, tuple[float, float]] = {}
        t_arr = np.array([v[0] for v in vals if v[0] is not None], dtype=np.float64)
        p30_arr = np.array([v[1] for v in vals if v[1] is not None], dtype=np.float64)
        p90_arr = np.array([v[2] for v in vals if v[2] is not None], dtype=np.float64)
        if t_arr.size >= min_cell_n:
            m = float(np.median(t_arr))
            st_d["t30"] = (m, max(1.4826 * float(np.median(np.abs(t_arr - m))), 2.0))
        if p30_arr.size >= min_cell_n:
            m = float(np.median(p30_arr))
            st_d["p30"] = (m, max(1.4826 * float(np.median(np.abs(p30_arr - m))), 15.0))
        if p90_arr.size >= min_cell_n:
            m = float(np.median(p90_arr))
            st_d["p90"] = (m, max(1.4826 * float(np.median(np.abs(p90_arr - m))), 30.0))
        if st_d:
            local_wx_stats[key] = st_d

    # Suppress freezing-temperature FRUITING hits (persistent dry winter seedheads / pods),
    # then cap to at most `max_per_site_species` highest-scoring hits per (species, stage, site_key).
    filtered_hits: list[dict[str, Any]] = []
    for h in raw_hits:
        oid = int(h["oid"])
        sym = str(h["sym"])
        stage = str(h["stage"])
        wx = anom_wx.get(oid)
        if stage == "FRUITING" and wx is not None and wx[0] is not None:
            t30_f = float(wx[0])
            sp_t = sp_stage_temp.get((sym, stage))
            if t30_f <= 0.0 or (t30_f <= 2.0 and sp_t is not None and sp_t >= 10.0):
                continue
        filtered_hits.append(h)

    filtered_hits.sort(key=lambda x: (-float(x["score"]), int(x["oid"])))
    site_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    pheno_species: dict[int, str] = {}
    pheno_scores: dict[int, float] = {}
    pheno_reasons: dict[int, list[dict[str, Any]]] = defaultdict(list)
    hit_meta: dict[int, tuple[str, str, float, float, str]] = {}

    for h in filtered_hits:
        cap_key = (str(h["sym"]), str(h["stage"]), str(h["site_key"]))
        if max_per_site_species > 0 and site_counts[cap_key] >= max_per_site_species:
            continue
        site_counts[cap_key] += 1
        oid = int(h["oid"])
        sym = str(h["sym"])
        score = float(h["score"])
        pheno_species[oid] = sym
        if score > pheno_scores.get(oid, 0.0):
            pheno_scores[oid] = score
            hit_meta[oid] = (sym, str(h["stage"]), float(h["lat"]), float(h["lon"]), str(h["obs_on"]))
        pheno_reasons[oid].extend(h["reasons"])

    for oid, (sym, stage, lat, lon, obs_on) in hit_meta.items():
        wx = anom_wx.get(oid)
        if not wx:
            continue
        t30, p30, p90 = wx
        mo = int(obs_on[5:7]) if len(obs_on) >= 7 else 0
        lkey = (round(lat / 2.0) * 2, round(lon / 4.0) * 4, mo)
        lstats = local_wx_stats.get(lkey, {})
        co_parts: list[str] = []
        max_co_z = 0.0

        if t30 is not None and "t30" in lstats:
            lt_m, lt_s = lstats["t30"]
            zt = (float(t30) - lt_m) / lt_s
            if zt >= 2.0:
                co_parts.append(f"warm spell +{zt:.1f}σ ({t30:.1f}°C vs local {lt_m:.1f}°C)")
                max_co_z = max(max_co_z, zt)
            elif zt <= -2.0:
                co_parts.append(f"cold snap {zt:.1f}σ ({t30:.1f}°C vs local {lt_m:.1f}°C)")
                max_co_z = max(max_co_z, abs(zt))
        if p30 is not None and "p30" in lstats:
            lp_m, lp_s = lstats["p30"]
            zp = (float(p30) - lp_m) / lp_s
            if zp >= 2.5:
                co_parts.append(f"wet 30d pulse +{zp:.1f}σ ({p30:.0f}mm vs local {lp_m:.0f}mm)")
                max_co_z = max(max_co_z, zp)
        if p90 is not None and "p90" in lstats:
            lp9_m, lp9_s = lstats["p90"]
            zp9 = (float(p90) - lp9_m) / lp9_s
            if zp9 >= 2.5:
                co_parts.append(f"wet 90d +{zp9:.1f}σ ({p90:.0f}mm vs local {lp9_m:.0f}mm)")
                max_co_z = max(max_co_z, zp9)
            elif zp9 <= -2.2 and lp9_m >= 60.0:
                co_parts.append(f"90d drought {zp9:.1f}σ ({p90:.0f}mm vs local {lp9_m:.0f}mm)")
                max_co_z = max(max_co_z, abs(zp9))

        sp_t = sp_stage_temp.get((sym, stage))
        if t30 is not None and float(t30) <= 2.0 and sp_t is not None and sp_t >= 12.0:
            co_parts.append(f"freezing-context ({t30:.1f}°C vs sp. {stage.lower()} avg {sp_t:.1f}°C)")

        if co_parts:
            pheno_reasons[oid].append(
                {
                    "axis": "weather",
                    "metric": "phenology_co_weather",
                    "obs": "; ".join(co_parts),
                    "expected": "local month climatology",
                    "score": round(max_co_z, 2),
                    "detail": f"Co-occurring weather: {'; '.join(co_parts)}",
                }
            )

    return (pheno_species, pheno_scores, pheno_reasons)


def compute_outliers(
    db: Database,
    *,
    min_species_obs: int = 8,
    substrate_score_threshold: float = 3.2,
    soil_z_threshold: float = 3.8,
    weather_z_threshold: float = 3.8,
    phenology_z_threshold: float = 3.8,
) -> OutlierComputeSummary:
    """Recompute the `observation_outliers` table across substrate, soil, and weather axes.

    Species baselines (median, MAD, and dominant substrate shares) are spatially
    deduplicated to ~1 km cells so repeated monitoring visits at one site (e.g. USA-NPN)
    do not collapse MAD to zero. Existing reviews in `outlier_reviews` are preserved.
    """
    t0 = time.monotonic()
    db.init_db()
    now = utc_now_iso()

    with db.read_session() as conn:
        # 1. Identify eligible species (>= min_species_obs distinct ~1 km locations)
        eligible_rows = conn.execute(
            """
            SELECT o.species_symbol,
                   COALESCE(sp.scientific_name, MAX(o.scientific_name)) AS scientific_name,
                   COUNT(*) AS n_obs,
                   COUNT(DISTINCT CASE
                       WHEN o.latitude IS NOT NULL AND o.longitude IS NOT NULL
                       THEN printf('%.2f,%.2f', o.latitude, o.longitude)
                       ELSE CAST(o.inat_id AS TEXT)
                   END) AS n_locs
            FROM observations o
            LEFT JOIN species sp ON sp.usda_symbol = o.species_symbol
            WHERE o.species_symbol IS NOT NULL AND o.species_symbol != ''
              AND COALESCE(sp.taxon_rank, 'species') != 'genus'
            GROUP BY o.species_symbol
            HAVING n_locs >= ?
            """,
            (min_species_obs,),
        ).fetchall()

        eligible_species: dict[str, tuple[str, int]] = {
            r["species_symbol"]: (r["scientific_name"], int(r["n_obs"]))
            for r in eligible_rows
        }
        if not eligible_species:
            with db.session() as wconn:
                wconn.execute("DELETE FROM observation_outliers")
            return OutlierComputeSummary(0, 0, 0, 0, 0, 0, round(time.monotonic() - t0, 2))

        obs_species: dict[int, str] = {}
        sub_scores: dict[int, float] = {}
        soil_scores: dict[int, float] = {}
        weather_scores: dict[int, float] = {}
        pheno_scores: dict[int, float] = {}
        reasons_by_obs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        species_profiles: dict[str, dict[str, Any]] = {
            sym: {"n_obs": n_obs} for sym, (_, n_obs) in eligible_species.items()
        }

        # ------------------------------------------------------------------
        # 2. Axis 1: SUBSTRATE outliers (streaming tuple cursor, low-RAM)
        # ------------------------------------------------------------------
        conn.row_factory = None
        sub_cur = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.latitude, o.longitude,
                   s.source, s.substrate_code, s.substrate_group, s.confidence
            FROM observation_substrates s
            INNER JOIN observations o ON o.inat_id = s.inat_id
            WHERE o.species_symbol IS NOT NULL
              AND s.substrate_code != 'UNKN'
            """
        )

        best_sub_by_obs: dict[int, tuple[str, str, str, str, float, tuple[Any, ...]]] = {}
        # Only track non-primary source conflicts when an obs has >1 source (saves millions of empty dicts)
        other_subs_by_obs: dict[int, dict[str, tuple[str, str, float]]] = {}
        for oid_r, sym, lat_r, lon_r, src, code, grp, conf_r in sub_cur:
            if sym not in eligible_species:
                continue
            oid = int(oid_r)
            conf = float(conf_r or 0.5)
            ck = _cell_key(lat_r, lon_r, oid)
            prev = best_sub_by_obs.get(oid)
            if prev is None:
                best_sub_by_obs[oid] = (sym, src, code, grp, conf, ck)
            else:
                od = other_subs_by_obs.get(oid)
                if od is None:
                    od = {prev[1]: (prev[2], prev[3], prev[4])}
                    other_subs_by_obs[oid] = od
                od[src] = (code, grp, conf)
                if _SUBSTRATE_SOURCE_PRIORITY.get(src, 0) > _SUBSTRATE_SOURCE_PRIORITY.get(prev[1], 0):
                    best_sub_by_obs[oid] = (sym, src, code, grp, conf, ck)

        # Spatially deduplicated substrate counts per species (1 vote per ~1km cell)
        sp_cell_sub: dict[str, dict[tuple[Any, ...], tuple[str, str]]] = defaultdict(dict)
        sp_sub_obs: dict[str, list[tuple[int, str, str, str, float]]] = defaultdict(list)
        for oid, (sym, src, code, grp, conf, ck) in best_sub_by_obs.items():
            sp_sub_obs[sym].append((oid, src, code, grp, conf))
            if ck not in sp_cell_sub[sym]:
                sp_cell_sub[sym][ck] = (code, grp)
        best_sub_by_obs.clear()

        for sym, items in sp_sub_obs.items():
            cell_votes = sp_cell_sub[sym]
            n_sub = len(cell_votes)
            if n_sub < min_species_obs:
                continue
            code_counter = Counter(c for c, _ in cell_votes.values())
            grp_counter = Counter(g for _, g in cell_votes.values())
            dom_code, dom_code_cnt = code_counter.most_common(1)[0]
            dom_grp, dom_grp_cnt = grp_counter.most_common(1)[0]
            dom_grp_share = dom_grp_cnt / n_sub

            n_codes = len(code_counter)
            if n_codes <= 1:
                specialist = 1.0
            else:
                ent = -sum((c / n_sub) * math.log2(c / n_sub) for c in code_counter.values())
                specialist = max(0.0, 1.0 - ent / math.log2(len(SUBSTRATE_SPECS) - 1))

            species_profiles[sym]["dominant_substrate"] = f"{dom_code} ({dom_grp}, {dom_grp_share:.0%}, {n_sub} sites)"

            for oid, src, code, grp, conf in items:
                p_grp = grp_counter[grp] / n_sub
                p_code = code_counter[code] / n_sub
                score = 0.0
                obs_reasons: list[dict[str, Any]] = []

                if dom_grp_share >= 0.70 and grp != dom_grp and p_grp <= 0.12:
                    surprise = -math.log2(max(p_grp, 0.005))
                    conf_wt = 0.65 + 0.55 * max(0.2, min(1.0, conf))
                    raw_s = min(9.5, surprise * (0.55 + 0.55 * specialist) * conf_wt)
                    score = max(score, raw_s)
                    obs_reasons.append(
                        {
                            "axis": "substrate",
                            "metric": "substrate_group",
                            "obs": f"{code} ({grp})",
                            "expected": f"{dom_code} ({dom_grp}, {dom_grp_share:.0%})",
                            "score": round(raw_s, 2),
                            "detail": (
                                f"Substrate {code} ({grp}, {src} conf={conf:.2f}) is only "
                                f"{p_grp:.1%} of sites (typical: {dom_code}/{dom_grp} {dom_grp_share:.0%})"
                            ),
                        }
                    )
                elif dom_code_cnt / n_sub >= 0.78 and code != dom_code and p_code <= 0.05:
                    surprise = -math.log2(max(p_code, 0.005))
                    raw_s = min(8.0, surprise * 0.62 * (0.65 + 0.45 * conf))
                    if raw_s >= substrate_score_threshold:
                        score = max(score, raw_s)
                        obs_reasons.append(
                            {
                                "axis": "substrate",
                                "metric": "substrate_code",
                                "obs": code,
                                "expected": f"{dom_code} ({dom_code_cnt / n_sub:.0%})",
                                "score": round(raw_s, 2),
                                "detail": (
                                    f"Substrate {code} ({src} conf={conf:.2f}) is only "
                                    f"{p_code:.1%} of sites (typical: {dom_code} {dom_code_cnt / n_sub:.0%})"
                                ),
                            }
                        )

                srcs = other_subs_by_obs.get(oid)
                if srcs and "photo_vision" in srcs and score >= substrate_score_threshold:
                    pv_code, pv_grp, pv_conf = srcs["photo_vision"]
                    for other_src in ("field_measured", "notes_nlp", "gnatsgo_inferred"):
                        if other_src in srcs and srcs[other_src][1] == dom_grp and pv_grp != dom_grp:
                            o_code, o_grp, _ = srcs[other_src]
                            obs_reasons.append(
                                {
                                    "axis": "substrate",
                                    "metric": "source_conflict",
                                    "obs": f"photo={pv_code} ({pv_conf:.2f})",
                                    "expected": f"{other_src}={o_code} ({o_grp})",
                                    "score": round(score, 2),
                                    "detail": (
                                        f"Photo classifier ({pv_code}, p={pv_conf:.2f}) conflicts with "
                                        f"{other_src} ({o_code}/{o_grp})"
                                    ),
                                }
                            )
                            score = min(10.0, score + 0.6)
                            break

                if score >= substrate_score_threshold:
                    obs_species[oid] = sym
                    sub_scores[oid] = round(score, 2)
                    reasons_by_obs[oid].extend(obs_reasons)

        sp_cell_sub.clear()
        sp_sub_obs.clear()
        other_subs_by_obs.clear()

        # ------------------------------------------------------------------
        # 3. Axis 2: SOIL / gNATSGO outliers (compact mapunit lookup + streaming tuples)
        #    Avoids loading 6.4M sqlite3.Row × 10-column objects (~5 GB -> ~250 MB RAM!).
        # ------------------------------------------------------------------
        mu_vals_list: list[tuple[float | None, ...]] = []
        mu_to_idx: dict[str, int] = {}
        for mk, ph, sand, clay, om, rock, slp in conn.execute(
            """
            SELECT mukey, ph_h2o, sand_pct, clay_pct, organic_matter_pct,
                   rock_frag_vol_pct, slope_pct
            FROM gnatsgo_mapunits
            """
        ):
            mu_to_idx[str(mk)] = len(mu_vals_list)
            mu_vals_list.append((ph, sand, clay, om, rock, slp))

        # Per species: store compact (oid, mu_idx, cell_key) tuples (~10x smaller than sqlite3.Row)
        soil_by_sp: dict[str, list[tuple[int, int, tuple[Any, ...]]]] = defaultdict(list)
        soil_cur = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.latitude, o.longitude, og.mukey
            FROM observation_gnatsgo og
            INNER JOIN observations o ON o.inat_id = og.inat_id
            WHERE og.status = 'ok' AND og.is_obscured_coord = 0
              AND o.species_symbol IS NOT NULL AND og.mukey IS NOT NULL
            """
        )
        for oid_r, sym, lat_r, lon_r, mk in soil_cur:
            if sym not in eligible_species:
                continue
            midx = mu_to_idx.get(str(mk))
            if midx is None:
                continue
            oid = int(oid_r)
            soil_by_sp[sym].append((oid, midx, _cell_key(lat_r, lon_r, oid)))
        mu_to_idx.clear()

        for sym, rows in soil_by_sp.items():
            # Deduplicate baseline rows by ~1 km cell
            dedup_cells: dict[tuple[Any, ...], int] = {}
            for _oid, midx, ck in rows:
                if ck not in dedup_cells:
                    dedup_cells[ck] = midx
            base_midxs = list(dedup_cells.values())
            if len(base_midxs) < min_species_obs:
                continue
            metric_stats: dict[int, tuple[str, float, float, float, str, str, bool]] = {}
            prof_parts: list[str] = []
            for m_i, (col, label, unit, min_sc, use_log) in enumerate(_SOIL_METRICS):
                vals = [float(mu_vals_list[mi][m_i]) for mi in base_midxs if mu_vals_list[mi][m_i] is not None]
                if len(vals) < min_species_obs:
                    continue
                raw_med, t_med, sc = _robust_center_scale(vals, min_scale=min_sc, use_log1p=use_log)
                metric_stats[m_i] = (col, raw_med, t_med, sc, label, unit, use_log)
                if col in ("ph_h2o", "sand_pct", "organic_matter_pct"):
                    prof_parts.append(f"{label} {raw_med:.1f}{unit}")
            if prof_parts:
                species_profiles[sym]["typical_soil"] = ", ".join(prof_parts)

            for oid, midx, _ck in rows:
                m_tup = mu_vals_list[midx]
                best_z = 0.0
                obs_reasons = []
                for m_i, (col, raw_med, t_med, sc, label, unit, use_log) in metric_stats.items():
                    v = m_tup[m_i]
                    if v is None:
                        continue
                    vf = float(v)
                    z = _robust_z(vf, t_med, sc, use_log1p=use_log)
                    az = abs(z)
                    if az >= soil_z_threshold:
                        best_z = max(best_z, az)
                        sign = "+" if z >= 0 else ""
                        obs_reasons.append(
                            {
                                "axis": "soil",
                                "metric": col,
                                "obs": round(vf, 2),
                                "expected": round(raw_med, 2),
                                "score": round(az, 2),
                                "detail": (
                                    f"{label} {vf:.1f}{unit} vs sp. median {raw_med:.1f}{unit} ({sign}{z:.1f}σ)"
                                ),
                            }
                        )
                if best_z >= soil_z_threshold:
                    obs_species[oid] = sym
                    soil_scores[oid] = round(min(12.0, best_z), 2)
                    obs_reasons.sort(key=lambda x: -x["score"])
                    reasons_by_obs[oid].extend(obs_reasons[:2])

        soil_by_sp.clear()
        mu_vals_list.clear()

        # ------------------------------------------------------------------
        # 4. Contextual weather profiles (weather outlier axis disabled)
        # ------------------------------------------------------------------
        for sym, p365, t30 in conn.execute(
            """
            SELECT species_symbol, precip_365d_median_mm, mean_temp_30d_mean_c
            FROM species_rainfall_phenology_stats
            WHERE phenology_stage = 'ALL'
            """
        ):
            if sym not in eligible_species:
                continue
            prof_parts = []
            if p365 is not None:
                prof_parts.append(f"365d precip {float(p365):.0f}mm")
            if t30 is not None:
                prof_parts.append(f"30d temp {float(t30):.1f}°C")
            if prof_parts:
                species_profiles[sym]["typical_weather"] = ", ".join(prof_parts)

        # ------------------------------------------------------------------
        # 4b. Axis 3: TEMPORAL PHENOLOGY outliers (FLOWERING & FRUITING only)
        #     Latitude-conditioned circular DOY + co-occurring precip/temp check.
        # ------------------------------------------------------------------
        ph_sp, ph_sc, ph_rs = _compute_phenology_axis(
            conn,
            eligible_species,
            species_profiles,
            min_species_cells=max(min_species_obs, 8),
            phenology_z_threshold=phenology_z_threshold,
        )
        obs_species.update(ph_sp)
        pheno_scores.update(ph_sc)
        for oid, rlist in ph_rs.items():
            reasons_by_obs[oid].extend(rlist)

        # ------------------------------------------------------------------
        # 5. Materialize `observation_outliers`
        # ------------------------------------------------------------------
        to_insert: list[tuple[Any, ...]] = []
        counts = {"substrate": 0, "soil": 0, "weather": 0, "phenology": 0, "multi": 0}
        for oid, sym in obs_species.items():
            s_sub = sub_scores.get(oid, 0.0)
            s_soil = soil_scores.get(oid, 0.0)
            s_wx = weather_scores.get(oid, 0.0)
            s_ph = pheno_scores.get(oid, 0.0)
            active_axes = []
            if s_sub >= substrate_score_threshold:
                active_axes.append(("substrate", s_sub))
            if s_soil >= soil_z_threshold:
                active_axes.append(("soil", s_soil))
            if s_wx >= weather_z_threshold:
                active_axes.append(("weather", s_wx))
            if s_ph >= phenology_z_threshold:
                active_axes.append(("phenology", s_ph))
            if not active_axes:
                continue

            active_axes.sort(key=lambda kv: -kv[1])
            primary_axis = "multi" if len(active_axes) >= 2 else active_axes[0][0]
            overall = active_axes[0][1] + 0.35 * sum(v for _, v in active_axes[1:])
            counts[primary_axis] += 1

            sci_name, n_sp_obs = eligible_species[sym]
            reasons = sorted(reasons_by_obs[oid], key=lambda x: -float(x.get("score", 0.0)))
            to_insert.append(
                (
                    oid,
                    sym,
                    sci_name,
                    n_sp_obs,
                    primary_axis,
                    round(overall, 2),
                    round(s_sub, 2),
                    round(s_soil, 2),
                    round(s_wx, 2),
                    round(s_ph, 2),
                    json.dumps(reasons, ensure_ascii=False),
                    "",
                    now,
                )
            )

        profile_rows = [
            (sym, json.dumps(prof, ensure_ascii=False), now)
            for sym, prof in species_profiles.items()
        ]

    with db.session() as wconn:
        wconn.execute("DELETE FROM species_outlier_profiles")
        wconn.executemany(
            """
            INSERT INTO species_outlier_profiles (species_symbol, profile_json, computed_at)
            VALUES (?, ?, ?)
            """,
            profile_rows,
        )
        wconn.execute("DELETE FROM observation_outliers")
        wconn.executemany(
            """
            INSERT INTO observation_outliers (
                inat_id, species_symbol, scientific_name, n_species_obs,
                primary_axis, overall_score, substrate_score, soil_score, weather_score,
                phenology_score, reasons_json, species_profile_json, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            to_insert,
        )

    elapsed = round(time.monotonic() - t0, 2)
    return OutlierComputeSummary(
        species_evaluated=len(eligible_species),
        total_outliers=len(to_insert),
        substrate_outliers=counts["substrate"],
        soil_outliers=counts["soil"],
        weather_outliers=counts["weather"],
        multi_axis_outliers=counts["multi"],
        elapsed_seconds=elapsed,
        phenology_outliers=counts["phenology"],
    )


def save_outlier_review(
    db: Database,
    inat_id: int,
    *,
    verdict: str,
    suggested_substrate_code: str | None = None,
    notes: str | None = None,
    reviewer: str = "human",
    apply_substrate_fix: bool = False,
) -> dict[str, Any]:
    """Persist a human or Helium review verdict for an outlier observation."""
    if verdict not in VALID_REVIEW_VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}; expected one of {VALID_REVIEW_VERDICTS}")

    clean_sub: str | None = None
    if suggested_substrate_code:
        cand = suggested_substrate_code.strip().upper()
        try:
            code_enum = SubstrateCode(cand)
        except ValueError as exc:
            raise ValueError(f"Unknown substrate code: {suggested_substrate_code!r}") from exc
        clean_sub = code_enum.value

    now = utc_now_iso()
    db.init_db()
    with db.session() as conn:
        exists = conn.execute(
            "SELECT 1 FROM observations WHERE inat_id = ?", (inat_id,)
        ).fetchone()
        if not exists:
            raise ValueError(f"Observation {inat_id} not found")

        conn.execute(
            """
            INSERT INTO outlier_reviews (
                inat_id, verdict, suggested_substrate_code, notes, reviewer, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(inat_id) DO UPDATE SET
                verdict = excluded.verdict,
                suggested_substrate_code = excluded.suggested_substrate_code,
                notes = excluded.notes,
                reviewer = excluded.reviewer,
                reviewed_at = excluded.reviewed_at
            """,
            (inat_id, verdict, clean_sub, (notes or "").strip() or None, reviewer.strip() or "human", now),
        )

        substrate_applied = False
        if apply_substrate_fix and clean_sub:
            spec = SUBSTRATE_SPECS[SubstrateCode(clean_sub)]
            conn.execute(
                """
                INSERT INTO observation_substrates (
                    inat_id, source, substrate_code, substrate_group,
                    confidence, model_name, evidence_text, photo_id, classified_at
                ) VALUES (?, 'manual', ?, ?, 1.0, ?, ?, 0, ?)
                ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                    substrate_code = excluded.substrate_code,
                    substrate_group = excluded.substrate_group,
                    confidence = excluded.confidence,
                    model_name = excluded.model_name,
                    evidence_text = excluded.evidence_text,
                    classified_at = excluded.classified_at
                """,
                (
                    inat_id,
                    spec.code.value,
                    spec.group.value,
                    f"outlier-review:{reviewer}",
                    (notes or f"Outlier review override -> {spec.code.value}")[:400],
                    now,
                ),
            )
            substrate_applied = True

    return {
        "inat_id": inat_id,
        "verdict": verdict,
        "suggested_substrate_code": clean_sub,
        "notes": (notes or "").strip() or None,
        "reviewer": reviewer,
        "reviewed_at": now,
        "substrate_applied": substrate_applied,
    }
