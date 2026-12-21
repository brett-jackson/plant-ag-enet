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
) -> tuple[dict[int, str], dict[int, float], dict[int, list[dict[str, Any]]]]:
    """Detect latitude-conditioned FLOWERING & FRUITING timing anomalies + co-occurring weather signals."""
    prev_rf = conn.row_factory
    conn.row_factory = None
    try:
        rows = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.observed_on,
                   o.observed_doy, o.latitude, o.longitude, p.phenology_stage
            FROM observation_phenology p
            INNER JOIN observations o ON o.inat_id = p.inat_id
            WHERE p.phenology_stage IN ('FLOWERING', 'FRUITING')
              AND o.species_symbol IS NOT NULL
              AND o.observed_doy IS NOT NULL
              AND o.latitude IS NOT NULL AND o.longitude IS NOT NULL
            """
        ).fetchall()
    finally:
        conn.row_factory = prev_rf

    by_sp_stage: dict[tuple[str, str], list[tuple[Any, ...]]] = defaultdict(list)
    for r in rows:
        sym = r[1]
        if sym in eligible_species:
            by_sp_stage[(sym, r[6])].append(r)

    pheno_species: dict[int, str] = {}
    pheno_scores: dict[int, float] = {}
    pheno_reasons: dict[int, list[dict[str, Any]]] = defaultdict(list)
    hit_meta: dict[int, tuple[str, str, float, float, str]] = {}

    for (sym, stage), items in by_sp_stage.items():
        cell_buckets: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
        for r in items:
            ck = (round(float(r[4]) * 20), round(float(r[5]) * 20))
            cell_buckets[ck].append((float(r[3]), float(r[4])))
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

        stage_lbl = "flowering" if stage == "FLOWERING" else "fruiting"
        peak_str = _doy_to_month_day((mean_doy + intercept) % 365.25)
        slope_str = f", {slope:+.1f}d/°N" if abs(slope) >= 0.5 else ""
        prev_prof = species_profiles[sym].get("typical_phenology")
        entry_prof = f"{stage_lbl} ~{peak_str} (lat {lat_med:.0f}°N{slope_str})"
        species_profiles[sym]["typical_phenology"] = f"{prev_prof}; {entry_prof}" if prev_prof else entry_prof

        all_doys = np.array([float(r[3]) for r in items], dtype=np.float64)
        all_lats = np.array([float(r[4]) for r in items], dtype=np.float64)
        all_deltas = _signed_circ_diff(all_doys, mean_doy)
        all_exp = intercept + slope * (all_lats - lat_med)
        all_resids = _signed_circ_diff(all_deltas, all_exp)
        all_z = np.abs(all_resids) / resid_scale

        hit_idxs = np.flatnonzero((all_z >= phenology_z_threshold) & (np.abs(all_resids) >= min_resid_days))
        for idx in hit_idxs:
            r = items[int(idx)]
            oid = int(r[0])
            res_d = float(all_resids[idx])
            z_d = float(all_z[idx])
            exp_doy = (mean_doy + float(all_exp[idx])) % 365.25
            obs_doy = int(r[3])
            score = round(min(12.0, z_d), 2)
            direction = "late" if res_d > 0 else "early"

            pheno_species[oid] = sym
            if score > pheno_scores.get(oid, 0.0):
                pheno_scores[oid] = score
                hit_meta[oid] = (sym, stage, float(r[4]), float(r[5]), str(r[2] or ""))

            pheno_reasons[oid].append(
                {
                    "axis": "phenology",
                    "metric": f"{stage_lbl}_doy",
                    "obs": _doy_to_month_day(obs_doy),
                    "expected": _doy_to_month_day(exp_doy),
                    "score": score,
                    "detail": (
                        f"{stage.title()} on {_doy_to_month_day(obs_doy)} (DOY {obs_doy}) vs "
                        f"expected ~{_doy_to_month_day(exp_doy)} at {float(r[4]):.1f}°N "
                        f"({abs(res_d):.0f}d {direction}, {z_d:.1f}σ)"
                    ),
                }
            )

    if not hit_meta:
        return (pheno_species, pheno_scores, pheno_reasons)

    # Check for co-occurring local-month precip / temperature anomalies ONLY on detected phenology hits
    conn.row_factory = None
    try:
        hit_ids = list(hit_meta.keys())
        anom_wx: dict[int, tuple[float | None, float | None, float | None]] = {}
        for i in range(0, len(hit_ids), 500):
            ch = hit_ids[i : i + 500]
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
              {stride_clause}
            """
        ).fetchall():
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
        # 2. Axis 1: SUBSTRATE outliers (spatially deduplicated species prior)
        # ------------------------------------------------------------------
        sub_rows = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.latitude, o.longitude,
                   s.source, s.substrate_code, s.substrate_group, s.confidence
            FROM observation_substrates s
            INNER JOIN observations o ON o.inat_id = s.inat_id
            WHERE o.species_symbol IS NOT NULL
              AND s.substrate_code != 'UNKN'
            """
        ).fetchall()

        best_sub_by_obs: dict[int, tuple[str, str, str, str, float, tuple[Any, ...]]] = {}
        all_groups_by_obs: dict[int, dict[str, tuple[str, str, float]]] = defaultdict(dict)
        for r in sub_rows:
            sym = r["species_symbol"]
            if sym not in eligible_species:
                continue
            oid = int(r["inat_id"])
            src = r["source"]
            code = r["substrate_code"]
            grp = r["substrate_group"]
            conf = float(r["confidence"] or 0.5)
            ck = _cell_key(r["latitude"], r["longitude"], oid)
            all_groups_by_obs[oid][src] = (code, grp, conf)
            prev = best_sub_by_obs.get(oid)
            if prev is None or _SUBSTRATE_SOURCE_PRIORITY.get(src, 0) > _SUBSTRATE_SOURCE_PRIORITY.get(prev[1], 0):
                best_sub_by_obs[oid] = (sym, src, code, grp, conf, ck)

        # Spatially deduplicated substrate counts per species (1 vote per ~1km cell)
        sp_cell_sub: dict[str, dict[tuple[Any, ...], tuple[str, str]]] = defaultdict(dict)
        sp_sub_obs: dict[str, list[tuple[int, str, str, str, float]]] = defaultdict(list)
        for oid, (sym, src, code, grp, conf, ck) in best_sub_by_obs.items():
            sp_sub_obs[sym].append((oid, src, code, grp, conf))
            if ck not in sp_cell_sub[sym]:
                sp_cell_sub[sym][ck] = (code, grp)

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

                srcs = all_groups_by_obs.get(oid, {})
                if "photo_vision" in srcs and score >= substrate_score_threshold:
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

        # ------------------------------------------------------------------
        # 3. Axis 2: SOIL / gNATSGO outliers (exact coords, 1-km deduplicated baselines)
        # ------------------------------------------------------------------
        soil_rows = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.latitude, o.longitude,
                   gm.ph_h2o, gm.sand_pct, gm.clay_pct, gm.organic_matter_pct,
                   gm.rock_frag_vol_pct, gm.slope_pct
            FROM observation_gnatsgo og
            INNER JOIN observations o ON o.inat_id = og.inat_id
            INNER JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
            WHERE og.status = 'ok' AND og.is_obscured_coord = 0
              AND o.species_symbol IS NOT NULL
            """
        ).fetchall()

        soil_by_sp: dict[str, list[Any]] = defaultdict(list)
        for r in soil_rows:
            sym = r["species_symbol"]
            if sym in eligible_species:
                soil_by_sp[sym].append(r)

        for sym, rows in soil_by_sp.items():
            # Deduplicate baseline rows by ~1 km cell
            dedup_cells: dict[tuple[Any, ...], Any] = {}
            for r in rows:
                ck = _cell_key(r["latitude"], r["longitude"], int(r["inat_id"]))
                if ck not in dedup_cells:
                    dedup_cells[ck] = r
            base_rows = list(dedup_cells.values())
            if len(base_rows) < min_species_obs:
                continue
            metric_stats: dict[str, tuple[float, float, float, str, str, bool]] = {}
            prof_parts: list[str] = []
            for col, label, unit, min_sc, use_log in _SOIL_METRICS:
                vals = [float(r[col]) for r in base_rows if r[col] is not None]
                if len(vals) < min_species_obs:
                    continue
                raw_med, t_med, sc = _robust_center_scale(vals, min_scale=min_sc, use_log1p=use_log)
                metric_stats[col] = (raw_med, t_med, sc, label, unit, use_log)
                if col in ("ph_h2o", "sand_pct", "organic_matter_pct"):
                    prof_parts.append(f"{label} {raw_med:.1f}{unit}")
            if prof_parts:
                species_profiles[sym]["typical_soil"] = ", ".join(prof_parts)

            for r in rows:
                oid = int(r["inat_id"])
                best_z = 0.0
                obs_reasons = []
                for col, (raw_med, t_med, sc, label, unit, use_log) in metric_stats.items():
                    v = r[col]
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

        # ------------------------------------------------------------------
        # 4. Contextual weather profiles (weather outlier axis disabled)
        #    Read precomputed species-level medians from `species_rainfall_phenology_stats`
        #    instead of scanning millions of raw rainfall rows.
        # ------------------------------------------------------------------
        for r in conn.execute(
            """
            SELECT species_symbol, precip_365d_median_mm, mean_temp_30d_mean_c
            FROM species_rainfall_phenology_stats
            WHERE phenology_stage = 'ALL'
            """
        ).fetchall():
            sym = r["species_symbol"]
            if sym not in eligible_species:
                continue
            prof_parts = []
            if r["precip_365d_median_mm"] is not None:
                prof_parts.append(f"365d precip {float(r['precip_365d_median_mm']):.0f}mm")
            if r["mean_temp_30d_mean_c"] is not None:
                prof_parts.append(f"30d temp {float(r['mean_temp_30d_mean_c']):.1f}°C")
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
                    json.dumps(species_profiles.get(sym, {}), ensure_ascii=False),
                    now,
                )
            )

    with db.session() as wconn:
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
