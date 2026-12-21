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

# Rainfall/moisture σ metrics (`precip_365d_mm`, `precip_30d_mm`, `water_balance_30d_mm`)
# were intentionally removed from outlier detection: transient storms and unmodeled
# microtopography/hydrology dominate rainfall variance without indicating site unsuitability
# unless paired with phenology-conditioned baselines or recorded moisture bounds.
_WEATHER_METRICS: tuple[tuple[str, str, str, float, bool], ...] = (
    ("mean_temp_30d_c", "30d temp", "°C", 3.5, False),
)


@dataclass(slots=True)
class OutlierComputeSummary:
    species_evaluated: int
    total_outliers: int
    substrate_outliers: int
    soil_outliers: int
    weather_outliers: int
    multi_axis_outliers: int
    elapsed_seconds: float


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


def compute_outliers(
    db: Database,
    *,
    min_species_obs: int = 8,
    substrate_score_threshold: float = 3.2,
    soil_z_threshold: float = 3.8,
    weather_z_threshold: float = 3.8,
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
        # 4. Axis 3: WEATHER / TEMPERATURE outliers (1-km deduplicated baselines)
        #    Note: rainfall σ is excluded from outlier scoring; 365d precip median
        #    is retained only as contextual species profile metadata.
        # ------------------------------------------------------------------
        rain_rows = conn.execute(
            """
            SELECT o.inat_id, o.species_symbol, o.latitude, o.longitude,
                   r.precip_365d_mm, r.mean_temp_30d_c
            FROM observation_rainfall r
            INNER JOIN observations o ON o.inat_id = r.inat_id
            WHERE o.species_symbol IS NOT NULL
            """
        ).fetchall()

        rain_by_sp: dict[str, list[Any]] = defaultdict(list)
        for r in rain_rows:
            sym = r["species_symbol"]
            if sym in eligible_species:
                rain_by_sp[sym].append(r)

        for sym, rows in rain_by_sp.items():
            dedup_cells = {}
            for r in rows:
                ck = _cell_key(r["latitude"], r["longitude"], int(r["inat_id"]))
                if ck not in dedup_cells:
                    dedup_cells[ck] = r
            base_rows = list(dedup_cells.values())
            if len(base_rows) < min_species_obs:
                continue
            metric_stats = {}
            prof_parts = []
            p365_vals = [float(r["precip_365d_mm"]) for r in base_rows if r["precip_365d_mm"] is not None]
            if len(p365_vals) >= min_species_obs:
                p365_med, _, _ = _robust_center_scale(p365_vals, min_scale=90.0, use_log1p=False)
                prof_parts.append(f"365d precip {p365_med:.0f}mm")
            for col, label, unit, min_sc, use_log in _WEATHER_METRICS:
                vals = [float(r[col]) for r in base_rows if r[col] is not None]
                if len(vals) < min_species_obs:
                    continue
                raw_med, t_med, sc = _robust_center_scale(vals, min_scale=min_sc, use_log1p=use_log)
                metric_stats[col] = (raw_med, t_med, sc, label, unit, use_log)
                if col == "mean_temp_30d_c":
                    prof_parts.append(f"{label} {raw_med:.1f}{unit}")
            if prof_parts:
                species_profiles[sym]["typical_weather"] = ", ".join(prof_parts)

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
                    if az >= weather_z_threshold:
                        best_z = max(best_z, az)
                        sign = "+" if z >= 0 else ""
                        obs_reasons.append(
                            {
                                "axis": "weather",
                                "metric": col,
                                "obs": round(vf, 1),
                                "expected": round(raw_med, 1),
                                "score": round(az, 2),
                                "detail": (
                                    f"{label} {vf:.1f}{unit} vs sp. median {raw_med:.1f}{unit} ({sign}{z:.1f}σ)"
                                ),
                            }
                        )
                if best_z >= weather_z_threshold:
                    obs_species[oid] = sym
                    weather_scores[oid] = round(min(12.0, best_z), 2)
                    obs_reasons.sort(key=lambda x: -x["score"])
                    reasons_by_obs[oid].extend(obs_reasons[:2])

        # ------------------------------------------------------------------
        # 5. Materialize `observation_outliers`
        # ------------------------------------------------------------------
        to_insert: list[tuple[Any, ...]] = []
        counts = {"substrate": 0, "soil": 0, "weather": 0, "multi": 0}
        for oid, sym in obs_species.items():
            s_sub = sub_scores.get(oid, 0.0)
            s_soil = soil_scores.get(oid, 0.0)
            s_wx = weather_scores.get(oid, 0.0)
            active_axes = []
            if s_sub >= substrate_score_threshold:
                active_axes.append(("substrate", s_sub))
            if s_soil >= soil_z_threshold:
                active_axes.append(("soil", s_soil))
            if s_wx >= weather_z_threshold:
                active_axes.append(("weather", s_wx))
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
                reasons_json, species_profile_json, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
