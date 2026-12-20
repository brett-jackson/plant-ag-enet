"""Compute species-level substrate (notes + photo + gNATSGO) and rainfall-by-phenology statistics."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.taxonomy import SUBSTRATE_SPECS, PhenologyStage

SOURCE_WEIGHTS: dict[str, float] = {
    "manual": 1.5,
    "field_measured": 1.5,
    "photo_vision": 1.2,
    "notes_nlp": 1.0,
    "gnatsgo_inferred": 0.8,
}

GNATSGO_CONTINUOUS_FIELDS: tuple[str, ...] = (
    "sand_pct",
    "silt_pct",
    "clay_pct",
    "organic_matter_pct",
    "ph_h2o",
    "slope_pct",
    "rock_frag_vol_pct",
    "bedrock_depth_cm",
    "aws_0_25cm",
    "aws_0_100cm",
)

GNATSGO_CATEGORICAL_FIELDS: tuple[str, ...] = (
    "texture_desc",
    "drclassdcd",
    "hydgrpdcd",
    "taxorder",
    "pmkind",
    "geomdesc",
)


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 3)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 3)


def _summarize_numeric(values: list[float]) -> dict[str, Any] | None:
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return None
    mean_v = sum(clean) / len(clean)
    med_v = statistics.median(clean)
    std_v = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {
        "n": len(clean),
        "mean": round(mean_v, 3),
        "median": round(med_v, 3),
        "std": round(std_v, 3),
        "p25": _percentile(clean, 0.25),
        "p75": _percentile(clean, 0.75),
        "min": round(clean[0], 3),
        "max": round(clean[-1], 3),
    }


def _shannon_entropy_and_specialist(counts: dict[str, float]) -> tuple[float | None, float | None]:
    total = sum(v for v in counts.values() if v > 0)
    if total <= 0:
        return (None, None)
    probs = [v / total for v in counts.values() if v > 0]
    entropy = -sum(p * math.log(p) for p in probs)
    max_k = len(SUBSTRATE_SPECS) - 1  # excluding UNKN
    norm = entropy / math.log(max_k) if max_k > 1 else 0.0
    specialist = max(0.0, min(1.0, 1.0 - norm))
    return (round(entropy, 4), round(specialist, 4))


def _top_key(mapping: dict[str, float]) -> str | None:
    if not mapping:
        return None
    return max(mapping.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _normalize_distribution(mapping: dict[str, float]) -> dict[str, dict[str, float]]:
    total = sum(mapping.values())
    if total <= 0:
        return {}
    return {
        k: {"weight": round(v, 3), "share": round(v / total, 4)}
        for k, v in sorted(mapping.items(), key=lambda kv: (-kv[1], kv[0]))
    }


def compute_species_substrate_stats(
    db: Database,
    *,
    include_obscured_gnatsgo: bool = False,
    min_observations: int = 1,
) -> int:
    """Compute and materialize `species_substrate_stats` for every observed species."""
    now = utc_now_iso()
    with db.read_session() as conn:
        species_rows = conn.execute(
            """
            SELECT
                o.species_symbol,
                COALESCE(s.scientific_name, o.scientific_name) AS scientific_name,
                COALESCE(s.common_name, o.common_name) AS common_name,
                COUNT(*) AS n_obs,
                SUM(CASE WHEN o.obscured = 0 THEN 1 ELSE 0 END) AS n_exact
            FROM observations o
            LEFT JOIN species s ON s.usda_symbol = o.species_symbol
            WHERE o.species_symbol IS NOT NULL
            GROUP BY o.species_symbol
            HAVING COUNT(*) >= ?
            """,
            (min_observations,),
        ).fetchall()

        # Load all non-UNKN substrate assignments per species
        sub_rows = conn.execute(
            """
            SELECT
                o.species_symbol,
                sub.inat_id,
                sub.source,
                sub.substrate_code,
                sub.substrate_group,
                sub.confidence,
                o.obscured
            FROM observation_substrates sub
            INNER JOIN observations o ON o.inat_id = sub.inat_id
            WHERE o.species_symbol IS NOT NULL
              AND sub.substrate_code != 'UNKN'
            """
        ).fetchall()

        obs_filter = "" if include_obscured_gnatsgo else "AND og.is_obscured_coord = 0"
        gnatsgo_rows = conn.execute(
            f"""
            SELECT
                o.species_symbol,
                o.latitude, o.longitude, og.mukey,
                gm.sand_pct, gm.silt_pct, gm.clay_pct, gm.organic_matter_pct,
                gm.ph_h2o, gm.slope_pct, gm.rock_frag_vol_pct, gm.bedrock_depth_cm,
                gm.aws_0_25cm, gm.aws_0_100cm,
                gm.texture_desc, gm.drclassdcd, gm.hydgrpdcd,
                gm.taxorder, gm.pmkind, gm.geomdesc
            FROM observation_gnatsgo og
            INNER JOIN observations o ON o.inat_id = og.inat_id
            INNER JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
            WHERE o.species_symbol IS NOT NULL
              AND og.status = 'ok'
              {obs_filter}
            """
        ).fetchall()

    subs_by_species: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub_rows:
        if r["source"] == "gnatsgo_inferred" and not include_obscured_gnatsgo and r["obscured"]:
            continue
        subs_by_species[r["species_symbol"]].append(dict(r))

    gnatsgo_by_species: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in gnatsgo_rows:
        gnatsgo_by_species[r["species_symbol"]].append(dict(r))

    records_to_write: list[tuple[Any, ...]] = []
    for sp in species_rows:
        sym = sp["species_symbol"]
        sub_list = subs_by_species.get(sym, [])
        g_list = gnatsgo_by_species.get(sym, [])

        combined_code_weights: dict[str, float] = defaultdict(float)
        combined_group_weights: dict[str, float] = defaultdict(float)
        by_source_counts: dict[str, Counter[str]] = defaultdict(Counter)
        obs_by_source: dict[str, set[int]] = defaultdict(set)

        for item in sub_list:
            src = item["source"]
            code = item["substrate_code"]
            grp = item["substrate_group"]
            conf = float(item["confidence"] or 0.5)
            weight = SOURCE_WEIGHTS.get(src, 1.0) * max(0.1, conf)

            combined_code_weights[code] += weight
            combined_group_weights[grp] += weight
            by_source_counts[src][code] += 1
            obs_by_source[src].add(int(item["inat_id"]))

        dom_code = _top_key(combined_code_weights)
        dom_group = _top_key(combined_group_weights)
        dom_notes = _top_key(dict(by_source_counts["notes_nlp"])) if by_source_counts["notes_nlp"] else None
        dom_photo = _top_key(dict(by_source_counts["photo_vision"])) if by_source_counts["photo_vision"] else None
        dom_gnatsgo = (
            _top_key(dict(by_source_counts["gnatsgo_inferred"]))
            if by_source_counts["gnatsgo_inferred"]
            else None
        )
        entropy, specialist = _shannon_entropy_and_specialist(combined_code_weights)

        source_breakdown = {
            src: dict(cnt.most_common())
            for src, cnt in by_source_counts.items()
        }

        # Summarize gNATSGO soil attributes site-deduplicated (~100 m cells, 0.001 deg)
        # so repeat fixed-station visits (e.g. USA-NPN) get 1 equal vote per site.
        sites_map: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for idx, row in enumerate(g_list):
            lat = row.get("latitude")
            lon = row.get("longitude")
            if lat is not None and lon is not None:
                site_key: Any = (round(float(lat), 3), round(float(lon), 3))
            else:
                site_key = ("mukey", row.get("mukey"), idx)
            sites_map[site_key].append(row)

        gnatsgo_summary: dict[str, Any] = {
            "n_records": len(g_list),
            "n_sites": len(sites_map),
            "site_dedup_precision_deg": 0.001,
            "continuous": {},
            "categorical": {},
        }
        if g_list:
            raw_ph_vals = [row["ph_h2o"] for row in g_list if row["ph_h2o"] is not None]
            raw_ph_sum = _summarize_numeric(raw_ph_vals)
            if raw_ph_sum is not None:
                gnatsgo_summary["raw_ph_h2o"] = raw_ph_sum

            for field in GNATSGO_CONTINUOUS_FIELDS:
                site_vals: list[float] = []
                for s_rows in sites_map.values():
                    f_vals = [float(r[field]) for r in s_rows if r[field] is not None]
                    if f_vals:
                        site_vals.append(sum(f_vals) / len(f_vals))
                summary = _summarize_numeric(site_vals)
                if summary is not None:
                    gnatsgo_summary["continuous"][field] = summary
            for field in GNATSGO_CATEGORICAL_FIELDS:
                site_modals: list[str] = []
                for s_rows in sites_map.values():
                    f_vals = [str(r[field]).strip() for r in s_rows if r[field]]
                    if f_vals:
                        site_modals.append(Counter(f_vals).most_common(1)[0][0])
                if site_modals:
                    c = Counter(site_modals)
                    gnatsgo_summary["categorical"][field] = {
                        "modal": c.most_common(1)[0][0],
                        "counts": dict(c.most_common(8)),
                    }

        records_to_write.append(
            (
                sym,
                sp["scientific_name"],
                sp["common_name"],
                int(sp["n_obs"]),
                int(sp["n_exact"]),
                len(obs_by_source["notes_nlp"]),
                len(obs_by_source["photo_vision"]),
                len(g_list),
                dom_code,
                dom_group,
                dom_notes,
                dom_photo,
                dom_gnatsgo,
                entropy,
                specialist,
                json.dumps(_normalize_distribution(combined_code_weights)),
                json.dumps(_normalize_distribution(combined_group_weights)),
                json.dumps(source_breakdown),
                json.dumps(gnatsgo_summary),
                now,
            )
        )

    with db.session() as conn:
        conn.execute("DELETE FROM species_substrate_stats")
        conn.executemany(
            """
            INSERT INTO species_substrate_stats (
                species_symbol, scientific_name, common_name,
                n_observations, n_exact_coord_obs,
                n_with_notes_substrate, n_with_photo_substrate, n_with_gnatsgo,
                dominant_substrate_code, dominant_substrate_group,
                dominant_notes_code, dominant_photo_code, dominant_gnatsgo_code,
                substrate_entropy, substrate_specialist_score,
                code_distribution_json, group_distribution_json,
                source_breakdown_json, gnatsgo_summary_json, computed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records_to_write,
        )

    return len(records_to_write)


def compute_species_rainfall_phenology_stats(
    db: Database,
    *,
    min_observations: int = 1,
) -> int:
    """Compute and materialize `species_rainfall_phenology_stats` per (species, phenology)."""
    now = utc_now_iso()

    with db.read_session() as conn:
        obs_rain_rows = conn.execute(
            """
            SELECT
                o.inat_id,
                o.species_symbol,
                COALESCE(s.scientific_name, o.scientific_name) AS scientific_name,
                o.observed_on,
                o.observed_doy,
                r.precip_7d_mm,
                r.precip_14d_mm,
                r.precip_30d_mm,
                r.precip_90d_mm,
                r.precip_365d_mm,
                r.water_balance_30d_mm,
                r.days_since_rain_1mm,
                r.wet_days_30d,
                r.mean_temp_30d_c
            FROM observation_rainfall r
            INNER JOIN observations o ON o.inat_id = r.inat_id
            LEFT JOIN species s ON s.usda_symbol = o.species_symbol
            WHERE o.species_symbol IS NOT NULL
            """
        ).fetchall()

        pheno_rows = conn.execute(
            "SELECT inat_id, phenology_stage FROM observation_phenology"
        ).fetchall()

    pheno_by_obs: dict[int, list[str]] = defaultdict(list)
    for r in pheno_rows:
        pheno_by_obs[int(r["inat_id"])].append(r["phenology_stage"])

    # Bucket observations into (species_symbol, stage) -> list[row]
    # Every observation contributes to 'ALL' AND to each of its annotated phenology stages
    # (or 'UNANNOTATED' if it has no phenology annotations).
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sci_names: dict[str, str] = {}

    for row in obs_rain_rows:
        d = dict(row)
        sym = d["species_symbol"]
        sci_names[sym] = d["scientific_name"]
        buckets[(sym, "ALL")].append(d)

        stages = pheno_by_obs.get(int(d["inat_id"]))
        if stages:
            for st in stages:
                buckets[(sym, st)].append(d)
        else:
            buckets[(sym, PhenologyStage.UNANNOTATED.value)].append(d)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    def _median(vals: list[float]) -> float | None:
        return round(statistics.median(vals), 3) if vals else None

    def _std(vals: list[float]) -> float | None:
        if not vals:
            return None
        return round(statistics.stdev(vals), 3) if len(vals) >= 2 else 0.0

    records_to_write: list[tuple[Any, ...]] = []
    for (sym, stage), rows in sorted(buckets.items()):
        if len(rows) < min_observations:
            continue

        doys = [int(r["observed_doy"]) for r in rows if r["observed_doy"] is not None]
        months: list[int] = []
        for r in rows:
            if r["observed_on"]:
                try:
                    months.append(date.fromisoformat(str(r["observed_on"])[:10]).month)
                except ValueError:
                    pass
        modal_month = Counter(months).most_common(1)[0][0] if months else None

        p7 = [float(r["precip_7d_mm"]) for r in rows if r["precip_7d_mm"] is not None]
        p14 = [float(r["precip_14d_mm"]) for r in rows if r["precip_14d_mm"] is not None]
        p30 = sorted(float(r["precip_30d_mm"]) for r in rows if r["precip_30d_mm"] is not None)
        p90 = [float(r["precip_90d_mm"]) for r in rows if r["precip_90d_mm"] is not None]
        p365 = [float(r["precip_365d_mm"]) for r in rows if r["precip_365d_mm"] is not None]
        wb30 = [float(r["water_balance_30d_mm"]) for r in rows if r["water_balance_30d_mm"] is not None]
        dsr1 = [float(r["days_since_rain_1mm"]) for r in rows if r["days_since_rain_1mm"] is not None]
        wet30 = [float(r["wet_days_30d"]) for r in rows if r["wet_days_30d"] is not None]
        t30 = [float(r["mean_temp_30d_c"]) for r in rows if r["mean_temp_30d_c"] is not None]

        records_to_write.append(
            (
                sym,
                sci_names[sym],
                stage,
                len(rows),
                round(statistics.median(doys), 1) if doys else None,
                min(doys) if doys else None,
                max(doys) if doys else None,
                modal_month,
                _mean(p7),
                _median(p7),
                _mean(p14),
                _median(p14),
                _mean(p30),
                _median(p30),
                _std(p30),
                _percentile(p30, 0.25),
                _percentile(p30, 0.75),
                _mean(p90),
                _median(p90),
                _mean(p365),
                _median(p365),
                _mean(wb30),
                _median(dsr1),
                _mean(wet30),
                _mean(t30),
                now,
            )
        )

    with db.session() as conn:
        conn.execute("DELETE FROM species_rainfall_phenology_stats")
        conn.executemany(
            """
            INSERT INTO species_rainfall_phenology_stats (
                species_symbol, scientific_name, phenology_stage, n_observations,
                doy_median, doy_min, doy_max, modal_month,
                precip_7d_mean_mm, precip_7d_median_mm,
                precip_14d_mean_mm, precip_14d_median_mm,
                precip_30d_mean_mm, precip_30d_median_mm, precip_30d_std_mm,
                precip_30d_p25_mm, precip_30d_p75_mm,
                precip_90d_mean_mm, precip_90d_median_mm,
                precip_365d_mean_mm, precip_365d_median_mm,
                water_balance_30d_mean_mm, days_since_rain_1mm_median,
                wet_days_30d_mean, mean_temp_30d_mean_c, computed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records_to_write,
        )

    return len(records_to_write)


@dataclass(slots=True)
class StatsComputeResult:
    species_substrate_rows: int
    species_rainfall_phenology_rows: int


def compute_all_stats(
    db: Database,
    *,
    include_obscured_gnatsgo: bool = False,
    min_observations: int = 1,
) -> StatsComputeResult:
    """Recompute both substrate and rainfall-phenology species summary tables."""
    sub_n = compute_species_substrate_stats(
        db,
        include_obscured_gnatsgo=include_obscured_gnatsgo,
        min_observations=min_observations,
    )
    rain_n = compute_species_rainfall_phenology_stats(
        db,
        min_observations=min_observations,
    )
    return StatsComputeResult(
        species_substrate_rows=sub_n,
        species_rainfall_phenology_rows=rain_n,
    )
