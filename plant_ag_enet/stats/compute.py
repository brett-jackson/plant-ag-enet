"""Compute species-level substrate (notes + photo + gNATSGO) and rainfall-by-phenology statistics."""

from __future__ import annotations

import json
import math
import statistics
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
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
    species_symbols: set[str] | None = None,
) -> int:
    """Compute and materialize `species_substrate_stats` (supports incremental `species_symbols`)."""
    now = utc_now_iso()
    n_cont = len(GNATSGO_CONTINUOUS_FIELDS)
    n_cat = len(GNATSGO_CATEGORICAL_FIELDS)
    target_syms = sorted(s for s in species_symbols if s) if species_symbols is not None else None
    if target_syms is not None and not target_syms:
        return 0

    # Compact per-species streaming accumulators (eliminates ~7M temporary Python dicts)
    code_weights_by_sp: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    group_weights_by_sp: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    src_counts_by_sp: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    notes_obs_by_sp: dict[str, set[int]] = defaultdict(set)
    photo_obs_by_sp: dict[str, set[int]] = defaultdict(set)

    gnatsgo_count_by_sp: dict[str, int] = defaultdict(int)
    raw_ph_by_sp: dict[str, array] = defaultdict(lambda: array("f"))
    # Per-species site accumulators: site_key -> [sums[10], cnts[10], cats[6]]
    # where each cat slot is either None, str (single-visit fast path), or Counter (multi-visit).
    sites_by_sp: dict[str, dict[Any, list[Any]]] = defaultdict(dict)

    with db.read_session() as conn:
        conn.row_factory = None
        if target_syms is None:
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
        else:
            species_rows = []
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                species_rows.extend(
                    conn.execute(
                        f"""
                        SELECT
                            o.species_symbol,
                            COALESCE(s.scientific_name, o.scientific_name) AS scientific_name,
                            COALESCE(s.common_name, o.common_name) AS common_name,
                            COUNT(*) AS n_obs,
                            SUM(CASE WHEN o.obscured = 0 THEN 1 ELSE 0 END) AS n_exact
                        FROM observations o
                        LEFT JOIN species s ON s.usda_symbol = o.species_symbol
                        WHERE o.species_symbol IN ({qm})
                        GROUP BY o.species_symbol
                        HAVING COUNT(*) >= ?
                        """,
                        (*ch, min_observations),
                    ).fetchall()
                )

        # Stream all non-UNKN substrate assignments directly into per-species counters
        def _consume_sub_cursor(cur: Any) -> None:
            for sym, inat_id, src, code, grp, conf, obs_obsc in cur:
                if src == "gnatsgo_inferred" and not include_obscured_gnatsgo and obs_obsc:
                    continue
                weight = SOURCE_WEIGHTS.get(src, 1.0) * max(0.1, float(conf or 0.5))
                code_weights_by_sp[sym][code] += weight
                group_weights_by_sp[sym][grp] += weight
                src_counts_by_sp[sym][src][code] += 1
                if src == "notes_nlp":
                    notes_obs_by_sp[sym].add(int(inat_id))
                elif src == "photo_vision":
                    photo_obs_by_sp[sym].add(int(inat_id))

        if target_syms is None:
            _consume_sub_cursor(
                conn.execute(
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
                )
            )
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                _consume_sub_cursor(
                    conn.execute(
                        f"""
                        SELECT
                            o.species_symbol,
                            sub.inat_id,
                            sub.source,
                            sub.substrate_code,
                            sub.substrate_group,
                            sub.confidence,
                            o.obscured
                        FROM observations o
                        INNER JOIN observation_substrates sub ON sub.inat_id = o.inat_id
                        WHERE o.species_symbol IN ({qm})
                          AND sub.substrate_code != 'UNKN'
                        """,
                        ch,
                    )
                )

        obs_filter = "" if include_obscured_gnatsgo else "AND og.is_obscured_coord = 0"

        def _consume_gn_cursor(cur: Any) -> None:
            for row in cur:
                sym = row[0]
                idx_rec = gnatsgo_count_by_sp[sym]
                gnatsgo_count_by_sp[sym] = idx_rec + 1

                ph_val = row[8]
                if ph_val is not None:
                    raw_ph_by_sp[sym].append(float(ph_val))

                lat = row[1]
                lon = row[2]
                if lat is not None and lon is not None:
                    site_key: Any = (round(float(lat), 3), round(float(lon), 3))
                else:
                    site_key = ("mukey", row[3], idx_rec)

                sp_sites = sites_by_sp[sym]
                acc = sp_sites.get(site_key)
                if acc is None:
                    sums = [0.0] * n_cont
                    cnts = [0] * n_cont
                    cats: list[Any] = [None] * n_cat
                    for k in range(n_cont):
                        v = row[4 + k]
                        if v is not None:
                            sums[k] = float(v)
                            cnts[k] = 1
                    for j in range(n_cat):
                        cv = row[14 + j]
                        if cv:
                            s_cv = str(cv).strip()
                            if s_cv:
                                cats[j] = s_cv
                    sp_sites[site_key] = [sums, cnts, cats]
                else:
                    sums, cnts, cats = acc
                    for k in range(n_cont):
                        v = row[4 + k]
                        if v is not None:
                            sums[k] += float(v)
                            cnts[k] += 1
                    for j in range(n_cat):
                        cv = row[14 + j]
                        if cv:
                            s_cv = str(cv).strip()
                            if s_cv:
                                cur_c = cats[j]
                                if cur_c is None:
                                    cats[j] = s_cv
                                elif isinstance(cur_c, str):
                                    c_obj: Counter[str] = Counter()
                                    c_obj[cur_c] += 1
                                    c_obj[s_cv] += 1
                                    cats[j] = c_obj
                                else:
                                    cur_c[s_cv] += 1

        if target_syms is None:
            _consume_gn_cursor(
                conn.execute(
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
                )
            )
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                _consume_gn_cursor(
                    conn.execute(
                        f"""
                        SELECT
                            o.species_symbol,
                            o.latitude, o.longitude, og.mukey,
                            gm.sand_pct, gm.silt_pct, gm.clay_pct, gm.organic_matter_pct,
                            gm.ph_h2o, gm.slope_pct, gm.rock_frag_vol_pct, gm.bedrock_depth_cm,
                            gm.aws_0_25cm, gm.aws_0_100cm,
                            gm.texture_desc, gm.drclassdcd, gm.hydgrpdcd,
                            gm.taxorder, gm.pmkind, gm.geomdesc
                        FROM observations o
                        INNER JOIN observation_gnatsgo og ON og.inat_id = o.inat_id
                        INNER JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
                        WHERE o.species_symbol IN ({qm})
                          AND og.status = 'ok'
                          {obs_filter}
                        """,
                        ch,
                    )
                )

    records_to_write: list[tuple[Any, ...]] = []
    for sym, sci_name, common_name, n_obs, n_exact in species_rows:
        combined_code_weights = code_weights_by_sp.get(sym) or {}
        combined_group_weights = group_weights_by_sp.get(sym) or {}
        by_source_counts = src_counts_by_sp.get(sym) or {}

        dom_code = _top_key(combined_code_weights)
        dom_group = _top_key(combined_group_weights)
        dom_notes = _top_key(dict(by_source_counts["notes_nlp"])) if by_source_counts.get("notes_nlp") else None
        dom_photo = _top_key(dict(by_source_counts["photo_vision"])) if by_source_counts.get("photo_vision") else None
        dom_gnatsgo = (
            _top_key(dict(by_source_counts["gnatsgo_inferred"]))
            if by_source_counts.get("gnatsgo_inferred")
            else None
        )
        entropy, specialist = _shannon_entropy_and_specialist(combined_code_weights)

        source_breakdown = {
            src: dict(cnt.most_common())
            for src, cnt in by_source_counts.items()
        }

        n_g = gnatsgo_count_by_sp.get(sym, 0)
        sp_sites = sites_by_sp.get(sym) or {}

        gnatsgo_summary: dict[str, Any] = {
            "n_records": n_g,
            "n_sites": len(sp_sites),
            "site_dedup_precision_deg": 0.001,
            "continuous": {},
            "categorical": {},
        }
        if n_g > 0:
            raw_ph_arr = raw_ph_by_sp.get(sym)
            raw_ph_sum = _summarize_numeric(list(raw_ph_arr)) if raw_ph_arr else None
            if raw_ph_sum is not None:
                gnatsgo_summary["raw_ph_h2o"] = raw_ph_sum

            site_acc_vals = list(sp_sites.values())
            for i, field in enumerate(GNATSGO_CONTINUOUS_FIELDS):
                site_vals = [
                    sums[i] / cnts[i]
                    for sums, cnts, _cats in site_acc_vals
                    if cnts[i] > 0
                ]
                summary = _summarize_numeric(site_vals)
                if summary is not None:
                    gnatsgo_summary["continuous"][field] = summary
            for j, field in enumerate(GNATSGO_CATEGORICAL_FIELDS):
                c_field: Counter[str] = Counter()
                for _sums, _cnts, cats in site_acc_vals:
                    cv = cats[j]
                    if cv is None:
                        continue
                    if isinstance(cv, str):
                        c_field[cv] += 1
                    else:
                        c_field[cv.most_common(1)[0][0]] += 1
                if c_field:
                    gnatsgo_summary["categorical"][field] = {
                        "modal": c_field.most_common(1)[0][0],
                        "counts": dict(c_field.most_common(8)),
                    }

        records_to_write.append(
            (
                sym,
                sci_name,
                common_name,
                int(n_obs),
                int(n_exact),
                len(notes_obs_by_sp.get(sym) or ()),
                len(photo_obs_by_sp.get(sym) or ()),
                n_g,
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
        if target_syms is None:
            conn.execute("DELETE FROM species_substrate_stats")
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                conn.execute(f"DELETE FROM species_substrate_stats WHERE species_symbol IN ({qm})", ch)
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
    species_symbols: set[str] | None = None,
) -> int:
    """Compute and materialize `species_rainfall_phenology_stats` (compact `array('f')` + incremental mode)."""
    now = utc_now_iso()
    target_syms = sorted(s for s in species_symbols if s) if species_symbols is not None else None
    if target_syms is not None and not target_syms:
        return 0

    # Compact bitmask mapping for phenology stages (~6x lower RAM than dict[int, list[str]])
    stage_to_bit: dict[str, int] = {}
    bit_to_stage: list[str] = []

    def _stage_bit(st_name: str) -> int:
        b = stage_to_bit.get(st_name)
        if b is None:
            b = 1 << len(bit_to_stage)
            stage_to_bit[st_name] = b
            bit_to_stage.append(st_name)
        return b

    # Bucket layout: [n, doys('h'), month_counter, p7('f'), p14('f'), p30('f'), p90('f'),
    #                 p365('f'), wb30('f'), dsr1('f'), wet30('f'), t30('f')]
    buckets: dict[tuple[str, str], list[Any]] = {}
    sci_names: dict[str, str] = {}
    unann = PhenologyStage.UNANNOTATED.value

    with db.read_session() as conn:
        conn.row_factory = None
        pheno_mask_by_obs: dict[int, int] = {}
        if target_syms is None:
            for inat_id, stage in conn.execute("SELECT inat_id, phenology_stage FROM observation_phenology"):
                oid = int(inat_id)
                pheno_mask_by_obs[oid] = pheno_mask_by_obs.get(oid, 0) | _stage_bit(stage)
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                for inat_id, stage in conn.execute(
                    f"""
                    SELECT op.inat_id, op.phenology_stage
                    FROM observations o
                    INNER JOIN observation_phenology op ON op.inat_id = o.inat_id
                    WHERE o.species_symbol IN ({qm})
                    """,
                    ch,
                ):
                    oid = int(inat_id)
                    pheno_mask_by_obs[oid] = pheno_mask_by_obs.get(oid, 0) | _stage_bit(stage)

        def _consume_rain_cursor(cur: Any) -> None:
            for (
                inat_id, sym, sci, obs_on, doy,
                p7, p14, p30, p90, p365, wb30, dsr1, wet30, t30,
            ) in cur:
                sci_names[sym] = sci
                month_val: int | None = None
                if obs_on and len(obs_on) >= 7:
                    try:
                        m_int = int(obs_on[5:7])
                        if 1 <= m_int <= 12:
                            month_val = m_int
                    except ValueError:
                        pass
                pmask = pheno_mask_by_obs.get(int(inat_id), 0)
                if pmask:
                    t_stages: list[str] = ["ALL"]
                    m_rem = pmask
                    idx_b = 0
                    while m_rem:
                        if m_rem & 1:
                            t_stages.append(bit_to_stage[idx_b])
                        m_rem >>= 1
                        idx_b += 1
                else:
                    t_stages = ["ALL", unann]
                for st in t_stages:
                    key = (sym, st)
                    b = buckets.get(key)
                    if b is None:
                        b = [
                            0,
                            array("h"),
                            Counter(),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                            array("f"),
                        ]
                        buckets[key] = b
                    b[0] += 1
                    if doy is not None:
                        b[1].append(int(doy))
                    if month_val is not None:
                        b[2][month_val] += 1
                    if p7 is not None:
                        b[3].append(float(p7))
                    if p14 is not None:
                        b[4].append(float(p14))
                    if p30 is not None:
                        b[5].append(float(p30))
                    if p90 is not None:
                        b[6].append(float(p90))
                    if p365 is not None:
                        b[7].append(float(p365))
                    if wb30 is not None:
                        b[8].append(float(wb30))
                    if dsr1 is not None:
                        b[9].append(float(dsr1))
                    if wet30 is not None:
                        b[10].append(float(wet30))
                    if t30 is not None:
                        b[11].append(float(t30))

        if target_syms is None:
            _consume_rain_cursor(
                conn.execute(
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
                      AND COALESCE(r.precip_source, '') != 'no_coverage'
                    """
                )
            )
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                _consume_rain_cursor(
                    conn.execute(
                        f"""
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
                        FROM observations o
                        INNER JOIN observation_rainfall r ON r.inat_id = o.inat_id
                        LEFT JOIN species s ON s.usda_symbol = o.species_symbol
                        WHERE o.species_symbol IN ({qm})
                          AND COALESCE(r.precip_source, '') != 'no_coverage'
                        """,
                        ch,
                    )
                )

    pheno_mask_by_obs.clear()

    def _mean(vals: Any) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    def _median(vals: Any) -> float | None:
        return round(float(statistics.median(vals)), 3) if vals else None

    def _std(vals: Any) -> float | None:
        if not vals:
            return None
        return round(float(statistics.stdev(vals)), 3) if len(vals) >= 2 else 0.0

    records_to_write: list[tuple[Any, ...]] = []
    for (sym, stage), b in sorted(buckets.items()):
        n_rows = b[0]
        if n_rows < min_observations:
            continue
        doys, month_cnt, p7, p14, p30, p90, p365, wb30, dsr1, wet30, t30 = b[1:]
        p30_sorted = sorted(p30)
        modal_month = month_cnt.most_common(1)[0][0] if month_cnt else None

        records_to_write.append(
            (
                sym,
                sci_names[sym],
                stage,
                n_rows,
                round(float(statistics.median(doys)), 1) if doys else None,
                min(doys) if doys else None,
                max(doys) if doys else None,
                modal_month,
                _mean(p7),
                _median(p7),
                _mean(p14),
                _median(p14),
                _mean(p30_sorted),
                _median(p30_sorted),
                _std(p30_sorted),
                _percentile(p30_sorted, 0.25),
                _percentile(p30_sorted, 0.75),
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
        if target_syms is None:
            conn.execute("DELETE FROM species_rainfall_phenology_stats")
        else:
            for i in range(0, len(target_syms), 400):
                ch = target_syms[i : i + 400]
                qm = ",".join("?" for _ in ch)
                conn.execute(
                    f"DELETE FROM species_rainfall_phenology_stats WHERE species_symbol IN ({qm})",
                    ch,
                )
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
    species_symbols: set[str] | None = None,
) -> StatsComputeResult:
    """Recompute both substrate and rainfall-phenology species summary tables."""
    sub_n = compute_species_substrate_stats(
        db,
        include_obscured_gnatsgo=include_obscured_gnatsgo,
        min_observations=min_observations,
        species_symbols=species_symbols,
    )
    rain_n = compute_species_rainfall_phenology_stats(
        db,
        min_observations=min_observations,
        species_symbols=species_symbols,
    )
    return StatsComputeResult(
        species_substrate_rows=sub_n,
        species_rainfall_phenology_rows=rain_n,
    )
