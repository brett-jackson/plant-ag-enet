"""Local web explorer & JSON API for browsing the plant-ag-enet SQLite database.

Zero external web-framework dependencies (uses Python stdlib `http.server` + SQLite).
Supports:
  - Database overview KPIs & hierarchical substrate breakdown
  - Searchable/filterable species directory with substrate, gNATSGO & rainfall details
  - Upper-level taxonomic aggregation (Family and Genus rollups with drill-down)
  - Observation & photo gallery browser with substrate, phenology, soil & rainfall metadata
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from plant_ag_enet.db.schema import Database
from plant_ag_enet.taxonomy import SUBSTRATE_SPECS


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

    def _connect_ro(self) -> sqlite3.Connection:
        conn = self.db.connect()
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def get_overview(self) -> dict[str, Any]:
        conn = self._connect_ro()
        try:
            summary = self.db.get_status_summary()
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
            summary["rainfall_by_source"] = rain_sources
            summary["substrate_groups"] = sub_groups
            summary["families_observed"] = families_obs
            summary["genera_observed"] = genera_obs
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

    def list_species(
        self,
        *,
        q: str = "",
        family: str = "",
        genus: str = "",
        substrate: str = "",
        group: str = "",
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

            where_sql = " AND ".join(clauses)
            order_map = {
                "obs": "st.n_observations DESC, st.scientific_name ASC",
                "name": "st.scientific_name ASC",
                "specialist": "COALESCE(st.substrate_specialist_score, -1) DESC, st.n_observations DESC",
                "rain365": "COALESCE(r.precip_365d_median_mm, -1) DESC, st.n_observations DESC",
                "rain30": "COALESCE(r.precip_30d_median_mm, -1) DESC, st.n_observations DESC",
            }
            order_sql = order_map.get(sort, order_map["obs"])

            total = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM species_substrate_stats st
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                LEFT JOIN species_rainfall_phenology_stats r
                  ON r.species_symbol = st.species_symbol AND r.phenology_stage = 'ALL'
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
                    r.days_since_rain_1mm_median, r.mean_temp_30d_mean_c
                FROM species_substrate_stats st
                LEFT JOIN species sp ON sp.usda_symbol = st.species_symbol
                LEFT JOIN species_rainfall_phenology_stats r
                  ON r.species_symbol = st.species_symbol AND r.phenology_stage = 'ALL'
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

            obs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        o.inat_id, o.url, o.observed_on, o.state_code, o.place_guess,
                        o.latitude, o.longitude, o.obscured, o.description,
                        (SELECT COALESCE(p.url_medium, p.url_square)
                         FROM observation_photos p
                         WHERE p.inat_id = o.inat_id
                         ORDER BY p.photo_index ASC LIMIT 1) AS photo_url,
                        (SELECT GROUP_CONCAT(ph.phenology_stage, ',')
                         FROM observation_phenology ph WHERE ph.inat_id = o.inat_id) AS phenology,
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
                    o.obscured, o.description,
                    (SELECT COALESCE(p.url_medium, p.url_square)
                     FROM observation_photos p WHERE p.inat_id = o.inat_id
                     ORDER BY p.photo_index ASC LIMIT 1) AS photo_url,
                    (SELECT GROUP_CONCAT(ph.phenology_stage, ',')
                     FROM observation_phenology ph WHERE ph.inat_id = o.inat_id) AS phenology,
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
                WHERE {where_sql}
                ORDER BY o.observed_on DESC, o.inat_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(100, limit)), max(0, offset)],
            ).fetchall()

            return {"total": total, "items": [dict(r) for r in rows]}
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
</style>
</head>
<body>
<header>
  <h1><span>plant-ag-enet</span> US Plant Ecology Explorer</h1>
  <nav>
    <button class="active" data-tab="overview">Overview</button>
    <button data-tab="species">Species</button>
    <button data-tab="taxa">Families &amp; Genera</button>
    <button data-tab="observations">Observations &amp; Photos</button>
  </nav>
</header>
<main>
  <section id="tab-overview"></section>
  <section id="tab-species" style="display:none"></section>
  <section id="tab-taxa" style="display:none"></section>
  <section id="tab-observations" style="display:none"></section>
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
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

let OVERVIEW = null;
let spState = { q:'', substrate:'', group:'', sort:'obs', offset:0, limit:50 };
let txState = { rank:'family', q:'', offset:0, limit:50 };
let obState = { q:'', substrate:'', phenology:'', state:'', has_notes:false, offset:0, limit:36 };

document.querySelectorAll('nav button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    ['overview','species','taxa','observations'].forEach(t => {
      document.getElementById('tab-'+t).style.display = (t === tab) ? '' : 'none';
    });
    if (tab === 'species') loadSpecies();
    if (tab === 'taxa') loadTaxa();
    if (tab === 'observations') loadObservations();
  });
});

async function api(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function closeModal() { document.getElementById('modal-bg').classList.remove('open'); }
function openModal(html) {
  document.getElementById('modal-content').innerHTML = html;
  document.getElementById('modal-bg').classList.add('open');
}

async function loadOverview() {
  OVERVIEW = await api('/api/overview');
  const o = OVERVIEW;
  const maxSub = Math.max(1, ...(o.top_substrates || []).map(x => x.cnt));
  const maxGrp = Math.max(1, ...(o.substrate_groups || []).map(x => x.cnt));
  document.getElementById('tab-overview').innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="lbl">US Plant Species</div><div class="val">${fmt(o.species,0)}</div><div class="sub">${fmt(o.species_synonyms,0)} synonyms</div></div>
      <div class="kpi"><div class="lbl">Observed Taxa</div><div class="val">${fmt(o.species_with_observations,0)}</div><div class="sub">${fmt(o.families_observed,0)} families · ${fmt(o.genera_observed,0)} genera</div></div>
      <div class="kpi"><div class="lbl">iNat Observations</div><div class="val">${fmt(o.observations,0)}</div><div class="sub">${fmt(o.observation_photos,0)} photos · ${fmt(o.observation_phenology,0)} phenology</div></div>
      <div class="kpi"><div class="lbl">gNATSGO Enriched</div><div class="val">${fmt(o.observation_gnatsgo,0)}</div><div class="sub">${fmt(o.gnatsgo_mapunits,0)} unique mapunits</div></div>
      <div class="kpi"><div class="lbl">Rainfall Enriched</div><div class="val">${fmt(o.observation_rainfall,0)}</div><div class="sub">${fmt(o.species_rainfall_phenology_stats,0)} species×pheno rows</div></div>
      <div class="kpi"><div class="lbl">Substrates Labeled</div><div class="val">${fmt(o.observation_substrates,0)}</div><div class="sub">${Object.entries(o.substrates_by_source||{}).map(([k,v])=>k+': '+fmt(v,0)).join(' · ')}</div></div>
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
        <h3 style="margin-top:0">Hierarchical Substrate Groups &amp; Weather Sources</h3>
        ${(o.substrate_groups||[]).map(r => `
          <div class="bar-row">
            <div>${badge(r.substrate_group, r.substrate_group)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(100*r.cnt/maxGrp).toFixed(1)}%"></div></div>
            <div style="text-align:right">${fmt(r.cnt,0)}</div>
          </div>`).join('')}
        <h4 style="margin:18px 0 8px">Rainfall Provenance</h4>
        <div>${(o.rainfall_by_source||[]).map(r => `<span class="pill">${esc(r.source)}: <b>${fmt(r.cnt,0)}</b></span>`).join('')}</div>
      </div>
    </div>`;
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
        <select id="sp-sort">
          <option value="obs">Sort: Most observations</option>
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
    document.getElementById('sp-sort').onchange = e => { spState.sort = e.target.value; spState.offset = 0; loadSpecies(); };
  }
  const qs = new URLSearchParams(spState);
  const data = await api('/api/species?' + qs.toString());
  document.getElementById('sp-table').innerHTML = `
    <div class="muted" style="margin-bottom:8px">${fmt(data.total,0)} species matched (click any row for full soil, substrate, rainfall &amp; photos)</div>
    <table>
      <thead><tr>
        <th>Species</th><th>Family</th><th>Obs</th><th>Dominant Substrate</th>
        <th>Specialist</th><th>Modal Soil / pH</th><th>Med Rain 30d / 365d</th>
      </tr></thead>
      <tbody>
        ${data.items.map(s => `
          <tr class="clickable" onclick="showSpecies('${esc(s.species_symbol)}')">
            <td><b><i>${esc(s.scientific_name)}</i></b><div class="muted" style="font-size:11px">${esc(s.common_name||'')} [${esc(s.species_symbol)}]</div></td>
            <td>${esc(s.family||'—')}</td>
            <td><b>${fmt(s.n_observations,0)}</b></td>
            <td>${badge(s.dominant_substrate_code, s.dominant_substrate_group)} <span class="muted" style="font-size:11px">${esc(s.dominant_substrate_group||'')}</span></td>
            <td>${fmt(s.substrate_specialist_score, 2)}</td>
            <td>${esc(s.modal_texture||'—')} ${s.median_ph!=null ? `<span class="pill">pH ${fmt(s.median_ph,1)}</span>` : ''}</td>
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
  openModal(`
    <div class="modal-hdr">
      <div>
        <h2 style="margin:0"><i>${esc(d.scientific_name)}</i> <span class="muted" style="font-weight:400">${esc(d.common_name||'')}</span></h2>
        <div class="muted" style="margin-top:4px">
          USDA: <b>${esc(d.species_symbol)}</b> · Family: <b>${esc(d.family||'—')}</b> · Genus: <b>${esc(d.genus||'—')}</b>
          · ${fmt(d.n_observations,0)} obs (${fmt(d.n_with_gnatsgo,0)} gNATSGO, ${fmt(d.n_with_notes_substrate,0)} notes, ${fmt(d.n_with_photo_substrate,0)} photos)
        </div>
      </div>
      <button class="close-btn" onclick="closeModal()">Close</button>
    </div>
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
        <h4 style="margin-top:0">gNATSGO Soil Profile (n=${fmt((d.gnatsgo_summary||{}).n_records||0,0)})</h4>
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
              <div><a href="${esc(o.url)}" target="_blank">#${o.inat_id}</a> · ${esc(o.observed_on||'')} · ${esc(o.state_code||'')}</div>
              <div>${o.photo_sub?'Photo:'+badge(o.photo_sub)+' ':''}${o.notes_sub?'Notes:'+badge(o.notes_sub)+' ':''}${o.gnatsgo_sub?'Soil:'+badge(o.gnatsgo_sub):''}</div>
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
            <div class="muted"><a href="${esc(o.url)}" target="_blank">#${o.inat_id}</a> · ${esc(o.observed_on||'')} · ${esc(o.state_code||'')}</div>
            <div>${o.photo_sub?'Photo:'+badge(o.photo_sub)+' ':''}${o.notes_sub?'Notes:'+badge(o.notes_sub)+' ':''}${o.gnatsgo_sub?'Soil:'+badge(o.gnatsgo_sub):''}</div>
            <div class="muted">${esc(o.phenology||'')}</div>
            ${o.muname?`<div class="muted">${esc(o.muname)}</div>`:''}
            ${o.precip_30d_mm!=null?`<div class="muted">Rain 30d/365d: ${fmt(o.precip_30d_mm,1)} / ${fmt(o.precip_365d_mm,0)} mm</div>`:''}
            ${o.description?`<div style="font-style:italic">"${esc(o.description.slice(0,120))}"</div>`:''}
          </div>
        </div>`).join('')}
    </div>
    <div class="pager">
      <button ${obState.offset<=0?'disabled':''} onclick="obState.offset=Math.max(0,obState.offset-obState.limit);loadObservations()">Prev</button>
      <span>${obState.offset+1}–${Math.min(data.total, obState.offset+data.items.length)} of ${fmt(data.total,0)}</span>
      <button ${obState.offset+obState.limit>=data.total?'disabled':''} onclick="obState.offset+=obState.limit;loadObservations()">Next</button>
    </div>`;
}

loadOverview();
</script>
</body>
</html>
"""


def make_handler(queries: ExplorerQueries) -> type[BaseHTTPRequestHandler]:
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

        def log_message(self, format: str, *args: Any) -> None:
            return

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
                if path == "/api/overview":
                    self._send_json(queries.get_overview())
                    return
                if path == "/api/species":
                    self._send_json(
                        queries.list_species(
                            q=_str("q"),
                            family=_str("family"),
                            genus=_str("genus"),
                            substrate=_str("substrate"),
                            group=_str("group"),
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
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ExplorerHandler


def serve_explorer(db: Database, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local read-only web explorer server."""
    db.init_db()
    queries = ExplorerQueries(db)
    server = ThreadingHTTPServer((host, port), make_handler(queries))
    print(f"plant-ag-enet explorer running at http://{host}:{port} (db={db.path})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down explorer server.", flush=True)
    finally:
        server.server_close()
