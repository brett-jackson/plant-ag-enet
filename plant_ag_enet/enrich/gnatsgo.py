"""NRCS Soil Data Access (SDA) client for live gNATSGO / SSURGO soil enrichment."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

from plant_ag_enet.config import (
    GNATSGO_COORD_DECIMALS,
    NRCS_SDA_URL,
    SDA_MIN_INTERVAL_S,
    USER_AGENT,
)
from plant_ag_enet.db.schema import PENDING_SOIL, Database, clear_pending_bits, utc_now_iso
from plant_ag_enet.enrich.gnatsgo_cog import (
    GnatsgoCogSampler,
    is_coarse_or_placeholder_mapunit,
)
from plant_ag_enet.substrate.gnatsgo_infer import infer_substrate_from_gnatsgo


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


_MINERAL_HORIZON_ORDER_SQL = """
CASE
    WHEN COALESCE(c.taxorder, '') = 'Histosols' THEN 0
    WHEN (ch.hzname IS NULL OR UPPER(LTRIM(ch.hzname)) NOT LIKE 'O%')
         AND COALESCE(ch.om_r, 0) < 30
         AND (ch.sandtotal_r IS NOT NULL OR ch.claytotal_r IS NOT NULL)
         THEN 0
    WHEN (ch.hzname IS NULL OR UPPER(LTRIM(ch.hzname)) NOT LIKE 'O%')
         AND COALESCE(ch.om_r, 0) < 30
         THEN 1
    ELSE 2
END ASC,
ch.hzdept_r ASC
""".strip()


def build_sda_point_sql(lon: float, lat: float) -> str:
    """Build an NRCS SDA SQL query retrieving dominant component + surface horizon at (lon, lat)."""
    return f"""
SELECT TOP 1
    m.mukey,
    m.musym,
    m.muname,
    c.compname,
    c.comppct_r,
    c.taxorder,
    c.taxsuborder,
    c.taxgrtgroup,
    c.taxclname,
    c.geomdesc,
    (SELECT TOP 1 pm.pmkind
     FROM copmgrp pmg
     INNER JOIN copm pm ON pm.copmgrpkey = pmg.copmgrpkey
     WHERE pmg.cokey = c.cokey AND pmg.rvindicator = 'Yes') AS pmkind,
    (SELECT TOP 1 pm.pmorigin
     FROM copmgrp pmg
     INNER JOIN copm pm ON pm.copmgrpkey = pmg.copmgrpkey
     WHERE pmg.cokey = c.cokey AND pmg.rvindicator = 'Yes') AS pmorigin,
    mu.drclassdcd,
    mu.hydgrpdcd,
    mu.flodfreqdcd,
    mu.pondfreqprs,
    mu.slopegraddcp,
    mu.aws025wta,
    mu.aws0100wta,
    mu.brockdepmin,
    mu.wtdepannmin,
    (SELECT TOP 1 tg.texdesc
     FROM chtexturegrp tg
     WHERE tg.chkey = ch.chkey AND tg.rvindicator = 'Yes') AS texture_desc,
    ch.sandtotal_r,
    ch.silttotal_r,
    ch.claytotal_r,
    ch.om_r,
    ch.ph1to1h2o_r,
    (SELECT SUM(f.fragvol_r)
     FROM chfrags f
     WHERE f.chkey = ch.chkey) AS rock_frag_vol_pct
FROM SDA_Get_Mukey_from_intersection_with_WktWgs84('point({lon:.6f} {lat:.6f})') k
INNER JOIN mapunit m ON m.mukey = k.mukey
LEFT JOIN muaggatt mu ON mu.mukey = m.mukey
LEFT JOIN component c ON c.mukey = m.mukey AND c.majcompflag = 'Yes'
LEFT JOIN chorizon ch ON ch.cokey = c.cokey
ORDER BY c.comppct_r DESC, {_MINERAL_HORIZON_ORDER_SQL}
""".strip()


def build_sda_mukeys_batch_sql(points: list[tuple[int, float, float]]) -> str:
    """Build a single NRCS SDA SQL query resolving mukeys for up to ~25 (idx, lon, lat) points."""
    values_sql = ",\n".join(
        f"({idx}, 'POINT({lon:.6f} {lat:.6f})')" for idx, lon, lat in points
    )
    return f"""
SELECT p.idx, m.mukey
FROM (VALUES
{values_sql}
) AS p(idx, wkt)
OUTER APPLY SDA_Get_Mukey_from_intersection_with_WktWgs84(p.wkt) AS m
""".strip()


def build_sda_mapunits_batch_sql(mukeys: list[str]) -> str:
    """Build a single NRCS SDA SQL query fetching dominant component + surface horizon for many mukeys."""
    quoted = ",".join("'" + str(m).replace("'", "") + "'" for m in mukeys)
    return f"""
WITH ranked AS (
    SELECT
        m.mukey,
        l.areasymbol,
        m.musym,
        m.muname,
        c.compname,
        c.comppct_r,
        c.taxorder,
        c.taxsuborder,
        c.taxgrtgroup,
        c.taxclname,
        c.geomdesc,
        c.cokey,
        mu.drclassdcd,
        mu.hydgrpdcd,
        mu.flodfreqdcd,
        mu.pondfreqprs,
        mu.slopegraddcp,
        mu.aws025wta,
        mu.aws0100wta,
        mu.brockdepmin,
        mu.wtdepannmin,
        ch.chkey,
        ch.sandtotal_r,
        ch.silttotal_r,
        ch.claytotal_r,
        ch.om_r,
        ch.ph1to1h2o_r,
        ROW_NUMBER() OVER (PARTITION BY m.mukey ORDER BY c.comppct_r DESC, {_MINERAL_HORIZON_ORDER_SQL}) AS rn
    FROM mapunit m
    LEFT JOIN legend l ON l.lkey = m.lkey
    LEFT JOIN muaggatt mu ON mu.mukey = m.mukey
    LEFT JOIN component c ON c.mukey = m.mukey AND c.majcompflag = 'Yes'
    LEFT JOIN chorizon ch ON ch.cokey = c.cokey
    WHERE m.mukey IN ({quoted})
)
SELECT
    r.mukey,
    r.areasymbol,
    r.musym,
    r.muname,
    r.compname,
    r.comppct_r,
    r.taxorder,
    r.taxsuborder,
    r.taxgrtgroup,
    r.taxclname,
    r.geomdesc,
    (SELECT TOP 1 pm.pmkind
     FROM copmgrp pmg
     INNER JOIN copm pm ON pm.copmgrpkey = pmg.copmgrpkey
     WHERE pmg.cokey = r.cokey AND pmg.rvindicator = 'Yes') AS pmkind,
    (SELECT TOP 1 pm.pmorigin
     FROM copmgrp pmg
     INNER JOIN copm pm ON pm.copmgrpkey = pmg.copmgrpkey
     WHERE pmg.cokey = r.cokey AND pmg.rvindicator = 'Yes') AS pmorigin,
    r.drclassdcd,
    r.hydgrpdcd,
    r.flodfreqdcd,
    r.pondfreqprs,
    r.slopegraddcp,
    r.aws025wta,
    r.aws0100wta,
    r.brockdepmin,
    r.wtdepannmin,
    (SELECT TOP 1 tg.texdesc
     FROM chtexturegrp tg
     WHERE tg.chkey = r.chkey AND tg.rvindicator = 'Yes') AS texture_desc,
    r.sandtotal_r,
    r.silttotal_r,
    r.claytotal_r,
    r.om_r,
    r.ph1to1h2o_r,
    (SELECT SUM(f.fragvol_r)
     FROM chfrags f
     WHERE f.chkey = r.chkey) AS rock_frag_vol_pct
FROM ranked r
WHERE r.rn = 1
""".strip()


def _parse_soil_row(headers: list[str], values: list[Any]) -> dict[str, Any]:
    raw = dict(zip(headers, values, strict=False))
    return {
        "mukey": str(raw["mukey"]),
        "areasymbol": raw.get("areasymbol"),
        "musym": raw.get("musym"),
        "muname": raw.get("muname"),
        "compname": raw.get("compname"),
        "comppct_r": _to_float(raw.get("comppct_r")),
        "taxorder": raw.get("taxorder"),
        "taxsuborder": raw.get("taxsuborder"),
        "taxgrtgroup": raw.get("taxgrtgroup"),
        "taxclname": raw.get("taxclname"),
        "geomdesc": raw.get("geomdesc"),
        "pmkind": raw.get("pmkind"),
        "pmorigin": raw.get("pmorigin"),
        "drclassdcd": raw.get("drclassdcd"),
        "hydgrpdcd": raw.get("hydgrpdcd"),
        "flodfreqdcd": raw.get("flodfreqdcd"),
        "pondfreqprs": _to_float(raw.get("pondfreqprs")),
        "slope_pct": _to_float(raw.get("slopegraddcp")),
        "aws_0_25cm": _to_float(raw.get("aws025wta")),
        "aws_0_100cm": _to_float(raw.get("aws0100wta")),
        "bedrock_depth_cm": _to_float(raw.get("brockdepmin")),
        "water_table_depth_cm": _to_float(raw.get("wtdepannmin")),
        "texture_desc": raw.get("texture_desc"),
        "sand_pct": _to_float(raw.get("sandtotal_r")),
        "silt_pct": _to_float(raw.get("silttotal_r")),
        "clay_pct": _to_float(raw.get("claytotal_r")),
        "organic_matter_pct": _to_float(raw.get("om_r")),
        "ph_h2o": _to_float(raw.get("ph1to1h2o_r")),
        "rock_frag_vol_pct": _to_float(raw.get("rock_frag_vol_pct")),
    }


@dataclass(slots=True)
class GnatsgoEnrichResult:
    processed: int
    enriched: int
    cache_hits: int
    no_coverage: int
    errors: int
    cog_hits: int = 0
    cog_fallbacks: int = 0


class GnatsgoEnricher:
    """Batch enriches observations with 10 m gNATSGO COG + live NRCS SDA fallback."""

    def __init__(
        self,
        db: Database,
        *,
        sda_url: str = NRCS_SDA_URL,
        min_interval_s: float = SDA_MIN_INTERVAL_S,
        timeout: int = 30,
        max_retries: int = 3,
        use_cog: bool = True,
        cog_sampler: GnatsgoCogSampler | None = None,
    ) -> None:
        self.db = db
        self.sda_url = sda_url
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cog = bool(use_cog)
        self._cog_sampler = cog_sampler
        self._cog_explicit = cog_sampler is not None
        self._coarse_or_retired_mukeys: set[str] = set()
        self._known_mukeys: set[str] = set()
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
        )
        self._last_req_ts = 0.0

    def _post_sda(self, sql: str, *, fmt: str = "JSON+COLUMNNAME") -> list[list[Any]]:
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()

            try:
                resp = self._session.post(
                    self.sda_url,
                    json={"query": sql, "format": fmt},
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 1.5)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                return payload.get("Table") or []
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        return []

    def query_point(self, lat: float, lon: float) -> dict[str, Any] | None:
        """Query NRCS SDA for the gNATSGO mapunit and surface soil properties at (lat, lon)."""
        table = self._post_sda(build_sda_point_sql(lon=lon, lat=lat))
        if not table or len(table) < 2:
            return None
        return _parse_soil_row(table[0], table[1])

    def fetch_mapunits_batch(self, mukeys: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch dominant component + mineral surface horizon attributes for a batch of mukeys."""
        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(mukeys), 50):
            chunk = mukeys[i : i + 50]
            mu_table = self._post_sda(build_sda_mapunits_batch_sql(chunk))
            if mu_table and len(mu_table) >= 2:
                headers = mu_table[0]
                for vals in mu_table[1:]:
                    parsed = _parse_soil_row(headers, vals)
                    out[parsed["mukey"]] = parsed
        return out

    def _check_mukeys_in_db(self, candidate_mukeys: set[str]) -> set[str]:
        """Check only the candidate mukeys via PK lookup instead of scanning all 100k+ mapunits."""
        unchecked = [mk for mk in candidate_mukeys if mk and mk not in self._known_mukeys and mk not in self._coarse_or_retired_mukeys]
        if unchecked:
            with self.db.read_session() as conn:
                for i in range(0, len(unchecked), 200):
                    ch = unchecked[i : i + 200]
                    qm = ",".join("?" for _ in ch)
                    for r in conn.execute(
                        f"SELECT mukey, musym, muname FROM gnatsgo_mapunits WHERE mukey IN ({qm})",
                        ch,
                    ).fetchall():
                        mk = str(r["mukey"])
                        self._known_mukeys.add(mk)
                        if is_coarse_or_placeholder_mapunit(dict(r)):
                            self._coarse_or_retired_mukeys.add(mk)
        return {mk for mk in candidate_mukeys if mk in self._known_mukeys}

    def query_points_batch(
        self,
        coords: list[tuple[float, float]],
        *,
        known_mukeys: set[str] | None = None,
    ) -> tuple[dict[tuple[float, float], str | None], dict[str, dict[str, Any]]]:
        """Resolve mukeys + new mapunit attributes for up to ~25 (lat, lon) pairs in 1–2 SQL POSTs."""
        if not coords:
            return ({}, {})
        pts = [(i, lon, lat) for i, (lat, lon) in enumerate(coords)]
        table = self._post_sda(build_sda_mukeys_batch_sql(pts), fmt="JSON")
        mukey_by_coord: dict[tuple[float, float], str | None] = {c: None for c in coords}
        returned_mukeys: set[str] = set()
        for row in table:
            if len(row) < 2:
                continue
            try:
                idx = int(row[0])
            except (TypeError, ValueError):
                continue
            mk = str(row[1]).strip() if row[1] not in (None, "") else None
            if 0 <= idx < len(coords) and mukey_by_coord[coords[idx]] is None:
                mukey_by_coord[coords[idx]] = mk
                if mk:
                    returned_mukeys.add(mk)

        known = set(known_mukeys) if known_mukeys is not None else set()
        if returned_mukeys:
            known |= self._check_mukeys_in_db(returned_mukeys)
        needed_mukeys = {mk for mk in returned_mukeys if mk not in known}

        new_soils: dict[str, dict[str, Any]] = {}
        if needed_mukeys:
            mu_list = sorted(needed_mukeys)
            for i in range(0, len(mu_list), 50):
                chunk = mu_list[i : i + 50]
                mu_table = self._post_sda(build_sda_mapunits_batch_sql(chunk))
                if mu_table and len(mu_table) >= 2:
                    headers = mu_table[0]
                    for vals in mu_table[1:]:
                        parsed = _parse_soil_row(headers, vals)
                        new_soils[parsed["mukey"]] = parsed
        return (mukey_by_coord, new_soils)

    def enrich_batch(
        self,
        *,
        limit: int = 100,
        include_obscured: bool = False,
        infer_substrate: bool = True,
        spatial_batch_size: int = 25,
    ) -> GnatsgoEnrichResult:
        """Enrich up to `limit` unenriched observations with gNATSGO soil records (batched SQL)."""
        obscured_filter = "" if include_obscured else "AND o.obscured = 0"
        pending_filter = (
            "AND o.pending_mask IS NOT NULL AND (o.pending_mask & 1) != 0"
            if not include_obscured
            else ""
        )
        with self.db.read_session() as conn:
            rows = conn.execute(
                f"""
                SELECT o.inat_id, o.latitude, o.longitude, o.obscured
                FROM observations o
                WHERE o.latitude IS NOT NULL
                  AND o.longitude IS NOT NULL
                  {obscured_filter}
                  {pending_filter}
                  AND NOT EXISTS (
                      SELECT 1 FROM observation_gnatsgo g WHERE g.inat_id = o.inat_id
                  )
                ORDER BY o.inat_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        if not rows:
            return GnatsgoEnrichResult(0, 0, 0, 0, 0)

        use_batched_sql = (
            spatial_batch_size > 1
            and "query_point" not in self.__dict__
            and type(self).query_point is GnatsgoEnricher.query_point
        )
        use_cog_now = self.use_cog and (
            self._cog_explicit
            or (
                use_batched_sql
                and "_post_sda" not in self.__dict__
                and type(self)._post_sda is GnatsgoEnricher._post_sda
            )
        )

        coord_keys = sorted(
            {
                (
                    round(float(r["latitude"]), GNATSGO_COORD_DECIMALS),
                    round(float(r["longitude"]), GNATSGO_COORD_DECIMALS),
                )
                for r in rows
            }
        )
        point_cache: dict[tuple[float, float], str | None] = {}
        cached_hit_keys: set[tuple[float, float]] = set()
        soil_by_mukey: dict[str, dict[str, Any]] = {}

        with self.db.read_session() as conn:
            for lk, lonk in coord_keys:
                c = conn.execute(
                    "SELECT mukey FROM gnatsgo_point_cache WHERE lat_key = ? AND lon_key = ?",
                    (lk, lonk),
                ).fetchone()
                if c is not None:
                    cached_hit_keys.add((lk, lonk))
                    point_cache[(lk, lonk)] = c["mukey"]

        known_mukeys: set[str] = self._known_mukeys

        uncached_keys = [ck for ck in coord_keys if ck not in cached_hit_keys]
        errors = 0
        cog_hits = 0
        cog_fallbacks = 0
        now = utc_now_iso()
        new_soils_to_persist: dict[str, dict[str, Any]] = {}
        new_points_to_persist: dict[tuple[float, float], str | None] = {}

        sda_keys = list(uncached_keys)
        if uncached_keys and use_cog_now:
            try:
                if self._cog_sampler is None:
                    self._cog_sampler = GnatsgoCogSampler(timeout=self.timeout)
                cog_results = self._cog_sampler.sample_points_batch(uncached_keys)
                cog_candidates: dict[tuple[float, float], str] = {}
                fallback_keys: list[tuple[float, float]] = []

                for ck in uncached_keys:
                    cres = cog_results.get(ck)
                    if (
                        cres is not None
                        and cres.is_interior
                        and cres.mukey is not None
                        and cres.mukey not in self._coarse_or_retired_mukeys
                    ):
                        cog_candidates[ck] = cres.mukey
                    else:
                        fallback_keys.append(ck)

                # Check only the <=250 candidate mukeys via PK lookup (avoid 100k-row full scan)
                cand_mukeys = set(cog_candidates.values())
                if cand_mukeys:
                    self._check_mukeys_in_db(cand_mukeys)
                    # Filter out any newly discovered coarse/placeholder mapunits
                    for ck in list(cog_candidates.keys()):
                        if cog_candidates[ck] in self._coarse_or_retired_mukeys:
                            cog_candidates.pop(ck)
                            fallback_keys.append(ck)

                # Fetch soil attributes for unseen COG mukeys in batched tabular SQL (no spatial WKT!)
                unseen_cog_mus = sorted(
                    {mk for mk in cog_candidates.values() if mk not in known_mukeys}
                )
                if unseen_cog_mus:
                    fetched_soils = self.fetch_mapunits_batch(unseen_cog_mus)
                    for mk in unseen_cog_mus:
                        soil = fetched_soils.get(mk)
                        if soil is None or is_coarse_or_placeholder_mapunit(soil):
                            # Retired 2020 mukey or coarse STATSGO2 ('US') -> verify live via vector SDA
                            self._coarse_or_retired_mukeys.add(mk)
                        else:
                            new_soils_to_persist[mk] = soil
                            known_mukeys.add(mk)

                for ck, mk in cog_candidates.items():
                    if mk in self._coarse_or_retired_mukeys:
                        fallback_keys.append(ck)
                    else:
                        new_points_to_persist[ck] = mk
                        point_cache[ck] = mk
                        cog_hits += 1

                cog_fallbacks = len(fallback_keys)
                sda_keys = fallback_keys
            except Exception as exc:  # noqa: BLE001
                logger.warning("gNATSGO COG sampling failed (%d pts), falling back to SDA: %s", len(uncached_keys), exc)
                sda_keys = list(uncached_keys)

        if sda_keys:
            if use_batched_sql:
                for i in range(0, len(sda_keys), spatial_batch_size):
                    chunk = sda_keys[i : i + spatial_batch_size]
                    try:
                        mk_map, new_soils = self.query_points_batch(chunk, known_mukeys=known_mukeys)
                        new_points_to_persist.update(mk_map)
                        point_cache.update(mk_map)
                        new_soils_to_persist.update(new_soils)
                        known_mukeys.update(new_soils.keys())
                    except (requests.RequestException, ValueError, KeyError) as exc:
                        logger.warning("gNATSGO batch SQL failed (%d pts), falling back per-point: %s", len(chunk), exc)
                        for lat_k, lon_k in chunk:
                            try:
                                s = self.query_point(lat=lat_k, lon=lon_k)
                                mk = s["mukey"] if s else None
                                new_points_to_persist[(lat_k, lon_k)] = mk
                                point_cache[(lat_k, lon_k)] = mk
                                if s:
                                    new_soils_to_persist[s["mukey"]] = s
                                    known_mukeys.add(s["mukey"])
                            except (requests.RequestException, ValueError, KeyError) as exc2:
                                logger.warning("gNATSGO point lookup failed for (%s,%s): %s", lat_k, lon_k, exc2)
                                errors += 1
            else:
                for lat_k, lon_k in sda_keys:
                    try:
                        s = self.query_point(lat=lat_k, lon=lon_k)
                        mk = s["mukey"] if s else None
                        new_points_to_persist[(lat_k, lon_k)] = mk
                        point_cache[(lat_k, lon_k)] = mk
                        if s:
                            new_soils_to_persist[s["mukey"]] = s
                    except (requests.RequestException, ValueError, KeyError) as exc:
                        logger.warning("gNATSGO lookup failed for (%s,%s): %s", lat_k, lon_k, exc)
                        errors += 1

        processed = len(rows)
        enriched = 0
        cache_hits = 0
        no_coverage = 0

        with self.db.session() as conn:
            if new_soils_to_persist:
                conn.executemany(
                    """
                    INSERT INTO gnatsgo_mapunits (
                        mukey, musym, muname, compname, comppct_r,
                        taxorder, taxsuborder, taxgrtgroup, taxclname, geomdesc,
                        pmkind, pmorigin, drclassdcd, hydgrpdcd, flodfreqdcd,
                        pondfreqprs, slope_pct, aws_0_25cm, aws_0_100cm,
                        bedrock_depth_cm, water_table_depth_cm, texture_desc,
                        sand_pct, silt_pct, clay_pct, organic_matter_pct,
                        ph_h2o, rock_frag_vol_pct, fetched_at
                    )
                    VALUES (
                        :mukey, :musym, :muname, :compname, :comppct_r,
                        :taxorder, :taxsuborder, :taxgrtgroup, :taxclname, :geomdesc,
                        :pmkind, :pmorigin, :drclassdcd, :hydgrpdcd, :flodfreqdcd,
                        :pondfreqprs, :slope_pct, :aws_0_25cm, :aws_0_100cm,
                        :bedrock_depth_cm, :water_table_depth_cm, :texture_desc,
                        :sand_pct, :silt_pct, :clay_pct, :organic_matter_pct,
                        :ph_h2o, :rock_frag_vol_pct, :fetched_at
                    )
                    ON CONFLICT(mukey) DO UPDATE SET
                        muname = excluded.muname,
                        texture_desc = excluded.texture_desc,
                        fetched_at = excluded.fetched_at
                    """,
                    [{**s, "fetched_at": now} for s in new_soils_to_persist.values()],
                )
            if new_points_to_persist:
                conn.executemany(
                    "INSERT OR REPLACE INTO gnatsgo_point_cache (lat_key, lon_key, mukey, fetched_at) VALUES (?, ?, ?, ?)",
                    [(lk, lonk, mk, now) for (lk, lonk), mk in new_points_to_persist.items()],
                )

            needed_for_infer = {mk for mk in point_cache.values() if mk}
            soil_by_mukey.update(new_soils_to_persist)
            missing_mem = [mk for mk in needed_for_infer if mk not in soil_by_mukey]
            for i in range(0, len(missing_mem), 200):
                ch = missing_mem[i : i + 200]
                qm = ",".join("?" for _ in ch)
                for mu_row in conn.execute(f"SELECT * FROM gnatsgo_mapunits WHERE mukey IN ({qm})", ch).fetchall():
                    soil_by_mukey[str(mu_row["mukey"])] = dict(mu_row)

            obs_gnatsgo_rows: list[tuple[Any, ...]] = []
            sub_rows: list[tuple[Any, ...]] = []
            for row in rows:
                inat_id = int(row["inat_id"])
                lat_k = round(float(row["latitude"]), GNATSGO_COORD_DECIMALS)
                lon_k = round(float(row["longitude"]), GNATSGO_COORD_DECIMALS)
                if (lat_k, lon_k) not in point_cache:
                    continue
                if (lat_k, lon_k) in cached_hit_keys:
                    cache_hits += 1
                mukey = point_cache[(lat_k, lon_k)]
                status = "ok" if mukey is not None else "no_coverage"
                obs_gnatsgo_rows.append((inat_id, mukey, int(row["obscured"]), status, now))
                if mukey is not None:
                    enriched += 1
                    soil = soil_by_mukey.get(mukey)
                    if soil is not None and infer_substrate:
                        inf = infer_substrate_from_gnatsgo(soil)
                        sub_rows.append(
                            (
                                inat_id,
                                inf.primary_code.value,
                                inf.primary_code.group.value,
                                inf.secondary_code.value if inf.secondary_code else None,
                                inf.confidence,
                                None,
                                now,
                            )
                        )
                else:
                    no_coverage += 1

            if obs_gnatsgo_rows:
                conn.executemany(
                    """
                    INSERT INTO observation_gnatsgo (
                        inat_id, mukey, is_obscured_coord, status, enriched_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(inat_id) DO UPDATE SET
                        mukey = excluded.mukey,
                        status = excluded.status,
                        enriched_at = excluded.enriched_at
                    """,
                    obs_gnatsgo_rows,
                )
                clear_pending_bits(conn, [int(r[0]) for r in obs_gnatsgo_rows], PENDING_SOIL)
            if sub_rows:
                conn.executemany(
                    """
                    INSERT INTO observation_substrates (
                        inat_id, source, substrate_code, substrate_group,
                        secondary_code, confidence, model_name, evidence_text,
                        photo_id, classified_at
                    )
                    VALUES (?, 'gnatsgo_inferred', ?, ?, ?, ?, 'gnatsgo-rules-v1', ?, 0, ?)
                    ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                        substrate_code = excluded.substrate_code,
                        substrate_group = excluded.substrate_group,
                        secondary_code = excluded.secondary_code,
                        confidence = excluded.confidence,
                        evidence_text = excluded.evidence_text,
                        classified_at = excluded.classified_at
                    """,
                    sub_rows,
                )

        return GnatsgoEnrichResult(
            processed=processed,
            enriched=enriched,
            cache_hits=cache_hits,
            no_coverage=no_coverage,
            errors=errors,
            cog_hits=cog_hits,
            cog_fallbacks=cog_fallbacks,
        )

    def refresh_o_horizon_mapunits(
        self,
        *,
        chunk_size: int = 80,
        re_infer_substrates: bool = True,
    ) -> dict[str, int]:
        """Re-fetch cached non-Histosol O-horizon mapunits using mineral surface horizon selection."""
        self.db.init_db()
        with self.db.session() as conn:
            target_mukeys = [
                str(r["mukey"])
                for r in conn.execute(
                    """
                    SELECT mukey
                    FROM gnatsgo_mapunits
                    WHERE COALESCE(taxorder, '') != 'Histosols'
                      AND (
                          organic_matter_pct >= 30.0
                          OR LOWER(COALESCE(texture_desc, '')) LIKE '%decomposed plant material%'
                      )
                    ORDER BY mukey
                    """
                ).fetchall()
            ]
        if not target_mukeys:
            return {"candidates": 0, "updated_mapunits": 0, "updated_substrates": 0, "errors": 0}

        updated_soils: dict[str, dict[str, Any]] = {}
        errors = 0
        for start in range(0, len(target_mukeys), max(1, chunk_size)):
            batch = target_mukeys[start : start + max(1, chunk_size)]
            try:
                fetched = self.fetch_mapunits_batch(batch)
                updated_soils.update(fetched)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed refreshing O-horizon mukey chunk (%d..%d): %s", start, start + len(batch), exc)
                errors += len(batch)

        now = utc_now_iso()
        updated_sub = 0
        with self.db.session() as conn:
            if updated_soils:
                conn.executemany(
                    """
                    INSERT INTO gnatsgo_mapunits (
                        mukey, musym, muname, compname, comppct_r,
                        taxorder, taxsuborder, taxgrtgroup, taxclname, geomdesc,
                        pmkind, pmorigin, drclassdcd, hydgrpdcd, flodfreqdcd,
                        pondfreqprs, slope_pct, aws_0_25cm, aws_0_100cm,
                        bedrock_depth_cm, water_table_depth_cm, texture_desc,
                        sand_pct, silt_pct, clay_pct, organic_matter_pct,
                        ph_h2o, rock_frag_vol_pct, fetched_at
                    )
                    VALUES (
                        :mukey, :musym, :muname, :compname, :comppct_r,
                        :taxorder, :taxsuborder, :taxgrtgroup, :taxclname, :geomdesc,
                        :pmkind, :pmorigin, :drclassdcd, :hydgrpdcd, :flodfreqdcd,
                        :pondfreqprs, :slope_pct, :aws_0_25cm, :aws_0_100cm,
                        :bedrock_depth_cm, :water_table_depth_cm, :texture_desc,
                        :sand_pct, :silt_pct, :clay_pct, :organic_matter_pct,
                        :ph_h2o, :rock_frag_vol_pct, :fetched_at
                    )
                    ON CONFLICT(mukey) DO UPDATE SET
                        muname = excluded.muname,
                        compname = excluded.compname,
                        taxorder = excluded.taxorder,
                        texture_desc = excluded.texture_desc,
                        sand_pct = excluded.sand_pct,
                        silt_pct = excluded.silt_pct,
                        clay_pct = excluded.clay_pct,
                        organic_matter_pct = excluded.organic_matter_pct,
                        ph_h2o = excluded.ph_h2o,
                        rock_frag_vol_pct = excluded.rock_frag_vol_pct,
                        fetched_at = excluded.fetched_at
                    """,
                    [{**s, "fetched_at": now} for s in updated_soils.values()],
                )

            if re_infer_substrates and updated_soils:
                mu_keys = list(updated_soils.keys())
                sub_rows: list[tuple[Any, ...]] = []
                for i in range(0, len(mu_keys), 500):
                    chunk = mu_keys[i : i + 500]
                    qm = ",".join("?" for _ in chunk)
                    obs_rows = conn.execute(
                        f"SELECT inat_id, mukey FROM observation_gnatsgo WHERE status = 'ok' AND mukey IN ({qm})",
                        chunk,
                    ).fetchall()
                    for r in obs_rows:
                        soil = updated_soils.get(str(r["mukey"]))
                        if soil is None:
                            continue
                        inf = infer_substrate_from_gnatsgo(soil)
                        sub_rows.append(
                            (
                                int(r["inat_id"]),
                                inf.primary_code.value,
                                inf.primary_code.group.value,
                                inf.secondary_code.value if inf.secondary_code else None,
                                inf.confidence,
                                None,
                                now,
                            )
                        )
                if sub_rows:
                    conn.executemany(
                        """
                        INSERT INTO observation_substrates (
                            inat_id, source, substrate_code, substrate_group,
                            secondary_code, confidence, model_name, evidence_text,
                            photo_id, classified_at
                        )
                        VALUES (?, 'gnatsgo_inferred', ?, ?, ?, ?, 'gnatsgo-rules-v1', ?, 0, ?)
                        ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                            substrate_code = excluded.substrate_code,
                            substrate_group = excluded.substrate_group,
                            secondary_code = excluded.secondary_code,
                            confidence = excluded.confidence,
                            evidence_text = excluded.evidence_text,
                            classified_at = excluded.classified_at
                        """,
                        sub_rows,
                    )
                    updated_sub = len(sub_rows)

        return {
            "candidates": len(target_mukeys),
            "updated_mapunits": len(updated_soils),
            "updated_substrates": updated_sub,
            "errors": errors,
        }
