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
from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.substrate.gnatsgo_infer import infer_substrate_from_gnatsgo


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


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
ORDER BY c.comppct_r DESC, ch.hzdept_r ASC
""".strip()


@dataclass(slots=True)
class GnatsgoEnrichResult:
    processed: int
    enriched: int
    cache_hits: int
    no_coverage: int
    errors: int


class GnatsgoEnricher:
    """Batch enriches observations with NRCS gNATSGO/SSURGO soil data via Soil Data Access."""

    def __init__(
        self,
        db: Database,
        *,
        sda_url: str = NRCS_SDA_URL,
        min_interval_s: float = SDA_MIN_INTERVAL_S,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.sda_url = sda_url
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
        )
        self._last_req_ts = 0.0

    def query_point(self, lat: float, lon: float) -> dict[str, Any] | None:
        """Query NRCS SDA for the gNATSGO mapunit and surface soil properties at (lat, lon)."""
        sql = build_sda_point_sql(lon=lon, lat=lat)
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()

            try:
                resp = self._session.post(
                    self.sda_url,
                    json={"query": sql, "format": "JSON+COLUMNNAME"},
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 1.5)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                table = payload.get("Table")
                if not table or len(table) < 2:
                    return None
                headers = table[0]
                values = table[1]
                raw = dict(zip(headers, values))
                return {
                    "mukey": str(raw["mukey"]),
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
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        return None

    def enrich_batch(
        self,
        *,
        limit: int = 100,
        include_obscured: bool = False,
        infer_substrate: bool = True,
    ) -> GnatsgoEnrichResult:
        """Enrich up to `limit` unenriched observations with gNATSGO soil records."""
        obscured_filter = "" if include_obscured else "AND o.obscured = 0"
        with self.db.session() as conn:
            rows = conn.execute(
                f"""
                SELECT o.inat_id, o.latitude, o.longitude, o.obscured
                FROM observations o
                WHERE o.latitude IS NOT NULL
                  AND o.longitude IS NOT NULL
                  {obscured_filter}
                  AND NOT EXISTS (
                      SELECT 1 FROM observation_gnatsgo g WHERE g.inat_id = o.inat_id
                  )
                ORDER BY o.inat_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        processed = 0
        enriched = 0
        cache_hits = 0
        no_coverage = 0
        errors = 0

        for row in rows:
            processed += 1
            inat_id = int(row["inat_id"])
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            obscured = int(row["obscured"])
            lat_key = round(lat, GNATSGO_COORD_DECIMALS)
            lon_key = round(lon, GNATSGO_COORD_DECIMALS)
            now = utc_now_iso()

            with self.db.session() as conn:
                cached = conn.execute(
                    "SELECT mukey FROM gnatsgo_point_cache WHERE lat_key = ? AND lon_key = ?",
                    (lat_key, lon_key),
                ).fetchone()

            soil: dict[str, Any] | None = None
            mukey: str | None = None

            if cached is not None:
                cache_hits += 1
                mukey = cached["mukey"]
                if mukey is not None:
                    with self.db.session() as conn:
                        mu_row = conn.execute(
                            "SELECT * FROM gnatsgo_mapunits WHERE mukey = ?", (mukey,)
                        ).fetchone()
                        if mu_row:
                            soil = dict(mu_row)
            else:
                try:
                    soil = self.query_point(lat=lat, lon=lon)
                except (requests.RequestException, ValueError, KeyError) as exc:
                    logger.warning("gNATSGO lookup failed for inat_id=%s: %s", inat_id, exc)
                    errors += 1
                    continue

                mukey = soil["mukey"] if soil else None
                with self.db.session() as conn:
                    if soil is not None:
                        conn.execute(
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
                            {**soil, "fetched_at": now},
                        )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO gnatsgo_point_cache (lat_key, lon_key, mukey, fetched_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (lat_key, lon_key, mukey, now),
                    )

            status = "ok" if mukey is not None else "no_coverage"
            with self.db.session() as conn:
                conn.execute(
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
                    (inat_id, mukey, obscured, status, now),
                )

                if soil is not None and infer_substrate:
                    inf = infer_substrate_from_gnatsgo(soil)
                    conn.execute(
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
                        (
                            inat_id,
                            inf.primary_code.value,
                            inf.primary_code.group.value,
                            inf.secondary_code.value if inf.secondary_code else None,
                            inf.confidence,
                            inf.rationale,
                            now,
                        ),
                    )

            if mukey is not None:
                enriched += 1
            else:
                no_coverage += 1

        return GnatsgoEnrichResult(
            processed=processed,
            enriched=enriched,
            cache_hits=cache_hits,
            no_coverage=no_coverage,
            errors=errors,
        )
