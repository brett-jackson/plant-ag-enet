"""Resumable ingestor for BLM Terrestrial AIM (`TerrADat`) plots & species indicators.

Queries BLM's public ArcGIS FeatureServers (US Public Domain, no API key):
  - Plot & surface cover: `BLM_Natl_AIM_TerrADat_Hub/FeatureServer/0`
  - Species cover (USDA PLANTS codes): `BLM_Natl_AIM_Terrestrial_Species_Indicators_Public/FeatureServer/6`

Produces exact-GPS plant occurrences paired with direct `field_measured`
substrate classifications derived from Line-Point Intercept (LPI) ground-surface
cover (`AH_RockCover`, `BareSoilCover`, `AH_TotalLitterCover`, `AH_DuffCover`,
`AH_MossCover`, `AH_WaterCover`) + NRCS Ecological Site Name (`EcolSiteName`).
"""

from __future__ import annotations

import logging
import re
import time
from datetime import UTC, datetime
from typing import Any

import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database, make_external_obs_id, utc_now_iso
from plant_ag_enet.ingest.common import (
    ExternalIngestResult,
    SpeciesMatcher,
    normalize_state_code,
)
from plant_ag_enet.taxonomy import SubstrateCode

logger = logging.getLogger(__name__)

BLM_AIM_PLOTS_URL = (
    "https://services1.arcgis.com/KbxwQRRfWyEYLgp4/arcgis/rest/services/"
    "BLM_Natl_AIM_TerrADat_Hub/FeatureServer/0/query"
)
BLM_AIM_SPECIES_URL = (
    "https://services1.arcgis.com/KbxwQRRfWyEYLgp4/arcgis/rest/services/"
    "BLM_Natl_AIM_Terrestrial_Species_Indicators_Public/FeatureServer/6/query"
)
BLM_AIM_HUB_URL = "https://gbp-blm-egis.hub.arcgis.com/pages/aim"

_ECOSITE_ROCK_CRAG_RE = re.compile(r"\b(outcrop|cliff|ledge|bedrock|canyon|rimrock|badland|slickrock)\b", re.IGNORECASE)
_ECOSITE_ROCK_TALU_RE = re.compile(r"\b(talus|scree|boulder|cobble|stony|very\s+stony|cobbly|rubble)\b", re.IGNORECASE)
_ECOSITE_ROCK_GRAV_RE = re.compile(r"\b(gravel|gravelly|alluvial\s+fan|wash|channery|shale)\b", re.IGNORECASE)
_ECOSITE_CALC_RE = re.compile(r"\b(limestone|gypsum|calcareous|alkali|saline|sodic|dolomite|caliche)\b", re.IGNORECASE)
_ECOSITE_SAND_RE = re.compile(r"\b(sand|sandy|dune|blowout)\b", re.IGNORECASE)
_ECOSITE_CLAY_RE = re.compile(r"\b(clay|clayey|shale|adobe|gumbo|vertisol)\b", re.IGNORECASE)
_ECOSITE_SILT_RE = re.compile(r"\b(silt|silty|loess)\b", re.IGNORECASE)
_ECOSITE_WETL_RE = re.compile(r"\b(wetland|riparian|meadow|marsh|playa|floodplain|bottomland|swale|seep|spring)\b", re.IGNORECASE)
_ECOSITE_FOREST_RE = re.compile(r"\b(pine|spruce|fir|forest|woodland|aspen|conifer|timber|hemlock|cedar)\b", re.IGNORECASE)
_AIM_EVIDENCE_RE = re.compile(
    r"rock=([0-9.]+)%, bare_soil=([0-9.]+)%, litter=([0-9.]+)%, "
    r"duff=([0-9.]+)%, moss=([0-9.]+)%, biocrust=([0-9.]+)%, water=([0-9.]+)%(?:\s*\|\s*EcolSite=(.*))?"
)


def _epoch_ms_to_iso(val: Any) -> tuple[str | None, int | None]:
    if val is None:
        return (None, None)
    try:
        dt = datetime.fromtimestamp(float(val) / 1000.0, tz=UTC).date()
        return (dt.isoformat(), dt.timetuple().tm_yday)
    except (TypeError, ValueError, OSError):
        return (None, None)


def _pct(attrs: dict[str, Any], key: str) -> float:
    val = attrs.get(key)
    try:
        return max(0.0, float(val)) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def infer_aim_field_substrate(
    attrs: dict[str, Any],
) -> tuple[SubstrateCode, SubstrateCode | None, float, str] | None:
    """Infer primary & secondary `field_measured` substrate from BLM AIM LPI surface cover."""
    rock = max(_pct(attrs, "AH_RockCover"), _pct(attrs, "FH_RockCover"))
    bare = _pct(attrs, "BareSoilCover")
    litter = _pct(attrs, "AH_TotalLitterCover")
    duff = _pct(attrs, "AH_DuffCover")
    moss = max(_pct(attrs, "AH_MossCover"), _pct(attrs, "FH_MossCover"))
    water = max(_pct(attrs, "AH_WaterCover"), _pct(attrs, "FH_WaterCover"))
    biocrust = _pct(attrs, "AH_BiocrustCover")
    ecosite = str(attrs.get("EcolSiteName") or "").strip()

    evidence = (
        f"AIM LPI: rock={rock:.1f}%, bare_soil={bare:.1f}%, litter={litter:.1f}%, "
        f"duff={duff:.1f}%, moss={moss:.1f}%, biocrust={biocrust:.1f}%, water={water:.1f}%"
        + (f" | EcolSite={ecosite}" if ecosite else "")
    )

    candidates: list[tuple[float, SubstrateCode]] = []

    if water >= 15.0 or (_ECOSITE_WETL_RE.search(ecosite) and water >= 2.0):
        candidates.append((water + 25.0, SubstrateCode.AQTQ if water >= 50.0 else SubstrateCode.WETB))

    if rock >= 12.0 or (rock >= 8.0 and _ECOSITE_ROCK_GRAV_RE.search(ecosite)):
        if _ECOSITE_ROCK_CRAG_RE.search(ecosite):
            r_code = SubstrateCode.CRAG
        elif _ECOSITE_ROCK_TALU_RE.search(ecosite):
            r_code = SubstrateCode.TALU
        elif _ECOSITE_ROCK_GRAV_RE.search(ecosite):
            r_code = SubstrateCode.GRAV
        else:
            r_code = SubstrateCode.GRAV if rock < 40.0 else SubstrateCode.TALU
        candidates.append((rock * 1.25, r_code))

    # True DUFF requires measured AH_DuffCover or forested/woodland litter — not arid grass/sagebrush litter
    is_forest_site = bool(_ECOSITE_FOREST_RE.search(ecosite))
    is_wet_site = bool(_ECOSITE_WETL_RE.search(ecosite)) or water >= 2.0

    # True MOSS substrate requires dominant tundra/forest/wetland moss carpet, not arid steppe soil biocrust
    if moss >= 65.0:
        candidates.append((moss * 1.15, SubstrateCode.MOSS))
    elif moss >= 25.0 and (is_forest_site or is_wet_site or duff >= 10.0) and bare < 15.0:
        candidates.append((moss * 1.1, SubstrateCode.MOSS))
    elif moss >= 25.0:
        # Record arid bryophyte biocrust as a secondary candidate only, letting mineral soil/rock win primary
        candidates.append((min(24.0, moss * 0.45), SubstrateCode.MOSS))

    if duff >= 15.0:
        candidates.append((duff * 1.35 + litter * 0.25, SubstrateCode.DUFF))
    elif is_forest_site and duff >= 5.0 and litter >= 45.0:
        candidates.append((duff * 1.2 + litter * 0.45, SubstrateCode.DUFF))
    elif is_forest_site and litter >= 70.0 and rock < 20.0 and bare < 15.0:
        candidates.append((litter * 0.55, SubstrateCode.DUFF))

    if _ECOSITE_CALC_RE.search(ecosite):
        s_code = SubstrateCode.CALC
    elif _ECOSITE_SAND_RE.search(ecosite):
        s_code = SubstrateCode.SAND
    elif _ECOSITE_CLAY_RE.search(ecosite):
        s_code = SubstrateCode.CLAY
    elif _ECOSITE_SILT_RE.search(ecosite):
        s_code = SubstrateCode.SILT
    elif _ECOSITE_WETL_RE.search(ecosite):
        s_code = SubstrateCode.WETB
    else:
        s_code = SubstrateCode.LOAM

    mineral_remainder = max(0.0, 100.0 - rock - water - duff - moss)
    soil_score = max(bare, mineral_remainder * 0.55)
    if bare >= 5.0 or soil_score >= 15.0 or not candidates:
        candidates.append((max(soil_score, 5.0), s_code))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    primary = candidates[0][1]
    secondary = None
    for score, code in candidates[1:]:
        if code != primary and score >= 12.0:
            secondary = code
            break

    top_score = candidates[0][0]
    conf = min(0.95, max(0.65, 0.65 + (top_score / 120.0)))
    return (primary, secondary, round(conf, 3), evidence)


def reclassify_aim_field_substrates(db: Database) -> dict[str, int]:
    """Re-apply `infer_aim_field_substrate` across all existing `field_measured` rows using stored LPI evidence."""
    db.init_db()
    now = utc_now_iso()
    updated = 0
    total = 0
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT inat_id, photo_id, substrate_code, secondary_code, evidence_text
            FROM observation_substrates
            WHERE source = 'field_measured' AND evidence_text IS NOT NULL
            """
        ).fetchall()
        updates: list[tuple[Any, ...]] = []
        for r in rows:
            total += 1
            m = _AIM_EVIDENCE_RE.search(r["evidence_text"])
            if not m:
                continue
            attrs = {
                "AH_RockCover": float(m.group(1)),
                "BareSoilCover": float(m.group(2)),
                "AH_TotalLitterCover": float(m.group(3)),
                "AH_DuffCover": float(m.group(4)),
                "AH_MossCover": float(m.group(5)),
                "AH_BiocrustCover": float(m.group(6)),
                "AH_WaterCover": float(m.group(7)),
                "EcolSiteName": (m.group(8) or "").strip(),
            }
            inf = infer_aim_field_substrate(attrs)
            if not inf:
                continue
            pri, sec, conf, _ = inf
            sec_val = sec.value if sec else None
            if pri.value != r["substrate_code"] or sec_val != r["secondary_code"]:
                updates.append(
                    (pri.value, pri.group.value, sec_val, conf, now, int(r["inat_id"]), int(r["photo_id"]))
                )
        if updates:
            conn.executemany(
                """
                UPDATE observation_substrates
                SET substrate_code = ?, substrate_group = ?, secondary_code = ?,
                    confidence = ?, classified_at = ?
                WHERE inat_id = ? AND source = 'field_measured' AND photo_id = ?
                """,
                updates,
            )
            updated = len(updates)
    return {"total": total, "updated": updated}


class BlmAimIngestor:
    """Resumable ingestor for BLM Terrestrial AIM plots + USDA-coded species observations."""

    def __init__(
        self,
        db: Database,
        *,
        plots_url: str = BLM_AIM_PLOTS_URL,
        species_url: str = BLM_AIM_SPECIES_URL,
        min_interval_s: float = 0.25,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.plots_url = plots_url
        self.species_url = species_url
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        self._last_req_ts = 0.0

    def _query_arcgis(self, url: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()
            try:
                resp = self._session.get(url, params={**params, "f": "json"}, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 2.0)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if "error" in payload:
                    raise RuntimeError(f"ArcGIS error: {payload['error']}")
                return [f["attributes"] for f in payload.get("features") or []]
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        raise RuntimeError(f"Exhausted retries querying {url}")

    def _fetch_species_for_plots(self, primary_keys: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Fetch species indicator rows for a chunk of AIM `PrimaryKey` values."""
        by_pk: dict[str, list[dict[str, Any]]] = {}
        # Chunk PrimaryKeys to stay well within ArcGIS URL length limits
        for i in range(0, len(primary_keys), 20):
            chunk = primary_keys[i : i + 20]
            quoted = ",".join("'" + pk.replace("'", "''") + "'" for pk in chunk)
            where = f"PrimaryKey IN ({quoted})"
            sp_offset = 0
            while True:
                rows = self._query_arcgis(
                    self.species_url,
                    {
                        "where": where,
                        "outFields": "PrimaryKey,Species,CurrentPLANTSCode,ScientificName,CommonName,AH_SpeciesCover,GrowthHabitSub,Nonnative,GlobalID",
                        "resultOffset": sp_offset,
                        "resultRecordCount": 1000,
                        "orderByFields": "OBJECTID ASC",
                    },
                )
                for row in rows:
                    pk = row.get("PrimaryKey")
                    if pk:
                        by_pk.setdefault(pk, []).append(row)
                if len(rows) < 1000:
                    break
                sp_offset += len(rows)
        return by_pk

    def ingest_plots(
        self,
        *,
        state: str | None = None,
        d1: str = "2011-01-01",
        d2: str = "2026-12-31",
        page_size: int = 50,
        max_plots: int = 100,
        reset_cursor: bool = False,
    ) -> ExternalIngestResult:
        """Ingest BLM AIM plots and expand each plot's observed species into `observations`."""
        self.db.init_db()
        page_size = max(1, min(200, page_size))
        state_norm = normalize_state_code(state) if state else None
        cursor_key = f"blm_aim:st={state_norm or 'ALL'}:d1={d1}:d2={d2}"

        if reset_cursor:
            self.db.reset_cursor(cursor_key)
        cursor = self.db.get_cursor(cursor_key)
        offset = int(cursor["last_inat_id"]) if cursor else 0

        where_parts = [
            "Latitude_NAD83 IS NOT NULL",
            "Longitude_NAD83 IS NOT NULL",
            f"DateVisited >= DATE '{d1}'",
            f"DateVisited <= DATE '{d2}'",
        ]
        if state_norm:
            where_parts.append(f"State = '{state_norm}'")
        where_sql = " AND ".join(where_parts)

        plot_fields = (
            "OBJECTID,PrimaryKey,PlotID,State,CountyName,"
            "Latitude_NAD83,Longitude_NAD83,DateVisited,"
            "EcologicalSiteId,EcolSiteName,"
            "BareSoilCover,AH_RockCover,FH_RockCover,"
            "AH_TotalLitterCover,AH_DuffCover,AH_MossCover,FH_MossCover,"
            "AH_LichenCover,AH_BiocrustCover,AH_WaterCover,FH_WaterCover,"
            "SoilStability_All"
        )

        with self.db.session() as conn:
            matcher = SpeciesMatcher(conn)

        plots_fetched = 0
        obs_stored = 0
        species_matched = 0
        subs_stored = 0
        exhausted = False

        while plots_fetched < max_plots:
            take = min(page_size, max_plots - plots_fetched)
            plots = self._query_arcgis(
                self.plots_url,
                {
                    "where": where_sql,
                    "outFields": plot_fields,
                    "resultOffset": offset,
                    "resultRecordCount": take,
                    "orderByFields": "OBJECTID ASC",
                },
            )
            if not plots:
                exhausted = True
                break

            plots_fetched += len(plots)
            offset += len(plots)
            pks = [str(p["PrimaryKey"]) for p in plots if p.get("PrimaryKey")]
            sp_by_pk = self._fetch_species_for_plots(pks)
            now = utc_now_iso()

            with self.db.session() as conn:
                for plot in plots:
                    pk = str(plot.get("PrimaryKey") or "")
                    if not pk:
                        continue
                    lat = plot.get("Latitude_NAD83")
                    lon = plot.get("Longitude_NAD83")
                    obs_date, doy = _epoch_ms_to_iso(plot.get("DateVisited"))
                    if lat is None or lon is None or not obs_date:
                        continue

                    st_code = normalize_state_code(plot.get("State"))
                    county = (plot.get("CountyName") or "").strip()
                    place = f"{county} County, {st_code}" if county and st_code else (st_code or "")
                    ecosite = (plot.get("EcolSiteName") or "").strip() or None
                    eco_id = (plot.get("EcologicalSiteId") or "").strip() or None
                    habitat_text = f"{ecosite} ({eco_id})" if ecosite and eco_id else (ecosite or eco_id)
                    field_sub = infer_aim_field_substrate(plot)
                    sub_raw = field_sub[3] if field_sub else None

                    for sp in sp_by_pk.get(pk, []):
                        plants_code = (sp.get("CurrentPLANTSCode") or sp.get("Species") or "").strip().upper()
                        sciname = (sp.get("ScientificName") or "").strip()
                        if not plants_code and not sciname:
                            continue
                        species_sym = matcher.resolve(usda_symbol=plants_code, scientific_name=sciname)
                        if species_sym:
                            species_matched += 1
                        display_sci = matcher.sci_by_symbol.get(species_sym, sciname or plants_code) if species_sym else (sciname or plants_code)
                        display_common = (
                            matcher.common_by_symbol.get(species_sym)
                            if species_sym
                            else (sp.get("CommonName") or None)
                        )

                        source_rec_id = f"{pk}:{plants_code or sciname}"
                        obs_pk = make_external_obs_id("blm_aim", source_rec_id)
                        cover = sp.get("AH_SpeciesCover")
                        desc = f"BLM AIM Plot {plot.get('PlotID')}: cover={cover}%" if cover is not None else f"BLM AIM Plot {plot.get('PlotID')}"

                        conn.execute(
                            """
                            INSERT INTO observations (
                                inat_id, uuid, url, species_symbol, inat_taxon_id,
                                scientific_name, common_name, taxon_rank, quality_grade,
                                observed_on, time_observed_at, observed_doy,
                                latitude, longitude, positional_accuracy_m,
                                geoprivacy, taxon_geoprivacy, obscured,
                                place_guess, state_code, description, tags_json,
                                alive_status, user_login, license_code,
                                data_source, source_record_id, source_collection,
                                habitat_text, substrate_raw, occurrence_uid, ingested_at
                            )
                            VALUES (
                                ?, ?, ?, ?, NULL,
                                ?, ?, 'species', 'research',
                                ?, NULL, ?,
                                ?, ?, 5.0,
                                NULL, NULL, 0,
                                ?, ?, ?, NULL,
                                'ALIVE', 'BLM_AIM', 'cc0',
                                'blm_aim', ?, 'BLM-AIM-TerrADat',
                                ?, ?, ?, ?
                            )
                            ON CONFLICT(inat_id) DO UPDATE SET
                                species_symbol = COALESCE(excluded.species_symbol, observations.species_symbol),
                                habitat_text = COALESCE(excluded.habitat_text, observations.habitat_text),
                                substrate_raw = COALESCE(excluded.substrate_raw, observations.substrate_raw),
                                ingested_at = excluded.ingested_at
                            """,
                            (
                                obs_pk,
                                sp.get("GlobalID"),
                                BLM_AIM_HUB_URL,
                                species_sym,
                                display_sci,
                                display_common,
                                obs_date,
                                doy,
                                float(lat),
                                float(lon),
                                place or None,
                                st_code,
                                desc,
                                source_rec_id,
                                habitat_text,
                                sub_raw,
                                sp.get("GlobalID"),
                                now,
                            ),
                        )
                        obs_stored += 1

                        if field_sub is not None:
                            primary_c, secondary_c, conf, evidence = field_sub
                            conn.execute(
                                """
                                INSERT INTO observation_substrates (
                                    inat_id, source, substrate_code, substrate_group,
                                    secondary_code, confidence, model_name, evidence_text,
                                    photo_id, classified_at
                                )
                                VALUES (?, 'field_measured', ?, ?, ?, ?, 'blm-aim-lpi-v1', ?, 0, ?)
                                ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                                    substrate_code = excluded.substrate_code,
                                    substrate_group = excluded.substrate_group,
                                    secondary_code = excluded.secondary_code,
                                    confidence = excluded.confidence,
                                    evidence_text = excluded.evidence_text,
                                    classified_at = excluded.classified_at
                                """,
                                (
                                    obs_pk,
                                    primary_c.value,
                                    primary_c.group.value,
                                    secondary_c.value if secondary_c else None,
                                    conf,
                                    evidence,
                                    now,
                                ),
                            )
                            subs_stored += 1

            self.db.upsert_cursor(
                cursor_key=cursor_key,
                last_inat_id=offset,
                params={"source": "blm_aim", "state": state_norm, "d1": d1, "d2": d2},
                added_observations=obs_stored,
                batches_added=1,
                status="exhausted" if len(plots) < take else "active",
            )

            if len(plots) < take:
                exhausted = True
                break

        return ExternalIngestResult(
            source="blm_aim",
            cursor_key=cursor_key,
            records_fetched=plots_fetched,
            observations_stored=obs_stored,
            species_matched=species_matched,
            phenology_stored=0,
            substrates_stored=subs_stored,
            next_offset=offset,
            exhausted=exhausted,
        )
