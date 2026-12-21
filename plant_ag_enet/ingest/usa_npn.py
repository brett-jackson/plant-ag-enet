"""Ingestor for USA National Phenology Network (USA-NPN, CC0 1.0) plant records.

Queries `https://services.usanpn.org/npn_portal/observations/getObservations.json`
(no API key required; CC0 public domain; includes NEON Plant Phenology mirror).
Groups active positive phenophase observations (`phenophase_status == 1`) by
`(individual_id, observation_date)` so each observation carries exact station
coordinates, exact date, USDA species match, and standardized phenology stages.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from typing import Any

import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database, make_external_obs_id, utc_now_iso
from plant_ag_enet.ingest.common import (
    ExternalIngestResult,
    SpeciesMatcher,
    normalize_state_code,
    parse_iso_date,
    parse_phenology_text,
)
from plant_ag_enet.taxonomy import PhenologyStage

logger = logging.getLogger(__name__)

USA_NPN_OBS_URL = "https://services.usanpn.org/npn_portal/observations/getObservations.json"
USA_NPN_PORTAL_URL = "https://www.usanpn.org/data/observational"

_NPN_OPEN_FLOWER_RE = re.compile(
    r"\b(open\s+flowers?|pollen\s+release|open\s+pollen\s+cones?|full\s+flowering)\b",
    re.IGNORECASE,
)
_NPN_FLOWER_BUD_RE = re.compile(
    r"\b(flowers?\s+or\s+flower\s+buds?|flower\s+buds?|flower\s+heads?|pollen\s+cones?|unopened\s+flowers?)\b",
    re.IGNORECASE,
)
_NPN_RIPE_FRUIT_RE = re.compile(
    r"\b(ripe\s+fruits?|recent\s+fruit\s+or\s+seed\s+drop|ripe\s+seed\s+cones?)\b",
    re.IGNORECASE,
)
_NPN_GENERAL_FRUIT_RE = re.compile(
    r"\b(fruits?|seed\s+cones?|unripe\s+seed\s+cones?)\b",
    re.IGNORECASE,
)


def parse_usa_npn_phenophase(description: str | None) -> list[tuple[PhenologyStage, str]]:
    """Map USA-NPN phenophase descriptions with strict distinction for open flowers & ripe fruits.

    - Only `"Open flowers"` / `"Pollen release"` maps to `FLOWERING` (`category='open_flowers'`).
    - `"Flowers or flower buds"` maps strictly to `BUDDING` (`category='flower_buds'`), never `FLOWERING`.
    - `"Ripe fruits"` / `"Recent fruit or seed drop"` maps to `FRUITING` (`category='ripe_fruits'`).
    - Generic `"Fruits"` (which includes green developing fruits & persistent winter seedheads)
      maps to `FRUITING` with `category='unripe_or_general_fruits'` so active ripe-fruit anomaly
      detectors can distinguish them cleanly.
    """
    if not description or not description.strip():
        return []
    text = description.strip()
    found: list[tuple[PhenologyStage, str]] = []
    seen: set[PhenologyStage] = set()

    if _NPN_OPEN_FLOWER_RE.search(text):
        found.append((PhenologyStage.FLOWERING, "open_flowers"))
        seen.add(PhenologyStage.FLOWERING)
    elif _NPN_FLOWER_BUD_RE.search(text):
        found.append((PhenologyStage.BUDDING, "flower_buds"))
        seen.add(PhenologyStage.BUDDING)

    if _NPN_RIPE_FRUIT_RE.search(text):
        found.append((PhenologyStage.FRUITING, "ripe_fruits"))
        seen.add(PhenologyStage.FRUITING)
    elif _NPN_GENERAL_FRUIT_RE.search(text):
        found.append((PhenologyStage.FRUITING, "unripe_or_general_fruits"))
        seen.add(PhenologyStage.FRUITING)

    for stage, cat in parse_phenology_text(text):
        if stage not in seen and stage not in (PhenologyStage.FLOWERING, PhenologyStage.BUDDING, PhenologyStage.FRUITING):
            found.append((stage, cat))
            seen.add(stage)
    return found


class UsaNpnIngestor:
    """Ingestor for USA-NPN status/intensity phenology observations."""

    def __init__(
        self,
        db: Database,
        *,
        obs_url: str = USA_NPN_OBS_URL,
        request_source: str = "plant-ag-enet",
        timeout: int = 45,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.obs_url = obs_url
        self.request_source = request_source
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})

    def _fetch_observations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        for attempt in range(self.max_retries):
            try:
                resp = self._session.get(self.obs_url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 2.0)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, list) else []
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        raise RuntimeError("Exhausted retries requesting USA-NPN API")

    def ingest_range(
        self,
        *,
        d1: str,
        d2: str,
        state: str | None = None,
        species_ids: list[int] | None = None,
        max_observations: int = 2000,
    ) -> ExternalIngestResult:
        """Fetch USA-NPN Plantae observations in `[d1, d2]` and persist grouped records."""
        self.db.init_db()
        state_norm = normalize_state_code(state) if state else None
        sp_tag = ",".join(str(x) for x in species_ids) if species_ids else "ALL"
        cursor_key = f"usa_npn:st={state_norm or 'ALL'}:d1={d1}:d2={d2}:sp={sp_tag}"

        params: dict[str, Any] = {
            "request_source": self.request_source,
            "start_date": d1,
            "end_date": d2,
        }
        if state_norm:
            params["state[0]"] = state_norm
        if species_ids:
            for idx, sid in enumerate(species_ids):
                params[f"species_id[{idx}]"] = sid

        raw_rows = self._fetch_observations(params)

        # Group positive Plantae phenophases per (individual_id, observation_date)
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        phenos_by_key: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)

        for row in raw_rows:
            if (row.get("kingdom") or "").lower() != "plantae":
                continue
            if int(row.get("phenophase_status") or 0) != 1:
                continue
            lat = row.get("latitude")
            lon = row.get("longitude")
            obs_date, doy = parse_iso_date(row.get("observation_date"))
            if lat is None or lon is None or not obs_date:
                continue
            ind_id = str(row.get("individual_id") or row.get("observation_id") or "")
            if not ind_id:
                continue
            key = (ind_id, obs_date)
            if key not in grouped:
                if len(grouped) >= max_observations:
                    continue
                grouped[key] = {**row, "_obs_date": obs_date, "_doy": doy}
            for stage, cat in parse_usa_npn_phenophase(row.get("phenophase_description")):
                # Prefer specific categories ('open_flowers', 'ripe_fruits') if both general & specific occur on same day
                existing_for_stage = [c for s, c in phenos_by_key[key] if s == stage.value]
                if existing_for_stage:
                    if cat in ("open_flowers", "ripe_fruits"):
                        for old_c in existing_for_stage:
                            phenos_by_key[key].discard((stage.value, old_c))
                        phenos_by_key[key].add((stage.value, cat))
                else:
                    phenos_by_key[key].add((stage.value, cat))

        with self.db.session() as conn:
            matcher = SpeciesMatcher(conn)
            now = utc_now_iso()
            stored = 0
            matched = 0
            pheno_stored = 0

            for key, rec in grouped.items():
                ind_id, obs_date = key
                genus = (rec.get("genus") or "").strip()
                epithet = (rec.get("species") or "").strip()
                sciname = f"{genus} {epithet}".strip()
                if not sciname:
                    continue

                species_sym = matcher.resolve(scientific_name=sciname)
                if species_sym:
                    matched += 1

                st_code = normalize_state_code(rec.get("state"))
                site_id = rec.get("site_id")
                source_rec_id = f"{ind_id}:{obs_date}"
                obs_pk = make_external_obs_id("usa_npn", source_rec_id)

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
                        ?, NULL, ?, ?, NULL,
                        ?, ?, 'species', 'research',
                        ?, NULL, ?,
                        ?, ?, 25.0,
                        NULL, NULL, 0,
                        ?, ?, NULL, NULL,
                        'ALIVE', 'USA-NPN', 'cc0',
                        'usa_npn', ?, ?,
                        NULL, NULL, ?, ?
                    )
                    ON CONFLICT(inat_id) DO UPDATE SET
                        species_symbol = COALESCE(excluded.species_symbol, observations.species_symbol),
                        ingested_at = excluded.ingested_at
                    """,
                    (
                        obs_pk,
                        USA_NPN_PORTAL_URL,
                        species_sym,
                        matcher.sci_by_symbol.get(species_sym, sciname) if species_sym else sciname,
                        rec.get("common_name") or (matcher.common_by_symbol.get(species_sym) if species_sym else None),
                        obs_date,
                        rec["_doy"],
                        float(rec["latitude"]),
                        float(rec["longitude"]),
                        f"USA-NPN Site #{site_id}" if site_id else None,
                        st_code,
                        source_rec_id,
                        f"USA-NPN:site-{site_id}" if site_id else "USA-NPN",
                        f"usa-npn:{source_rec_id}",
                        now,
                    ),
                )
                stored += 1

                for stage_val, cat in phenos_by_key.get(key, set()):
                    conn.execute(
                        """
                        INSERT INTO observation_phenology (
                            inat_id, phenology_stage, phenology_category, vote_score
                        )
                        VALUES (?, ?, ?, 1)
                        ON CONFLICT(inat_id, phenology_stage) DO UPDATE SET
                            phenology_category = CASE
                                WHEN excluded.phenology_category IN ('open_flowers', 'ripe_fruits', 'flower_buds', 'unripe_or_general_fruits')
                                THEN excluded.phenology_category
                                ELSE observation_phenology.phenology_category
                            END
                        """,
                        (obs_pk, stage_val, cat),
                    )
                    pheno_stored += 1

        self.db.upsert_cursor(
            cursor_key=cursor_key,
            last_inat_id=stored,
            params={"source": "usa_npn", "state": state_norm, "d1": d1, "d2": d2, "species_ids": species_ids},
            added_observations=stored,
            batches_added=1,
            status="exhausted",
        )

        return ExternalIngestResult(
            source="usa_npn",
            cursor_key=cursor_key,
            records_fetched=len(raw_rows),
            observations_stored=stored,
            species_matched=matched,
            phenology_stored=pheno_stored,
            substrates_stored=0,
            next_offset=stored,
            exhausted=True,
        )
