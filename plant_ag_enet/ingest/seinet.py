"""Resumable batch ingestor for SEINet (Symbiota v2 REST API) US plant records.

Targets `https://swbiodiversity.org/seinet/api/v2/occurrence` (which serves the
shared 548-collection Symbiota network including SEINet, SERNEC, TORCH, Midwest,
Mid-Atlantic, and Intermountain portals). Preserves Symbiota's dedicated
`substrate` and `habitat` fields (which GBIF silently drops) and maps
`reproductiveCondition` into `observation_phenology`.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database, make_external_obs_id, utc_now_iso
from plant_ag_enet.ingest.common import (
    US_STATE_CODE_TO_NAME,
    ExternalIngestResult,
    SpeciesMatcher,
    normalize_state_code,
    parse_iso_date,
    parse_phenology_text,
)
from plant_ag_enet.substrate.notes import NotesSubstrateExtractor

logger = logging.getLogger(__name__)

SEINET_API_BASE = "https://swbiodiversity.org/seinet/api/v2"
SEINET_RECORD_URL = "https://swbiodiversity.org/seinet/collections/individual/index.php?occid="

# Curated high-richness SEINet collections:
#   102: SEINet General Research Observations (~97k post-2002 field obs, 100% coords, 69% habitat)
#     1: ASU Vascular Plant Herbarium (~69k post-2002, 79% habitat)
#     2: ARIZ University of Arizona Herbarium (~55k post-2002, 86% habitat)
#   357: BLM New Mexico State Offices (99% habitat, 89% substrate, 91% repro)
#   480: Southwest Seed Partnership (99% habitat, 94% substrate)
DEFAULT_SEINET_COLLIDS: tuple[int, ...] = (102, 1, 2, 357, 480)


def _float_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class SEINetIngestor:
    """Resumable Symbiota v2 API harvester for SEINet US plant records."""

    def __init__(
        self,
        db: Database,
        *,
        api_base: str = SEINET_API_BASE,
        min_interval_s: float = 0.5,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.api_base = api_base.rstrip("/")
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        # SEINet requires a non-default User-Agent header
        self._session.headers.update({"User-Agent": USER_AGENT})
        self._last_req_ts = 0.0

    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_base}/{path.lstrip('/')}"
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 2.0)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 1.5)
        raise RuntimeError(f"Exhausted retries requesting {url}")

    def ingest_collection(
        self,
        *,
        collid: int = 102,
        d1: str = "2002-01-01",
        d2: str = "2026-12-31",
        state: str | None = None,
        page_size: int = 200,
        max_records: int = 1000,
        max_gnatsgo_uncertainty_m: float = 500.0,
        classify_habitat: bool = True,
        reset_cursor: bool = False,
    ) -> ExternalIngestResult:
        """Ingest records from one SEINet collection (`collid`) with resumable offset cursor."""
        self.db.init_db()
        page_size = max(1, min(300, page_size))
        state_norm = normalize_state_code(state) if state else None
        cursor_key = f"seinet:coll={collid}:d1={d1}:d2={d2}:st={state_norm or 'ALL'}"

        if reset_cursor:
            self.db.reset_cursor(cursor_key)
        cursor = self.db.get_cursor(cursor_key)
        offset = int(cursor["last_inat_id"]) if cursor else 0

        extractor = NotesSubstrateExtractor() if classify_habitat else None
        ml_text_clf = None
        if classify_habitat:
            from pathlib import Path

            default_mpath = Path("data/text_substrate/model.joblib")
            if default_mpath.exists():
                from plant_ag_enet.substrate.text_ml import TextSubstrateClassifier

                ml_text_clf = TextSubstrateClassifier.load(default_mpath)

        with self.db.session() as conn:
            matcher = SpeciesMatcher(conn)

        fetched = 0
        stored = 0
        matched = 0
        pheno_stored = 0
        subs_stored = 0
        exhausted = False

        while fetched < max_records:
            take = min(page_size, max_records - fetched)
            params: dict[str, Any] = {
                "collid": collid,
                "eventDateMin": d1,
                "eventDateMax": d2,
                "limit": take,
                "offset": offset,
            }
            if state:
                # Symbiota v2 stateProvince requires full state name (e.g. "Arizona", not "AZ")
                params["stateProvince"] = (
                    US_STATE_CODE_TO_NAME.get(state_norm, state) if state_norm else state
                )

            payload = self._get_json("occurrence", params)
            rows = payload.get("results") or []
            if not rows:
                exhausted = True
                break

            fetched += len(rows)
            offset += len(rows)
            now = utc_now_iso()

            pending_text_items: list[tuple[int, str, str | None]] = []

            with self.db.session() as conn:
                for rec in rows:
                    occid = rec.get("occid")
                    sciname = (rec.get("sciname") or "").strip()
                    if not occid or not sciname:
                        continue

                    lat = _float_or_none(rec.get("decimalLatitude"))
                    lon = _float_or_none(rec.get("decimalLongitude"))
                    obs_date, doy = parse_iso_date(rec.get("eventDate"))
                    if lat is None or lon is None or not obs_date:
                        continue

                    st_code = normalize_state_code(rec.get("stateProvince"))
                    country = (rec.get("country") or "").strip().lower()
                    if state_norm and st_code != state_norm:
                        continue
                    # Keep US records (either explicit US country or valid US state)
                    if country and country not in ("united states", "usa", "us", "u.s.a.", "united states of america"):
                        continue
                    if not country and not st_code:
                        continue

                    species_sym = matcher.resolve(scientific_name=sciname)
                    if species_sym:
                        matched += 1

                    uncert = _float_or_none(rec.get("coordinateUncertaintyInMeters"))
                    rec_sec = int(rec.get("recordSecurity") or 0)
                    # Gate coarse georeferencing or security-masked records from 10-30m gNATSGO joins
                    obscured = 1 if (rec_sec > 0 or (uncert is not None and uncert > max_gnatsgo_uncertainty_m)) else 0

                    habitat = (rec.get("habitat") or "").strip() or None
                    substrate_raw = (rec.get("substrate") or "").strip() or None
                    remarks = (rec.get("occurrenceRemarks") or "").strip() or None
                    locality = (rec.get("locality") or "").strip() or None
                    inst = (rec.get("institutionCode") or f"COLL{collid}").strip()
                    coll_label = f"SEINet:{inst}({collid})"
                    source_rec_id = str(occid)
                    obs_pk = make_external_obs_id("seinet", source_rec_id)
                    occ_uid = (rec.get("occurrenceID") or "").strip() or None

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
                            ?, ?, ?, ?,
                            ?, NULL, ?,
                            ?, ?, ?,
                            ?, NULL, ?,
                            ?, ?, ?, NULL,
                            NULL, ?, NULL,
                            'seinet', ?, ?,
                            ?, ?, ?, ?
                        )
                        ON CONFLICT(inat_id) DO UPDATE SET
                            species_symbol = COALESCE(excluded.species_symbol, observations.species_symbol),
                            habitat_text = COALESCE(excluded.habitat_text, observations.habitat_text),
                            substrate_raw = COALESCE(excluded.substrate_raw, observations.substrate_raw),
                            description = COALESCE(excluded.description, observations.description),
                            obscured = excluded.obscured,
                            ingested_at = excluded.ingested_at
                        """,
                        (
                            obs_pk,
                            occ_uid,
                            f"{SEINET_RECORD_URL}{occid}",
                            species_sym,
                            matcher.sci_by_symbol.get(species_sym, sciname) if species_sym else sciname,
                            matcher.common_by_symbol.get(species_sym) if species_sym else None,
                            rec.get("taxonRank") or "species",
                            rec.get("basisOfRecord") or "PreservedSpecimen",
                            obs_date,
                            doy,
                            lat,
                            lon,
                            uncert,
                            "obscured" if rec_sec > 0 else None,
                            obscured,
                            locality,
                            st_code,
                            remarks,
                            rec.get("recordedBy"),
                            source_rec_id,
                            coll_label,
                            habitat,
                            substrate_raw,
                            occ_uid,
                            now,
                        ),
                    )
                    stored += 1

                    # Phenology from `reproductiveCondition`
                    for stage, category in parse_phenology_text(rec.get("reproductiveCondition")):
                        conn.execute(
                            """
                            INSERT INTO observation_phenology (
                                inat_id, phenology_stage, phenology_category, vote_score
                            )
                            VALUES (?, ?, ?, 1)
                            ON CONFLICT(inat_id, phenology_stage) DO NOTHING
                            """,
                            (obs_pk, stage.value, category),
                        )
                        pheno_stored += 1

                    # Queue botanist `substrate` + `habitat` + `occurrenceRemarks` for batch classification
                    if classify_habitat and (substrate_raw or habitat or remarks):
                        combined = " ; ".join(p for p in (substrate_raw, habitat, remarks) if p)
                        pending_text_items.append((obs_pk, combined, locality))

                if pending_text_items:
                    if ml_text_clf is not None:
                        text_preds = ml_text_clf.predict_batch([t for _, t, _ in pending_text_items])
                        sub_model_name = ml_text_clf.model_name
                    else:
                        text_preds = [
                            extractor.extract(t, place_guess=loc) if extractor else None
                            for _, t, loc in pending_text_items
                        ]
                        sub_model_name = "seinet-habitat-v1"

                    for (p_obs_pk, _, _), res in zip(pending_text_items, text_preds, strict=True):
                        if res is None:
                            continue
                        conn.execute(
                            """
                            INSERT INTO observation_substrates (
                                inat_id, source, substrate_code, substrate_group,
                                secondary_code, confidence, model_name, evidence_text,
                                photo_id, classified_at
                            )
                            VALUES (?, 'notes_nlp', ?, ?, ?, ?, ?, ?, 0, ?)
                            ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                                substrate_code = excluded.substrate_code,
                                substrate_group = excluded.substrate_group,
                                secondary_code = excluded.secondary_code,
                                confidence = excluded.confidence,
                                model_name = excluded.model_name,
                                evidence_text = excluded.evidence_text,
                                classified_at = excluded.classified_at
                            """,
                            (
                                p_obs_pk,
                                res.primary_code.value,
                                res.primary_code.group.value,
                                res.secondary_code.value if res.secondary_code else None,
                                res.confidence,
                                sub_model_name,
                                res.evidence_text,
                                now,
                            ),
                        )
                        subs_stored += 1

            self.db.upsert_cursor(
                cursor_key=cursor_key,
                last_inat_id=offset,
                params={"source": "seinet", "collid": collid, "d1": d1, "d2": d2, "state": state_norm},
                added_observations=stored,
                batches_added=1,
                status="exhausted" if payload.get("endOfRecords") else "active",
            )

            if payload.get("endOfRecords") or len(rows) < take:
                exhausted = True
                break

        return ExternalIngestResult(
            source="seinet",
            cursor_key=cursor_key,
            records_fetched=fetched,
            observations_stored=stored,
            species_matched=matched,
            phenology_stored=pheno_stored,
            substrates_stored=subs_stored,
            next_offset=offset,
            exhausted=exhausted,
        )
