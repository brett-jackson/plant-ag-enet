"""Resumable batch harvester for US plant observations from the iNaturalist v1 API."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from plant_ag_enet.config import (
    INAT_API_BASE,
    INAT_MIN_INTERVAL_S,
    INAT_PLANTAE_TAXON_ID,
    INAT_US_PLACE_ID,
    US_STATE_INAT_PLACE_IDS,
    USER_AGENT,
)
from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.taxonomy import INAT_ALIVE_DEAD_MAP, INAT_PHENOLOGY_MAP

logger = logging.getLogger(__name__)

_US_STATE_NAMES: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
}
_PLACE_ID_TO_STATE: dict[int, str] = {v: k for k, v in US_STATE_INAT_PLACE_IDS.items()}
_STATE_ABBR_RE = re.compile(r",\s*([A-Z]{2})(?:,|\s+US|\s+USA|\s*$)")


def _infer_state_code(place_ids: list[int] | None, place_guess: str | None) -> str | None:
    if place_ids:
        for pid in place_ids:
            if pid in _PLACE_ID_TO_STATE:
                return _PLACE_ID_TO_STATE[pid]
    if place_guess:
        m = _STATE_ABBR_RE.search(place_guess)
        if m and m.group(1) in US_STATE_INAT_PLACE_IDS:
            return m.group(1)
        lower = place_guess.lower()
        for name, code in _US_STATE_NAMES.items():
            if name in lower:
                return code
    return None


def _photo_size_urls(raw_url: str | None) -> tuple[str | None, str | None, str | None]:
    if not raw_url:
        return (None, None, None)
    # Store only canonical medium URL; square/large are trivial suffix swaps (saves ~300 MB)
    medium = raw_url.replace("/square.", "/medium.") if "/square." in raw_url else raw_url
    return (None, medium, None)


def _compute_doy(observed_on: str | None) -> int | None:
    if not observed_on:
        return None
    try:
        return date.fromisoformat(observed_on[:10]).timetuple().tm_yday
    except ValueError:
        return None


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (numeric seconds or RFC 7231 HTTP-date) into delay seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        return max(1.0, min(300.0, secs))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(1.0, min(300.0, delta))
    except (TypeError, ValueError):
        return None


@dataclass(slots=True)
class IngestBatchResult:
    cursor_key: str
    batches_run: int
    observations_fetched: int
    observations_stored: int
    photos_stored: int
    phenology_stored: int
    last_inat_id: int
    exhausted: bool


class INatIngestor:
    """Gradual, resumable iNaturalist observation harvester."""

    def __init__(
        self,
        db: Database,
        *,
        min_interval_s: float = INAT_MIN_INTERVAL_S,
        max_requests_per_day: int = 9000,
        timeout: int = 30,
        max_retries: int = 3,
        stop_event: threading.Event | None = None,
        on_wait: Callable[[str | None, str], None] | None = None,
    ) -> None:
        self.db = db
        self.min_interval_s = min_interval_s
        self.max_requests_per_day = max(0, int(max_requests_per_day))
        self.timeout = timeout
        self.max_retries = max_retries
        self.stop_event = stop_event
        self.on_wait = on_wait
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        self._last_req_ts = 0.0
        self._adaptive_interval_s = float(min_interval_s)
        self._clean_streak = 0
        self._req_timestamps: deque[float] = deque()
        self._req_log_loaded = False
        self._req_writes_since_prune = 0
        self._genus_family_cache: dict[str, str | None] = {}

    def _ensure_req_log_loaded(self) -> None:
        if self._req_log_loaded:
            return
        self._req_log_loaded = True
        if self.max_requests_per_day <= 0:
            return
        recent = self.db.load_recent_api_requests("inaturalist", window_seconds=86400.0)
        if recent:
            self._req_timestamps.extend(recent)
            logger.info(
                "Loaded %d persisted iNat API request timestamps from last 24h (cap=%d/24h)",
                len(self._req_timestamps),
                self.max_requests_per_day,
            )

    def _record_request_ts(self, now_wall: float) -> None:
        self._req_timestamps.append(now_wall)
        self._req_writes_since_prune += 1
        prune_before: float | None = None
        if self._req_writes_since_prune >= 100:
            prune_before = now_wall - 86400.0
            self._req_writes_since_prune = 0
        self.db.record_api_request("inaturalist", now_wall, prune_before=prune_before)

    def _sleep_interruptible(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        if self.stop_event is not None:
            if self.stop_event.wait(timeout=seconds):
                raise InterruptedError("iNat ingestor stopped while waiting")
        else:
            time.sleep(seconds)

    def _pace_request(self) -> None:
        """Enforce adaptive per-request pacing and persisted rolling 24h daily cap (`max_requests_per_day`)."""
        if self.stop_event is not None and self.stop_event.is_set():
            raise InterruptedError("iNat ingestor stopped")
        self._ensure_req_log_loaded()
        now_mono = time.monotonic()
        target_interval = max(self.min_interval_s, self._adaptive_interval_s)
        elapsed = now_mono - self._last_req_ts
        if self._last_req_ts > 0.0 and elapsed < target_interval:
            self._sleep_interruptible(target_interval - elapsed)
            now_mono = time.monotonic()

        now_wall = time.time()
        if self.max_requests_per_day > 0:
            notified_wait = False
            try:
                while True:
                    if self.stop_event is not None and self.stop_event.is_set():
                        raise InterruptedError("iNat ingestor stopped while waiting on 24h budget")
                    cutoff_24h = now_wall - 86400.0
                    while self._req_timestamps and self._req_timestamps[0] < cutoff_24h:
                        self._req_timestamps.popleft()
                    n_recent = len(self._req_timestamps)
                    if n_recent < self.max_requests_per_day:
                        break
                    excess_idx = min(n_recent - 1, n_recent - self.max_requests_per_day)
                    eta_s = max(1.0, (self._req_timestamps[excess_idx] + 86400.0) - now_wall)
                    wait_s = max(0.5, (self._req_timestamps[0] + 86400.0) - now_wall)
                    if self.on_wait is not None:
                        eta_txt = (
                            f"{eta_s / 3600.0:.1f}h"
                            if eta_s >= 3600.0
                            else (f"{eta_s / 60.0:.0f}m" if eta_s >= 60.0 else f"{eta_s:.0f}s")
                        )
                        self.on_wait(
                            f"24h cap ({n_recent:,}/{self.max_requests_per_day:,})",
                            f"iNat rolling 24h cap reached ({n_recent:,}/{self.max_requests_per_day:,} req); resumes in ~{eta_txt}",
                        )
                        notified_wait = True
                    logger.info(
                        "iNat rolling 24h budget (%d/%d req) reached; sleeping %.1fs until oldest slot expires...",
                        n_recent,
                        self.max_requests_per_day,
                        min(wait_s, 60.0),
                    )
                    self._sleep_interruptible(min(wait_s, 60.0))
                    now_wall = time.time()
            finally:
                if notified_wait and self.on_wait is not None:
                    self.on_wait(None, "")
        self._last_req_ts = time.monotonic()

    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{INAT_API_BASE}/{path.lstrip('/')}"
        max_attempts = max(self.max_retries, 5)
        for attempt in range(max_attempts):
            self._pace_request()

            try:
                resp = self._session.get(url, params=params, timeout=self.timeout)
                if self.max_requests_per_day > 0:
                    self._record_request_ts(time.time())
                if resp.status_code == 429:
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                    if retry_after is not None:
                        wait_s = retry_after
                    else:
                        wait_s = min(60.0, max(5.0, self._adaptive_interval_s * 1.8, (2 ** attempt) * 4.0))
                    self._clean_streak = 0
                    self._adaptive_interval_s = min(
                        30.0,
                        max(self._adaptive_interval_s * 1.5, wait_s * 0.65),
                    )
                    logger.info(
                        "iNat HTTP 429 (Retry-After=%s); backing off %.1fs (adaptive interval -> %.1fs, attempt %d/%d)",
                        resp.headers.get("Retry-After") or "none",
                        wait_s,
                        self._adaptive_interval_s,
                        attempt + 1,
                        max_attempts,
                    )
                    if self.on_wait is not None:
                        self.on_wait(
                            f"429 backoff {wait_s:.0f}s",
                            f"iNat HTTP 429 rate-limit backoff ({wait_s:.0f}s)",
                        )
                    try:
                        self._sleep_interruptible(wait_s)
                    finally:
                        if self.on_wait is not None:
                            self.on_wait(None, "")
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    if attempt >= self.max_retries - 1:
                        break
                    backoff = (2 ** attempt) * 2.0
                    self._sleep_interruptible(backoff)
                    continue
                resp.raise_for_status()
                # Smoothly decay adaptive spacing back toward min_interval_s after consecutive clean 200s
                if self._adaptive_interval_s > self.min_interval_s:
                    self._clean_streak += 1
                    if self._clean_streak >= 5:
                        self._adaptive_interval_s = max(
                            self.min_interval_s,
                            self._adaptive_interval_s * 0.85,
                        )
                        self._clean_streak = 0
                return resp.json()
            except requests.RequestException:
                if attempt >= self.max_retries - 1:
                    raise
                self._sleep_interruptible((2 ** attempt) * 1.5)
        raise RuntimeError(f"Exhausted retries requesting {url}")

    def resolve_taxon_id_by_name(self, scientific_name: str) -> int | None:
        data = self._get_json(
            "taxa",
            {
                "q": scientific_name,
                "taxon_id": INAT_PLANTAE_TAXON_ID,
                "is_active": "true",
                "per_page": 5,
            },
        )
        for item in data.get("results", []):
            if (item.get("name") or "").lower() == scientific_name.lower():
                return int(item["id"])
        return int(data["results"][0]["id"]) if data.get("results") else None

    def _match_or_create_species(
        self,
        conn: Any,
        inat_taxon_id: int | None,
        scientific_name: str,
        common_name: str | None,
        taxon_rank: str | None,
    ) -> str:
        """Link an iNat taxon to a USDA PLANTS `species.usda_symbol`, or register `INAT:<id>`."""
        # 1. Exact iNat taxon_id match
        if inat_taxon_id is not None:
            row = conn.execute(
                "SELECT usda_symbol FROM species WHERE inat_taxon_id = ?",
                (inat_taxon_id,),
            ).fetchone()
            if row:
                return row["usda_symbol"]

        # 2. Exact scientific_name match in USDA accepted species
        row = conn.execute(
            "SELECT usda_symbol, inat_taxon_id FROM species WHERE scientific_name = ? COLLATE NOCASE LIMIT 1",
            (scientific_name,),
        ).fetchone()
        if row:
            symbol = row["usda_symbol"]
            if inat_taxon_id is not None and row["inat_taxon_id"] is None:
                conn.execute(
                    "UPDATE species SET inat_taxon_id = ?, updated_at = ? WHERE usda_symbol = ?",
                    (inat_taxon_id, utc_now_iso(), symbol),
                )
            return symbol

        # 3. Synonym match in USDA PLANTS
        row = conn.execute(
            """
            SELECT accepted_usda_symbol
            FROM species_synonyms
            WHERE synonym_scientific_name = ? COLLATE NOCASE
            LIMIT 1
            """,
            (scientific_name,),
        ).fetchone()
        if row:
            return row["accepted_usda_symbol"]

        # 4. If trinomial (subspecies/variety), try binomial parent in USDA PLANTS
        parts = scientific_name.split()
        if len(parts) >= 3:
            binomial = f"{parts[0]} {parts[1]}"
            row = conn.execute(
                "SELECT usda_symbol FROM species WHERE scientific_name = ? COLLATE NOCASE LIMIT 1",
                (binomial,),
            ).fetchone()
            if row:
                return row["usda_symbol"]

        # 5. Not in USDA PLANTS (or DB not synced yet) -> create synthetic symbol so FK holds
        symbol = (
            f"INAT:{inat_taxon_id}"
            if inat_taxon_id is not None
            else f"NAME:{scientific_name.upper().replace(' ', '_')}"
        )
        genus = parts[0] if parts else None
        if genus in ("×", "x") and len(parts) >= 2:
            genus = parts[1]
        elif genus and genus.startswith("×"):
            genus = genus.lstrip("×")
        family = self._resolve_family(conn, genus=genus, inat_taxon_id=inat_taxon_id)
        conn.execute(
            """
            INSERT INTO species (
                usda_symbol, scientific_name, common_name, family, genus,
                taxon_rank, inat_taxon_id, source, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'inat', ?)
            ON CONFLICT(usda_symbol) DO UPDATE SET
                common_name = COALESCE(species.common_name, excluded.common_name),
                family = COALESCE(NULLIF(species.family, ''), excluded.family),
                updated_at = excluded.updated_at
            """,
            (
                symbol,
                scientific_name,
                common_name,
                family,
                genus,
                taxon_rank or "species",
                inat_taxon_id,
                utc_now_iso(),
            ),
        )
        return symbol

    def _resolve_family(
        self,
        conn: sqlite3.Connection,
        *,
        genus: str | None,
        inat_taxon_id: int | None,
    ) -> str | None:
        """Resolve botanical family from local USDA PLANTS genus map, else iNat /v1/taxa ancestors."""
        g_key = (genus or "").strip().lower()
        if g_key and g_key in self._genus_family_cache:
            return self._genus_family_cache[g_key]

        if g_key:
            row = conn.execute(
                """
                SELECT family FROM species
                WHERE genus = ? COLLATE NOCASE
                  AND family IS NOT NULL AND family != ''
                LIMIT 1
                """,
                (genus,),
            ).fetchone()
            if row and row["family"]:
                fam = str(row["family"]).strip()
                self._genus_family_cache[g_key] = fam
                return fam

        if inat_taxon_id is not None:
            try:
                fam = self._fetch_family_from_inat_taxa([inat_taxon_id]).get(inat_taxon_id)
                if fam:
                    if g_key:
                        self._genus_family_cache[g_key] = fam
                    return fam
            except Exception as exc:  # noqa: BLE001
                logger.debug("iNat family lookup failed for taxon %s: %s", inat_taxon_id, exc)
        if g_key:
            self._genus_family_cache[g_key] = None
        return None

    def _fetch_family_from_inat_taxa(self, taxon_ids: list[int]) -> dict[int, str]:
        """Batch-resolve botanical family names for up to 30 iNat taxon IDs per API call."""
        out: dict[int, str] = {}
        clean_ids = [int(t) for t in taxon_ids if t is not None]
        for start in range(0, len(clean_ids), 30):
            chunk = clean_ids[start : start + 30]
            id_str = ",".join(str(x) for x in chunk)
            payload = self._get_json(f"/taxa/{id_str}", {})
            for taxon in payload.get("results") or []:
                tid = taxon.get("id")
                if tid is None:
                    continue
                fam: str | None = None
                if taxon.get("rank") == "family" and taxon.get("name"):
                    fam = str(taxon["name"]).strip()
                else:
                    for anc in taxon.get("ancestors") or []:
                        if anc.get("rank") == "family" and anc.get("name"):
                            fam = str(anc["name"]).strip()
                            break
                if fam:
                    out[int(tid)] = fam
        return out

    def backfill_missing_families(self) -> dict[str, int]:
        """Fill missing `species.family` values via local genus match + batched iNat /v1/taxa lookup."""
        self.db.init_db()
        now = utc_now_iso()
        filled_local = 0
        filled_api = 0
        with self.db.session() as conn:
            # Pass 1: Local genus -> family lookup from USDA PLANTS rows
            cur = conn.execute(
                """
                UPDATE species
                SET family = (
                    SELECT s2.family FROM species s2
                    WHERE s2.genus = species.genus COLLATE NOCASE
                      AND s2.family IS NOT NULL AND s2.family != ''
                    LIMIT 1
                ),
                updated_at = ?
                WHERE (family IS NULL OR family = '')
                  AND genus IS NOT NULL AND genus != ''
                  AND EXISTS (
                      SELECT 1 FROM species s2
                      WHERE s2.genus = species.genus COLLATE NOCASE
                        AND s2.family IS NOT NULL AND s2.family != ''
                  )
                """,
                (now,),
            )
            filled_local = cur.rowcount

            # Pass 2: Pick 1 representative inat_taxon_id per remaining genus (plus any genus-less taxa)
            rem_rows = conn.execute(
                """
                SELECT usda_symbol, genus, inat_taxon_id
                FROM species
                WHERE (family IS NULL OR family = '')
                  AND inat_taxon_id IS NOT NULL
                """
            ).fetchall()

        if rem_rows:
            rep_by_genus: dict[str, int] = {}
            no_genus_tids: list[int] = []
            for r in rem_rows:
                g = (r["genus"] or "").strip().lower()
                tid = int(r["inat_taxon_id"])
                if g:
                    rep_by_genus.setdefault(g, tid)
                else:
                    no_genus_tids.append(tid)

            query_tids = sorted(set(rep_by_genus.values()) | set(no_genus_tids))
            fam_by_tid = self._fetch_family_from_inat_taxa(query_tids)
            fam_by_genus = {
                g: fam_by_tid[tid] for g, tid in rep_by_genus.items() if tid in fam_by_tid
            }

            updates: list[tuple[str, str, str]] = []
            for r in rem_rows:
                g = (r["genus"] or "").strip().lower()
                tid = int(r["inat_taxon_id"])
                fam = fam_by_genus.get(g) or fam_by_tid.get(tid)
                if fam:
                    updates.append((fam, now, r["usda_symbol"]))

            if updates:
                with self.db.session() as conn:
                    conn.executemany(
                        "UPDATE species SET family = ?, updated_at = ? WHERE usda_symbol = ?",
                        updates,
                    )
                    filled_api = len(updates)

        with self.db.session() as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM species WHERE family IS NULL OR family = ''"
            ).fetchone()[0]

        return {
            "filled_local_genus": filled_local,
            "filled_inat_api": filled_api,
            "remaining_missing": int(remaining),
        }

    def store_observations(self, raw_results: list[dict[str, Any]]) -> tuple[int, int, int]:
        """Parse and upsert a batch of raw iNat observation dicts into SQLite."""
        obs_stored = 0
        photos_stored = 0
        pheno_stored = 0
        now = utc_now_iso()

        with self.db.session() as conn:
            for obs in raw_results:
                inat_id = obs.get("id")
                taxon = obs.get("taxon") or {}
                sci_name = (taxon.get("name") or obs.get("species_guess") or "").strip()
                if not inat_id or not sci_name:
                    continue

                inat_taxon_id = taxon.get("id")
                common_name = taxon.get("preferred_common_name")
                taxon_rank = taxon.get("rank")

                species_symbol = self._match_or_create_species(
                    conn,
                    inat_taxon_id=int(inat_taxon_id) if inat_taxon_id is not None else None,
                    scientific_name=sci_name,
                    common_name=common_name,
                    taxon_rank=taxon_rank,
                )

                # Coordinates: geojson is [lon, lat]
                lat: float | None = None
                lon: float | None = None
                geojson = obs.get("geojson") or {}
                coords = geojson.get("coordinates")
                if isinstance(coords, list) and len(coords) == 2:
                    lon, lat = float(coords[0]), float(coords[1])
                elif obs.get("location"):
                    try:
                        lat_s, lon_s = str(obs["location"]).split(",")
                        lat, lon = float(lat_s), float(lon_s)
                    except ValueError:
                        pass

                observed_on = obs.get("observed_on")
                doy = _compute_doy(observed_on)
                geoprivacy = obs.get("geoprivacy")
                taxon_geoprivacy = obs.get("taxon_geoprivacy")
                obscured = 1 if (
                    obs.get("obscured")
                    or geoprivacy in ("obscured", "private")
                    or taxon_geoprivacy in ("obscured", "private")
                ) else 0

                place_guess = obs.get("place_guess")
                state_code = _infer_state_code(obs.get("place_ids"), place_guess)
                description = (obs.get("description") or "").strip() or None
                tags = obs.get("tags") or []
                url = obs.get("uri") or f"https://www.inaturalist.org/observations/{inat_id}"

                # Extract phenology & alive/dead annotations
                alive_status: str | None = None
                phenology_entries: list[tuple[int, str, str, int]] = []
                for ann in obs.get("annotations") or []:
                    attr_id = ann.get("controlled_attribute_id")
                    val_id = ann.get("controlled_value_id")
                    vote_score = int(ann.get("vote_score") or 0)
                    if vote_score < 0:
                        continue
                    if attr_id == 17 and val_id in INAT_ALIVE_DEAD_MAP:
                        alive_status = INAT_ALIVE_DEAD_MAP[val_id]
                    elif (attr_id, val_id) in INAT_PHENOLOGY_MAP:
                        stage, category = INAT_PHENOLOGY_MAP[(attr_id, val_id)]
                        phenology_entries.append((int(inat_id), stage.value, category, vote_score))

                conn.execute(
                    """
                    INSERT INTO observations (
                        inat_id, uuid, url, species_symbol, inat_taxon_id,
                        scientific_name, common_name, taxon_rank, quality_grade,
                        observed_on, time_observed_at, observed_doy,
                        latitude, longitude, positional_accuracy_m,
                        geoprivacy, taxon_geoprivacy, obscured,
                        place_guess, state_code, description, tags_json,
                        alive_status, user_login, license_code, ingested_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(inat_id) DO UPDATE SET
                        species_symbol = excluded.species_symbol,
                        inat_taxon_id = excluded.inat_taxon_id,
                        scientific_name = excluded.scientific_name,
                        common_name = excluded.common_name,
                        quality_grade = excluded.quality_grade,
                        latitude = excluded.latitude,
                        longitude = excluded.longitude,
                        obscured = excluded.obscured,
                        description = excluded.description,
                        tags_json = excluded.tags_json,
                        alive_status = excluded.alive_status,
                        ingested_at = excluded.ingested_at
                    """,
                    (
                        int(inat_id),
                        obs.get("uuid"),
                        url,
                        species_symbol,
                        int(inat_taxon_id) if inat_taxon_id is not None else None,
                        sci_name,
                        common_name,
                        taxon_rank,
                        obs.get("quality_grade"),
                        observed_on,
                        obs.get("time_observed_at"),
                        doy,
                        lat,
                        lon,
                        obs.get("positional_accuracy"),
                        geoprivacy,
                        taxon_geoprivacy,
                        obscured,
                        place_guess,
                        state_code,
                        description,
                        json.dumps(tags) if tags else None,
                        alive_status,
                        (obs.get("user") or {}).get("login"),
                        obs.get("license_code"),
                        now,
                    ),
                )
                obs_stored += 1

                for idx, photo in enumerate(obs.get("photos") or []):
                    pid = photo.get("id")
                    if not pid:
                        continue
                    sq, med, lg = _photo_size_urls(photo.get("url"))
                    dims = photo.get("original_dimensions") or {}
                    conn.execute(
                        """
                        INSERT INTO observation_photos (
                            photo_id, inat_id, photo_index,
                            url_square, url_medium, url_large,
                            license_code, width, height
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(photo_id) DO UPDATE SET
                            url_medium = excluded.url_medium,
                            url_large = excluded.url_large
                        """,
                        (
                            int(pid),
                            int(inat_id),
                            idx,
                            sq,
                            med,
                            lg,
                            photo.get("license_code"),
                            dims.get("width"),
                            dims.get("height"),
                        ),
                    )
                    photos_stored += 1

                for entry in phenology_entries:
                    conn.execute(
                        """
                        INSERT INTO observation_phenology (
                            inat_id, phenology_stage, phenology_category, vote_score
                        )
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(inat_id, phenology_stage) DO UPDATE SET
                            vote_score = excluded.vote_score
                        """,
                        entry,
                    )
                    pheno_stored += 1

        return (obs_stored, photos_stored, pheno_stored)

    def ingest_batches(
        self,
        *,
        batch_size: int = 200,
        max_batches: int = 1,
        place_id: int = INAT_US_PLACE_ID,
        state: str | None = None,
        taxon_id: int = INAT_PLANTAE_TAXON_ID,
        species_name: str | None = None,
        user_login: str | None = None,
        quality_grade: str = "research",
        d1: str | None = None,
        d2: str | None = None,
        phenology_only: bool = False,
        photos_only: bool = True,
        order: str = "asc",
        cursor_key: str | None = None,
        reset_cursor: bool = False,
    ) -> IngestBatchResult:
        """Fetch observations in resumable batches using `id_above` (asc) or `id_below` (desc)."""
        self.db.init_db()

        if state:
            st = state.strip().upper()
            if st not in US_STATE_INAT_PLACE_IDS:
                raise ValueError(f"Unknown US state code: {state}")
            place_id = US_STATE_INAT_PLACE_IDS[st]

        if species_name:
            resolved = self.resolve_taxon_id_by_name(species_name)
            if resolved is None:
                raise ValueError(f"Could not find iNaturalist Plantae taxon for '{species_name}'")
            taxon_id = resolved

        per_page = max(1, min(200, batch_size))
        order = order.lower()
        if order not in ("asc", "desc"):
            raise ValueError("order must be 'asc' or 'desc'")

        clean_user = user_login.strip().lstrip("@") if user_login else None
        user_part = f":user={clean_user}" if clean_user else ""
        key = cursor_key or (
            f"inat:place={place_id}:taxon={taxon_id}:qg={quality_grade}"
            f":d1={d1 or '*'}:d2={d2 or '*'}:pheno={int(phenology_only)}:order={order}{user_part}"
        )

        if reset_cursor:
            self.db.reset_cursor(key)

        cursor = self.db.get_cursor(key)
        last_id = int(cursor["last_inat_id"]) if cursor else 0

        base_params: dict[str, Any] = {
            "taxon_id": taxon_id,
            "place_id": place_id,
            "quality_grade": quality_grade,
            "verifiable": "true",
            "geo": "true",
            "per_page": per_page,
            "order_by": "id",
            "order": order,
        }
        if clean_user:
            base_params["user_login"] = clean_user
        if photos_only:
            base_params["photos"] = "true"
        if d1:
            base_params["d1"] = d1
        if d2:
            base_params["d2"] = d2
        if phenology_only:
            base_params["term_id"] = 12  # Plant Phenology (Flowers & Fruits)

        total_fetched = 0
        total_obs = 0
        total_photos = 0
        total_pheno = 0
        batches_run = 0
        exhausted = False

        for _ in range(max_batches):
            req_params = dict(base_params)
            if last_id > 0:
                if order == "asc":
                    req_params["id_above"] = last_id
                else:
                    req_params["id_below"] = last_id

            payload = self._get_json("observations", req_params)
            results = payload.get("results") or []
            batches_run += 1

            if not results:
                exhausted = True
                self.db.upsert_cursor(
                    cursor_key=key,
                    last_inat_id=last_id,
                    params=base_params,
                    added_observations=0,
                    batches_added=0,
                    status="exhausted",
                )
                break

            ids = [int(r["id"]) for r in results if r.get("id") is not None]
            existing_count = 0
            if ids:
                with self.db.session() as conn:
                    qmarks = ",".join("?" for _ in ids)
                    existing_count = int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM observations WHERE inat_id IN ({qmarks})",
                            ids,
                        ).fetchone()[0]
                    )

            obs_n, photo_n, pheno_n = self.store_observations(results)
            total_fetched += len(results)
            new_obs_n = max(0, obs_n - existing_count)
            total_obs += new_obs_n
            total_photos += photo_n
            total_pheno += pheno_n

            if ids:
                last_id = max(ids) if order == "asc" else min(ids)

            # Fast-skip: if an entire full page is already in the DB, check whether a prior
            # overlapping cursor with identical filters already scanned further in this date band
            # so we jump directly past the already-harvested block instead of re-fetching pages.
            if ids and len(results) == per_page and new_obs_n == 0 and order == "desc":
                page_dates = [str(r.get("observed_on") or "")[:10] for r in results if r.get("observed_on")]
                if page_dates:
                    p_min_d, p_max_d = min(page_dates), max(page_dates)
                    with self.db.session() as conn:
                        other_cursors = conn.execute(
                            "SELECT cursor_key, last_inat_id, params_json FROM ingest_cursors WHERE cursor_key != ? AND last_inat_id > 0",
                            (key,),
                        ).fetchall()
                    for oc in other_cursors:
                        try:
                            op = json.loads(oc["params_json"] or "{}")
                        except json.JSONDecodeError:
                            continue
                        if (
                            op.get("place_id") == place_id
                            and op.get("taxon_id") == taxon_id
                            and op.get("quality_grade") == quality_grade
                            and op.get("order") == "desc"
                            and bool(op.get("term_id") == 12) == phenology_only
                            and (op.get("user_login") or None) == clean_user
                        ):
                            oc_d1 = op.get("d1") or "1900-01-01"
                            oc_d2 = op.get("d2") or "2999-12-31"
                            if oc_d1 <= p_min_d and p_max_d <= oc_d2 and int(oc["last_inat_id"]) < last_id:
                                last_id = int(oc["last_inat_id"])
                                break

            if len(results) < per_page:
                exhausted = True

            self.db.upsert_cursor(
                cursor_key=key,
                last_inat_id=last_id,
                params=base_params,
                added_observations=new_obs_n,
                batches_added=1,
                status="exhausted" if exhausted else "active",
            )

            if exhausted:
                break

        return IngestBatchResult(
            cursor_key=key,
            batches_run=batches_run,
            observations_fetched=total_fetched,
            observations_stored=total_obs,
            photos_stored=total_photos,
            phenology_stored=total_pheno,
            last_inat_id=last_id,
            exhausted=exhausted,
        )
