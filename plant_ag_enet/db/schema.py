"""SQLite schema definition, connection management, and shared DB utilities."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from plant_ag_enet.taxonomy import SUBSTRATE_SPECS

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[str, threading.RLock] = {}


def _lock_for_path(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock


def make_external_obs_id(data_source: str, source_record_id: str) -> int:
    """Deterministic negative 64-bit integer PK for non-iNaturalist records.

    Positive integers remain reserved for native iNaturalist observation IDs so
    all existing foreign-key joins (photos, phenology, substrates, gNATSGO,
    rainfall, stats, explorer) work seamlessly across all data sources.
    """
    digest = hashlib.blake2b(
        f"{data_source}:{source_record_id}".encode(),
        digest_size=8,
    ).digest()
    val = int.from_bytes(digest, "big") & ((1 << 62) - 1)
    return -(val or 1)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS substrate_taxonomy (
    code TEXT PRIMARY KEY,
    group_code TEXT NOT NULL,
    label TEXT NOT NULL,
    description TEXT NOT NULL,
    visual_cues TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS species (
    usda_symbol TEXT PRIMARY KEY,
    scientific_name TEXT NOT NULL,
    scientific_name_with_author TEXT,
    common_name TEXT,
    family TEXT,
    genus TEXT,
    taxon_rank TEXT NOT NULL DEFAULT 'species',
    inat_taxon_id INTEGER UNIQUE,
    source TEXT NOT NULL DEFAULT 'usda_plants',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_species_scientific_name
    ON species (scientific_name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_species_genus
    ON species (genus COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_species_family
    ON species (family COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS species_synonyms (
    synonym_scientific_name TEXT NOT NULL,
    synonym_symbol TEXT,
    accepted_usda_symbol TEXT NOT NULL REFERENCES species(usda_symbol) ON DELETE CASCADE,
    PRIMARY KEY (synonym_scientific_name, accepted_usda_symbol)
);

CREATE INDEX IF NOT EXISTS idx_synonyms_sci_name
    ON species_synonyms (synonym_scientific_name COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS observations (
    inat_id INTEGER PRIMARY KEY,
    uuid TEXT,
    url TEXT NOT NULL,
    species_symbol TEXT REFERENCES species(usda_symbol),
    inat_taxon_id INTEGER,
    scientific_name TEXT NOT NULL,
    common_name TEXT,
    taxon_rank TEXT,
    quality_grade TEXT,
    observed_on TEXT,
    time_observed_at TEXT,
    observed_doy INTEGER,
    latitude REAL,
    longitude REAL,
    positional_accuracy_m REAL,
    geoprivacy TEXT,
    taxon_geoprivacy TEXT,
    obscured INTEGER NOT NULL DEFAULT 0,
    place_guess TEXT,
    state_code TEXT,
    description TEXT,
    tags_json TEXT,
    alive_status TEXT,
    user_login TEXT,
    license_code TEXT,
    data_source TEXT NOT NULL DEFAULT 'inaturalist',
    source_record_id TEXT,
    source_collection TEXT,
    habitat_text TEXT,
    substrate_raw TEXT,
    occurrence_uid TEXT,
    ingested_at TEXT NOT NULL,
    pending_mask INTEGER DEFAULT 15
);

CREATE INDEX IF NOT EXISTS idx_obs_species ON observations (species_symbol, observed_on DESC);
CREATE INDEX IF NOT EXISTS idx_obs_inat_taxon ON observations (inat_taxon_id);
CREATE INDEX IF NOT EXISTS idx_obs_observed_on ON observations (observed_on);
CREATE INDEX IF NOT EXISTS idx_obs_state ON observations (state_code);
CREATE UNIQUE INDEX IF NOT EXISTS idx_obs_source_record
    ON observations (data_source, source_record_id)
    WHERE source_record_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_obs_pending_soil
    ON observations (inat_id)
    WHERE pending_mask IS NOT NULL AND (pending_mask & 1) != 0
      AND obscured = 0 AND latitude IS NOT NULL AND longitude IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_obs_pending_rain
    ON observations (observed_on, inat_id)
    WHERE pending_mask IS NOT NULL AND (pending_mask & 2) != 0
      AND latitude IS NOT NULL AND longitude IS NOT NULL AND observed_on IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_obs_pending_notes
    ON observations (inat_id DESC)
    WHERE pending_mask IS NOT NULL AND (pending_mask & 4) != 0;
CREATE INDEX IF NOT EXISTS idx_obs_pending_photo
    ON observations (inat_id DESC)
    WHERE pending_mask IS NOT NULL AND (pending_mask & 8) != 0;

CREATE TABLE IF NOT EXISTS observation_photos (
    photo_id INTEGER PRIMARY KEY,
    inat_id INTEGER NOT NULL REFERENCES observations(inat_id) ON DELETE CASCADE,
    photo_index INTEGER NOT NULL DEFAULT 0,
    url_square TEXT,
    url_medium TEXT,
    url_large TEXT,
    license_code TEXT,
    width INTEGER,
    height INTEGER
);

CREATE INDEX IF NOT EXISTS idx_photos_inat_id ON observation_photos (inat_id);

CREATE TABLE IF NOT EXISTS observation_phenology (
    inat_id INTEGER NOT NULL REFERENCES observations(inat_id) ON DELETE CASCADE,
    phenology_stage TEXT NOT NULL,
    phenology_category TEXT NOT NULL,
    vote_score INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (inat_id, phenology_stage)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_phenology_stage ON observation_phenology (phenology_stage);

CREATE TABLE IF NOT EXISTS observation_substrates (
    inat_id INTEGER NOT NULL REFERENCES observations(inat_id) ON DELETE CASCADE,
    source TEXT NOT NULL CHECK (source IN ('photo_vision', 'notes_nlp', 'gnatsgo_inferred', 'field_measured', 'manual')),
    substrate_code TEXT NOT NULL REFERENCES substrate_taxonomy(code),
    substrate_group TEXT NOT NULL,
    secondary_code TEXT REFERENCES substrate_taxonomy(code),
    confidence REAL NOT NULL DEFAULT 0.0,
    model_name TEXT,
    evidence_text TEXT,
    photo_id INTEGER NOT NULL DEFAULT 0,
    classified_at TEXT NOT NULL,
    PRIMARY KEY (inat_id, source, photo_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS gnatsgo_mapunits (
    mukey TEXT PRIMARY KEY,
    musym TEXT,
    muname TEXT,
    compname TEXT,
    comppct_r REAL,
    taxorder TEXT,
    taxsuborder TEXT,
    taxgrtgroup TEXT,
    taxclname TEXT,
    geomdesc TEXT,
    pmkind TEXT,
    pmorigin TEXT,
    drclassdcd TEXT,
    hydgrpdcd TEXT,
    flodfreqdcd TEXT,
    pondfreqprs REAL,
    slope_pct REAL,
    aws_0_25cm REAL,
    aws_0_100cm REAL,
    bedrock_depth_cm REAL,
    water_table_depth_cm REAL,
    texture_desc TEXT,
    sand_pct REAL,
    silt_pct REAL,
    clay_pct REAL,
    organic_matter_pct REAL,
    ph_h2o REAL,
    rock_frag_vol_pct REAL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gnatsgo_point_cache (
    lat_key REAL NOT NULL,
    lon_key REAL NOT NULL,
    mukey TEXT,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (lat_key, lon_key)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS observation_gnatsgo (
    inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
    mukey TEXT REFERENCES gnatsgo_mapunits(mukey),
    is_obscured_coord INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    enriched_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_obs_gnatsgo_mukey ON observation_gnatsgo (mukey);

CREATE TABLE IF NOT EXISTS observation_topography (
    inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
    elev_m REAL,
    slope_deg REAL,
    aspect_deg REAL,
    dem_source TEXT NOT NULL DEFAULT '3dep_10m',
    enriched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weather_daily_cache (
    lat_grid REAL NOT NULL,
    lon_grid REAL NOT NULL,
    obs_date TEXT NOT NULL,
    precip_mm REAL,
    rain_mm REAL,
    snowfall_cm REAL,
    temp_mean_c REAL,
    et0_mm REAL,
    PRIMARY KEY (lat_grid, lon_grid, obs_date)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS observation_rainfall (
    inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
    grid_lat REAL NOT NULL,
    grid_lon REAL NOT NULL,
    precip_7d_mm REAL,
    precip_14d_mm REAL,
    precip_30d_mm REAL,
    precip_60d_mm REAL,
    precip_90d_mm REAL,
    precip_180d_mm REAL,
    precip_365d_mm REAL,
    rain_30d_mm REAL,
    snow_30d_cm REAL,
    et0_30d_mm REAL,
    water_balance_30d_mm REAL,
    wet_days_30d INTEGER,
    days_since_rain_1mm INTEGER,
    days_since_rain_5mm INTEGER,
    max_daily_precip_30d_mm REAL,
    mean_temp_30d_c REAL,
    days_covered_365d INTEGER,
    precip_source TEXT,
    temp_source TEXT,
    enriched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_cursors (
    cursor_key TEXT PRIMARY KEY,
    last_inat_id INTEGER NOT NULL DEFAULT 0,
    params_json TEXT,
    total_observations INTEGER NOT NULL DEFAULT 0,
    batches_completed INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS harvest_coverage (
    data_source TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    d1 TEXT NOT NULL,
    d2 TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'exhausted',
    obs_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (data_source, scope_key, d1, d2)
);

CREATE INDEX IF NOT EXISTS idx_harvest_coverage_lookup
    ON harvest_coverage (data_source, scope_key, status);

CREATE TABLE IF NOT EXISTS api_request_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    api_name TEXT NOT NULL,
    requested_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_api_req_log_lookup
    ON api_request_log (api_name, requested_at);

CREATE TABLE IF NOT EXISTS species_substrate_stats (
    species_symbol TEXT PRIMARY KEY REFERENCES species(usda_symbol) ON DELETE CASCADE,
    scientific_name TEXT NOT NULL,
    common_name TEXT,
    n_observations INTEGER NOT NULL,
    n_exact_coord_obs INTEGER NOT NULL,
    n_with_notes_substrate INTEGER NOT NULL,
    n_with_photo_substrate INTEGER NOT NULL,
    n_with_gnatsgo INTEGER NOT NULL,
    dominant_substrate_code TEXT,
    dominant_substrate_group TEXT,
    dominant_notes_code TEXT,
    dominant_photo_code TEXT,
    dominant_gnatsgo_code TEXT,
    substrate_entropy REAL,
    substrate_specialist_score REAL,
    code_distribution_json TEXT NOT NULL,
    group_distribution_json TEXT NOT NULL,
    source_breakdown_json TEXT NOT NULL,
    gnatsgo_summary_json TEXT NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS species_rainfall_phenology_stats (
    species_symbol TEXT NOT NULL REFERENCES species(usda_symbol) ON DELETE CASCADE,
    scientific_name TEXT NOT NULL,
    phenology_stage TEXT NOT NULL,
    n_observations INTEGER NOT NULL,
    doy_median REAL,
    doy_min INTEGER,
    doy_max INTEGER,
    modal_month INTEGER,
    precip_7d_mean_mm REAL,
    precip_7d_median_mm REAL,
    precip_14d_mean_mm REAL,
    precip_14d_median_mm REAL,
    precip_30d_mean_mm REAL,
    precip_30d_median_mm REAL,
    precip_30d_std_mm REAL,
    precip_30d_p25_mm REAL,
    precip_30d_p75_mm REAL,
    precip_90d_mean_mm REAL,
    precip_90d_median_mm REAL,
    precip_365d_mean_mm REAL,
    precip_365d_median_mm REAL,
    water_balance_30d_mean_mm REAL,
    days_since_rain_1mm_median REAL,
    wet_days_30d_mean REAL,
    mean_temp_30d_mean_c REAL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (species_symbol, phenology_stage)
);

CREATE INDEX IF NOT EXISTS idx_rain_pheno_stage
    ON species_rainfall_phenology_stats (phenology_stage);

CREATE TABLE IF NOT EXISTS species_phenology_altitude (
    species_symbol TEXT NOT NULL REFERENCES species(usda_symbol) ON DELETE CASCADE,
    phenology_stage TEXT NOT NULL,
    n_obs INTEGER NOT NULL,
    elev_min_m REAL NOT NULL,
    elev_max_m REAL NOT NULL,
    elev_span_m REAL NOT NULL,
    elev_median_m REAL NOT NULL,
    doy_mean REAL NOT NULL,
    doy_std REAL NOT NULL,
    slope_days_per_100m REAL NOT NULL,
    intercept_doy REAL NOT NULL,
    r_value REAL NOT NULL,
    r2_univariate REAL NOT NULL,
    p_value REAL NOT NULL,
    adj_slope_days_per_100m REAL,
    adj_slope_days_per_deg_lat REAL,
    adj_intercept_doy REAL,
    r2_multivariate REAL,
    adj_t_stat_elev REAL,
    adj_p_value_elev REAL,
    elev_bins_json TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (species_symbol, phenology_stage)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_pheno_alt_stage_slope
    ON species_phenology_altitude (phenology_stage, adj_slope_days_per_100m DESC);

CREATE TABLE IF NOT EXISTS species_outlier_profiles (
    species_symbol TEXT PRIMARY KEY REFERENCES species(usda_symbol) ON DELETE CASCADE,
    profile_json TEXT NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observation_outliers (
    inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
    species_symbol TEXT NOT NULL REFERENCES species(usda_symbol) ON DELETE CASCADE,
    scientific_name TEXT NOT NULL,
    n_species_obs INTEGER NOT NULL DEFAULT 0,
    primary_axis TEXT NOT NULL CHECK (primary_axis IN ('substrate', 'soil', 'weather', 'phenology', 'multi')),
    overall_score REAL NOT NULL DEFAULT 0.0,
    substrate_score REAL NOT NULL DEFAULT 0.0,
    soil_score REAL NOT NULL DEFAULT 0.0,
    weather_score REAL NOT NULL DEFAULT 0.0,
    phenology_score REAL NOT NULL DEFAULT 0.0,
    reasons_json TEXT NOT NULL,
    species_profile_json TEXT NOT NULL DEFAULT '',
    computed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outliers_score
    ON observation_outliers (overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_outliers_axis_score
    ON observation_outliers (primary_axis, overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_outliers_species
    ON observation_outliers (species_symbol, overall_score DESC);

CREATE TABLE IF NOT EXISTS outlier_reviews (
    inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
    verdict TEXT NOT NULL CHECK (
        verdict IN (
            'valid_ecology',
            'bad_substrate',
            'bad_location_or_date',
            'bad_species_id',
            'bad_weather_or_soil',
            'needs_review'
        )
    ),
    suggested_substrate_code TEXT REFERENCES substrate_taxonomy(code),
    notes TEXT,
    reviewer TEXT NOT NULL DEFAULT 'human',
    reviewed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outlier_reviews_verdict
    ON outlier_reviews (verdict);

CREATE TABLE IF NOT EXISTS species_usda_characteristics (
    species_symbol TEXT PRIMARY KEY REFERENCES species(usda_symbol) ON DELETE CASCADE,
    usda_plant_id INTEGER,
    ph_min REAL,
    ph_max REAL,
    precip_min_mm REAL,
    precip_max_mm REAL,
    temp_min_c REAL,
    frost_free_days_min INTEGER,
    root_depth_min_cm REAL,
    adapted_coarse_soil INTEGER,
    adapted_medium_soil INTEGER,
    adapted_fine_soil INTEGER,
    drought_tolerance TEXT,
    moisture_use TEXT,
    salinity_tolerance TEXT,
    caco3_tolerance TEXT,
    anaerobic_tolerance TEXT,
    fertility_requirement TEXT,
    shade_tolerance TEXT,
    fire_tolerance TEXT,
    active_growth_period TEXT,
    bloom_period TEXT,
    raw_characteristics_json TEXT NOT NULL,
    synced_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS species_nwpl (
    species_symbol TEXT PRIMARY KEY REFERENCES species(usda_symbol) ON DELETE CASCADE,
    scientific_name TEXT NOT NULL,
    nwpl_version TEXT NOT NULL DEFAULT '2022',
    modal_status TEXT,
    wetland_index REAL,
    regions_json TEXT NOT NULL,
    synced_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_nwpl_modal_status
    ON species_nwpl (modal_status);

CREATE VIEW IF NOT EXISTS v_observation_overview AS
SELECT
    o.inat_id,
    o.url,
    o.species_symbol,
    o.scientific_name,
    o.common_name,
    o.observed_on,
    o.observed_doy,
    o.latitude,
    o.longitude,
    o.obscured,
    o.state_code,
    o.place_guess,
    (SELECT GROUP_CONCAT(p.phenology_stage, ',')
     FROM observation_phenology p WHERE p.inat_id = o.inat_id) AS phenology_stages,
    (SELECT s.substrate_code
     FROM observation_substrates s
     WHERE s.inat_id = o.inat_id AND s.source = 'photo_vision'
     ORDER BY s.confidence DESC LIMIT 1) AS photo_substrate,
    (SELECT s.substrate_code
     FROM observation_substrates s
     WHERE s.inat_id = o.inat_id AND s.source = 'notes_nlp'
     ORDER BY s.confidence DESC LIMIT 1) AS notes_substrate,
    (SELECT s.substrate_code
     FROM observation_substrates s
     WHERE s.inat_id = o.inat_id AND s.source = 'gnatsgo_inferred'
     ORDER BY s.confidence DESC LIMIT 1) AS gnatsgo_substrate,
    gm.muname AS gnatsgo_mapunit,
    gm.texture_desc AS gnatsgo_texture,
    gm.drclassdcd AS gnatsgo_drainage,
    gm.ph_h2o AS gnatsgo_ph,
    r.precip_7d_mm,
    r.precip_30d_mm,
    r.precip_90d_mm,
    r.precip_365d_mm,
    r.days_since_rain_1mm
FROM observations o
LEFT JOIN observation_gnatsgo og ON og.inat_id = o.inat_id
LEFT JOIN gnatsgo_mapunits gm ON gm.mukey = og.mukey
LEFT JOIN observation_rainfall r ON r.inat_id = o.inat_id;
"""


PENDING_SOIL = 1
PENDING_RAIN = 2
PENDING_NOTES = 4
PENDING_PHOTO = 8
PENDING_ALL = PENDING_SOIL | PENDING_RAIN | PENDING_NOTES | PENDING_PHOTO


def clear_pending_bits(conn: sqlite3.Connection, inat_ids: list[int] | set[int], bit: int) -> None:
    """Clear enrichment bit(s) in `observations.pending_mask` (NULL once all bits are 0)."""
    if not inat_ids:
        return
    ids = list(inat_ids)
    inv_bit = ~int(bit)
    for i in range(0, len(ids), 500):
        ch = ids[i : i + 500]
        qm = ",".join("?" for _ in ch)
        conn.execute(
            f"""
            UPDATE observations
            SET pending_mask = CASE
                WHEN (pending_mask & ?) = 0 THEN NULL
                ELSE (pending_mask & ?)
            END
            WHERE inat_id IN ({qm}) AND pending_mask IS NOT NULL
            """,
            (inv_bit, inv_bit, *ch),
        )


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Database:
    """SQLite database wrapper with WAL mode, schema initialization, and helpers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._write_lock = _lock_for_path(self.path)

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=45.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 45000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA cache_size = -262144;")
        conn.execute("PRAGMA mmap_size = 4294967296;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def read_session(self) -> Iterator[sqlite3.Connection]:
        """Lock-free read-only WAL session so SELECT queries never block concurrent writers."""
        conn = sqlite3.connect(self.path, timeout=45.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 45000;")
        conn.execute("PRAGMA cache_size = -262144;")
        conn.execute("PRAGMA mmap_size = 4294967296;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA query_only = ON;")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self.connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_db(self) -> None:
        """Create all tables, indexes, views, run lightweight migrations, and seed taxonomy."""
        # Step 1: Run any pre-SCHEMA_SQL table migrations needed on existing DBs
        # (so CREATE INDEX statements on new columns in SCHEMA_SQL always succeed).
        conn_pre = self.connect()
        try:
            tables = {
                row["name"]
                for row in conn_pre.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "observations" in tables:
                obs_cols = {
                    row["name"]
                    for row in conn_pre.execute("PRAGMA table_info(observations)").fetchall()
                }
                for col, ddl in (
                    ("data_source", "TEXT NOT NULL DEFAULT 'inaturalist'"),
                    ("source_record_id", "TEXT"),
                    ("source_collection", "TEXT"),
                    ("habitat_text", "TEXT"),
                    ("substrate_raw", "TEXT"),
                    ("occurrence_uid", "TEXT"),
                    ("pending_mask", "INTEGER DEFAULT 15"),
                ):
                    if col not in obs_cols:
                        conn_pre.execute(f"ALTER TABLE observations ADD COLUMN {col} {ddl}")

            if "observation_rainfall" in tables:
                rain_cols = {
                    row["name"]
                    for row in conn_pre.execute("PRAGMA table_info(observation_rainfall)").fetchall()
                }
                if "precip_source" not in rain_cols:
                    conn_pre.execute("ALTER TABLE observation_rainfall ADD COLUMN precip_source TEXT")
                if "temp_source" not in rain_cols:
                    conn_pre.execute("ALTER TABLE observation_rainfall ADD COLUMN temp_source TEXT")

            if "observation_substrates" in tables:
                sub_ddl = conn_pre.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='observation_substrates'"
                ).fetchone()["sql"]
                if "field_measured" not in (sub_ddl or ""):
                    conn_pre.commit()
                    conn_pre.execute("PRAGMA foreign_keys = OFF;")
                    conn_pre.execute("BEGIN")
                    conn_pre.execute(
                        """
                        CREATE TABLE observation_substrates_v2 (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            inat_id INTEGER NOT NULL REFERENCES observations(inat_id) ON DELETE CASCADE,
                            source TEXT NOT NULL CHECK (source IN ('photo_vision', 'notes_nlp', 'gnatsgo_inferred', 'field_measured', 'manual')),
                            substrate_code TEXT NOT NULL REFERENCES substrate_taxonomy(code),
                            substrate_group TEXT NOT NULL,
                            secondary_code TEXT REFERENCES substrate_taxonomy(code),
                            confidence REAL NOT NULL DEFAULT 0.0,
                            model_name TEXT,
                            evidence_text TEXT,
                            photo_id INTEGER NOT NULL DEFAULT 0,
                            classified_at TEXT NOT NULL,
                            UNIQUE (inat_id, source, photo_id)
                        )
                        """
                    )
                    conn_pre.execute(
                        """
                        INSERT INTO observation_substrates_v2 (
                            id, inat_id, source, substrate_code, substrate_group,
                            secondary_code, confidence, model_name, evidence_text,
                            photo_id, classified_at
                        )
                        SELECT
                            id, inat_id, source, substrate_code, substrate_group,
                            secondary_code, confidence, model_name, evidence_text,
                            photo_id, classified_at
                        FROM observation_substrates
                        """
                    )
                    conn_pre.execute("DROP VIEW IF EXISTS v_observation_overview")
                    conn_pre.execute("DROP TABLE observation_substrates")
                    conn_pre.execute("ALTER TABLE observation_substrates_v2 RENAME TO observation_substrates")
                    conn_pre.commit()
                    conn_pre.execute("PRAGMA foreign_keys = ON;")

            if "observation_outliers" in tables:
                out_ddl = conn_pre.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='observation_outliers'"
                ).fetchone()["sql"]
                if "phenology_score" not in (out_ddl or ""):
                    conn_pre.commit()
                    conn_pre.execute("PRAGMA foreign_keys = OFF;")
                    conn_pre.execute("BEGIN")
                    conn_pre.execute(
                        """
                        CREATE TABLE observation_outliers_v2 (
                            inat_id INTEGER PRIMARY KEY REFERENCES observations(inat_id) ON DELETE CASCADE,
                            species_symbol TEXT NOT NULL REFERENCES species(usda_symbol) ON DELETE CASCADE,
                            scientific_name TEXT NOT NULL,
                            n_species_obs INTEGER NOT NULL DEFAULT 0,
                            primary_axis TEXT NOT NULL CHECK (primary_axis IN ('substrate', 'soil', 'weather', 'phenology', 'multi')),
                            overall_score REAL NOT NULL DEFAULT 0.0,
                            substrate_score REAL NOT NULL DEFAULT 0.0,
                            soil_score REAL NOT NULL DEFAULT 0.0,
                            weather_score REAL NOT NULL DEFAULT 0.0,
                            phenology_score REAL NOT NULL DEFAULT 0.0,
                            reasons_json TEXT NOT NULL,
                            species_profile_json TEXT NOT NULL,
                            computed_at TEXT NOT NULL
                        )
                        """
                    )
                    conn_pre.execute(
                        """
                        INSERT INTO observation_outliers_v2 (
                            inat_id, species_symbol, scientific_name, n_species_obs,
                            primary_axis, overall_score, substrate_score, soil_score, weather_score,
                            phenology_score, reasons_json, species_profile_json, computed_at
                        )
                        SELECT
                            inat_id, species_symbol, scientific_name, n_species_obs,
                            primary_axis, overall_score, substrate_score, soil_score, weather_score,
                            0.0, reasons_json, species_profile_json, computed_at
                        FROM observation_outliers
                        """
                    )
                    conn_pre.execute("DROP TABLE observation_outliers")
                    conn_pre.execute("ALTER TABLE observation_outliers_v2 RENAME TO observation_outliers")
                    conn_pre.commit()
                    conn_pre.execute("PRAGMA foreign_keys = ON;")

            conn_pre.commit()
        finally:
            conn_pre.close()

        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.executemany(
                """
                INSERT INTO substrate_taxonomy (code, group_code, label, description, visual_cues)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code) DO UPDATE SET
                    group_code = excluded.group_code,
                    label = excluded.label,
                    description = excluded.description,
                    visual_cues = excluded.visual_cues
                """,
                [
                    (
                        spec.code.value,
                        spec.group.value,
                        spec.label,
                        spec.description,
                        spec.visual_cues,
                    )
                    for spec in SUBSTRATE_SPECS.values()
                ],
            )

    def get_cursor(self, cursor_key: str) -> dict[str, Any] | None:
        with self.session() as conn:
            row = conn.execute(
                "SELECT * FROM ingest_cursors WHERE cursor_key = ?", (cursor_key,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_cursor(
        self,
        cursor_key: str,
        last_inat_id: int,
        params: dict[str, Any],
        added_observations: int,
        batches_added: int = 1,
        status: str = "active",
    ) -> None:
        now = utc_now_iso()
        with self.session() as conn:
            conn.execute(
                """
                INSERT INTO ingest_cursors (
                    cursor_key, last_inat_id, params_json,
                    total_observations, batches_completed, status, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cursor_key) DO UPDATE SET
                    last_inat_id = excluded.last_inat_id,
                    params_json = excluded.params_json,
                    total_observations = ingest_cursors.total_observations + excluded.total_observations,
                    batches_completed = ingest_cursors.batches_completed + excluded.batches_completed,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    cursor_key,
                    last_inat_id,
                    json.dumps(params, sort_keys=True),
                    added_observations,
                    batches_added,
                    status,
                    now,
                ),
            )

    def reset_cursor(self, cursor_key: str) -> None:
        with self.session() as conn:
            conn.execute("DELETE FROM ingest_cursors WHERE cursor_key = ?", (cursor_key,))

    def load_recent_api_requests(
        self,
        api_name: str,
        *,
        window_seconds: float = 86400.0,
        now_epoch: float | None = None,
    ) -> list[float]:
        """Return wall-clock Unix timestamps of API requests within the rolling window."""
        import time as _time

        cutoff = (_time.time() if now_epoch is None else now_epoch) - window_seconds
        try:
            with self.read_session() as conn:
                rows = conn.execute(
                    """
                    SELECT requested_at
                    FROM api_request_log
                    WHERE api_name = ? AND requested_at >= ?
                    ORDER BY requested_at ASC
                    """,
                    (api_name, cutoff),
                ).fetchall()
                return [float(r[0]) for r in rows]
        except sqlite3.OperationalError:
            return []

    def record_api_request(
        self,
        api_name: str,
        requested_at: float,
        *,
        prune_before: float | None = None,
    ) -> None:
        """Persist one API request timestamp (and optionally prune expired entries)."""
        try:
            with self.session() as conn:
                conn.execute(
                    "INSERT INTO api_request_log (api_name, requested_at) VALUES (?, ?)",
                    (api_name, float(requested_at)),
                )
                if prune_before is not None:
                    conn.execute(
                        "DELETE FROM api_request_log WHERE api_name = ? AND requested_at < ?",
                        (api_name, float(prune_before)),
                    )
        except sqlite3.OperationalError:
            pass

    def get_status_summary(self, *, include_cursors: bool = True) -> dict[str, Any]:
        with self.read_session() as conn:
            counts: dict[str, Any] = {}
            for table in [
                "species",
                "species_synonyms",
                "observations",
                "observation_photos",
                "observation_phenology",
                "observation_substrates",
                "gnatsgo_mapunits",
                "observation_gnatsgo",
                "weather_daily_cache",
                "observation_rainfall",
                "species_substrate_stats",
                "species_rainfall_phenology_stats",
                "species_usda_characteristics",
                "species_nwpl",
            ]:
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

            counts["species_with_observations"] = conn.execute(
                "SELECT COUNT(DISTINCT species_symbol) FROM observations WHERE species_symbol IS NOT NULL"
            ).fetchone()[0]
            counts["species_with_inat_id"] = conn.execute(
                "SELECT COUNT(*) FROM species WHERE inat_taxon_id IS NOT NULL"
            ).fetchone()[0]

            obs_by_source = {
                row["data_source"]: row["cnt"]
                for row in conn.execute(
                    "SELECT COALESCE(data_source, 'inaturalist') AS data_source, COUNT(*) AS cnt "
                    "FROM observations GROUP BY COALESCE(data_source, 'inaturalist') ORDER BY cnt DESC"
                ).fetchall()
            }
            counts["observations_by_source"] = obs_by_source

            sub_by_source = {
                row["source"]: row["cnt"]
                for row in conn.execute(
                    "SELECT source, COUNT(*) AS cnt FROM observation_substrates GROUP BY source"
                ).fetchall()
            }
            counts["substrates_by_source"] = sub_by_source

            top_substrates = [
                dict(row)
                for row in conn.execute(
                    """
                    SELECT substrate_code, substrate_group, COUNT(*) AS cnt
                    FROM observation_substrates
                    WHERE substrate_code != 'UNKN'
                    GROUP BY substrate_code, substrate_group
                    ORDER BY cnt DESC
                    LIMIT 10
                    """
                ).fetchall()
            ]
            counts["top_substrates"] = top_substrates

            if include_cursors:
                cursors = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT cursor_key, last_inat_id, total_observations, batches_completed, status, updated_at "
                        "FROM ingest_cursors ORDER BY updated_at DESC"
                    ).fetchall()
                ]
                counts["cursors"] = cursors
            return counts
