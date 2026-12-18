"""Integration tests for USDA PLANTS parsing, SQLite storage, rainfall metrics, stats, and export."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.enrich.rainfall import DailyWeatherRow, compute_preceding_rainfall_metrics
from plant_ag_enet.export import export_relation
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.usda_plants import parse_usda_scientific_name, sync_usda_plants
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.taxonomy import PhenologyStage, SubstrateCode


def test_parse_usda_scientific_name():
    assert parse_usda_scientific_name("Acer rubrum L.") == ("Acer rubrum", "Acer", "species")
    assert parse_usda_scientific_name("Abies Mill.") == ("Abies", "Abies", "genus")
    assert parse_usda_scientific_name(
        "Abies concolor (Gord. & Glend.) Lindl. ex Hildebr. var. lowiana (Gord. & Glend.) Lemmon"
    ) == ("Abies concolor var. lowiana", "Abies", "variety")
    assert parse_usda_scientific_name(
        "Eriogonum umbellatum Torr. ssp. aureum (Gandog.) S. Stokes"
    ) == ("Eriogonum umbellatum subsp. aureum", "Eriogonum", "subspecies")
    assert parse_usda_scientific_name("Quercus ×bebbiana C.K. Schneid.") == (
        "Quercus ×bebbiana",
        "Quercus",
        "hybrid",
    )


def test_preceding_rainfall_metrics():
    obs_date = date(2025, 6, 15)
    daily: dict[date, DailyWeatherRow] = {}
    for delta in range(1, 366):
        d = obs_date - timedelta(days=delta)
        # Rain of 10mm 3 days prior, 2mm 10 days prior, 0 otherwise
        precip = 10.0 if delta == 3 else (2.0 if delta == 10 else 0.0)
        daily[d] = DailyWeatherRow(
            obs_date=d,
            precip_mm=precip,
            rain_mm=precip,
            snowfall_cm=0.0,
            temp_mean_c=20.0,
            et0_mm=4.0,
        )

    m = compute_preceding_rainfall_metrics(obs_date, daily)
    assert m["precip_7d_mm"] == 10.0
    assert m["precip_14d_mm"] == 12.0
    assert m["precip_30d_mm"] == 12.0
    assert m["precip_365d_mm"] == 12.0
    assert m["wet_days_30d"] == 2
    assert m["days_since_rain_1mm"] == 3
    assert m["days_since_rain_5mm"] == 3
    assert m["max_daily_precip_30d_mm"] == 10.0
    assert m["et0_30d_mm"] == 120.0
    assert m["water_balance_30d_mm"] == -108.0
    assert m["mean_temp_30d_c"] == 20.0
    assert m["days_covered_365d"] == 365


def test_end_to_end_offline_pipeline_and_stats(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_db()

    # 1. Sync sample USDA PLANTS checklist
    usda_file = tmp_path / "plantlst.txt"
    usda_file.write_text(
        '"Symbol","Synonym Symbol","Scientific Name with Author","Common Name","Family"\n'
        '"ERUM","","Eriogonum umbellatum Torr.","sulphur-flower buckwheat","Polygonaceae"\n'
        '"ERUM","ERUM2","Eriogonum umbelliferum Small","",""\n'
        '"ABIES","","Abies Mill.","fir","Pinaceae"\n',
        encoding="utf-8",
    )
    sync_res = sync_usda_plants(db, local_file=usda_file)
    assert sync_res.accepted_count == 1
    assert sync_res.synonym_count == 1

    # 2. Store two synthetic iNat observations (one flowering, one fruiting; one matches synonym!)
    ingestor = INatIngestor(db)
    raw_obs = [
        {
            "id": 1001,
            "uuid": "u-1001",
            "uri": "https://www.inaturalist.org/observations/1001",
            "quality_grade": "research",
            "observed_on": "2024-07-10",
            "geojson": {"type": "Point", "coordinates": [-105.5, 40.2]},
            "obscured": False,
            "place_guess": "Boulder County, CO, US",
            "place_ids": [1, 34],
            "description": "Growing between craggy granite rocks on a dry ridge.",
            "tags": ["alpine"],
            "taxon": {
                "id": 54947,
                "name": "Eriogonum umbellatum",
                "rank": "species",
                "preferred_common_name": "Sulphur-flower Buckwheat",
            },
            "photos": [
                {
                    "id": 9001,
                    "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/9001/square.jpg",
                    "license_code": "cc-by",
                    "original_dimensions": {"width": 1024, "height": 768},
                }
            ],
            "annotations": [
                {"controlled_attribute_id": 12, "controlled_value_id": 13, "vote_score": 1},
            ],
        },
        {
            "id": 1002,
            "uuid": "u-1002",
            "uri": "https://www.inaturalist.org/observations/1002",
            "quality_grade": "research",
            "observed_on": "2024-08-20",
            "geojson": {"type": "Point", "coordinates": [-105.6, 40.3]},
            "obscured": False,
            "place_guess": "Larimer County, CO, US",
            "place_ids": [1, 34],
            "description": "In rocky talus slope with sparse gravel.",
            "tags": [],
            "taxon": {
                "id": 999999,
                "name": "Eriogonum umbelliferum",  # synonym -> should map to ERUM!
                "rank": "species",
            },
            "photos": [],
            "annotations": [
                {"controlled_attribute_id": 12, "controlled_value_id": 14, "vote_score": 0},
            ],
        },
    ]
    n_obs, n_photos, n_pheno = ingestor.store_observations(raw_obs)
    assert (n_obs, n_photos, n_pheno) == (2, 1, 2)

    # Verify synonym linked to ERUM
    with db.session() as conn:
        syms = [r["species_symbol"] for r in conn.execute("SELECT species_symbol FROM observations").fetchall()]
        assert syms == ["ERUM", "ERUM"]

    # 3. Extract substrates from notes
    proc, cls = classify_notes_batch(db)
    assert (proc, cls) == (2, 2)

    # 4. Insert synthetic gNATSGO & rainfall records
    now = utc_now_iso()
    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO gnatsgo_mapunits (
                mukey, muname, texture_desc, drclassdcd, sand_pct, silt_pct, clay_pct,
                organic_matter_pct, ph_h2o, slope_pct, rock_frag_vol_pct, fetched_at
            )
            VALUES ('500', 'Rock outcrop-Catamount complex', 'Gravelly sandy loam', 'Somewhat excessively drained',
                    68.0, 22.0, 10.0, 2.1, 6.4, 32.0, 45.0, ?)
            """,
            (now,),
        )
        for oid, p30, p90, dsr in [(1001, 45.0, 140.0, 4), (1002, 18.0, 95.0, 11)]:
            conn.execute(
                "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, '500', 0, 'ok', ?)",
                (oid, now),
            )
            conn.execute(
                """
                INSERT INTO observation_substrates (
                    inat_id, source, substrate_code, substrate_group, confidence,
                    model_name, evidence_text, photo_id, classified_at
                )
                VALUES (?, 'gnatsgo_inferred', 'CRAG', 'ROCK', 0.85, 'gnatsgo-rules-v1', 'rock outcrop', 0, ?)
                """,
                (oid, now),
            )
            conn.execute(
                """
                INSERT INTO observation_rainfall (
                    inat_id, grid_lat, grid_lon,
                    precip_7d_mm, precip_14d_mm, precip_30d_mm, precip_60d_mm,
                    precip_90d_mm, precip_180d_mm, precip_365d_mm,
                    water_balance_30d_mm, wet_days_30d, days_since_rain_1mm,
                    mean_temp_30d_c, days_covered_365d, enriched_at
                )
                VALUES (?, 40.2, -105.5, 10.0, 20.0, ?, 60.0, ?, 200.0, 450.0, -30.0, 6, ?, 16.5, 365, ?)
                """,
                (oid, p30, p90, dsr, now),
            )

    # 5. Compute stats
    st_res = compute_all_stats(db)
    assert st_res.species_substrate_rows == 1
    assert st_res.species_rainfall_phenology_rows == 3  # ALL, FLOWERING, FRUITING

    with db.session() as conn:
        sp_stat = dict(conn.execute("SELECT * FROM species_substrate_stats WHERE species_symbol = 'ERUM'").fetchone())
        assert sp_stat["dominant_substrate_code"] == SubstrateCode.CRAG.value
        assert sp_stat["dominant_substrate_group"] == "ROCK"
        assert sp_stat["n_with_gnatsgo"] == 2
        g_sum = json.loads(sp_stat["gnatsgo_summary_json"])
        assert g_sum["continuous"]["ph_h2o"]["median"] == 6.4

        rain_rows = {
            r["phenology_stage"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM species_rainfall_phenology_stats WHERE species_symbol = 'ERUM'"
            ).fetchall()
        }
        assert set(rain_rows.keys()) == {"ALL", PhenologyStage.FLOWERING.value, PhenologyStage.FRUITING.value}
        assert rain_rows["FLOWERING"]["precip_30d_median_mm"] == 45.0
        assert rain_rows["FRUITING"]["precip_30d_median_mm"] == 18.0
        assert rain_rows["ALL"]["precip_30d_mean_mm"] == 31.5

    # 6. Export CSV & JSONL
    csv_out = tmp_path / "stats.csv"
    jsonl_out = tmp_path / "overview.jsonl"
    assert export_relation(db, "species_substrate_stats", csv_out) == 1
    assert export_relation(db, "v_observation_overview", jsonl_out) == 2
    assert "ERUM" in csv_out.read_text(encoding="utf-8")
