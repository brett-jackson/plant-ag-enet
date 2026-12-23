"""Tests for multi-source ingestors (SEINet, BLM AIM, USA-NPN) and web harvester controls."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from plant_ag_enet.db.schema import Database, make_external_obs_id, utc_now_iso
from plant_ag_enet.ingest.blm_aim import BlmAimIngestor, infer_aim_field_substrate
from plant_ag_enet.ingest.seinet import SEINetIngestor
from plant_ag_enet.ingest.usa_npn import UsaNpnIngestor
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.taxonomy import SubstrateCode
from plant_ag_enet.web import (
    ExplorerQueries,
    HarvesterController,
    _parse_run_metrics,
    make_handler,
)


def _seed_species(db: Database) -> None:
    db.init_db()
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO species (
                usda_symbol, scientific_name, common_name, family, genus, taxon_rank, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'species', ?)
            """,
            [
                ("ERFA2", "Eriogonum fasciculatum", "Eastern Mojave buckwheat", "Polygonaceae", "Eriogonum", now),
                ("JUOS", "Juniperus osteosperma", "Utah juniper", "Cupressaceae", "Juniperus", now),
                ("ACRU", "Acer rubrum", "Red maple", "Sapindaceae", "Acer", now),
            ],
        )


def test_external_obs_id_deterministic_negative() -> None:
    a = make_external_obs_id("seinet", "12345")
    b = make_external_obs_id("seinet", "12345")
    c = make_external_obs_id("blm_aim", "12345")
    assert a == b
    assert a < 0
    assert c < 0
    assert a != c


def test_aim_field_substrate_inference() -> None:
    res = infer_aim_field_substrate(
        {
            "AH_RockCover": 42.0,
            "BareSoilCover": 18.0,
            "AH_TotalLitterCover": 20.0,
            "EcolSiteName": "Dry Mountain Shale Outcrop",
        }
    )
    assert res is not None
    primary, secondary, conf, evidence = res
    assert primary == SubstrateCode.CRAG
    assert secondary == SubstrateCode.CLAY
    assert conf >= 0.7
    assert "rock=42.0%" in evidence

    # Arid sagebrush plot with herbaceous litter & 0% duff must NOT become forest DUFF
    arid = infer_aim_field_substrate(
        {
            "AH_RockCover": 5.3,
            "BareSoilCover": 20.7,
            "AH_TotalLitterCover": 67.3,
            "AH_DuffCover": 0.0,
            "EcolSiteName": "Upland Loam (Wyoming Big Sagebrush)",
        }
    )
    assert arid is not None
    assert arid[0] == SubstrateCode.LOAM

    # True measured forest duff stays DUFF
    forest = infer_aim_field_substrate(
        {
            "AH_RockCover": 4.0,
            "BareSoilCover": 2.0,
            "AH_TotalLitterCover": 60.0,
            "AH_DuffCover": 32.0,
            "EcolSiteName": "Dry Ponderosa Pine Woodland",
        }
    )
    assert forest is not None
    assert forest[0] == SubstrateCode.DUFF

    # Arid steppe bryophyte biocrust must NOT override underlying mineral soil into primary MOSS
    biocrust = infer_aim_field_substrate(
        {
            "AH_RockCover": 0.0,
            "BareSoilCover": 1.0,
            "AH_TotalLitterCover": 85.0,
            "AH_DuffCover": 0.0,
            "AH_MossCover": 34.0,
            "AH_BiocrustCover": 34.0,
            "EcolSiteName": "Clayey-Steep Dry Grassland 10-12 PZ",
        }
    )
    assert biocrust is not None
    assert biocrust[0] == SubstrateCode.CLAY
    assert biocrust[1] == SubstrateCode.MOSS

    # True dominant tundra/wetland moss carpet stays MOSS
    tundra = infer_aim_field_substrate(
        {
            "AH_RockCover": 2.0,
            "BareSoilCover": 0.0,
            "AH_TotalLitterCover": 15.0,
            "AH_DuffCover": 20.0,
            "AH_MossCover": 72.0,
            "EcolSiteName": "Wet Spruce Moss Woodland",
        }
    )
    assert tundra is not None
    assert tundra[0] == SubstrateCode.MOSS

    # Poorly drained 97.9% quartz sand (e.g. Florida Smyrna fine sand) must infer SAND, not MUDD
    from plant_ag_enet.substrate.gnatsgo_infer import infer_substrate_from_gnatsgo

    smyrna = infer_substrate_from_gnatsgo(
        {
            "muname": "Smyrna fine sand",
            "texture_desc": "Fine sand",
            "drclassdcd": "Poorly drained",
            "pondfreqprs": 0.0,
            "sand_pct": 97.9,
            "clay_pct": 1.5,
            "organic_matter_pct": 2.0,
        }
    )
    assert smyrna.primary_code == SubstrateCode.SAND
    assert smyrna.secondary_code == SubstrateCode.WETB


def test_seinet_blm_aim_and_usa_npn_ingestors(tmp_path: Path) -> None:
    db = Database(tmp_path / "multi.db")
    _seed_species(db)

    # 1. SEINet ingestor (mocked API)
    seinet = SEINetIngestor(db, min_interval_s=0.0)
    seinet._get_json = lambda path, params: {  # type: ignore[method-assign]
        "endOfRecords": True,
        "results": [
            {
                "occid": 99001,
                "occurrenceID": "uuid-seinet-1",
                "sciname": "Eriogonum fasciculatum var. polifolium",
                "decimalLatitude": 33.45,
                "decimalLongitude": -111.82,
                "coordinateUncertaintyInMeters": 50,
                "eventDate": "2024-04-12",
                "country": "United States",
                "stateProvince": "Arizona",
                "locality": "Superstition Mountains",
                "habitat": "Granitic rock crevices on steep rocky slope",
                "substrate": "granite bedrock",
                "reproductiveCondition": "flowers and young fruit",
                "institutionCode": "ASU",
                "basisOfRecord": "PreservedSpecimen",
            }
        ],
    }
    res_s = seinet.ingest_collection(collid=1, max_records=10)
    assert res_s.observations_stored == 1
    assert res_s.species_matched == 1
    assert res_s.phenology_stored >= 2
    assert res_s.substrates_stored == 1

    # 2. BLM AIM ingestor (mocked ArcGIS)
    aim = BlmAimIngestor(db, min_interval_s=0.0)

    def _fake_arcgis(url: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "TerrADat_Hub" in url:
            return [
                {
                    "OBJECTID": 1,
                    "PrimaryKey": "CO_PLOT_001",
                    "PlotID": "GJFO-134",
                    "State": "CO",
                    "CountyName": "Mesa",
                    "Latitude_NAD83": 39.127,
                    "Longitude_NAD83": -108.23,
                    "DateVisited": 1727352000000,
                    "EcologicalSiteId": "R048AY242CO",
                    "EcolSiteName": "Dry Mountain Shale",
                    "BareSoilCover": 18.0,
                    "AH_RockCover": 38.0,
                    "AH_TotalLitterCover": 25.0,
                    "AH_DuffCover": 0.0,
                    "AH_MossCover": 1.0,
                    "AH_WaterCover": 0.0,
                }
            ]
        return [
            {
                "PrimaryKey": "CO_PLOT_001",
                "CurrentPLANTSCode": "JUOS",
                "ScientificName": "Juniperus osteosperma",
                "CommonName": "Utah juniper",
                "AH_SpeciesCover": 12.5,
                "GlobalID": "{GUID-1}",
            }
        ]

    aim._query_arcgis = _fake_arcgis  # type: ignore[method-assign]
    res_a = aim.ingest_plots(state="CO", max_plots=10)
    assert res_a.observations_stored == 1
    assert res_a.species_matched == 1
    assert res_a.substrates_stored == 1

    # 3. USA-NPN ingestor (mocked REST)
    npn = UsaNpnIngestor(db)
    npn._fetch_observations = lambda params: [  # type: ignore[method-assign]
        {
            "observation_id": 5001,
            "individual_id": 8801,
            "site_id": 57029,
            "kingdom": "Plantae",
            "genus": "Acer",
            "species": "rubrum",
            "common_name": "red maple",
            "state": "MA",
            "latitude": 42.538,
            "longitude": -72.172,
            "observation_date": "2025-05-01",
            "phenophase_status": 1,
            "phenophase_description": "Breaking leaf buds",
        },
        {
            "observation_id": 5002,
            "individual_id": 8801,
            "site_id": 57029,
            "kingdom": "Plantae",
            "genus": "Acer",
            "species": "rubrum",
            "common_name": "red maple",
            "state": "MA",
            "latitude": 42.538,
            "longitude": -72.172,
            "observation_date": "2025-05-01",
            "phenophase_status": 1,
            "phenophase_description": "Open flowers",
        },
        {
            "observation_id": 5003,
            "individual_id": 8801,
            "site_id": 57029,
            "kingdom": "Plantae",
            "genus": "Acer",
            "species": "rubrum",
            "common_name": "red maple",
            "state": "MA",
            "latitude": 42.538,
            "longitude": -72.172,
            "observation_date": "2025-05-01",
            "phenophase_status": 0,  # negative absence ignored
            "phenophase_description": "Ripe fruits",
        },
    ]
    res_n = npn.ingest_range(d1="2025-05-01", d2="2025-05-02")
    assert res_n.observations_stored == 1
    assert res_n.species_matched == 1
    assert res_n.phenology_stored == 2

    # Downstream stats & status work seamlessly across all 3 external sources
    stats_res = compute_all_stats(db)
    assert stats_res.species_substrate_rows == 3
    summary = db.get_status_summary()
    assert summary["observations_by_source"] == {"blm_aim": 1, "seinet": 1, "usa_npn": 1}
    assert summary["substrates_by_source"]["field_measured"] == 1
    assert summary["substrates_by_source"]["notes_nlp"] == 1


def test_harvester_controller_and_http_endpoints(tmp_path: Path) -> None:
    db = Database(tmp_path / "web.db")
    db.init_db()
    log_file = tmp_path / "overnight_summer.log"
    log_file.write_text(
        "2026-12-19 00:29:40 [INFO] Starting overnight batch runner (pid=94331, hours=720.00, batch_size=50)\n"
        "2026-12-19 00:29:40 [INFO] --- Cycle 1 starting ---\n"
        "2026-12-19 00:29:41 [INFO] [Cycle 1] iNat: +50 obs (+96 photos, +95 phenology, last_id=372463108, exhausted=False)\n"
        "2026-12-19 00:29:44 [INFO] [Cycle 1] Photo substrate (cnn:convnext+dinov2): 50/50 classified\n"
        "2026-12-19 00:30:14 [INFO] [Cycle 1] gNATSGO: +48 enriched (2 cache hits, 0 no_cov, 0 errors)\n"
        "2026-12-19 00:35:00 [INFO] [Cycle 10] Radar+GridMET batch: +500 CONUS, +2 AK/HI/PR (radar dl=0 cached=500, gridmet dl=0, err=0)\n"
        "2026-12-19 00:35:05 [INFO] [Cycle 10] Stats refreshed: 5824 species substrate rows, 22488 rainfall×phenology rows (cycle 120.0s)\n",
        encoding="utf-8",
    )

    metrics = _parse_run_metrics(log_file.read_text(encoding="utf-8").splitlines())
    assert metrics["planned_hours"] == 720.0
    assert metrics["obs_added"] == 50
    assert metrics["photos_classified"] == 50
    assert metrics["gnatsgo_enriched"] == 48
    assert metrics["rainfall_enriched"] == 502
    assert metrics["species_count"] == 5824

    ctrl = HarvesterController(db.path, log_file=log_file, pid_file=tmp_path / "test.pid")
    cmd = ctrl.build_command(ctrl._sanitize_config({"user_login": "@alice_botanist"}))
    assert "--hours" in cmd and "720.0" in cmd
    assert "--rainfall-every" in cmd
    assert "--user" in cmd and "alice_botanist" in cmd

    # Verify INatIngestor passes user_login to API and includes it in cursor_key
    from plant_ag_enet.ingest.inat import INatIngestor

    seen_params: dict[str, Any] = {}
    inat = INatIngestor(db, min_interval_s=0.0)

    def _fake_inat(path: str, params: dict[str, Any]) -> dict[str, Any]:
        seen_params.update(params)
        return {"results": []}

    inat._get_json = _fake_inat  # type: ignore[method-assign]
    ing_res = inat.ingest_batches(user_login="@alice_botanist", max_batches=1)
    assert seen_params["user_login"] == "alice_botanist"
    assert ":user=alice_botanist" in ing_res.cursor_key

    # Spin up local test HTTP server and verify /api/harvester/status & /api/harvester/stop when idle
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ExplorerQueries(db), ctrl))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/harvester/status") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["running"] is False
            assert data["config"]["hours"] == 720.0
            assert data["metrics"]["obs_added"] == 50
            assert len(data["log_lines"]) == 7

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/harvester/all") as resp:
            assert resp.status == 200
            all_data = json.loads(resp.read().decode("utf-8"))
            assert set(all_data["sources"].keys()) == {
                "coordinated",
                "inaturalist",
                "seinet",
                "blm_aim",
                "usa_npn",
            }
            assert "weather_cache_gb" in all_data
            assert all_data["any_running"] is False

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/us_map") as resp:
            assert resp.status == 200
            map_data = json.loads(resp.read().decode("utf-8"))
            assert map_data["viewBox"] == [960, 600]
            assert len(map_data["states"]) == 52
            assert "CO" in map_data["states"] and "AK" in map_data["states"] and "HI" in map_data["states"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert "Start 1-Month Run" in html
            assert "Start Coordinated Sweep" in html
            assert "Harvest Region Map" in html
            assert "Run Progress Graph" in html
            assert "SEINet" in html and "BLM AIM" in html and "USA-NPN" in html
    finally:
        server.shutdown()
        server.server_close()


def test_harvester_button_reset_on_natural_completion(tmp_path: Path) -> None:
    """Verify running/stopping/pid reset cleanly as soon as a short run finishes."""
    import sys
    import time

    db = Database(tmp_path / "reset.db")
    db.init_db()
    log_file = tmp_path / "short.log"
    pid_file = tmp_path / "short.pid"
    ctrl = HarvesterController(db.path, source="seinet", log_file=log_file, pid_file=pid_file)

    # Mock build_command to spawn a tiny real subprocess that writes PID, emits Progress, and exits cleanly
    script = (
        "import os, time, pathlib; "
        f"p = pathlib.Path({str(pid_file)!r}); "
        f"l = pathlib.Path({str(log_file)!r}); "
        "p.write_text(str(os.getpid())); "
        "l.write_text('2026-12-19 13:00:00 [INFO] Starting overnight batch runner (source=seinet, pid=1, hours=0.01, baseline_species=10)\\n"
        "2026-12-19 13:00:01 [INFO] --- Cycle 1 starting ---\\n"
        "2026-12-19 13:00:01 [INFO] [Cycle 1] Progress: total_obs_added=+25, new_species_added=+7, db_species=17, db_obs=25\\n'); "
        "time.sleep(0.35); "
        "p.unlink(missing_ok=True); "
        "l.open('a').write('2026-12-19 13:00:02 [INFO] Overnight runner stopped (max_cycles): 1 cycles in 0.0 min\\n')"
    )
    ctrl.build_command = lambda cfg: [sys.executable, "-c", script]  # type: ignore[method-assign]

    started, st_start = ctrl.start({"max_cycles": 1})
    assert started is True
    assert st_start["running"] is True
    assert st_start["pid"] is not None

    # Wait up to 3s for natural completion & automatic reset
    st_final = st_start
    for _ in range(30):
        time.sleep(0.1)
        st_final = ctrl.get_status()
        if not st_final["running"]:
            break

    assert st_final["running"] is False
    assert st_final["stopping"] is False
    assert st_final["pid"] is None
    assert st_final["metrics"]["obs_added"] == 25
    assert st_final["metrics"]["new_species_added"] == 7
    assert len(st_final["metrics"]["series"]) == 2  # origin + cycle 1
    assert st_final["metrics"]["stopped_summary"].startswith("max_cycles:")

    # Confirm a subsequent run can start immediately (Play button unlocked!)
    started_again, st_again = ctrl.start({"max_cycles": 1})
    assert started_again is True
    assert st_again["running"] is True
    for _ in range(30):
        time.sleep(0.1)
        if not ctrl.get_status()["running"]:
            break
    assert ctrl.get_status()["running"] is False


def test_text_ml_classifier_train_and_classify_notes_batch(tmp_path: Path) -> None:
    """Train the local two-head text ML model (TF-IDF+regex mode) and run classify_notes_batch."""
    from plant_ag_enet.substrate.notes import classify_notes_batch
    from plant_ag_enet.substrate.text_ml import train_text_classifier

    samples = [
        ("granite rock crevice on cliff face", "CRAG"),
        ("steep granite outcrop ledges", "CRAG"),
        ("rocky talus boulder slope", "TALU"),
        ("loose basalt talus scree", "TALU"),
        ("sandy desert wash and dunes", "SAND"),
        ("deep loose beach sand", "SAND"),
        ("limestone calcareous outcrop hills", "CALC"),
        ("gypsum flats and caliche soil", "CALC"),
        ("roadside ditch along dirt road", "ROAD"),
        ("highway shoulder gravel verge", "ROAD"),
        ("moist streambank riparian margin", "WETB"),
        ("creekside wet seep meadow", "WETB"),
        ("Saw this pretty wildflower on my walk", "UNKN"),
        ("Growing with Larrea tridentata and Yucca", "UNKN"),
        ("Nice afternoon hike, blooming nicely", "UNKN"),
        ("Associated with Pinus ponderosa and Quercus", "UNKN"),
    ] * 3  # 48 samples across 7 classes
    labels_file = tmp_path / "labels.jsonl"
    with labels_file.open("w", encoding="utf-8") as fh:
        for idx, (txt, code) in enumerate(samples):
            fh.write(json.dumps({"inat_id": idx + 1, "combined_text": f"{txt} #{idx}", "substrate_code": code}) + "\n")

    out_dir = tmp_path / "text_model"
    summary = train_text_classifier(labels_file, output_dir=out_dir, use_embeddings=False, seed=42)
    assert summary.model_path.exists()
    assert summary.exact_accuracy >= 0.70

    db = Database(tmp_path / "notes_ml.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                habitat_text, data_source, ingested_at
            ) VALUES (
                -101, 'https://example.org/1', 'ERFA2', 'Eriogonum fasciculatum', '2024-05-01',
                'granite rock crevice on steep cliff face', 'seinet', ?
            )
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                description, data_source, ingested_at
            ) VALUES (
                -102, 'https://example.org/2', 'ACRU', 'Acer rubrum', '2024-05-01',
                'Saw this pretty wildflower on my walk', 'inaturalist', ?
            )
            """,
            (now,),
        )

    proc, cls = classify_notes_batch(
        db,
        limit=10,
        reclassify=True,
        backend="ml",
        model_path=str(summary.model_path),
    )
    assert proc == 2
    assert cls == 1
    with db.session() as conn:
        row = conn.execute(
            "SELECT substrate_code, model_name FROM observation_substrates WHERE inat_id = -101 AND source = 'notes_nlp'"
        ).fetchone()
        assert row is not None
        assert row["substrate_code"] == "CRAG"
        assert row["model_name"] == "text-ml:tfidf"


def test_date_coverage_gap_subtraction_and_batched_gnatsgo(tmp_path: Path) -> None:
    """Verify date-coverage interval subtraction prevents redundant re-harvesting, and batched gNATSGO SQL works."""
    from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
    from plant_ag_enet.ingest.coverage import (
        make_scope_key,
        record_covered_range,
        subtract_covered_ranges,
    )

    db = Database(tmp_path / "cov.db")
    _seed_species(db)
    scope = make_scope_key("usa_npn", state="CO")

    # Record two adjacent exhausted intervals -> should coalesce into 2025-05-01..2025-09-30
    record_covered_range(db, data_source="usa_npn", scope_key=scope, d1="2025-05-01", d2="2025-07-15", obs_count=400)
    record_covered_range(db, data_source="usa_npn", scope_key=scope, d1="2025-07-16", d2="2025-09-30", obs_count=500)

    # Disjoint earlier year repeated 70 times must NOT exponentially double obs_count!
    record_covered_range(db, data_source="usa_npn", scope_key=scope, d1="2018-01-01", d2="2018-12-31", obs_count=100)
    for day in range(1, 25):
        ds = f"2000-01-{day:02d}"
        record_covered_range(db, data_source="usa_npn", scope_key=scope, d1=ds, d2=ds, obs_count=1)
    with db.session() as conn:
        max_cnt = conn.execute("SELECT MAX(obs_count) FROM harvest_coverage").fetchone()[0]
        assert max_cnt == 900  # 400 + 500 only; disjoint intervals never double!

    # Fully covered sub-range -> 0 gaps!
    assert subtract_covered_ranges(db, data_source="usa_npn", scope_key=scope, d1="2025-06-01", d2="2025-08-31") == []
    # Wider range -> only uncovered before/after gaps!
    assert subtract_covered_ranges(db, data_source="usa_npn", scope_key=scope, d1="2025-01-01", d2="2025-12-31") == [
        ("2025-01-01", "2025-04-30"),
        ("2025-10-01", "2025-12-31"),
    ]

    # Test batched gNATSGO SQL enrich_batch (mocking _post_sda)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, data_source, ingested_at
            ) VALUES (?, ?, 'ERFA2', 'Eriogonum fasciculatum', '2025-06-01', ?, ?, 0, 'inaturalist', ?)
            """,
            [
                (1001, "https://example.org/1", 40.015, -105.270, now),
                (1002, "https://example.org/2", 33.450, -111.820, now),
            ],
        )

    enricher = GnatsgoEnricher(db, min_interval_s=0.0)
    calls: list[str] = []

    def _fake_post(sql: str, *, fmt: str = "JSON+COLUMNNAME") -> list[list[Any]]:
        calls.append(sql)
        if "OUTER APPLY" in sql:
            return [["0", "111111"], ["1", "222222"]]
        return [
            ["mukey", "musym", "muname", "compname", "comppct_r", "taxorder", "texture_desc", "sandtotal_r", "silttotal_r", "claytotal_r", "om_r", "ph1to1h2o_r", "rock_frag_vol_pct", "drclassdcd", "slopegraddcp"],
            ["111111", "A1", "Granite rock outcrop", "Rock outcrop", "80", "Entisols", "Very gravelly sandy loam", "70", "20", "10", "1.2", "6.5", "45", "Well drained", "25"],
            ["222222", "B2", "Deep desert sand", "Rositas", "85", "Entisols", "Fine sand", "92", "5", "3", "0.4", "7.8", "2", "Excessively drained", "3"],
        ]

    enricher._post_sda = _fake_post  # type: ignore[method-assign]
    res = enricher.enrich_batch(limit=10, spatial_batch_size=25)
    assert res.enriched == 2
    assert len(calls) == 2  # 1 batched mukey query + 1 batched mapunit attributes query for BOTH points!

    # Verify async Consumer log parsing
    c_metrics = _parse_run_metrics(
        [
            "2026-12-19 15:00:00 [INFO] Starting overnight batch runner (mode=producer-consumer, source=inaturalist, pid=1, hours=720.00, baseline_species=5000)",
            "2026-12-19 15:00:01 [INFO] --- Cycle 1 starting ---",
            "2026-12-19 15:00:02 [INFO] [Cycle 1] iNat: +200 obs (+350 photos, +340 phenology, last_id=300000, exhausted=False)",
            "2026-12-19 15:00:05 [INFO] [Consumer:ML] Notes substrate: 12/80 classified",
            "2026-12-19 15:00:08 [INFO] [Consumer:ML] Photo substrate (cnn:convnext+dinov2): 200/200 classified",
            "2026-12-19 15:00:12 [INFO] [Consumer:gNATSGO] +185 enriched (10 cache hits, 0 no_cov, 0 errors)",
            "2026-12-19 15:01:00 [INFO] [Consumer:Rainfall] Radar+GridMET batch: +1800 CONUS, +15 AK/HI/PR (radar dl=0 cached=400, gridmet dl=0, err=0)",
            "2026-12-19 15:01:02 [INFO] [Cycle 1] Progress: total_obs_added=+200, new_species_added=+18, db_species=5018, db_obs=55000",
        ]
    )
    assert c_metrics["obs_added"] == 200
    assert c_metrics["new_species_added"] == 18
    assert c_metrics["notes_classified"] == 12
    assert c_metrics["photos_classified"] == 200
    assert c_metrics["gnatsgo_enriched"] == 185
    assert c_metrics["rainfall_enriched"] == 1815

    # Verify non-blocking cross-process file lock prevents duplicate rainfall/stats work
    from plant_ag_enet.runner import _try_file_lock

    lock_file = tmp_path / "rainfall.lock"
    with _try_file_lock(lock_file) as first:
        assert first is True
        with _try_file_lock(lock_file) as second:
            assert second is False
    with _try_file_lock(lock_file) as after:
        assert after is True


def test_coordinated_pruning_command_and_metrics(tmp_path: Path) -> None:
    """Verify safe year-strict weather raster pruning, coordinated CLI builder, and log metrics."""
    from plant_ag_enet.coordinator import (
        prune_weather_rasters_for_year,
        weather_cache_size_bytes,
    )

    cache_dir = tmp_path / "weather_rasters"
    (cache_dir / "mrms_aws_24h" / "CONUS").mkdir(parents=True)
    (cache_dir / "stage4_24h").mkdir(parents=True)
    (cache_dir / "gridmet").mkdir(parents=True)

    f_2018_mrms = cache_dir / "mrms_aws_24h" / "CONUS" / "MultiSensor_QPE_24H_Pass2_00.00_20180704-120000.grib2.gz"
    f_2018_st4 = cache_dir / "stage4_24h" / "st4_2018070412.24h.grib2"
    f_2018_gm = cache_dir / "gridmet" / "tmmx_2018.nc"
    f_2019_mrms = cache_dir / "mrms_aws_24h" / "CONUS" / "MultiSensor_QPE_24H_Pass2_00.00_20190704-120000.grib2.gz"
    f_2019_gm = cache_dir / "gridmet" / "tmmx_2019.nc"

    for f in (f_2018_mrms, f_2018_st4, f_2018_gm, f_2019_mrms, f_2019_gm):
        f.write_bytes(b"x" * 1024)

    assert weather_cache_size_bytes(cache_dir) == 5 * 1024
    deleted, freed = prune_weather_rasters_for_year(cache_dir, 2018)
    assert deleted == 3
    assert freed == 3 * 1024
    assert not f_2018_mrms.exists()
    assert not f_2018_st4.exists()
    assert not f_2018_gm.exists()
    assert f_2019_mrms.exists()
    assert f_2019_gm.exists()
    assert weather_cache_size_bytes(cache_dir) == 2 * 1024

    # Verify HarvesterController builds run-coordinated command cleanly (explicit + auto + nationwide)
    coord_db = Database(tmp_path / "coord.db")
    _seed_species(coord_db)
    now = utc_now_iso()
    with coord_db.session() as conn:
        conn.executemany(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on, state_code, data_source, ingested_at
            ) VALUES (?, ?, 'ERFA2', 'Eriogonum fasciculatum', '2024-06-01', ?, 'inaturalist', ?)
            """,
            [(1, "https://x/1", "CA", now), (2, "https://x/2", "CA", now), (3, "https://x/3", "CO", now)],
        )
    from plant_ag_enet.coordinator import plan_auto_states

    auto_order = plan_auto_states(coord_db)
    assert len(auto_order) == 51
    assert auto_order[-1] == "CA"  # most sampled state goes last
    assert auto_order[-2] == "CO"
    assert auto_order[0] == "AK"  # 0-obs states come first alphabetically

    # Verify SEINet translates 2-letter state code -> full state name for Symbiota stateProvince
    seen_seinet: dict[str, Any] = {}
    sei = SEINetIngestor(coord_db, min_interval_s=0.0)

    def _fake_seinet(path: str, params: dict[str, Any]) -> dict[str, Any]:
        seen_seinet.update(params)
        return {"endOfRecords": True, "results": []}

    sei._get_json = _fake_seinet  # type: ignore[method-assign]
    sei.ingest_collection(collid=102, state="AZ", max_records=10)
    assert seen_seinet["stateProvince"] == "Arizona"

    ctrl = HarvesterController(coord_db.path, source="coordinated")
    cmd_auto = ctrl.build_command(ctrl._sanitize_config({"states": "", "auto_states": True}))
    assert "--states" not in cmd_auto and "--no-auto-states" not in cmd_auto
    cmd_all_us = ctrl.build_command(ctrl._sanitize_config({"states": "", "auto_states": False}))
    assert "--no-auto-states" in cmd_all_us

    cfg = ctrl._sanitize_config(
        {
            "states": "co, nm, az",
            "start_year": 2019,
            "end_year": 2022,
            "sources": ["inaturalist", "seinet", "blm_aim"],
            "max_obs_per_year": 2500,
            "prune_rasters": False,
        }
    )
    assert cfg["states"] == "CO,NM,AZ"
    cmd = ctrl.build_command(cfg)
    assert "run-coordinated" in cmd
    assert "--states" in cmd and "CO,NM,AZ" in cmd
    assert "--start-year" in cmd and "2019" in cmd
    assert "--end-year" in cmd and "2022" in cmd
    assert "--sources" in cmd and "inaturalist,seinet,blm_aim" in cmd
    assert "--max-obs-per-year" in cmd and "2500" in cmd
    assert "--no-prune-rasters" in cmd

    # Verify coordinated log lines parse into live metrics, active region, data label & chart series
    m = _parse_run_metrics(
        [
            "2026-12-19 16:00:00 [INFO] Starting overnight batch runner (mode=coordinated, source=coordinated, pid=42, hours=720.00, regions=CO,NM, years=2018..2020, sources=inaturalist,seinet, baseline_species=11915)",
            "2026-12-19 16:00:01 [INFO] === Coordinated Year 2019 (2019-01-01..2019-12-31) starting across regions=[CO,NM] sources=[inaturalist,seinet] ===",
            "2026-12-19 16:00:02 [INFO] === Coordinated Slice region=CO year=2019 (2019-01-01..2019-12-31) sources=[inaturalist,seinet] ===",
            "2026-12-19 16:00:05 [INFO] [Cycle 1] iNat (CO 2019-01-01..2019-12-31): +200 obs (+350 photos, last_id=999, exhausted=False)",
            "2026-12-19 16:00:06 [INFO] [Cycle 2] BLM AIM (CO 2019-01-01..2019-12-31): 20 plots -> +340 obs (offset=20, exhausted=False)",
            "2026-12-19 16:00:07 [INFO] [Cycle 2] Progress: total_obs_added=+540, new_species_added=+19, db_species=11934, db_obs=146540",
            "2026-12-19 16:01:00 [INFO] [Consumer:Rainfall] Radar+GridMET batch (year=2019): +520 CONUS, +0 AK/HI/PR (radar dl=2 cached=363, gridmet dl=0, err=0)",
            "2026-12-19 16:01:05 [INFO] [Prune] Pruned year 2018 rasters: 367 files, 2.45 GB freed (weather cache now 3.10 GB)",
        ]
    )
    assert m["current_year"] == 2019
    assert m["planned_regions"] == ["CO", "NM"]
    assert m["active_region"] == "CO,NM"
    assert m["obs_added"] == 540
    assert m["new_species_added"] == 19
    assert m["rainfall_enriched"] == 520
    assert m["pruned_gb"] == 2.45
    assert len(m["series"]) == 2
    assert "rates" in m and m["rates"]["obs_per_s_run"] is not None
    assert any(ev["lane"] == "inat" and ev["obs"] == 200 for ev in m["recent_events"])
    assert any(ev["lane"] == "rainfall" for ev in m["recent_events"])

    # Verify hybrid gNATSGO COG/SDA log line splits into gnatsgo_cog and gnatsgo_sda lanes
    mh = _parse_run_metrics(
        [
            "2026-12-20 11:50:00 [INFO] Starting overnight batch runner (mode=coordinated, source=coordinated, pid=99, hours=10.00, regions=CO, years=2024..2024, sources=inaturalist, baseline_species=1000)",
            "2026-12-20 11:50:05 [INFO] [Consumer:gNATSGO] +200 enriched (20 cache, 140 cog, 40 sda_fallback, 0 no_cov, 0 errors)",
        ]
    )
    lanes_h = {ev["lane"] for ev in mh["recent_events"]}
    assert {"gnatsgo_cog", "gnatsgo_sda"}.issubset(lanes_h)


def test_outlier_detection_review_and_http_api(tmp_path: Path) -> None:
    """Verify multi-axis outlier scoring, review persistence (incl. 63-bit IDs), and Outliers HTTP API."""
    from plant_ag_enet.stats.outliers import compute_outliers, save_outlier_review

    db = Database(tmp_path / "outliers.db")
    _seed_species(db)
    now = utc_now_iso()

    # Seed 10 typical desert Eriogonum observations + 1 extreme multi-axis outlier (wetland, acidic peat, rainforest)
    outlier_id = -1869719738670159982  # 63-bit negative external ID
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO gnatsgo_mapunits (
                mukey, muname, sand_pct, clay_pct, organic_matter_pct, ph_h2o, rock_frag_vol_pct, slope_pct, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("MU_TYP", "Dry gravelly sand", 82.0, 6.0, 0.8, 7.6, 20.0, 8.0, now),
                ("MU_OUT", "Acidic bog peat", 5.0, 48.0, 68.0, 4.1, 0.0, 1.0, now),
            ],
        )
        for i in range(10):
            oid = 100 + i
            lat = 33.0 + i * 0.12
            lon = -111.0 - i * 0.12
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on,
                    latitude, longitude, obscured, state_code, data_source, ingested_at
                ) VALUES (?, ?, 'ERFA2', 'Eriogonum fasciculatum', '2024-05-01', ?, ?, 0, 'AZ', 'inaturalist', ?)
                """,
                (oid, f"https://example.org/{oid}", lat, lon, now),
            )
            conn.execute(
                """
                INSERT INTO observation_substrates (
                    inat_id, source, substrate_code, substrate_group, confidence, photo_id, classified_at
                ) VALUES (?, 'photo_vision', 'SAND', 'SOIL', 0.88, 0, ?)
                """,
                (oid, now),
            )
            conn.execute(
                "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, 'MU_TYP', 0, 'ok', ?)",
                (oid, now),
            )
            conn.execute(
                """
                INSERT INTO observation_rainfall (
                    inat_id, grid_lat, grid_lon, precip_30d_mm, precip_365d_mm, mean_temp_30d_c, water_balance_30d_mm, enriched_at
                ) VALUES (?, ?, ?, 10.0, 220.0, 24.0, -90.0, ?)
                """,
                (oid, lat, lon, now),
            )

        # Insert the multi-axis outlier
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, state_code, data_source, ingested_at
            ) VALUES (?, 'https://example.org/out', 'ERFA2', 'Eriogonum fasciculatum', '2024-05-01', 47.6, -122.3, 0, 'WA', 'seinet', ?)
            """,
            (outlier_id, now),
        )
        conn.execute(
            """
            INSERT INTO observation_substrates (
                inat_id, source, substrate_code, substrate_group, confidence, photo_id, classified_at
            ) VALUES (?, 'photo_vision', 'WETB', 'WETL', 0.90, 0, ?)
            """,
            (outlier_id, now),
        )
        conn.execute(
            "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, 'MU_OUT', 0, 'ok', ?)",
            (outlier_id, now),
        )
        conn.execute(
            """
            INSERT INTO observation_rainfall (
                inat_id, grid_lat, grid_lon, precip_30d_mm, precip_365d_mm, mean_temp_30d_c, water_balance_30d_mm, enriched_at
            ) VALUES (?, 47.6, -122.3, 280.0, 2400.0, 6.0, 210.0, ?)
            """,
            (outlier_id, now),
        )

        # Insert an observation with extreme rainfall AND 30d temperature only (normal soil & substrate) ->
        # must NOT be flagged as an outlier now that the ephemeral weather σ axis is disabled.
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, state_code, data_source, ingested_at
            ) VALUES (-8888, 'https://example.org/storm', 'ERFA2', 'Eriogonum fasciculatum', '2024-05-01', 33.9, -116.5, 0, 'CA', 'inaturalist', ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO observation_substrates (
                inat_id, source, substrate_code, substrate_group, confidence, photo_id, classified_at
            ) VALUES (-8888, 'photo_vision', 'SAND', 'SOIL', 0.88, 0, ?)
            """,
            (now,),
        )
        conn.execute(
            "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (-8888, 'MU_TYP', 0, 'ok', ?)",
            (now,),
        )
        conn.execute(
            """
            INSERT INTO observation_rainfall (
                inat_id, grid_lat, grid_lon, precip_30d_mm, precip_365d_mm, mean_temp_30d_c, water_balance_30d_mm, enriched_at
            ) VALUES (-8888, 33.9, -116.5, 420.0, 3200.0, -10.0, 360.0, ?)
            """,
            (now,),
        )

    res = compute_outliers(db, min_species_obs=8)
    assert res.total_outliers == 1
    assert res.weather_outliers == 0
    assert res.multi_axis_outliers == 1

    # Save a Helium review with substrate fix and verify it survives recomputation
    saved = save_outlier_review(
        db,
        outlier_id,
        verdict="bad_substrate",
        suggested_substrate_code="SAND",
        notes="Wetland label was wrong; photo shows sandy bank",
        reviewer="helium",
        apply_substrate_fix=True,
    )
    assert saved["substrate_applied"] is True

    # Recompute outliers and verify the review persisted in outlier_reviews
    compute_outliers(db, min_species_obs=8)
    queries = ExplorerQueries(db)
    listed = queries.list_outliers(review="reviewed")
    assert listed["total"] == 1
    item = listed["items"][0]
    assert item["inat_id_str"] == str(outlier_id)
    assert item["review_verdict"] == "bad_substrate"
    assert item["review_reviewer"] == "helium"
    assert item["manual_sub"] == "SAND"

    # Verify HTTP API endpoints for Outliers
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(queries))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/outliers?review=all") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["total"] == 1
            assert payload["summary"]["reviewed"] == 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/outliers/review",
            data=json.dumps(
                {
                    "inat_id": str(outlier_id),
                    "verdict": "bad_location_or_date",
                    "notes": "Geocoded to Seattle instead of AZ",
                    "reviewer": "helium",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            rv = json.loads(resp.read().decode("utf-8"))
            assert rv["verdict"] == "bad_location_or_date"
    finally:
        server.shutdown()
        server.server_close()


def test_gnatsgo_mineral_horizon_sql_and_o_horizon_refresh(tmp_path: Path) -> None:
    """Verify gNATSGO SQL prefers mineral horizons on non-Histosols and refresh_o_horizon_mapunits fixes cached O-horizons."""
    from plant_ag_enet.enrich.gnatsgo import (
        GnatsgoEnricher,
        build_sda_mapunits_batch_sql,
        build_sda_point_sql,
    )

    pt_sql = build_sda_point_sql(-122.0, 44.5)
    mu_sql = build_sda_mapunits_batch_sql(["61775"])
    for sql in (pt_sql, mu_sql):
        assert "COALESCE(c.taxorder, '') = 'Histosols'" in sql
        assert "NOT LIKE 'O%'" in sql
        assert "COALESCE(ch.om_r, 0) < 30" in sql

    db = Database(tmp_path / "gnatsgo_o.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO gnatsgo_mapunits (
                mukey, muname, taxorder, texture_desc, sand_pct, silt_pct, clay_pct,
                organic_matter_pct, ph_h2o, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("61775", "Goble silt loam", "Inceptisols", "Slightly decomposed plant material", None, None, None, 75.0, 4.5, now),
                ("279243", "Carlisle muck", "Histosols", "Muck", 70.0, 25.0, 5.0, 84.5, 6.2, now),
            ],
        )
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, data_source, ingested_at
            ) VALUES (7001, 'https://example.org/7001', 'ACRU', 'Acer rubrum', '2025-06-01', 45.8, -122.9, 0, 'inaturalist', ?)
            """,
            (now,),
        )
        conn.execute(
            "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (7001, '61775', 0, 'ok', ?)",
            (now,),
        )

    enr = GnatsgoEnricher(db, min_interval_s=0.0)
    seen_chunks: list[list[str]] = []

    def _fake_fetch(mukeys: list[str]) -> dict[str, dict[str, Any]]:
        seen_chunks.append(mukeys)
        return {
            "61775": {
                "mukey": "61775",
                "musym": "10",
                "muname": "Goble silt loam",
                "compname": "Goble",
                "comppct_r": 85.0,
                "taxorder": "Inceptisols",
                "taxsuborder": None,
                "taxgrtgroup": None,
                "taxclname": None,
                "geomdesc": None,
                "pmkind": None,
                "pmorigin": None,
                "drclassdcd": "Well drained",
                "hydgrpdcd": "C",
                "flodfreqdcd": "None",
                "pondfreqprs": 0.0,
                "slope_pct": 15.0,
                "aws_0_25cm": 5.0,
                "aws_0_100cm": 18.0,
                "bedrock_depth_cm": None,
                "water_table_depth_cm": None,
                "texture_desc": "Silt loam",
                "sand_pct": 13.6,
                "silt_pct": 68.9,
                "clay_pct": 17.5,
                "organic_matter_pct": 5.5,
                "ph_h2o": 5.6,
                "rock_frag_vol_pct": 2.0,
            }
        }

    enr.fetch_mapunits_batch = _fake_fetch  # type: ignore[method-assign]
    res = enr.refresh_o_horizon_mapunits(chunk_size=50, re_infer_substrates=True)
    assert seen_chunks == [["61775"]]  # Histosols '279243' untouched!
    assert res["updated_mapunits"] == 1
    assert res["updated_substrates"] == 1
    with db.session() as conn:
        mu = conn.execute("SELECT texture_desc, organic_matter_pct, sand_pct FROM gnatsgo_mapunits WHERE mukey = '61775'").fetchone()
        assert mu["texture_desc"] == "Silt loam"
        assert mu["organic_matter_pct"] == 5.5
        assert mu["sand_pct"] == 13.6
        sub = conn.execute("SELECT substrate_code FROM observation_substrates WHERE inat_id = 7001 AND source = 'gnatsgo_inferred'").fetchone()
        assert sub["substrate_code"] == "SILT"


def test_inat_family_resolution_and_backfill(tmp_path: Path) -> None:
    """Verify synthetic INAT:* species populate family via local genus match or iNat /v1/taxa ancestors."""
    from plant_ag_enet.ingest.inat import INatIngestor

    db = Database(tmp_path / "fam.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        # Insert two missing-family INAT:* rows: one matching existing genus (Acer), one new genus (Psydrax)
        conn.executemany(
            """
            INSERT INTO species (
                usda_symbol, scientific_name, genus, taxon_rank, inat_taxon_id, source, updated_at
            ) VALUES (?, ?, ?, 'species', ?, 'inat', ?)
            """,
            [
                ("INAT:90001", "Acer × freemanii", "Acer", 90001, now),
                ("INAT:370117", "Psydrax odoratus", "Psydrax", 370117, now),
            ],
        )

    ing = INatIngestor(db, min_interval_s=0.0)
    ing._get_json = lambda path, params: {  # type: ignore[method-assign]
        "results": [
            {
                "id": 370117,
                "rank": "species",
                "name": "Psydrax odoratus",
                "ancestors": [
                    {"rank": "kingdom", "name": "Plantae"},
                    {"rank": "family", "name": "Rubiaceae"},
                    {"rank": "genus", "name": "Psydrax"},
                ],
            }
        ]
    }
    res = ing.backfill_missing_families()
    assert res == {"filled_local_genus": 1, "filled_inat_api": 1, "remaining_missing": 0}
    with db.session() as conn:
        f_acer = conn.execute("SELECT family FROM species WHERE usda_symbol = 'INAT:90001'").fetchone()[0]
        f_psy = conn.execute("SELECT family FROM species WHERE usda_symbol = 'INAT:370117'").fetchone()[0]
        assert f_acer == "Sapindaceae"
        assert f_psy == "Rubiaceae"


def test_usda_characteristics_nwpl_and_ph_comparison(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify USDA Characteristics & USACE NWPL parsers, DB sync, and pH comparison API."""
    import io
    import zipfile

    import requests

    from plant_ag_enet.ingest.traits import (
        parse_nwpl_xlsx_bytes,
        parse_usda_characteristics_items,
        sync_nwpl,
        sync_usda_characteristics,
    )
    from plant_ag_enet.stats.compute import compute_all_stats

    # 1. Test USDA Characteristics item parser & unit conversions
    parsed_usda = parse_usda_characteristics_items(
        [
            {"PlantCharacteristicName": "pH, Minimum", "PlantCharacteristicValue": "4.5"},
            {"PlantCharacteristicName": "pH, Maximum", "PlantCharacteristicValue": "6.5"},
            {"PlantCharacteristicName": "Precipitation, Minimum", "PlantCharacteristicValue": "30"},
            {"PlantCharacteristicName": "Precipitation, Maximum", "PlantCharacteristicValue": "60"},
            {"PlantCharacteristicName": "Temperature, Minimum (°F)", "PlantCharacteristicValue": "-40"},
            {"PlantCharacteristicName": "Frost Free Days, Minimum", "PlantCharacteristicValue": "120"},
            {"PlantCharacteristicName": "Root Depth, Minimum (inches)", "PlantCharacteristicValue": "24"},
            {"PlantCharacteristicName": "Adapted to Coarse Textured Soils", "PlantCharacteristicValue": "Yes"},
            {"PlantCharacteristicName": "Adapted to Medium Textured Soils", "PlantCharacteristicValue": "Yes"},
            {"PlantCharacteristicName": "Adapted to Fine Textured Soils", "PlantCharacteristicValue": "No"},
            {"PlantCharacteristicName": "Drought Tolerance", "PlantCharacteristicValue": "Medium"},
            {"PlantCharacteristicName": "Bloom Period", "PlantCharacteristicValue": "Early Spring"},
        ]
    )
    assert parsed_usda["ph_min"] == 4.5
    assert parsed_usda["ph_max"] == 6.5
    assert parsed_usda["precip_min_mm"] == 762.0
    assert parsed_usda["precip_max_mm"] == 1524.0
    assert parsed_usda["temp_min_c"] == -40.0
    assert parsed_usda["frost_free_days_min"] == 120
    assert parsed_usda["root_depth_min_cm"] == 61.0
    assert parsed_usda["adapted_coarse_soil"] == 1
    assert parsed_usda["adapted_fine_soil"] == 0
    assert parsed_usda["drought_tolerance"] == "Medium"
    assert parsed_usda["bloom_period"] == "Early Spring"

    # 2. Build minimal in-memory USACE NWPL .xlsx workbook and test parser + sync
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        strings = ["Scientific Name", "AGCP", "EMP", "NCNE", "Acer rubrum", "FAC", "FACW", "Eriogonum fasciculatum", "UPL"]
        ss_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            + "".join(f"<si><t>{s}</t></si>" for s in strings)
            + "</sst>"
        )
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>4</v></c><c r="B2" t="s"><v>5</v></c><c r="C2" t="s"><v>5</v></c><c r="D2" t="s"><v>6</v></c></row>'
            '<row r="3"><c r="A3" t="s"><v>7</v></c><c r="B3" t="s"><v>8</v></c></row>'
            "</sheetData></worksheet>"
        )
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    xlsx_bytes = buf.getvalue()
    parsed_nwpl = parse_nwpl_xlsx_bytes(xlsx_bytes)
    assert len(parsed_nwpl) == 2
    assert parsed_nwpl[0]["scientific_name"] == "Acer rubrum"
    assert parsed_nwpl[0]["modal_status"] == "FAC"
    assert parsed_nwpl[0]["regions"] == {"AGCP": "FAC", "EMP": "FAC", "NCNE": "FACW"}
    assert parsed_nwpl[0]["wetland_index"] == 2.67

    db = Database(tmp_path / "traits.db")
    _seed_species(db)
    xlsx_path = tmp_path / "nwpl.xlsx"
    xlsx_path.write_bytes(xlsx_bytes)
    nw_res = sync_nwpl(db, local_file=xlsx_path)
    assert nw_res.stored == 2

    # 3. Mock USDA Characteristics API sync for ACRU (in-range) and ERFA2 (observed acidic vs USDA)
    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    def _fake_get(url: str, **kwargs: Any) -> _FakeResp:
        if "characteristicSearchResults" in url:
            return _FakeResp(
                [
                    {"id": 10, "symbol": "ACRU", "isSynonym": False},
                    {"id": 20, "symbol": "ERFA2", "isSynonym": False},
                ]
            )
        if url.endswith("/10"):
            return _FakeResp(
                [
                    {"PlantCharacteristicName": "pH, Minimum", "PlantCharacteristicValue": "4.5"},
                    {"PlantCharacteristicName": "pH, Maximum", "PlantCharacteristicValue": "6.5"},
                ]
            )
        if url.endswith("/20"):
            return _FakeResp(
                [
                    {"PlantCharacteristicName": "pH, Minimum", "PlantCharacteristicValue": "6.5"},
                    {"PlantCharacteristicName": "pH, Maximum", "PlantCharacteristicValue": "8.0"},
                ]
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(requests, "get", _fake_get)
    uc_res = sync_usda_characteristics(db, max_workers=2)
    assert uc_res.stored == 2
    assert uc_res.errors == 0

    # 4. Seed exact-coord observations + gNATSGO pH (including 40 pseudoreplicated repeat obs at 1 site)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            "INSERT INTO gnatsgo_mapunits (mukey, muname, texture_desc, ph_h2o, fetched_at) VALUES (?, ?, 'Loam', ?, ?)",
            [
                ("MU_ACRU", "Red maple loam", 5.5, now),
                ("MU_ACRU_PSEUDO", "Single acidic repeat site", 4.0, now),
                ("MU_ERFA", "Acid sand", 5.2, now),
            ],
        )
        for i in range(6):
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on,
                    latitude, longitude, obscured, data_source, ingested_at
                ) VALUES (?, ?, 'ACRU', 'Acer rubrum', '2024-05-01', ?, -71.0, 0, 'inaturalist', ?)
                """,
                (8000 + i, f"https://example.org/{8000 + i}", 42.0 + i * 0.01, now),
            )
            conn.execute(
                "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, 'MU_ACRU', 0, 'ok', ?)",
                (8000 + i, now),
            )
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on,
                    latitude, longitude, obscured, data_source, ingested_at
                ) VALUES (?, ?, 'ERFA2', 'Eriogonum fasciculatum', '2024-05-01', ?, -118.0, 0, 'inaturalist', ?)
                """,
                (9000 + i, f"https://example.org/{9000 + i}", 34.0 + i * 0.01, now),
            )
            conn.execute(
                "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, 'MU_ERFA', 0, 'ok', ?)",
                (9000 + i, now),
            )
        # Add 40 repeat USA-NPN observations of ACRU at ONE fixed site (42.999, -71.999) with pH=4.0
        for j in range(40):
            oid = 8500 + j
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on,
                    latitude, longitude, obscured, data_source, ingested_at
                ) VALUES (?, ?, 'ACRU', 'Acer rubrum', '2024-05-01', 42.999, -71.999, 0, 'usa_npn', ?)
                """,
                (oid, f"https://example.org/{oid}", now),
            )
            conn.execute(
                "INSERT INTO observation_gnatsgo (inat_id, mukey, is_obscured_coord, status, enriched_at) VALUES (?, 'MU_ACRU_PSEUDO', 0, 'ok', ?)",
                (oid, now),
            )
    compute_all_stats(db)

    queries = ExplorerQueries(db)
    # Site-deduplication keeps ACRU at median 5.5 (6 sites @ 5.5 + 1 site @ 4.0) instead of raw 4.0!
    acru_detail = queries.get_species_detail("ACRU")
    assert acru_detail is not None
    assert acru_detail["gnatsgo_summary"]["n_sites"] == 7
    assert acru_detail["gnatsgo_summary"]["n_records"] == 46
    assert acru_detail["ph_comparison"]["n_sites_ph"] == 7
    assert acru_detail["ph_comparison"]["n_exact_ph"] == 46
    assert acru_detail["ph_comparison"]["obs_median"] == 5.5
    assert acru_detail["ph_comparison"]["raw_obs_median"] == 4.0
    assert acru_detail["ph_comparison"]["median_status"] == "in_range"

    below = queries.list_species(usda_traits="ph_below")
    assert below["total"] == 1
    assert below["items"][0]["species_symbol"] == "ERFA2"
    assert below["items"][0]["ph_vs_usda"] == "below"
    assert below["items"][0]["ph_delta_from_range"] == -1.3

    fac = queries.list_species(nwpl="FAC")
    assert fac["total"] == 1
    assert fac["items"][0]["species_symbol"] == "ACRU"

    detail = queries.get_species_detail("ERFA2")
    assert detail is not None
    assert detail["nwpl"]["modal_status"] == "UPL"
    assert detail["usda_characteristics"]["ph_min"] == 6.5
    assert detail["ph_comparison"]["n_sites_ph"] == 6
    assert detail["ph_comparison"]["n_exact_ph"] == 6
    assert detail["ph_comparison"]["median_status"] == "below"
    assert detail["ph_comparison"]["pct_below"] == 100.0

    ph_cmp = queries.get_ph_comparison(min_obs=5)
    assert ph_cmp["site_deduplicated"] is True
    assert ph_cmp["n_species"] == 2
    assert ph_cmp["n_in_range"] == 1
    assert ph_cmp["n_below"] == 1
    assert ph_cmp["top_below"][0]["species_symbol"] == "ERFA2"

    # Also verify /api/ph_comparison HTTP route
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(queries))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ph_comparison?min_obs=5") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["n_species"] == 2
            assert payload["n_in_range"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_cnn_batch_marks_permanent_404_unkn_without_retry_loop(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify HTTP 404 photos are marked UNKN once (no 0/1 infinite loop) while timeouts stay retryable."""
    from plant_ag_enet.substrate import cnn as cnn_mod

    db = Database(tmp_path / "dead_photo.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on, data_source, ingested_at
            ) VALUES (?, ?, 'ACRU', 'Acer rubrum', '2024-05-01', 'inaturalist', ?)
            """,
            [(101, "https://example.org/101", now), (102, "https://example.org/102", now)],
        )
        conn.executemany(
            """
            INSERT INTO observation_photos (photo_id, inat_id, photo_index, url_medium)
            VALUES (?, ?, 0, ?)
            """,
            [
                (557457, 101, "https://example.org/404.JPG"),
                (557458, 102, "https://example.org/timeout.jpg"),
            ],
        )

    def _fake_fetch(url: str, timeout: int = 20) -> tuple[Any | None, str | None]:
        if "404" in url:
            return (None, "HTTP 404")
        return (None, None)  # transient timeout

    monkeypatch.setattr(cnn_mod, "_fetch_pil_image", _fake_fetch)

    class _DummyClf:
        model_name = "cnn:convnext+dinov2"

    att1, ok1 = cnn_mod.classify_photos_cnn_batch(db, _DummyClf(), limit=10, download_workers=2)  # type: ignore[arg-type]
    assert (att1, ok1) == (2, 0)

    # On second run, the 404 photo is permanently marked UNKN and skipped; only the timeout photo is retried!
    att2, ok2 = cnn_mod.classify_photos_cnn_batch(db, _DummyClf(), limit=10, download_workers=2)  # type: ignore[arg-type]
    assert (att2, ok2) == (1, 0)

    with db.session() as conn:
        row = conn.execute(
            "SELECT substrate_code, confidence, evidence_text FROM observation_substrates WHERE inat_id = 101"
        ).fetchone()
        assert row["substrate_code"] == "UNKN"
        assert row["confidence"] == 0.0
        assert "HTTP 404" in row["evidence_text"]


def test_gnatsgo_cog_tiff_parser_and_hybrid_boundary_fallback(tmp_path: Path) -> None:
    """Verify pure-Python COG TIFF decoding and all 4 hybrid COG -> SDA fallback triggers."""
    import struct
    import zlib

    import numpy as np

    from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
    from plant_ag_enet.enrich.gnatsgo_cog import (
        CogSampleResult,
        decode_subtile_int32,
        is_coarse_or_placeholder_mapunit,
        parse_tiff_ifd_bytes,
    )

    # 1. Build a minimal valid Classic TIFF with 1 zlib-compressed 4x4 int32 tile and decode it
    arr_orig = np.arange(100, 116, dtype="<i4").reshape((4, 4))
    comp_tile = zlib.compress(arr_orig.tobytes())
    # Header (8B) + IFD at offset 8: 2B count (8 entries) + 8*12B (96B) + 4B next_ifd = 110B; tile at 112
    tile_offset = 112
    entries = [
        (256, 3, 1, 4),                # ImageWidth
        (257, 3, 1, 4),                # ImageLength
        (258, 3, 1, 32),               # BitsPerSample
        (259, 3, 1, 8),                # Compression = DEFLATE
        (317, 3, 1, 1),                # Predictor = None
        (322, 3, 1, 4),                # TileWidth
        (323, 3, 1, 4),                # TileLength
        (324, 4, 1, tile_offset),      # TileOffsets (1 tile stored inline)
        (325, 4, 1, len(comp_tile)),   # TileByteCounts (1 tile stored inline)
    ]
    tile_offset = 8 + 2 + len(entries) * 12 + 4
    entries[7] = (324, 4, 1, tile_offset)
    tiff_buf = bytearray()
    tiff_buf += b"II" + struct.pack("<HI", 42, 8)
    tiff_buf += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        tiff_buf += struct.pack("<HHII", tag, typ, cnt, val)
    tiff_buf += struct.pack("<I", 0)
    assert len(tiff_buf) == tile_offset
    tiff_buf += comp_tile

    ifd, _ = parse_tiff_ifd_bytes(bytes(tiff_buf))
    assert ifd is not None
    assert (ifd.width, ifd.height, ifd.tile_w, ifd.tile_h, ifd.compression) == (4, 4, 4, 4, 8)
    decoded = decode_subtile_int32(bytes(tiff_buf[ifd.offsets[0] : ifd.offsets[0] + ifd.counts[0]]), ifd)
    assert np.array_equal(decoded, arr_orig)

    # 2. Verify STATSGO2 / placeholder detector
    assert is_coarse_or_placeholder_mapunit({"areasymbol": "US", "musym": "s1262", "muname": "Foo (s1262)"})
    assert is_coarse_or_placeholder_mapunit({"areasymbol": "NH001", "musym": "NOTCOM", "muname": "No Digital Data Available"})
    assert not is_coarse_or_placeholder_mapunit({"areasymbol": "CO013", "musym": "VaD", "muname": "Valmont cobbly clay loam"})

    # 3. Hybrid COG + SDA enrich_batch: 1 clean interior + 3 fallback triggers (boundary, retired, STATSGO2)
    db = Database(tmp_path / "cog_hybrid.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, data_source, ingested_at
            ) VALUES (?, ?, 'ERFA2', 'Eriogonum fasciculatum', '2025-06-01', ?, ?, 0, 'inaturalist', ?)
            """,
            [
                (2001, "https://x/2001", 40.0001, -105.0001, now),  # clean 3x3 interior SSURGO
                (2002, "https://x/2002", 40.0002, -105.0002, now),  # 3x3 boundary (smoothed risk!)
                (2003, "https://x/2003", 40.0003, -105.0003, now),  # interior but retired 2020 mukey
                (2004, "https://x/2004", 40.0004, -105.0004, now),  # interior but coarse STATSGO2 ('US')
            ],
        )

    class _FakeCogSampler:
        def sample_points_batch(self, coords: list[tuple[float, float]]) -> dict[tuple[float, float], CogSampleResult]:
            return {
                (40.0001, -105.0001): CogSampleResult("100001", True, 1, "interior"),
                (40.0002, -105.0002): CogSampleResult("100002", False, 2, "boundary"),
                (40.0003, -105.0003): CogSampleResult("631574", True, 1, "interior"),  # retired
                (40.0004, -105.0004): CogSampleResult("659583", True, 1, "interior"),  # STATSGO2
            }

    spatial_wkt_calls: list[str] = []
    hdr = [
        "mukey", "areasymbol", "musym", "muname", "compname", "comppct_r",
        "taxorder", "texture_desc", "sandtotal_r", "silttotal_r", "claytotal_r",
        "om_r", "ph1to1h2o_r", "rock_frag_vol_pct", "drclassdcd", "slopegraddcp",
    ]

    def _fake_post(sql: str, *, fmt: str = "JSON+COLUMNNAME") -> list[list[Any]]:
        if "OUTER APPLY" in sql:
            spatial_wkt_calls.append(sql)
            # Only the 3 fallback coords (2002, 2003, 2004) should hit spatial SDA — NOT 2001!
            assert "-105.000100 40.000100" not in sql
            return [["0", "200002"], ["1", "3116293"], ["2", "3390174"]]
        rows_out: list[list[Any]] = [hdr]
        if "'100001'" in sql:
            rows_out.append(["100001", "CO013", "VaD", "Valmont loam", "Valmont", "85", "Mollisols", "Loam", "45", "35", "20", "2.0", "7.1", "5", "Well drained", "4"])
        if "'659583'" in sql:
            # Coarse STATSGO2 -> should be rejected and routed to live spatial SDA!
            rows_out.append(["659583", "US", "s1262", "Fluvaquents (s1262)", "Fluvaquents", "50", "Entisols", "Loam", "40", "40", "20", "1.0", "7.5", "0", "Poorly drained", "1"])
        # Note: '631574' intentionally omitted -> simulates retired 2020 mukey!
        if "'200002'" in sql:
            rows_out.append(["200002", "CO013", "Rk", "Rock outcrop", "Rock", "90", "Entisols", "Gravelly sand", "80", "15", "5", "0.5", "6.8", "60", "Excessively drained", "35"])
        if "'3116293'" in sql:
            rows_out.append(["3116293", "FL086", "12", "Updated Miami loam", "Miami", "85", "Entisols", "Loam", "50", "30", "20", "1.5", "7.6", "10", "Well drained", "2"])
        if "'3390174'" in sql:
            rows_out.append(["3390174", "CO618", "UaB", "Updated Denver SSURGO loam", "Denver", "85", "Mollisols", "Clay loam", "30", "35", "35", "2.2", "7.4", "2", "Well drained", "2"])
        return rows_out

    enr = GnatsgoEnricher(db, min_interval_s=0.0, use_cog=True, cog_sampler=_FakeCogSampler())  # type: ignore[arg-type]
    enr._post_sda = _fake_post  # type: ignore[method-assign]
    res = enr.enrich_batch(limit=10, spatial_batch_size=25)

    assert res.enriched == 4
    assert res.cog_hits == 1
    assert res.cog_fallbacks == 3
    assert len(spatial_wkt_calls) == 1
    with db.session() as conn:
        got = dict(conn.execute("SELECT inat_id, mukey FROM observation_gnatsgo").fetchall())
        assert got == {2001: "100001", 2002: "200002", 2003: "3116293", 2004: "3390174"}


def test_harvester_reattached_pid_recovers_elapsed_and_started_at(tmp_path: Path) -> None:
    """Re-attaching to a live PID after a server restart must populate elapsed_seconds & started_at."""
    import os
    from datetime import datetime, timedelta

    db_path = tmp_path / "reattach.db"
    log_file = tmp_path / "coord.log"
    pid_file = tmp_path / "coord.pid"

    started_dt = datetime.now() - timedelta(minutes=12, seconds=30)
    started_str = started_dt.strftime("%Y-%m-%d %H:%M:%S")
    log_file.write_text(
        f"[{started_str}] === Coordinated Harvester started (hours=24.0, years=2016-2026) ===\n",
        encoding="utf-8",
    )
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    os.utime(pid_file, (started_dt.timestamp(), started_dt.timestamp()))

    ctrl = HarvesterController(db_path, source="coordinated", log_file=log_file, pid_file=pid_file)
    st = ctrl.get_status()
    assert st["running"] is True
    assert st["pid"] == os.getpid()
    assert st["started_at"] == started_str
    assert st["elapsed_seconds"] is not None
    assert 740.0 <= st["elapsed_seconds"] <= 770.0


def test_ingested_at_index_and_lock_free_read_session(tmp_path: Path) -> None:
    """Verify idx_obs_ingested_at exists and read_session() does not block on _write_lock."""
    import threading

    db = Database(tmp_path / "wal_read.db")
    db.init_db()

    with db.read_session() as conn:
        idxs = {r["name"] for r in conn.execute("PRAGMA index_list(observations)").fetchall()}
        assert {"idx_obs_pending_soil", "idx_obs_pending_rain", "idx_obs_pending_notes", "idx_obs_pending_photo"} <= idxs
        assert "idx_obs_ingested_at" not in idxs

    # Hold _write_lock on main thread; a worker thread using read_session() must NOT deadlock!
    result_box: list[int] = []
    err_box: list[BaseException] = []

    def _reader() -> None:
        try:
            with db.read_session() as rconn:
                result_box.append(int(rconn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]))
        except BaseException as exc:  # noqa: BLE001
            err_box.append(exc)

    with db.session():
        t = threading.Thread(target=_reader)
        t.start()
        t.join(timeout=3.0)
        assert not t.is_alive(), "read_session() blocked on active write session lock!"

    assert not err_box
    assert result_box == [0]


def test_efficiency_optimizations_notes_unkn_photo_urls_and_indexes(tmp_path: Path) -> None:
    """Verify UNKN sentinel stops notes re-scans, photo URLs store canonical medium, and indexes match."""
    from plant_ag_enet.ingest.inat import _photo_size_urls
    from plant_ag_enet.substrate.notes import classify_notes_batch

    # 1. Canonical medium-only photo URL storage
    sq, med, lg = _photo_size_urls("https://static.inaturalist.org/photos/12345/square.jpg")
    assert sq is None
    assert med == "https://static.inaturalist.org/photos/12345/medium.jpg"
    assert lg is None

    # 2. Schema indexes & overview without cursors
    db = Database(tmp_path / "eff.db")
    db.init_db()
    with db.read_session() as conn:
        sub_idxs = {r["name"] for r in conn.execute("PRAGMA index_list(observation_substrates)").fetchall()}
        rain_idxs = {r["name"] for r in conn.execute("PRAGMA index_list(observation_rainfall)").fetchall()}
        obs_idxs = {r["name"] for r in conn.execute("PRAGMA index_list(observations)").fetchall()}
    assert "idx_obs_sub_grp_code" not in sub_idxs
    assert "idx_obs_sub_inat" not in sub_idxs
    assert "idx_obs_rain_precip_source" not in rain_idxs
    assert "idx_obs_data_source" not in obs_idxs
    assert "idx_obs_coords" not in obs_idxs
    assert {"idx_obs_pending_soil", "idx_obs_pending_rain", "idx_obs_pending_notes", "idx_obs_pending_photo"} <= obs_idxs

    ov = db.get_status_summary(include_cursors=False)
    assert "cursors" not in ov

    # 3. Notes NLP writes UNKN sentinel on None so second pass skips already-checked obs
    now = utc_now_iso()
    with db.session() as conn:
        conn.execute(
            "INSERT INTO species (usda_symbol, scientific_name, updated_at) VALUES ('ACRU', 'Acer rubrum', ?)",
            (now,),
        )
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                description, data_source, ingested_at
            ) VALUES (9001, 'https://example.org/9001', 'ACRU', 'Acer rubrum', '2024-06-01',
                      'Nice sunny walk in the park today', 'inaturalist', ?)
            """,
            (now,),
        )
    p1, c1 = classify_notes_batch(db, limit=10, backend="regex")
    assert p1 == 1 and c1 == 0
    # Second call must NOT re-process observation 9001!
    p2, c2 = classify_notes_batch(db, limit=10, backend="regex")
    assert p2 == 0 and c2 == 0


def test_inat_persisted_24h_budget_and_retry_after(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify rolling 24h iNat request timestamps persist across restarts and Retry-After / adaptive 429 backoff work."""
    import time
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    from plant_ag_enet.ingest.inat import INatIngestor, _parse_retry_after

    # 1. Retry-After parser (numeric + HTTP-date + invalid)
    assert _parse_retry_after("17") == 17.0
    assert _parse_retry_after("9999") == 300.0
    assert _parse_retry_after("not-a-date") is None
    future_hdr = format_datetime(datetime.now(UTC) + timedelta(seconds=25), usegmt=True)
    parsed_dt = _parse_retry_after(future_hdr)
    assert parsed_dt is not None and 20.0 <= parsed_dt <= 27.0

    # 2. Rolling 24h persistence across separate INatIngestor instances (simulating restart)
    db = Database(tmp_path / "budget.db")
    db.init_db()
    now_wall = time.time()
    # Record 1 expired (>24h ago) + 2 active requests
    db.record_api_request("inaturalist", now_wall - 90000.0)
    db.record_api_request("inaturalist", now_wall - 120.0)
    db.record_api_request("inaturalist", now_wall - 60.0)

    ing1 = INatIngestor(db, min_interval_s=0.0, max_requests_per_day=9000)
    ing1._pace_request()
    ing1._record_request_ts(time.time())
    assert len(ing1._req_timestamps) == 3  # 2 active loaded + 1 newly recorded

    # Restart -> brand new INatIngestor must reload all 3 persisted timestamps!
    ing2 = INatIngestor(db, min_interval_s=0.0, max_requests_per_day=9000)
    ing2._ensure_req_log_loaded()
    assert len(ing2._req_timestamps) == 3

    # 3. Respect Retry-After on HTTP 429 and bump/decay adaptive interval cleanly
    slept: list[float] = []
    monkeypatch.setattr("plant_ag_enet.ingest.inat.time.sleep", lambda s: slept.append(float(s)))

    class _FakeResp:
        def __init__(self, status_code: int, headers: dict[str, str] | None = None, payload: Any = None) -> None:
            self.status_code = status_code
            self.headers = headers or {}
            self._payload = payload or {"results": []}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._payload

    responses = [
        _FakeResp(429, headers={"Retry-After": "14"}),
        _FakeResp(200, payload={"results": [{"id": 1}]}),
        *[_FakeResp(200, payload={"results": []}) for _ in range(5)],
    ]
    call_idx = {"i": 0}

    def _fake_get(_url: str, *, params: Any = None, timeout: Any = None) -> _FakeResp:
        r = responses[call_idx["i"]]
        call_idx["i"] += 1
        return r

    ing2._session.get = _fake_get  # type: ignore[method-assign]
    out = ing2._get_json("observations", {"per_page": 1})
    assert out == {"results": [{"id": 1}]}
    assert 14.0 in slept
    bumped_interval = ing2._adaptive_interval_s
    assert bumped_interval >= 9.0

    # 5 consecutive clean 200s must decay adaptive interval smoothly
    for _ in range(5):
        ing2._get_json("observations", {"per_page": 1})
    assert ing2._adaptive_interval_s < bumped_interval


def test_phenology_outlier_latitude_conditioning_and_co_weather(tmp_path: Path) -> None:
    """Verify FLOWERING/FRUITING circular DOY anomalies respect latitude slope & attach co-occurring weather."""
    from plant_ag_enet.stats.outliers import compute_outliers

    db = Database(tmp_path / "pheno_out.db")
    db.init_db()
    now = utc_now_iso()

    with db.session() as conn:
        conn.execute(
            "INSERT INTO species (usda_symbol, scientific_name, taxon_rank, updated_at) VALUES ('CYAC3', 'Cypripedium acaule', 'species', ?)",
            (now,),
        )
        # 14 normal flowering observations following a +4 days/degN latitude gradient (32N..45N -> DOY 108..160)
        # Plus 6 normal February rainfall obs near (44N, -93W) at -6°C so a +10°C Feb bloom triggers a warm-spell tag!
        for i in range(14):
            oid = 5000 + i
            lat = 32.0 + i * 1.0
            lon = -93.0 + (i % 3) * 0.2
            doy = 108 + i * 4
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on, observed_doy,
                    latitude, longitude, obscured, state_code, data_source, ingested_at
                ) VALUES (?, ?, 'CYAC3', 'Cypripedium acaule', '2024-05-15', ?, ?, ?, 0, 'MN', 'inaturalist', ?)
                """,
                (oid, f"https://example.org/{oid}", doy, lat, lon, now),
            )
            conn.execute(
                "INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (?, 'FLOWERING', 'flowers')",
                (oid,),
            )

        # Normal February local climate baseline near (44N, -93W): -6°C, 25 mm 30d precip
        for j in range(6):
            oid = 6000 + j
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on, observed_doy,
                    latitude, longitude, obscured, state_code, data_source, ingested_at
                ) VALUES (?, ?, 'CYAC3', 'Cypripedium acaule', '2024-02-10', 41, ?, -93.0, 0, 'MN', 'inaturalist', ?)
                """,
                (oid, f"https://example.org/{oid}", 43.8 + j * 0.05, now),
            )
            conn.execute(
                """
                INSERT INTO observation_rainfall (
                    inat_id, grid_lat, grid_lon, precip_30d_mm, precip_90d_mm, precip_365d_mm, mean_temp_30d_c, enriched_at
                ) VALUES (?, 44.0, -93.0, 25.0, 75.0, 750.0, -6.0, ?)
                """,
                (oid, now),
            )

        # Anomalous orchid flowering on Feb 14 (DOY 45) at 44°N during a +10°C warm spell & 120mm wet pulse!
        anom_id = 7777
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on, observed_doy,
                latitude, longitude, obscured, state_code, data_source, ingested_at
            ) VALUES (?, 'https://example.org/7777', 'CYAC3', 'Cypripedium acaule', '2024-02-14', 45, 44.0, -93.0, 0, 'MN', 'inaturalist', ?)
            """,
            (anom_id, now),
        )
        conn.execute(
            "INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (?, 'FLOWERING', 'flowers')",
            (anom_id,),
        )
        conn.execute(
            """
            INSERT INTO observation_rainfall (
                inat_id, grid_lat, grid_lon, precip_30d_mm, precip_90d_mm, precip_365d_mm, mean_temp_30d_c, enriched_at
            ) VALUES (?, 44.0, -93.0, 120.0, 220.0, 900.0, 10.0, ?)
            """,
            (anom_id, now),
        )

    res = compute_outliers(db, min_species_obs=8)
    assert res.phenology_outliers == 1
    assert res.total_outliers == 1
    with db.read_session() as conn:
        row = conn.execute(
            "SELECT primary_axis, phenology_score, reasons_json FROM observation_outliers WHERE inat_id = ?",
            (anom_id,),
        ).fetchone()
    assert row is not None
    assert row["primary_axis"] == "phenology"
    assert row["phenology_score"] >= 3.8
    reasons = json.loads(row["reasons_json"])
    assert any(r["axis"] == "phenology" and "Flowering" in r["detail"] for r in reasons)
    assert any(r["metric"] == "phenology_co_weather" and "warm spell" in r["detail"] and "wet 30d" in r["detail"] for r in reasons)


def test_harvester_pause_and_resume_endpoints(tmp_path: Path) -> None:
    """Verify graceful Pause/Resume API endpoints manage the .pause sentinel cleanly."""
    import os
    import urllib.request
    from http.server import ThreadingHTTPServer

    from plant_ag_enet.web import (
        ExplorerQueries,
        HarvesterController,
        MultiSourceHarvesterManager,
        make_handler,
    )

    db = Database(tmp_path / "pause_test.db")
    db.init_db()
    ctrl = HarvesterController(db.path, source="coordinated")
    # Simulate a live attached harvester PID using our own process PID
    ctrl.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    mgr = MultiSourceHarvesterManager(db.path, overrides={"coordinated": ctrl})
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ExplorerQueries(db), harvester=mgr))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Pause via HTTP POST
        req_p = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/harvester/pause",
            data=json.dumps({"source": "coordinated"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p) as resp:
            assert resp.status == 200
            st_p = json.loads(resp.read().decode("utf-8"))
            assert st_p["running"] is True
            assert st_p["paused"] is True
        assert ctrl.pause_file.exists()

        # Verify /api/harvester/all surfaces any_paused=True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/harvester/all") as resp:
            all_st = json.loads(resp.read().decode("utf-8"))
            assert all_st["any_paused"] is True
            assert all_st["sources"]["coordinated"]["paused"] is True

        # Resume via HTTP POST
        req_r = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/harvester/resume",
            data=json.dumps({"source": "coordinated"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_r) as resp:
            assert resp.status == 200
            st_r = json.loads(resp.read().decode("utf-8"))
            assert st_r["running"] is True
            assert st_r["paused"] is False
        assert not ctrl.pause_file.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_inat_connection_error_does_not_burn_daily_budget(tmp_path: Path, monkeypatch: Any) -> None:
    """Local DNS/connection failures must not consume rolling 24h iNat API budget slots."""
    import pytest
    import requests

    from plant_ag_enet.ingest.inat import INatIngestor

    db = Database(tmp_path / "inat_offline.db")
    db.init_db()
    ing = INatIngestor(db, min_interval_s=0.0, max_requests_per_day=9000, max_retries=2)
    monkeypatch.setattr("plant_ag_enet.ingest.inat.time.sleep", lambda _s: None)

    def _fail_get(*_args: Any, **_kwargs: Any) -> Any:
        raise requests.ConnectionError("Network is unreachable")

    monkeypatch.setattr(ing._session, "get", _fail_get)
    with pytest.raises(requests.ConnectionError):
        ing._get_json("observations", {"per_page": 1})

    assert db.load_recent_api_requests("inaturalist", window_seconds=86400.0) == []


def test_coordinated_survives_internet_outage_and_graceful_pause(tmp_path: Path, monkeypatch: Any) -> None:
    """Coordinated harvester must wait in-place during a network outage and resume the exact interrupted slice."""
    import time

    import requests

    from plant_ag_enet import coordinator as coord_mod
    from plant_ag_enet.ingest.inat import IngestBatchResult

    db = Database(tmp_path / "coord_outage.db")
    db.init_db()
    pid_file = tmp_path / "harvester_coordinated.pid"
    pause_file = pid_file.with_suffix(".pause")

    calls = {"n": 0, "net_probes": 0}
    real_wait = threading.Event.wait

    # Speed up outage/retry waits so the test completes in <1s
    def _fast_wait(self: threading.Event, timeout: float | None = None) -> bool:
        return real_wait(self, min(timeout, 0.02) if timeout is not None else 0.02)

    monkeypatch.setattr(threading.Event, "wait", _fast_wait)

    def _fake_net_check(timeout_s: float = 3.0) -> bool:
        calls["net_probes"] += 1
        # Stay offline for the first 2 probes, then come back online
        return calls["net_probes"] >= 3

    monkeypatch.setattr(coord_mod, "check_internet_reachable", _fake_net_check)

    class _FlakyINat:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def ingest_batches(self, **_kw: Any) -> IngestBatchResult:
            calls["n"] += 1
            # Fail 3 times (triggers outage recovery instead of skipping slice!)
            if calls["n"] <= 3:
                raise requests.ConnectionError("Simulated 1-hour internet loss")
            if calls["n"] == 4:
                # Trigger a brief graceful pause between batch 4 and 5
                pause_file.write_text("paused\n", encoding="utf-8")

                def _unpause() -> None:
                    time.sleep(0.06)
                    if pause_file.exists():
                        pause_file.unlink()

                threading.Thread(target=_unpause, daemon=True).start()
                return IngestBatchResult("k", 1, 10, 10, 0, 0, 100, exhausted=False)
            return IngestBatchResult("k", 1, 5, 5, 0, 0, 105, exhausted=True)

    monkeypatch.setattr(coord_mod, "INatIngestor", _FlakyINat)
    monkeypatch.setattr(coord_mod, "classify_notes_batch", lambda *_a, **_kw: (0, 0))
    monkeypatch.setattr(coord_mod, "compute_all_stats", lambda *_a, **_kw: type("S", (), {"species_substrate_rows": 0, "species_rainfall_phenology_rows": 0})())

    class _NoopGnatsgo:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def enrich_batch(self, **_kw: Any) -> Any:
            return type("G", (), {"processed": 0, "enriched": 0, "cache_hits": 0, "cog_hits": 0, "cog_fallbacks": 0, "no_coverage": 0, "errors": 0})()

    monkeypatch.setattr(coord_mod, "GnatsgoEnricher", _NoopGnatsgo)

    res = coord_mod.run_coordinated_sweep(
        db,
        states=["MN"],
        auto_states=False,
        start_year=2024,
        end_year=2024,
        sources=["inaturalist"],
        hours=1.0,
        photo_provider="skip",
        prune_rasters=False,
        pid_file=pid_file,
    )
    assert res.stop_reason == "completed"
    assert calls["net_probes"] >= 3
    assert calls["n"] == 5
    assert res.total_obs_ingested == 15
    assert not pause_file.exists()


def test_dem_3dep_horn_math_predictor3_and_enrich_all(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify Horn's slope/aspect math, TIFF Predictor-3 float32 decoding, and standalone Dem3depEnricher."""
    import math

    import numpy as np

    from plant_ag_enet.enrich import dem_3dep
    from plant_ag_enet.enrich.dem_3dep import (
        Dem3depEnricher,
        DemCogIfd,
        DemTileMeta,
        compute_horn_slope_aspect,
        decode_dem_subtile_float32,
    )

    # 1. Horn's slope & aspect math: planar surface sloping downhill toward Southeast (135°)
    # Row increases South, Col increases East -> Northwest high, Southeast low
    lat = 45.0
    dx_deg = 1.0 / 10800.0
    dy_deg = -1.0 / 10800.0
    dx_m = abs(dx_deg) * 111320.0 * math.cos(math.radians(lat))
    dy_m = abs(dy_deg) * 111132.0
    # Target gradient: dz/dE = -0.1 (downhill East), dz/dN = +0.1 (downhill South) -> slope=atan(sqrt(0.02))~8.05°, aspect=135°
    win = np.zeros((3, 3), dtype=np.float32)
    for r in range(3):
        for c in range(3):
            x_e = (c - 1) * dx_m
            y_n = (1 - r) * dy_m
            win[r, c] = 500.0 - 0.1 * x_e + 0.1 * y_n
    elev, slope, aspect = compute_horn_slope_aspect(win, lat_deg=lat, dx_deg=dx_deg, dy_deg=dy_deg)
    assert elev == 500.0
    assert slope is not None and abs(slope - 8.05) < 0.05
    assert aspect is not None and abs(aspect - 135.0) < 0.5

    # Flat surface -> aspect is None
    flat_elev, flat_slope, flat_aspect = compute_horn_slope_aspect(
        np.full((3, 3), 250.0, dtype=np.float32), lat_deg=lat, dx_deg=dx_deg, dy_deg=dy_deg
    )
    assert flat_elev == 250.0 and flat_slope == 0.0 and flat_aspect is None

    # 2. TIFF Predictor-3 (float32 horizontal differencing) round-trip
    orig = np.arange(16, dtype="<f4").reshape((4, 4)) + 123.5
    raw_u8 = orig.view(np.uint8).reshape((4, 4, 4))
    # Predictor 3 stores MSB..LSB byte planes per row, then horizontally differences across each row
    msb_planes = np.transpose(raw_u8[:, :, ::-1], (0, 2, 1)).reshape((4, 16))
    diffed = np.empty_like(msb_planes)
    diffed[:, 0] = msb_planes[:, 0]
    diffed[:, 1:] = (msb_planes[:, 1:].astype(np.int16) - msb_planes[:, :-1].astype(np.int16)) & 0xFF
    ifd = DemCogIfd(
        width=4, height=4, tile_w=4, tile_h=4, bits_per_sample=32,
        compression=1, predictor=3, sample_format=3, endian="<",
        offsets=(0,), counts=(64,),
    )
    decoded = decode_dem_subtile_float32(diffed.tobytes(), ifd)
    assert np.allclose(decoded, orig)

    # 3. End-to-end Dem3depEnricher.enrich_all() on mock sampler (skips obscured obs!)
    db = Database(tmp_path / "dem_test.db")
    _seed_species(db)
    now = utc_now_iso()
    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on,
                latitude, longitude, obscured, data_source, ingested_at
            ) VALUES (?, ?, 'ACRU', 'Acer rubrum', '2025-06-01', ?, ?, ?, 'inaturalist', ?)
            """,
            [
                (9001, "https://example.org/9001", 44.5, -93.5, 0, now),
                (9002, "https://example.org/9002", 44.51, -93.49, 0, now),
                (9003, "https://example.org/9003", 44.52, -93.48, 1, now),  # obscured -> skipped
            ],
        )

    class _FakeDemSampler:
        def __init__(self) -> None:
            self.subtiles_fetched = 1
            self.tile = DemTileMeta(
                tile_id="n45w094-13", gsd=10.0,
                bbox=(-94.0, 44.0, -93.0, 45.0),
                transform=(dx_deg, 0.0, -94.0, 0.0, dy_deg, 45.0),
                shape=(10800, 10800), href="https://example.org/tile.tif",
            )
            self.ifd = DemCogIfd(
                width=10800, height=10800, tile_w=256, tile_h=256,
                bits_per_sample=32, compression=1, predictor=1, sample_format=3,
                endian="<", offsets=(0,), counts=(0,),
            )

        def find_tile_for_point(self, lat: float, lon: float) -> DemTileMeta | None:
            return self.tile

        def get_ifd(self, tile: DemTileMeta) -> DemCogIfd:
            return self.ifd

        def get_subtile(self, tile: DemTileMeta, ifd: DemCogIfd, tx: int, ty: int) -> np.ndarray:
            return np.full((256, 256), 312.5, dtype=np.float32)

        def sample_point_on_tile(self, tile: DemTileMeta, ifd: DemCogIfd, lat: float, lon: float) -> tuple[float, float, float | None]:
            return (312.5, 4.2, 180.0)

    monkeypatch.setattr(dem_3dep, "check_internet_reachable", lambda timeout_s=3.0: True)
    enr = Dem3depEnricher(db, sampler=_FakeDemSampler())  # type: ignore[arg-type]
    summary = enr.enrich_all(workers=2, commit_batch_size=10)
    assert summary.processed == 2
    assert summary.enriched_10m == 2
    assert summary.errors == 0

    with db.read_session() as conn:
        rows = conn.execute(
            "SELECT inat_id, elev_m, slope_deg, aspect_deg, dem_source FROM observation_topography ORDER BY inat_id"
        ).fetchall()
    assert [int(r["inat_id"]) for r in rows] == [9001, 9002]
    assert rows[0]["elev_m"] == 312.5 and rows[0]["slope_deg"] == 4.2 and rows[0]["aspect_deg"] == 180.0
    assert rows[0]["dem_source"] == "3dep_10m"


def test_phenology_precision_rules_and_usa_npn_mapping(tmp_path: Path) -> None:
    """Verify USA-NPN strict bud/open-flower/ripe-fruit mapping, NO_LIVE_LEAVES & freezing fruiting suppression,
    stage-swap & Jan-1 date flags, and per-(site, species) repeat capping."""
    from plant_ag_enet.ingest.usa_npn import parse_usa_npn_phenophase
    from plant_ag_enet.stats.outliers import compute_outliers
    from plant_ag_enet.taxonomy import PhenologyStage

    # 1. Strict USA-NPN phenophase mapping
    assert parse_usa_npn_phenophase("Flowers or flower buds") == [(PhenologyStage.BUDDING, "flower_buds")]
    assert parse_usa_npn_phenophase("Open flowers") == [(PhenologyStage.FLOWERING, "open_flowers")]
    assert parse_usa_npn_phenophase("Ripe fruits") == [(PhenologyStage.FRUITING, "ripe_fruits")]
    assert parse_usa_npn_phenophase("Fruits") == [(PhenologyStage.FRUITING, "unripe_or_general_fruits")]

    # 2. Outlier precision rules
    db = Database(tmp_path / "pheno_precision.db")
    db.init_db()
    now = utc_now_iso()
    with db.session() as conn:
        conn.execute(
            "INSERT INTO species (usda_symbol, scientific_name, common_name, family, updated_at) "
            "VALUES ('COFL2', 'Cornus florida', 'Flowering dogwood', 'Cornaceae', ?)",
            (now,),
        )
        # 12 baseline flowering cells around May 1 (DOY 121) & 12 baseline fruiting cells around Sep 15 (DOY 258)
        for i in range(12):
            lat = 36.0 + i * 0.1
            lon = -84.0 + i * 0.1
            f_oid = 1000 + i
            fr_oid = 2000 + i
            conn.execute(
                "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
                "latitude, longitude, obscured, state_code, data_source, ingested_at) "
                "VALUES (?, ?, 'COFL2', 'Cornus florida', '2024-05-01', 121, ?, ?, 0, 'TN', 'inaturalist', ?)",
                (f_oid, f"https://example.org/{f_oid}", lat, lon, now),
            )
            conn.execute(
                "INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (?, 'FLOWERING', 'flowers')",
                (f_oid,),
            )
            conn.execute(
                "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
                "latitude, longitude, obscured, state_code, data_source, ingested_at) "
                "VALUES (?, ?, 'COFL2', 'Cornus florida', '2024-09-15', 258, ?, ?, 0, 'TN', 'inaturalist', ?)",
                (fr_oid, f"https://example.org/{fr_oid}", lat + 0.02, lon + 0.02, now),
            )
            conn.execute(
                "INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (?, 'FRUITING', 'fruits')",
                (fr_oid,),
            )

        # Case A: Dead winter stalk (FRUITING + NO_LIVE_LEAVES) -> MUST be suppressed
        conn.execute(
            "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
            "latitude, longitude, obscured, state_code, data_source, ingested_at) "
            "VALUES (8001, 'https://example.org/8001', 'COFL2', 'Cornus florida', '2024-02-15', 46, 36.5, -83.5, 0, 'TN', 'inaturalist', ?)",
            (now,),
        )
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8001, 'FRUITING', 'fruits')")
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8001, 'NO_LIVE_LEAVES', 'foliar')")

        # Case B: Freezing winter FRUITING (-3°C) -> MUST be suppressed
        conn.execute(
            "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
            "latitude, longitude, obscured, state_code, data_source, ingested_at) "
            "VALUES (8002, 'https://example.org/8002', 'COFL2', 'Cornus florida', '2024-02-10', 41, 36.6, -83.6, 0, 'TN', 'inaturalist', ?)",
            (now,),
        )
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8002, 'FRUITING', 'fruits')")
        conn.execute(
            "INSERT INTO observation_rainfall (inat_id, grid_lat, grid_lon, mean_temp_30d_c, enriched_at) VALUES (8002, 36.6, -83.6, -3.0, ?)",
            (now,),
        )

        # Case C: Legacy USA-NPN dormant bud (BUDDING + FLOWERING, category='reproductive') -> MUST be suppressed
        conn.execute(
            "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
            "latitude, longitude, obscured, state_code, data_source, place_guess, ingested_at) "
            "VALUES (8003, 'https://example.org/8003', 'COFL2', 'Cornus florida', '2024-01-20', 20, 36.5, -83.5, 0, 'TN', 'usa_npn', 'USA-NPN Site #99', ?)",
            (now,),
        )
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8003, 'FLOWERING', 'reproductive')")
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8003, 'BUDDING', 'reproductive')")

        # Case D: Likely stage swap (FLOWERING on Sep 14, 1d from typical fruiting peak Sep 15!) -> flagged with likely_stage_swap
        conn.execute(
            "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
            "latitude, longitude, obscured, state_code, data_source, ingested_at) "
            "VALUES (8004, 'https://example.org/8004', 'COFL2', 'Cornus florida', '2024-09-14', 257, 36.5, -83.5, 0, 'TN', 'inaturalist', ?)",
            (now,),
        )
        conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (8004, 'FLOWERING', 'flowers')")

        # Case E: Jan 1 default date artifact + 4 repeats at exact same site -> flagged with jan1_default_date AND capped at 2
        for k in range(4):
            oid = 8010 + k
            conn.execute(
                "INSERT INTO observations (inat_id, url, species_symbol, scientific_name, observed_on, observed_doy, "
                "latitude, longitude, obscured, state_code, data_source, ingested_at) "
                "VALUES (?, ?, 'COFL2', 'Cornus florida', '2020-01-01', 1, 36.2, -83.2, 0, 'TN', 'inaturalist', ?)",
                (oid, f"https://example.org/{oid}", now),
            )
            conn.execute("INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) VALUES (?, 'FLOWERING', 'flowers')", (oid,))

    compute_outliers(db, min_species_obs=8)
    with db.read_session() as conn:
        out_rows = {
            int(r["inat_id"]): json.loads(r["reasons_json"])
            for r in conn.execute("SELECT inat_id, reasons_json FROM observation_outliers").fetchall()
        }

    assert 8001 not in out_rows  # NO_LIVE_LEAVES fruiting suppressed
    assert 8002 not in out_rows  # freezing fruiting suppressed
    assert 8003 not in out_rows  # legacy USA-NPN bud+flower suppressed
    assert 8004 in out_rows and any(r["metric"] == "likely_stage_swap" for r in out_rows[8004])
    jan1_kept = [oid for oid in (8010, 8011, 8012, 8013) if oid in out_rows]
    assert len(jan1_kept) == 2  # per-(site, species, stage) cap = 2
    assert any(r["metric"] == "jan1_default_date" for r in out_rows[jan1_kept[0]])


def test_harvester_all_includes_inat_24h_count_and_defaults_to_coordinated(tmp_path: Path) -> None:
    """`/api/harvester/all` exposes rolling 24h iNat request count & UI defaults to Coordinated."""
    import time

    from plant_ag_enet.web import INDEX_HTML, MultiSourceHarvesterManager

    db = Database(tmp_path / "inat_quota.db")
    db.init_db()
    now_wall = time.time()
    # 3 recent requests inside rolling 24h window + 1 stale request (>24h ago) + 1 other API
    for dt in (60.0, 300.0, 3600.0):
        db.record_api_request("inaturalist", now_wall - dt)
    db.record_api_request("inaturalist", now_wall - 90000.0)
    db.record_api_request("seinet", now_wall - 30.0)

    mgr = MultiSourceHarvesterManager(db.path)
    payload = mgr.get_all_status(tail_lines=10, db=db)
    q = payload["inat_24h"]
    assert q["count"] == 3
    assert q["limit"] == 9000
    assert q["remaining"] == 8997
    assert q["pct"] == 0.0
    assert q["eta_seconds"] is None

    assert "let HV_FILTER = 'coordinated';" in INDEX_HTML
    assert "iNat 24h Requests" in INDEX_HTML
    assert "hv-rate-inat24" in INDEX_HTML


def test_harvester_status_server_now_ts_advances_on_log_cache_hit(tmp_path: Path, monkeypatch: Any) -> None:
    """`metrics['server_now_ts']` must stay fresh on log-cache hits so the timing diagram never stutters."""
    from plant_ag_enet.web import HarvesterController

    db = Database(tmp_path / "clock_sync.db")
    db.init_db()
    ctrl = HarvesterController(db.path, source="coordinated")
    ctrl.log_file.write_text("2026-12-22 20:00:00 [INFO] Starting coordinated sweep\n", encoding="utf-8")

    fake_now = [1_700_000_000.0]
    monkeypatch.setattr("plant_ag_enet.web.time.time", lambda: fake_now[0])

    st1 = ctrl.get_status(tail_lines=10)
    assert st1["metrics"]["server_now_ts"] == 1_700_000_000.0

    # Advance wall clock 12s without modifying the log file (guaranteed cache hit)
    fake_now[0] = 1_700_000_012.5
    st2 = ctrl.get_status(tail_lines=10)
    assert st2["metrics"]["server_now_ts"] == 1_700_000_012.5


def test_incremental_stats_pending_mask_and_weather_lru_cap(tmp_path: Path) -> None:
    """Verify Wave 1–3: incremental dirty-species stats, pending_mask bit clearing, WITHOUT ROWID, and LRU cap."""
    from plant_ag_enet.coordinator import enforce_weather_cache_cap
    from plant_ag_enet.db.schema import (
        PENDING_NOTES,
        PENDING_RAIN,
        PENDING_SOIL,
        clear_pending_bits,
    )
    from plant_ag_enet.stats.compute import compute_all_stats

    db = Database(tmp_path / "waves.db")
    db.init_db()
    now = utc_now_iso()

    # Verify WITHOUT ROWID tables exist cleanly
    with db.read_session() as conn:
        for tbl in ("observation_phenology", "observation_substrates", "gnatsgo_point_cache", "weather_daily_cache"):
            ddl = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
            ).fetchone()[0]
            assert "WITHOUT ROWID" in ddl.upper()

    with db.session() as conn:
        for sym, sci in (("ACRU", "Acer rubrum"), ("QURU", "Quercus rubra")):
            conn.execute(
                "INSERT INTO species (usda_symbol, scientific_name, updated_at) VALUES (?, ?, ?)",
                (sym, sci, now),
            )
        conn.execute(
            """
            INSERT INTO observations (
                inat_id, url, species_symbol, scientific_name, observed_on, observed_doy,
                latitude, longitude, obscured, data_source, ingested_at
            ) VALUES
                (1, 'https://example.org/1', 'ACRU', 'Acer rubrum', '2024-05-01', 122, 35.0, -83.0, 0, 'inaturalist', ?),
                (2, 'https://example.org/2', 'QURU', 'Quercus rubra', '2024-06-01', 153, 36.0, -82.0, 0, 'inaturalist', ?)
            """,
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO observation_rainfall (
                inat_id, grid_lat, grid_lon, precip_30d_mm, days_covered_365d, precip_source, enriched_at
            ) VALUES (1, 35.0, -83.0, 88.5, 365, 'mrms_aws_24h', ?),
                     (2, 36.0, -82.0, NULL, 0, 'no_coverage', ?)
            """,
            (now, now),
        )
        clear_pending_bits(conn, [1], PENDING_SOIL | PENDING_RAIN | PENDING_NOTES)

    with db.read_session() as conn:
        m1 = conn.execute("SELECT pending_mask FROM observations WHERE inat_id = 1").fetchone()[0]
        assert m1 == 8  # only PENDING_PHOTO remains

    full = compute_all_stats(db)
    assert full.species_substrate_rows == 2
    # no_coverage row for QURU must NOT create a bogus rainfall_phenology_stats row
    assert full.species_rainfall_phenology_rows == 2  # ACRU (ALL + UNANNOTATED)

    # Incremental update for ACRU only must preserve QURU untouched
    inc = compute_all_stats(db, species_symbols={"ACRU"})
    assert inc.species_substrate_rows == 1
    with db.read_session() as conn:
        syms = {r[0] for r in conn.execute("SELECT species_symbol FROM species_substrate_stats").fetchall()}
        assert syms == {"ACRU", "QURU"}

    # LRU weather cache cap prunes oldest unprotected year while preserving keep_years
    wdir = tmp_path / "weather_rasters"
    (wdir / "stage4_24h" / "2014").mkdir(parents=True)
    (wdir / "mrms_aws_24h" / "2024").mkdir(parents=True)
    (wdir / "stage4_24h" / "2014" / "st4_20140601.grib2").write_bytes(b"x" * 2_000_000)
    (wdir / "mrms_aws_24h" / "2024" / "mrms_20240601.grib2").write_bytes(b"y" * 2_000_000)
    n_del, freed, yrs = enforce_weather_cache_cap(wdir, max_gb=0.0025, keep_years={2024})
    assert n_del == 1 and yrs == [2014] and freed == 2_000_000
    assert (wdir / "mrms_aws_24h" / "2024" / "mrms_20240601.grib2").exists()



