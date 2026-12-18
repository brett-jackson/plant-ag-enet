"""Tests for local web explorer queries and MLX training dataset preparation."""

from __future__ import annotations

import json
from pathlib import Path

from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.usda_plants import sync_usda_plants
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.mlx_train import prepare_mlx_dataset
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import _extract_primary_code_prob
from plant_ag_enet.web import ExplorerQueries


def test_explorer_queries_species_and_upper_taxa(tmp_path: Path):
    db = Database(tmp_path / "web_test.db")
    db.init_db()

    usda = tmp_path / "plantlst.txt"
    usda.write_text(
        '"Symbol","Synonym Symbol","Scientific Name with Author","Common Name","Family"\n'
        '"ERUM","","Eriogonum umbellatum Torr.","sulphur-flower buckwheat","Polygonaceae"\n'
        '"ERFL4","","Eriogonum flavum Nutt.","alpine golden buckwheat","Polygonaceae"\n',
        encoding="utf-8",
    )
    sync_usda_plants(db, local_file=usda)

    INatIngestor(db).store_observations(
        [
            {
                "id": 2001,
                "uri": "https://www.inaturalist.org/observations/2001",
                "quality_grade": "research",
                "observed_on": "2025-07-01",
                "geojson": {"type": "Point", "coordinates": [-105.5, 40.2]},
                "obscured": False,
                "description": "Growing between craggy granite rocks on ridge.",
                "taxon": {"id": 77040, "name": "Eriogonum umbellatum", "rank": "species"},
                "photos": [],
                "annotations": [{"controlled_attribute_id": 12, "controlled_value_id": 13, "vote_score": 1}],
            },
            {
                "id": 2002,
                "uri": "https://www.inaturalist.org/observations/2002",
                "quality_grade": "research",
                "observed_on": "2025-07-10",
                "geojson": {"type": "Point", "coordinates": [-105.6, 40.3]},
                "obscured": False,
                "description": "Rocky talus slope above timberline.",
                "taxon": {"id": 77041, "name": "Eriogonum flavum", "rank": "species"},
                "photos": [],
                "annotations": [{"controlled_attribute_id": 12, "controlled_value_id": 13, "vote_score": 1}],
            },
        ]
    )
    classify_notes_batch(db)
    compute_all_stats(db)

    q = ExplorerQueries(db)
    ov = q.get_overview()
    assert ov["observations"] == 2
    assert ov["families_observed"] == 1
    assert ov["genera_observed"] == 1

    sp = q.list_species(q="Eriogonum")
    assert sp["total"] == 2

    detail = q.get_species_detail("ERUM")
    assert detail is not None
    assert detail["dominant_substrate_code"] == "CRAG"

    fams = q.list_upper_taxa(rank="family")
    assert fams["total"] == 1
    assert fams["items"][0]["taxon_name"] == "Polygonaceae"
    assert fams["items"][0]["n_species_observed"] == 2

    fam_det = q.get_upper_taxon_detail("family", "Polygonaceae")
    assert fam_det is not None
    assert fam_det["n_observations"] == 2
    assert set(fam_det["code_counts"].keys()) == {"CRAG", "TALU"}


def test_prepare_mlx_dataset_stratified_split(tmp_path: Path):
    # Create 6 dummy image files (3 CRAG, 3 UNKN)
    labels_path = tmp_path / "labels.jsonl"
    lines = []
    for i in range(6):
        img = tmp_path / f"img_{i}.jpg"
        img.write_bytes(b"not-needed-when-max-side-none")
        code = "CRAG" if i < 3 else "UNKN"
        lines.append(
            json.dumps(
                {
                    "photo_id": i,
                    "inat_id": 100 + i,
                    "image_path": str(img),
                    "scientific_name": "Eriogonum umbellatum",
                    "primary_code": code,
                    "secondary_code": None,
                    "confidence": 0.9,
                    "rationale": "Test rationale.",
                }
            )
        )
    labels_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = prepare_mlx_dataset(
        labels_path,
        tmp_path / "mlx_out",
        val_fraction=0.33,
        max_image_side=None,
        seed=42,
    )
    assert res.total_valid == 6
    assert res.train_count == 4
    assert res.valid_count == 2
    valid_rows = [json.loads(l) for l in (tmp_path / "mlx_out" / "valid.jsonl").read_text().splitlines()]
    assert {r["meta"]["primary_code"] for r in valid_rows} == {"CRAG", "UNKN"}
    _ = utc_now_iso()


def test_extract_primary_code_prob():
    import math

    text = '{"primary_code": "CRAG", "secondary_code": null}'
    # 'CR' at [18:20] with p=0.8, 'AG' at [20:22] with p=0.9 -> joint p=0.72
    spans = [
        (0, 18, 0.0),
        (18, 20, math.log(0.8)),
        (20, 22, math.log(0.9)),
        (22, len(text), 0.0),
    ]
    prob = _extract_primary_code_prob(text, spans)
    assert prob == 0.72
