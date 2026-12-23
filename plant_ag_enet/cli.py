"""Command-line interface for plant-ag-enet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plant_ag_enet import __version__
from plant_ag_enet.config import DEFAULT_DB_PATH, INAT_PLANTAE_TAXON_ID, INAT_US_PLACE_ID
from plant_ag_enet.coordinator import run_coordinated_sweep
from plant_ag_enet.db.schema import Database
from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher
from plant_ag_enet.export import EXPORTABLE_RELATIONS, export_relation
from plant_ag_enet.ingest.inat import INatIngestor
from plant_ag_enet.ingest.usda_plants import resolve_inat_taxon_ids, sync_usda_plants
from plant_ag_enet.runner import run_overnight_batches
from plant_ag_enet.stats.compute import compute_all_stats
from plant_ag_enet.substrate.notes import classify_notes_batch
from plant_ag_enet.substrate.vision import classify_photos_batch, get_photo_classifier
from plant_ag_enet.taxonomy import SUBSTRATE_SPECS, SubstrateGroup


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plant-ag-enet",
        description=(
            "US plant species database integrating batch iNaturalist observations, "
            "hierarchical substrate classification, gNATSGO soils, and phenology-stratified rainfall stats."
        ),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # init-db
    sub.add_parser("init-db", help="Initialize the SQLite schema and seed substrate taxonomy")

    # list-substrates
    sub.add_parser("list-substrates", help="Display the hierarchical substrate enum taxonomy")

    # sync-species
    p_sp = sub.add_parser("sync-species", help="Sync all US plant species from USDA PLANTS Database")
    p_sp.add_argument("--local-file", type=Path, default=None, help="Use a local plantlst.txt file")
    p_sp.add_argument("--save-raw", type=Path, default=None, help="Save a local copy of plantlst.txt")
    p_sp.add_argument("--include-genera", action="store_true", help="Also include genus-only USDA rows")
    p_sp.add_argument(
        "--resolve-inat-limit",
        type=int,
        default=0,
        help="Optionally resolve iNat taxon_ids for up to N species right away",
    )

    # backfill-families
    sub.add_parser("backfill-families", help="Fill missing species.family values via local genus match + iNat /v1/taxa")

    # sync-usda-characteristics
    p_uc = sub.add_parser(
        "sync-usda-characteristics",
        help="Sync official USDA PLANTS Characteristics (pH min/max, precip min/max, tolerances) for all US species",
    )
    p_uc.add_argument("--workers", type=int, default=10, help="Concurrent HTTP workers")
    p_uc.add_argument("--limit", type=int, default=None, help="Optional max species to fetch")
    p_uc.add_argument("--refresh-all", action="store_true", help="Re-fetch even already-synced species")

    # sync-nwpl
    p_nw = sub.add_parser(
        "sync-nwpl",
        help="Sync USACE 2022 National Wetland Plant List (OBL/FACW/FAC/FACU/UPL by region)",
    )
    p_nw.add_argument("--local-file", type=Path, default=None, help="Optional local 2022_NWPL_National.xlsx path")

    # ingest-inat
    p_in = sub.add_parser("ingest-inat", help="Ingest US plant observations from iNaturalist in resumable batches")
    p_in.add_argument("--batch-size", type=int, default=200, help="Observations per API call (1-200)")
    p_in.add_argument("--max-batches", type=int, default=1, help="Number of batches to fetch in this run")
    p_in.add_argument("--place-id", type=int, default=INAT_US_PLACE_ID, help="iNat place_id (1 = United States)")
    p_in.add_argument("--state", type=str, default=None, help="Optional 2-letter US state code (e.g. CO, CA)")
    p_in.add_argument("--taxon-id", type=int, default=INAT_PLANTAE_TAXON_ID, help="iNat taxon_id (47126 = Plantae)")
    p_in.add_argument("--species", type=str, default=None, help="Optional scientific name to scope ingestion")
    p_in.add_argument("--user", dest="user_login", type=str, default=None, help="Optional iNaturalist username (user_login) filter")
    p_in.add_argument("--quality-grade", type=str, default="research", choices=["research", "needs_id", "casual"])
    p_in.add_argument("--d1", type=str, default=None, help="Start observed date (YYYY-MM-DD)")
    p_in.add_argument("--d2", type=str, default=None, help="End observed date (YYYY-MM-DD)")
    p_in.add_argument("--phenology-only", action="store_true", help="Only fetch observations with plant phenology annotations")
    p_in.add_argument("--include-no-photos", action="store_true", help="Include observations without photos")
    p_in.add_argument("--order", type=str, default="asc", choices=["asc", "desc"], help="Cursor direction (asc=id_above, desc=id_below)")
    p_in.add_argument("--cursor-key", type=str, default=None, help="Custom resumable cursor name")
    p_in.add_argument("--reset-cursor", action="store_true", help="Reset the cursor before fetching")

    # ingest-seinet
    p_sei = sub.add_parser("ingest-seinet", help="Ingest US plant records from SEINet (Symbiota v2 API)")
    p_sei.add_argument("--collid", type=int, default=102, help="SEINet collection ID (102=GenObs, 1=ASU, 2=ARIZ, 357=BLM NM, 480=SWSP)")
    p_sei.add_argument("--state", type=str, default=None, help="Optional US state name or 2-letter code (e.g. Arizona, AZ)")
    p_sei.add_argument("--d1", type=str, default="2002-01-01", help="Start eventDate (YYYY-MM-DD)")
    p_sei.add_argument("--d2", type=str, default="2026-12-31", help="End eventDate (YYYY-MM-DD)")
    p_sei.add_argument("--max-records", type=int, default=1000, help="Max records to fetch in this run")
    p_sei.add_argument("--page-size", type=int, default=200, help="Records per API page (1-300)")
    p_sei.add_argument("--reset-cursor", action="store_true", help="Reset offset cursor before fetching")

    # ingest-blm-aim
    p_aim = sub.add_parser("ingest-blm-aim", help="Ingest BLM Terrestrial AIM plots + USDA-coded species + LPI field substrates")
    p_aim.add_argument("--state", type=str, default=None, help="Optional 2-letter Western US state code (e.g. CO, NM, UT, AZ, NV, WY)")
    p_aim.add_argument("--d1", type=str, default="2011-01-01", help="Start DateVisited (YYYY-MM-DD)")
    p_aim.add_argument("--d2", type=str, default="2026-12-31", help="End DateVisited (YYYY-MM-DD)")
    p_aim.add_argument("--max-plots", type=int, default=100, help="Max AIM plots to ingest (each plot yields ~15-40 species records)")
    p_aim.add_argument("--page-size", type=int, default=50, help="Plots per ArcGIS page")
    p_aim.add_argument("--reset-cursor", action="store_true", help="Reset offset cursor before fetching")

    # ingest-usa-npn
    p_npn = sub.add_parser("ingest-usa-npn", help="Ingest USA National Phenology Network (CC0) plant phenology observations")
    p_npn.add_argument("--d1", type=str, required=True, help="Start observation_date (YYYY-MM-DD)")
    p_npn.add_argument("--d2", type=str, required=True, help="End observation_date (YYYY-MM-DD)")
    p_npn.add_argument("--state", type=str, default=None, help="Optional 2-letter US state code")
    p_npn.add_argument("--species-ids", type=str, default=None, help="Optional comma-separated USA-NPN species_id list (e.g. 3,12,61)")
    p_npn.add_argument("--max-records", type=int, default=2000, help="Max grouped plant-date observations to store")

    # classify-notes
    p_cn = sub.add_parser("classify-notes", help="Extract substrate enums from observer/herbarium notes, habitat_text, and tags")
    p_cn.add_argument("--limit", type=int, default=1000, help="Max observations to process")
    p_cn.add_argument("--backend", type=str, default="auto", choices=["auto", "ml", "regex"], help="Classifier backend ('auto' uses trained ML text model if available)")
    p_cn.add_argument("--model", type=str, default=None, help="Path to trained text model (default: data/text_substrate/model.joblib)")
    p_cn.add_argument("--reclassify", action="store_true", help="Re-run even on previously classified notes")

    # train-text-model
    p_tm = sub.add_parser("train-text-model", help="Train calibrated local ML text substrate classifier (BGE-small + TF-IDF + regex prior)")
    p_tm.add_argument("--labels", type=Path, default=Path("data/text_training/teacher_labels_600.jsonl"))
    p_tm.add_argument("--output-dir", type=Path, default=Path("data/text_substrate"))
    p_tm.add_argument("--val-fraction", type=float, default=0.2)
    p_tm.add_argument("--no-embeddings", action="store_true", help="Train TF-IDF + regex prior only (skip BGE-small embeddings)")
    p_tm.add_argument("--seed", type=int, default=42)

    # classify-photos
    p_cp = sub.add_parser("classify-photos", help="Classify visible substrate in observation photos")
    p_cp.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "cnn", "gemini", "anthropic", "openai", "mlx", "heuristic"],
        help="Vision backend ('cnn' = fast local ConvNeXt/DINOv2; 'mlx' = local Qwen2.5-VL; 'auto' = API key else stub)",
    )
    p_cp.add_argument("--model", type=str, default=None, help="Model ID or path (e.g. data/cnn_substrate/model.joblib for --provider cnn)")
    p_cp.add_argument("--adapter-path", type=Path, default=None, help="Optional MLX LoRA adapter directory (for --provider mlx)")
    p_cp.add_argument("--limit", type=int, default=50, help="Max photos to classify in this batch")
    p_cp.add_argument("--all-photos", action="store_true", help="Classify every photo per observation, not just primary photo")
    p_cp.add_argument("--delay", type=float, default=0.0, help="Delay between vision calls (seconds)")
    p_cp.add_argument("--reclassify", action="store_true", help="Reclassify photos that already have photo_vision rows")

    # train-cnn
    p_cnn = sub.add_parser(
        "train-cnn",
        help="Train fast two-head ConvNeXt (+ optional DINOv2) substrate classifier on labeled photos",
    )
    p_cnn.add_argument("--labels", type=Path, default=Path("data/training_v2/teacher_labels_combined.jsonl"))
    p_cnn.add_argument("--output-dir", type=Path, default=Path("data/cnn_substrate"))
    p_cnn.add_argument("--backbone", type=str, default="convnext+dinov2", choices=["convnext", "convnext+dinov2"])
    p_cnn.add_argument("--val-fraction", type=float, default=0.2)
    p_cnn.add_argument("--fixed-valid-jsonl", type=Path, default=None, help="Optional valid.jsonl to pin exact validation split")
    p_cnn.add_argument("--vis-threshold", type=float, default=0.50)
    p_cnn.add_argument("--seed", type=int, default=42)

    # sample-training-photos
    p_smp = sub.add_parser("sample-training-photos", help="Download a stratified iNat photo sample for teacher labeling & LoRA fine-tuning")
    p_smp.add_argument("--count", type=int, default=200)
    p_smp.add_argument("--output-dir", type=Path, default=Path("data/training"))
    p_smp.add_argument("--seed", type=int, default=42)
    p_smp.add_argument("--max-per-species", type=int, default=3)

    # prepare-mlx-dataset
    p_prep = sub.add_parser("prepare-mlx-dataset", help="Convert teacher_labels.jsonl into stratified train.jsonl/valid.jsonl for mlx-vlm")
    p_prep.add_argument("--labels", type=Path, default=Path("data/training/teacher_labels.jsonl"))
    p_prep.add_argument("--output-dir", type=Path, default=Path("data/training/mlx_dataset"))
    p_prep.add_argument("--val-fraction", type=float, default=0.2)
    p_prep.add_argument("--max-image-side", type=int, default=384, help="Downscale training copies to max N px per side (0 to disable)")
    p_prep.add_argument("--max-unkn-fraction", type=float, default=None, help="Optional cap on UNKN share in train.jsonl (e.g. 0.30)")
    p_prep.add_argument("--seed", type=int, default=42)

    # train-mlx-lora
    p_tr = sub.add_parser("train-mlx-lora", help="QLoRA fine-tune Qwen2.5-VL locally on Apple Silicon via mlx-vlm")
    p_tr.add_argument("--data-dir", type=Path, default=Path("data/training/mlx_dataset"))
    p_tr.add_argument("--output-path", type=Path, default=Path("data/lora_substrate"))
    p_tr.add_argument("--model", type=str, default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--iters", type=int, default=None, help="Optional fixed iteration count (overrides --epochs)")
    p_tr.add_argument("--lora-rank", type=int, default=8)
    p_tr.add_argument("--lora-alpha", type=float, default=16.0)
    p_tr.add_argument("--learning-rate", type=float, default=2e-4)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--steps-per-eval", type=int, default=60)
    p_tr.add_argument("--clear-cache-gb", type=float, default=4.0)
    p_tr.add_argument("--max-memory-gb", type=float, default=14.5)

    # eval-photos
    p_ev = sub.add_parser("eval-photos", help="Evaluate a photo substrate classifier against valid.jsonl")
    p_ev.add_argument("--valid-jsonl", type=Path, default=Path("data/training/mlx_dataset/valid.jsonl"))
    p_ev.add_argument("--provider", type=str, default="cnn", choices=["cnn", "mlx", "gemini", "anthropic", "openai", "heuristic"])
    p_ev.add_argument("--model", type=str, default=None)
    p_ev.add_argument("--adapter-path", type=Path, default=None)
    p_ev.add_argument("--max-samples", type=int, default=None)

    # enrich-gnatsgo
    p_gn = sub.add_parser("enrich-gnatsgo", help="Enrich observations with NRCS gNATSGO/SSURGO soil properties")
    p_gn.add_argument("--limit", type=int, default=100, help="Max observations to enrich in this batch")
    p_gn.add_argument("--include-obscured", action="store_true", help="Also query observations with obscured coordinates")
    p_gn.add_argument("--no-infer-substrate", action="store_true", help="Skip inferring SubstrateCode from gNATSGO")

    # enrich-dem
    p_dem = sub.add_parser(
        "enrich-dem",
        help="Standalone USGS 3DEP DEM enrichment (10m/30m elevation, Horn's slope, compass aspect via Planetary Computer COGs)",
    )
    p_dem.add_argument("--limit", type=int, default=None, help="Max pending observations to enrich (default: all)")
    p_dem.add_argument("--workers", type=int, default=20, help="Parallel HTTP range-request workers (default: 20)")
    p_dem.add_argument("--commit-batch", type=int, default=10000, help="Rows per SQLite commit batch (default: 10000)")
    p_dem.add_argument("--include-obscured", action="store_true", help="Also enrich obscured-coordinate observations")
    p_dem.add_argument("--cache-dir", type=Path, default=Path("data/dem_3dep_cache"), help="Directory for lightweight STAC tile index cache")
    p_dem.add_argument("--log-file", type=Path, default=None, help="Optional log file path")

    # enrich-rainfall
    p_rf = sub.add_parser(
        "enrich-rainfall",
        help="Enrich observations with preceding rainfall & temperature (MRMS CONUS/AK/HI/CARIB + Stage IV + GridMET)",
    )
    p_rf.add_argument("--limit", type=int, default=2000, help="Max observations to enrich in this batch")
    p_rf.add_argument("--lookback-days", type=int, default=365, help="Days of antecedent rainfall history")
    p_rf.add_argument("--cache-dir", type=Path, default=Path("data/weather_rasters"), help="Local cache for MRMS/Stage IV GRIBs and GridMET NetCDFs")
    p_rf.add_argument("--aws-workers", type=int, default=8, help="Parallel workers for AWS S3 MRMS downloads")
    p_rf.add_argument("--iem-workers", type=int, default=2, help="Parallel workers for IEM Stage IV / MRMS downloads")
    p_rf.add_argument("--re-enrich", action="store_true", help="Re-enrich observations even if already present")
    p_rf.add_argument("--upgrade-open-meteo", action="store_true", help="Upgrade legacy Open-Meteo rows to MRMS/Stage IV + GridMET")

    # compute-stats
    p_st = sub.add_parser("compute-stats", help="Compute species substrate/gNATSGO and rainfall-phenology stats")
    p_st.add_argument("--include-obscured-gnatsgo", action="store_true", help="Include obscured-coord gNATSGO rows in species summaries")
    p_st.add_argument("--min-observations", type=int, default=1, help="Minimum observations per species")

    # compute-outliers
    p_out = sub.add_parser("compute-outliers", help="Detect ecological outliers across substrate, gNATSGO soil, and weather axes")
    p_out.add_argument("--min-species-obs", type=int, default=8, help="Minimum distinct ~1 km locations per species")
    p_out.add_argument("--substrate-threshold", type=float, default=3.2)
    p_out.add_argument("--soil-z", type=float, default=3.8)
    p_out.add_argument("--weather-z", type=float, default=3.8)

    # compute-phenology-altitude
    p_pa = sub.add_parser("compute-phenology-altitude", help="Compute intraspecies phenology timing vs. elevation (Hopkins' Law) stats")
    p_pa.add_argument("--min-obs", type=int, default=20)
    p_pa.add_argument("--min-elev-span", type=float, default=150.0)

    # run-pipeline
    p_run = sub.add_parser("run-pipeline", help="Run an end-to-end batch: ingest -> notes -> photos -> gNATSGO -> rainfall -> stats")
    p_run.add_argument("--batch-size", type=int, default=50)
    p_run.add_argument("--max-batches", type=int, default=1)
    p_run.add_argument("--state", type=str, default=None)
    p_run.add_argument("--species", type=str, default=None)
    p_run.add_argument("--user", dest="user_login", type=str, default=None, help="Optional iNaturalist username filter")
    p_run.add_argument("--phenology-only", action="store_true")
    p_run.add_argument("--order", type=str, default="desc", choices=["asc", "desc"])
    p_run.add_argument("--d1", type=str, default=None)
    p_run.add_argument("--d2", type=str, default=None)
    p_run.add_argument("--photo-provider", type=str, default="auto", choices=["auto", "cnn", "gemini", "anthropic", "openai", "mlx", "heuristic", "skip"])
    p_run.add_argument("--enrich-limit", type=int, default=50)

    # run-overnight
    p_ov = sub.add_parser(
        "run-overnight",
        help="Run resilient continuous multi-source harvest + environmental enrichment cycles",
    )
    p_ov.add_argument("--source", type=str, default="inaturalist", choices=["inaturalist", "seinet", "blm_aim", "usa_npn"], help="Data source to harvest")
    p_ov.add_argument("--hours", type=float, default=9.0, help="Duration in hours before stopping cleanly (0 = unlimited)")
    p_ov.add_argument("--max-cycles", type=int, default=None, help="Optional maximum number of cycles")
    p_ov.add_argument("--batch-size", type=int, default=200, help="Records (or AIM plots) fetched per API call (iNat max 200)")
    p_ov.add_argument("--enrich-limit", type=int, default=200, help="Batch size for async ML/gNATSGO consumers")
    p_ov.add_argument("--cycle-sleep", type=float, default=2.0, help="Seconds between producer API fetches")
    p_ov.add_argument("--place-id", type=int, default=INAT_US_PLACE_ID)
    p_ov.add_argument("--state", type=str, default=None)
    p_ov.add_argument("--taxon-id", type=int, default=INAT_PLANTAE_TAXON_ID)
    p_ov.add_argument("--species", type=str, default=None)
    p_ov.add_argument("--user", dest="user_login", type=str, default=None, help="Optional iNaturalist username (user_login) filter")
    p_ov.add_argument("--seinet-collid", type=int, default=102, help="SEINet collection ID (102=GenObs, 1=ASU, 2=ARIZ, 357=BLM NM, 480=SWSP)")
    p_ov.add_argument("--npn-species-ids", type=str, default=None, help="Optional comma-separated USA-NPN species_id list")
    p_ov.add_argument("--phenology-only", action="store_true")
    p_ov.add_argument("--order", type=str, default="desc", choices=["asc", "desc"])
    p_ov.add_argument("--d1", type=str, default=None)
    p_ov.add_argument("--d2", type=str, default=None)
    p_ov.add_argument("--cursor-key", type=str, default=None)
    p_ov.add_argument("--photo-provider", type=str, default="skip", choices=["auto", "cnn", "gemini", "anthropic", "openai", "mlx", "heuristic", "skip"])
    p_ov.add_argument("--gnatsgo-interval", type=float, default=0.45)
    p_ov.add_argument("--rainfall-every", type=int, default=10, help="Async rainfall trigger multiplier (batch_size * N pending obs)")
    p_ov.add_argument("--stats-every", type=int, default=2, help="Refresh species stats every N cycles")
    p_ov.add_argument("--log-file", type=Path, default=Path("data/overnight.log"))
    p_ov.add_argument("--pid-file", type=Path, default=Path("data/overnight.pid"))

    # run-coordinated
    p_co = sub.add_parser(
        "run-coordinated",
        help="Run coordinated Region × Year multi-source sweep sharing gNATSGO & weather rasters with safe rolling pruning",
    )
    p_co.add_argument("--hours", type=float, default=720.0, help="Duration in hours before stopping cleanly (0 = unlimited)")
    p_co.add_argument("--states", type=str, default=None, help="Optional comma-separated 2-letter US states (blank = auto least-sampled first)")
    p_co.add_argument("--no-auto-states", action="store_true", help="When --states is blank, sweep nationwide (All US) instead of auto state-by-state")
    p_co.add_argument("--start-year", type=int, default=2018, help="First year to harvest chronologically")
    p_co.add_argument("--end-year", type=int, default=2025, help="Last year to harvest chronologically")
    p_co.add_argument(
        "--sources",
        type=str,
        default="inaturalist,seinet,blm_aim,usa_npn",
        help="Comma-separated sources to run in lockstep per (Region, Year)",
    )
    p_co.add_argument(
        "--max-obs-per-year",
        type=int,
        default=5000,
        help="Cap observations per source per year so iNat doesn't block fast sources (0 = unlimited)",
    )
    p_co.add_argument("--batch-size", type=int, default=200, help="Records per API request (iNat max 200)")
    p_co.add_argument(
        "--photo-provider",
        type=str,
        default="cnn",
        choices=["auto", "cnn", "gemini", "anthropic", "openai", "mlx", "heuristic", "skip"],
    )
    p_co.add_argument("--seinet-collid", type=int, default=102, help="SEINet collection ID")
    p_co.add_argument("--phenology-only", action="store_true", help="Restrict iNat to observations with phenology annotations")
    p_co.add_argument("--gnatsgo-interval", type=float, default=0.45)
    p_co.add_argument("--no-prune-rasters", action="store_true", help="Keep all downloaded weather rasters on disk")
    p_co.add_argument("--log-file", type=Path, default=Path("data/harvester_coordinated.log"))
    p_co.add_argument("--pid-file", type=Path, default=Path("data/harvester_coordinated.pid"))

    # status
    p_status = sub.add_parser("status", help="Show database counts, cursors, and substrate coverage")
    p_status.add_argument("--json", action="store_true", help="Output raw JSON")

    # report
    p_rep = sub.add_parser("report", help="Print substrate, gNATSGO, and rainfall-phenology stats for species")
    p_rep.add_argument("--species", type=str, default=None, help="Filter by scientific name or USDA symbol")
    p_rep.add_argument("--top", type=int, default=10, help="Show top N most-observed species")

    # export
    p_exp = sub.add_parser("export", help="Export a table or view to CSV, JSONL, or Parquet")
    p_exp.add_argument("relation", choices=sorted(EXPORTABLE_RELATIONS))
    p_exp.add_argument("output", type=Path)
    p_exp.add_argument("--format", dest="fmt", choices=["csv", "jsonl", "parquet"], default=None)

    # serve
    p_srv = sub.add_parser("serve", help="Start a local web server to explore species, families/genera, and observations")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    return parser


def _print_substrates() -> None:
    by_group: dict[SubstrateGroup, list] = {g: [] for g in SubstrateGroup}
    for spec in SUBSTRATE_SPECS.values():
        by_group[spec.group].append(spec)
    for grp, specs in by_group.items():
        print(f"\n[{grp.value}]")
        for s in specs:
            print(f"  {s.code.value:4s}  {s.label:30s}  {s.description}")


def _print_report(db: Database, species_filter: str | None, top: int) -> None:
    with db.session() as conn:
        if species_filter:
            sub_rows = conn.execute(
                """
                SELECT * FROM species_substrate_stats
                WHERE species_symbol = ? COLLATE NOCASE
                   OR scientific_name LIKE ?
                ORDER BY n_observations DESC
                LIMIT ?
                """,
                (species_filter, f"%{species_filter}%", top),
            ).fetchall()
        else:
            sub_rows = conn.execute(
                """
                SELECT * FROM species_substrate_stats
                ORDER BY n_observations DESC, scientific_name ASC
                LIMIT ?
                """,
                (top,),
            ).fetchall()

        if not sub_rows:
            print("No species statistics computed yet. Run `plant-ag-enet compute-stats` first.")
            return

        for sp in sub_rows:
            sym = sp["species_symbol"]
            print("=" * 78)
            cname = f" ({sp['common_name']})" if sp["common_name"] else ""
            print(f"{sp['scientific_name']}{cname}  [USDA: {sym}]")
            print(
                f"  Observations: {sp['n_observations']} total "
                f"({sp['n_exact_coord_obs']} exact coords, "
                f"{sp['n_with_notes_substrate']} notes, "
                f"{sp['n_with_photo_substrate']} photos, "
                f"{sp['n_with_gnatsgo']} gNATSGO)"
            )
            print(
                f"  Typical substrate: {sp['dominant_substrate_code'] or 'N/A'} "
                f"(group={sp['dominant_substrate_group'] or 'N/A'}, "
                f"specialist={sp['substrate_specialist_score']})"
            )
            print(
                f"  By source: photo={sp['dominant_photo_code'] or '-'}, "
                f"notes={sp['dominant_notes_code'] or '-'}, "
                f"gNATSGO={sp['dominant_gnatsgo_code'] or '-'}"
            )

            g_sum = json.loads(sp["gnatsgo_summary_json"])
            if g_sum.get("n_records"):
                cont = g_sum.get("continuous", {})
                cat = g_sum.get("categorical", {})
                parts = []
                if "texture_desc" in cat:
                    parts.append(f"texture={cat['texture_desc']['modal']}")
                if "drclassdcd" in cat:
                    parts.append(f"drainage={cat['drclassdcd']['modal']}")
                if "ph_h2o" in cont:
                    parts.append(f"pH={cont['ph_h2o']['median']}")
                if "sand_pct" in cont and "clay_pct" in cont:
                    parts.append(
                        f"sand/clay={cont['sand_pct']['mean']:.0f}%/{cont['clay_pct']['mean']:.0f}%"
                    )
                if "organic_matter_pct" in cont:
                    parts.append(f"OM={cont['organic_matter_pct']['median']}%")
                print(f"  gNATSGO (n={g_sum['n_records']}): " + ", ".join(parts))

            rain_rows = conn.execute(
                """
                SELECT * FROM species_rainfall_phenology_stats
                WHERE species_symbol = ?
                ORDER BY CASE phenology_stage WHEN 'ALL' THEN 0 ELSE 1 END, n_observations DESC
                """,
                (sym,),
            ).fetchall()
            if rain_rows:
                print("  Preceding rainfall by phenology:")
                for r in rain_rows:
                    p7 = f"{r['precip_7d_median_mm']:.1f}" if r["precip_7d_median_mm"] is not None else "-"
                    p30 = f"{r['precip_30d_median_mm']:.1f}" if r["precip_30d_median_mm"] is not None else "-"
                    p90 = f"{r['precip_90d_median_mm']:.1f}" if r["precip_90d_median_mm"] is not None else "-"
                    p365 = f"{r['precip_365d_median_mm']:.1f}" if r["precip_365d_median_mm"] is not None else "-"
                    dsr = f"{r['days_since_rain_1mm_median']:.0f}d" if r["days_since_rain_1mm_median"] is not None else "-"
                    doy = f"DOY~{r['doy_median']:.0f}" if r["doy_median"] is not None else "DOY=-"
                    print(
                        f"    {r['phenology_stage']:18s} n={r['n_observations']:<4d} {doy:9s} "
                        f"med_mm[7d={p7}, 30d={p30}, 90d={p90}, 365d={p365}] dry_spell={dsr}"
                    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    db = Database(args.db)

    if args.command == "init-db":
        db.init_db()
        print(f"Initialized database at {db.path} with {len(SUBSTRATE_SPECS)} substrate taxonomy codes.")
        return 0

    if args.command == "list-substrates":
        _print_substrates()
        return 0

    if args.command == "sync-species":
        res = sync_usda_plants(
            db,
            local_file=args.local_file,
            save_copy_to=args.save_raw,
            include_genera=args.include_genera,
        )
        print(
            f"Synced USDA PLANTS ({res.source_path_or_url}): "
            f"{res.accepted_count:,} accepted US taxa ({res.species_rank_count:,} species/hybrids), "
            f"{res.synonym_count:,} synonyms."
        )
        if args.resolve_inat_limit > 0:
            n_res = resolve_inat_taxon_ids(db, limit=args.resolve_inat_limit)
            print(f"Resolved {n_res} iNaturalist taxon IDs.")
        return 0

    if args.command == "backfill-families":
        res = INatIngestor(db).backfill_missing_families()
        print(
            f"Backfilled species families: +{res['filled_local_genus']} via local genus match, "
            f"+{res['filled_inat_api']} via iNat /v1/taxa, {res['remaining_missing']} remaining missing."
        )
        return 0

    if args.command == "sync-usda-characteristics":
        from plant_ag_enet.ingest.traits import sync_usda_characteristics

        res = sync_usda_characteristics(
            db,
            max_workers=args.workers,
            limit=args.limit,
            only_missing=not args.refresh_all,
        )
        print(
            f"USDA Characteristics: {res.listed_species} listed, {res.matched_in_db} matched in DB, "
            f"fetched {res.fetched}, stored {res.stored}, skipped {res.skipped_existing}, errors {res.errors}."
        )
        return 0

    if args.command == "sync-nwpl":
        from plant_ag_enet.ingest.traits import sync_nwpl

        res = sync_nwpl(db, local_file=args.local_file)
        print(
            f"USACE 2022 NWPL: parsed {res.rows_parsed} species, matched & stored {res.stored} in DB "
            f"({res.unmatched} unmatched)."
        )
        return 0

    if args.command == "ingest-inat":
        ingestor = INatIngestor(db)
        res = ingestor.ingest_batches(
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            place_id=args.place_id,
            state=args.state,
            taxon_id=args.taxon_id,
            species_name=args.species,
            user_login=args.user_login,
            quality_grade=args.quality_grade,
            d1=args.d1,
            d2=args.d2,
            phenology_only=args.phenology_only,
            photos_only=not args.include_no_photos,
            order=args.order,
            cursor_key=args.cursor_key,
            reset_cursor=args.reset_cursor,
        )
        print(
            f"Cursor '{res.cursor_key}': {res.batches_run} batch(es), "
            f"{res.observations_stored} observations, {res.photos_stored} photos, "
            f"{res.phenology_stored} phenology annotations (last_inat_id={res.last_inat_id}, "
            f"exhausted={res.exhausted})."
        )
        return 0

    if args.command == "ingest-seinet":
        from plant_ag_enet.ingest.seinet import SEINetIngestor

        res = SEINetIngestor(db).ingest_collection(
            collid=args.collid,
            d1=args.d1,
            d2=args.d2,
            state=args.state,
            page_size=args.page_size,
            max_records=args.max_records,
            reset_cursor=args.reset_cursor,
        )
        print(
            f"SEINet '{res.cursor_key}': fetched {res.records_fetched}, stored {res.observations_stored} obs "
            f"({res.species_matched} USDA species matched, {res.phenology_stored} phenology, "
            f"{res.substrates_stored} habitat substrates, next_offset={res.next_offset}, exhausted={res.exhausted})."
        )
        return 0

    if args.command == "ingest-blm-aim":
        from plant_ag_enet.ingest.blm_aim import BlmAimIngestor

        res = BlmAimIngestor(db).ingest_plots(
            state=args.state,
            d1=args.d1,
            d2=args.d2,
            page_size=args.page_size,
            max_plots=args.max_plots,
            reset_cursor=args.reset_cursor,
        )
        print(
            f"BLM AIM '{res.cursor_key}': {res.records_fetched} plots -> {res.observations_stored} species obs "
            f"({res.species_matched} USDA species matched, {res.substrates_stored} field_measured substrates, "
            f"next_offset={res.next_offset}, exhausted={res.exhausted})."
        )
        return 0

    if args.command == "ingest-usa-npn":
        from plant_ag_enet.ingest.usa_npn import UsaNpnIngestor

        sp_ids = (
            [int(x.strip()) for x in args.species_ids.split(",") if x.strip()]
            if args.species_ids
            else None
        )
        res = UsaNpnIngestor(db).ingest_range(
            d1=args.d1,
            d2=args.d2,
            state=args.state,
            species_ids=sp_ids,
            max_observations=args.max_records,
        )
        print(
            f"USA-NPN '{res.cursor_key}': {res.records_fetched} raw rows -> {res.observations_stored} obs "
            f"({res.species_matched} USDA species matched, {res.phenology_stored} phenology stages)."
        )
        return 0

    if args.command == "classify-notes":
        db.init_db()
        proc, cls = classify_notes_batch(
            db,
            limit=args.limit,
            reclassify=args.reclassify,
            backend=args.backend,
            model_path=args.model,
        )
        print(f"Notes substrate extraction ({args.backend}): processed {proc} observations with notes, classified {cls}.")
        return 0

    if args.command == "train-text-model":
        from plant_ag_enet.substrate.text_ml import train_text_classifier

        res = train_text_classifier(
            args.labels,
            output_dir=args.output_dir,
            val_fraction=args.val_fraction,
            use_embeddings=not args.no_embeddings,
            seed=args.seed,
        )
        print(
            f"Trained {res.model_name} ({res.n_train} train / {res.n_val} val, {res.elapsed_seconds}s) -> {res.model_path}\n"
            f"  Exact 22-class: {res.exact_accuracy:.1%} (vs regex {res.regex_exact_accuracy:.1%})\n"
            f"  6-Group acc:    {res.group_accuracy:.1%} (vs regex {res.regex_group_accuracy:.1%})\n"
            f"  UNKN P / R:     {res.unkn_precision:.1%} / {res.unkn_recall:.1%} (vis_thr={res.vis_threshold})\n"
            f"  Conf >= 0.60:   {res.high_conf_accuracy:.1%} acc (cov={res.high_conf_coverage:.1%}) | "
            f"mean conf right={res.mean_conf_right:.3f} vs wrong={res.mean_conf_wrong:.3f}"
        )
        if res.top_confusions:
            print("  Top confusions (truth -> pred: count):", res.top_confusions[:8])
        return 0

    if args.command == "classify-photos":
        db.init_db()
        clf = get_photo_classifier(
            args.provider,
            model=args.model,
            adapter_path=args.adapter_path,
        )
        att, ok = classify_photos_batch(
            db,
            clf,
            limit=args.limit,
            first_photo_only=not args.all_photos,
            delay_s=args.delay,
            reclassify=args.reclassify,
        )
        print(f"Photo substrate classification ({clf.model_name}): attempted {att}, stored {ok}.")
        return 0

    if args.command == "train-cnn":
        from plant_ag_enet.substrate.cnn import train_cnn_classifier

        res = train_cnn_classifier(
            args.labels,
            args.output_dir,
            backbone=args.backbone,
            val_fraction=args.val_fraction,
            fixed_valid_jsonl=args.fixed_valid_jsonl,
            vis_threshold=args.vis_threshold,
            seed=args.seed,
        )
        print(
            f"Trained CNN ({res.backbone}) in {res.elapsed_seconds}s -> {res.model_path}\n"
            f"  Split: {res.train_count} train / {res.valid_count} valid\n"
            f"  Accuracy: exact={res.exact_accuracy:.1%}, group={res.group_accuracy:.1%}, "
            f"UNKN prec={res.unkn_precision:.1%} rec={res.unkn_recall:.1%}\n"
            f"  Calibration: right={res.mean_conf_right:.3f} vs wrong={res.mean_conf_wrong:.3f} | "
            f"p>=0.60: acc={res.acc_at_p60:.1%} (n={res.n_at_p60}/{res.valid_count})"
        )
        return 0

    if args.command == "sample-training-photos":
        from plant_ag_enet.substrate.mlx_train import sample_training_photos

        db.init_db()
        res = sample_training_photos(
            db,
            args.output_dir,
            count=args.count,
            seed=args.seed,
            max_per_species=args.max_per_species,
        )
        print(
            f"Sampled {res.downloaded}/{res.requested} photos (failed={res.failed}) -> "
            f"{res.manifest_path}"
        )
        return 0

    if args.command == "prepare-mlx-dataset":
        from plant_ag_enet.substrate.mlx_train import prepare_mlx_dataset

        res = prepare_mlx_dataset(
            args.labels,
            args.output_dir,
            val_fraction=args.val_fraction,
            max_image_side=args.max_image_side if args.max_image_side > 0 else None,
            max_unkn_train_fraction=args.max_unkn_fraction,
            seed=args.seed,
        )
        print(
            f"Prepared MLX dataset in {res.output_dir}: {res.train_count} train, "
            f"{res.valid_count} valid ({res.total_valid} total). Classes: {res.class_counts}"
        )
        return 0

    if args.command == "train-mlx-lora":
        from plant_ag_enet.substrate.mlx_train import train_mlx_lora

        out = train_mlx_lora(
            args.data_dir,
            args.output_path,
            model=args.model,
            epochs=args.epochs,
            iters=args.iters,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            learning_rate=args.learning_rate,
            grad_accum=args.grad_accum,
            steps_per_eval=args.steps_per_eval,
            clear_cache_gb=args.clear_cache_gb,
            max_memory_gb=args.max_memory_gb,
        )
        print(f"Saved MLX LoRA adapter to {out}")
        return 0

    if args.command == "eval-photos":
        from plant_ag_enet.substrate.mlx_train import evaluate_photo_classifier

        clf = get_photo_classifier(
            args.provider,
            model=args.model,
            adapter_path=args.adapter_path,
        )
        ev = evaluate_photo_classifier(
            args.valid_jsonl,
            clf,
            max_samples=args.max_samples,
        )
        print(
            f"Eval ({clf.model_name}, n={ev.n_samples}, {ev.elapsed_seconds}s, {ev.photos_per_second} img/s): "
            f"exact_acc={ev.exact_accuracy:.1%}, group_acc={ev.group_accuracy:.1%}, "
            f"UNKN_prec={ev.unkn_precision:.1%}, UNKN_rec={ev.unkn_recall:.1%}"
        )
        if ev.top_confusions:
            print("Top confusions (true -> pred: count):", ev.top_confusions[:8])
        return 0

    if args.command == "enrich-gnatsgo":
        db.init_db()
        enricher = GnatsgoEnricher(db)
        res = enricher.enrich_batch(
            limit=args.limit,
            include_obscured=args.include_obscured,
            infer_substrate=not args.no_infer_substrate,
        )
        print(
            f"gNATSGO enrichment: processed {res.processed}, enriched {res.enriched}, "
            f"cache_hits {res.cache_hits}, no_coverage {res.no_coverage}, errors {res.errors}."
        )
        return 0

    if args.command == "enrich-dem":
        from plant_ag_enet.enrich.dem_3dep import Dem3depEnricher

        db.init_db()
        enricher = Dem3depEnricher(db, cache_dir=args.cache_dir)
        res = enricher.enrich_all(
            limit=args.limit,
            include_obscured=args.include_obscured,
            workers=args.workers,
            commit_batch_size=args.commit_batch,
            log_file=args.log_file,
        )
        print(
            f"3DEP DEM enrichment ({res.stop_reason}, {res.elapsed_seconds}s): "
            f"processed={res.processed}, 10m={res.enriched_10m}, 30m={res.enriched_30m}, "
            f"no_coverage={res.no_coverage}, errors={res.errors}, subtiles={res.subtiles_fetched}."
        )
        return 0

    if args.command == "enrich-rainfall":
        from plant_ag_enet.enrich.radar_weather import RadarGridmetEnricher

        db.init_db()
        enricher = RadarGridmetEnricher(
            db,
            cache_dir=args.cache_dir,
            aws_workers=args.aws_workers,
            iem_workers=args.iem_workers,
        )
        res = enricher.enrich_batch(
            limit=args.limit,
            lookback_days=args.lookback_days,
            re_enrich=args.re_enrich,
            only_open_meteo=args.upgrade_open_meteo,
        )
        print(
            f"Radar+GridMET rainfall enrichment: processed {res.processed}, "
            f"conus_enriched {res.conus_enriched}, non_conus_enriched {res.non_conus_enriched}, "
            f"radar_days (dl={res.radar_days_downloaded}, cached={res.radar_days_cached}), "
            f"gridmet_dl {res.gridmet_files_downloaded}, errors {res.errors}."
        )
        return 0

    if args.command == "compute-stats":
        db.init_db()
        res = compute_all_stats(
            db,
            include_obscured_gnatsgo=args.include_obscured_gnatsgo,
            min_observations=args.min_observations,
        )
        print(
            f"Computed stats: {res.species_substrate_rows} species substrate rows, "
            f"{res.species_rainfall_phenology_rows} species×phenology rainfall rows."
        )
        return 0

    if args.command == "compute-outliers":
        from plant_ag_enet.stats.outliers import compute_outliers

        db.init_db()
        res = compute_outliers(
            db,
            min_species_obs=args.min_species_obs,
            substrate_score_threshold=args.substrate_threshold,
            soil_z_threshold=args.soil_z,
            weather_z_threshold=args.weather_z,
        )
        print(
            f"Computed outliers in {res.elapsed_seconds}s across {res.species_evaluated} species: "
            f"{res.total_outliers} total (multi={res.multi_axis_outliers}, substrate={res.substrate_outliers}, "
            f"soil={res.soil_outliers}, weather={res.weather_outliers})."
        )
        return 0

    if args.command == "compute-phenology-altitude":
        from plant_ag_enet.stats.phenology_altitude import compute_phenology_altitude_stats

        db.init_db()
        res = compute_phenology_altitude_stats(
            db,
            min_obs=args.min_obs,
            min_elev_span_m=args.min_elev_span,
        )
        print(
            f"Computed {res.species_stage_rows} phenology-altitude profiles across {res.distinct_species} species "
            f"({res.observations_used:,} obs) in {res.elapsed_seconds}s "
            f"(flowering median raw={res.median_raw_days_per_100m}, lat-adj={res.median_adj_days_per_100m} days/+100m)."
        )
        return 0

    if args.command == "run-pipeline":
        db.init_db()
        ing = INatIngestor(db).ingest_batches(
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            state=args.state,
            species_name=args.species,
            user_login=args.user_login,
            phenology_only=args.phenology_only,
            order=args.order,
            d1=args.d1,
            d2=args.d2,
        )
        print(f"[1/5] iNat ingest: {ing.observations_stored} obs, {ing.photos_stored} photos, {ing.phenology_stored} phenology")
        n_proc, n_cls = classify_notes_batch(db, limit=args.enrich_limit * 2)
        print(f"[2/5] Notes substrate: {n_cls}/{n_proc} classified")
        if args.photo_provider != "skip":
            clf = get_photo_classifier(args.photo_provider)
            p_att, p_ok = classify_photos_batch(db, clf, limit=args.enrich_limit)
            print(f"[3/5] Photo substrate ({clf.model_name}): {p_ok}/{p_att} classified")
        else:
            print("[3/5] Photo substrate: skipped")
        from plant_ag_enet.enrich.radar_weather import RadarGridmetEnricher

        g_res = GnatsgoEnricher(db).enrich_batch(limit=args.enrich_limit)
        print(f"[4/5] gNATSGO: {g_res.enriched}/{g_res.processed} enriched ({g_res.cache_hits} cached)")
        r_res = RadarGridmetEnricher(db).enrich_batch(limit=args.enrich_limit)
        print(
            f"[5/5] Radar+GridMET: {r_res.conus_enriched} CONUS + {r_res.non_conus_enriched} AK/HI/PR enriched "
            f"(radar dl={r_res.radar_days_downloaded} cached={r_res.radar_days_cached})"
        )
        s_res = compute_all_stats(db)
        print(
            f"[Done] Stats updated: {s_res.species_substrate_rows} species substrate rows, "
            f"{s_res.species_rainfall_phenology_rows} rainfall×phenology rows."
        )
        return 0

    if args.command == "run-overnight":
        npn_sp_ids = (
            [int(x.strip()) for x in args.npn_species_ids.split(",") if x.strip()]
            if args.npn_species_ids
            else None
        )
        run_overnight_batches(
            db,
            source=args.source,
            hours=args.hours,
            max_cycles=args.max_cycles,
            batch_size=args.batch_size,
            enrich_limit=args.enrich_limit,
            cycle_sleep_s=args.cycle_sleep,
            place_id=args.place_id,
            state=args.state,
            taxon_id=args.taxon_id,
            species_name=args.species,
            user_login=args.user_login,
            seinet_collid=args.seinet_collid,
            npn_species_ids=npn_sp_ids,
            phenology_only=args.phenology_only,
            order=args.order,
            d1=args.d1,
            d2=args.d2,
            cursor_key=args.cursor_key,
            photo_provider=args.photo_provider,
            gnatsgo_interval_s=args.gnatsgo_interval,
            rainfall_every_n_cycles=args.rainfall_every,
            stats_every_n_cycles=args.stats_every,
            log_file=args.log_file,
            pid_file=args.pid_file,
        )
        return 0

    if args.command == "run-coordinated":
        state_list = (
            [s.strip().upper() for s in args.states.split(",") if s.strip()]
            if args.states
            else None
        )
        source_list = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
        run_coordinated_sweep(
            db,
            states=state_list,
            auto_states=not args.no_auto_states,
            start_year=args.start_year,
            end_year=args.end_year,
            sources=source_list,
            hours=args.hours,
            max_obs_per_source_per_year=args.max_obs_per_year,
            batch_size=args.batch_size,
            photo_provider=args.photo_provider,
            phenology_only=args.phenology_only,
            seinet_collid=args.seinet_collid,
            gnatsgo_interval_s=args.gnatsgo_interval,
            prune_rasters=not args.no_prune_rasters,
            log_file=args.log_file,
            pid_file=args.pid_file,
        )
        return 0

    if args.command == "status":
        db.init_db()
        summary = db.get_status_summary()
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Database: {db.path}")
            print(
                f"  US Species catalog:     {summary['species']:,} accepted "
                f"({summary['species_synonyms']:,} synonyms, {summary['species_with_inat_id']:,} linked to iNat)"
            )
            print(
                f"  Observations:           {summary['observations']:,} "
                f"across {summary['species_with_observations']:,} species "
                f"({summary['observation_photos']:,} photos, {summary['observation_phenology']:,} phenology annotations)"
            )
            if summary.get("observations_by_source"):
                print(f"    by data source:       {summary['observations_by_source']}")
            print(
                f"  Substrates classified:  {summary['observation_substrates']:,} "
                f"by source: {summary['substrates_by_source']}"
            )
            print(
                f"  gNATSGO enrichment:     {summary['observation_gnatsgo']:,} obs "
                f"({summary['gnatsgo_mapunits']:,} unique mapunits)"
            )
            print(
                f"  Rainfall enrichment:    {summary['observation_rainfall']:,} obs "
                f"({summary['weather_daily_cache']:,} cached grid-days)"
            )
            print(
                f"  Species stats rows:     {summary['species_substrate_stats']:,} substrate, "
                f"{summary['species_rainfall_phenology_stats']:,} rainfall×phenology"
            )
            if summary["top_substrates"]:
                top_str = ", ".join(
                    f"{r['substrate_code']}({r['substrate_group']})={r['cnt']}"
                    for r in summary["top_substrates"][:6]
                )
                print(f"  Top substrates:         {top_str}")
        return 0

    if args.command == "report":
        db.init_db()
        _print_report(db, args.species, args.top)
        return 0

    if args.command == "export":
        db.init_db()
        n = export_relation(db, args.relation, args.output, fmt=args.fmt)
        print(f"Exported {n:,} rows from '{args.relation}' to {args.output}")
        return 0

    if args.command == "serve":
        from plant_ag_enet.web import serve_explorer

        serve_explorer(db, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
