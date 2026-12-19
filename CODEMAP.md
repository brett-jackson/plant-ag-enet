# CODEMAP — `plant-ag-enet`

```text
plant-ag-enet/
├── pyproject.toml                       # Package metadata, CLI entry point (`plant-ag-enet`), pytest/ruff config
├── README.md                            # Overview, substrate taxonomy table, CLI usage
├── CODEMAP.md                           # Architecture & module map (this file)
├── LICENSE                              # MIT License
├── data/                                # Local SQLite DB & exports (gitignored except .gitkeep)
├── plant_ag_enet/
│   ├── __init__.py                      # Package version & public taxonomy exports
│   ├── __main__.py                      # `python -m plant_ag_enet` entry point
│   ├── config.py                        # Default DB path, external API URLs, rate limits, US state place IDs
│   ├── taxonomy.py                      # Hierarchical SubstrateGroup -> SubstrateCode enum & iNat PhenologyStage map
│   ├── cli.py                           # Argparse CLI (init-db, sync-species, ingest-inat, classify-*, enrich-*, compute-stats, run-pipeline, run-overnight, serve, status, report, export, MLX LoRA commands)
│   ├── export.py                        # Allowlisted CSV / JSONL / Parquet exporter
│   ├── web.py                           # Local read-only web explorer & JSON API (Species, Families/Genera, Observations)
│   ├── db/
│   │   ├── __init__.py
│   │   └── schema.py                    # SQLite WAL schema, views (`v_observation_overview`), cursors, Database helper
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── usda_plants.py               # USDA PLANTS `plantlst.txt` parser, authority stripper, synonym loader, iNat taxon resolver
│   │   └── inat.py                      # Resumable batch iNaturalist v1 harvester (cursoring, photos, phenology, species matching)
│   ├── substrate/
│   │   ├── __init__.py
│   │   ├── cnn.py                       # Fast two-head ConvNeXt (+ optional DINOv2) classifier + batched MPS inference
│   │   ├── notes.py                     # Botanical/edaphic regex extractor over observer descriptions & tags
│   │   ├── vision.py                    # Pluggable Vision classifiers (CNN, Gemini, Anthropic, OpenAI, Apple Silicon MLX, HeuristicStub)
│   │   ├── mlx_train.py                 # Stratified photo sampling, MLX-VLM SFT dataset prep, QLoRA trainer & evaluator
│   │   └── gnatsgo_infer.py             # Deterministic gNATSGO/SSURGO soil -> SubstrateCode inference rules
│   ├── enrich/
│   │   ├── __init__.py
│   │   ├── gnatsgo.py                   # NRCS Soil Data Access (SDA) REST client + point/mapunit cache
│   │   ├── grib_reader.py               # In-process libeccodes GRIB1/GRIB2 decoder + vectorized MRMS/Stage IV point sampler
│   │   ├── radar_weather.py             # MRMS 24h (AWS/IEM) + Stage IV 24h (IEM) + GridMET NetCDF temp/ET0/pr enricher
│   │   └── rainfall.py                  # Open-Meteo Historical Weather API client (AK/HI fallback & standalone backend)
│   ├── runner.py                        # Resilient overnight batch orchestrator
│   └── stats/
│       ├── __init__.py
│       └── compute.py                   # Materializes `species_substrate_stats` and `species_rainfall_phenology_stats`
└── tests/
    ├── test_taxonomy_and_substrates.py  # Enum hierarchy, notes NLP, vision JSON parser, gNATSGO inference rules
    ├── test_ingest_and_stats.py         # USDA parser, SQLite schema, iNat ingest, rainfall metrics, species stats, export
    └── test_radar_weather.py            # MRMS/Stage IV/GridMET date routing, CONUS bounds, and GRIB sampling tests
```

## Core Data Flow

1. **Species backbone**: `sync_usda_plants()` loads `species` and `species_synonyms` from USDA PLANTS.
2. **Observation batches**: `INatIngestor.ingest_batches()` walks iNaturalist observations via `ingest_cursors`, matching taxa to `species.usda_symbol` and populating `observations`, `observation_photos`, and `observation_phenology`.
3. **Substrate evidence (multi-source)**:
   - `classify_notes_batch()` -> `observation_substrates (source='notes_nlp')`
   - `classify_photos_batch()` -> `observation_substrates (source='photo_vision')`
   - `GnatsgoEnricher.enrich_batch()` -> `gnatsgo_mapunits`, `observation_gnatsgo`, and `observation_substrates (source='gnatsgo_inferred')`
4. **Antecedent rainfall**: `RainfallEnricher.enrich_batch()` caches 0.1° daily weather in `weather_daily_cache` and populates `observation_rainfall` with 7d–365d preceding precipitation, water balance, dry-spell duration, and temperature.
5. **Species statistics**: `compute_all_stats()` aggregates weighted substrate distributions, hierarchical group shares, Shannon specialist scores, exact-coordinate gNATSGO soil summaries (`species_substrate_stats`), and phenology-stratified preceding rainfall profiles (`species_rainfall_phenology_stats`).
