# plant-ag-enet

A SQLite-backed US plant ecology database and incremental data pipeline integrating:

1. **Every plant species in the United States** — seeded from the official [USDA PLANTS Database](https://plants.usda.gov/) master checklist (`plantlst.txt`), including accepted taxa, botanical authorities, families, synonyms, and cross-links to iNaturalist `taxon_id`.
2. **Gradual, resumable iNaturalist plant observation ingestion** — cursor-tracked batch harvesting (`id_above` / `id_below`) storing coordinates, geoprivacy/obscured flags, species identifiers, observation & photo URLs, observer notes, and iNaturalist plant phenology annotations (reproductive + foliar).
3. **Hierarchical substrate classification (`SubstrateGroup` -> `SubstrateCode`)** — classifies growing substrates into a 2-level enum (including `CRAG`, `DIST`, `ROAD`, `TALU`, `SAND`, `DUFF`, `PEAT`, `WETB`, etc.) from three complementary sources:
   - **Photo vision** (pluggable Gemini, Anthropic Claude, or OpenAI vision APIs, plus offline heuristic fallback)
   - **Observer notes NLP** (ecological/botanical regex extractor over descriptions & tags)
   - **gNATSGO soil inference** (deterministic edaphic rules over NRCS soil properties)
4. **Live NRCS gNATSGO / SSURGO soil enrichment** — queries the USDA NRCS Soil Data Access (SDA) REST API with local point + mapunit caching (no 50+ GB raster download required) for drainage class, hydrologic group, texture, sand/silt/clay %, organic matter, pH, rock fragment volume, bedrock depth, parent material, geomorphology, and available water storage.
5. **Preceding rainfall & phenology statistics** — high-throughput, rate-limit-free multi-source weather pipeline:
   - **MRMS AWS 24h Pass2** (`2020-10-14` → present, 1 km radar-gauge QPE via public AWS S3 across **CONUS, Alaska, Hawaii, and Puerto Rico/Caribbean**)
   - **MRMS IEM 24h GaugeCorr** (`2015-05-01` → `2020-10-13`, 1 km CONUS via IEM MTArchive)
   - **NCEP Stage IV 24h** (`2002-01-01` → `2015-04-30`, 4 km CONUS radar-gauge QPE via IEM)
   - **GridMET** (`1979` → present, 4 km CONUS NetCDF) for daily temperature (`tmmx`/`tmmn`), reference evapotranspiration (`pet`), and automatic gap-fill for radar beam-blockage pixels or pre-2002 dates
   - Computes antecedent rainfall windows (`7d`, `14d`, `30d`, `60d`, `90d`, `180d`, `365d`), 30-day water balance (`precip - ET0`), dry-spell duration, mean 30-day temperature, and phenology-stratified species summaries (`FLOWERING`, `FRUITING`, `BUDDING`, `NO_FLOWERS_FRUITS`, leaf stages, and `ALL`).

---

## Hierarchical Substrate Taxonomy

| Group | Code | Label | Typical Examples |
| :--- | :--- | :--- | :--- |
| **`ROCK`** | `CRAG` | Craggy Rock / Crevice | Growing between craggy rocks, cliff ledges, rock crevices, outcrops |
| | `TALU` | Talus / Scree / Boulders | Scree slopes, boulder fields, angular cobble aprons |
| | `GRAV` | Gravel / Rocky Alluvium | Coarse gravel washes, cobble bars, stony pavement |
| | `PAVE` | Bedrock Slab / Slickrock | Exposed slickrock, granite domes, limestone glades |
| **`SOIL`** | `SAND` | Sandy Soil / Dunes | Dunes, beach sand, desert sand flats |
| | `LOAM` | Loamy / Mesic Soil | Natural prairie, meadow, or woodland mineral topsoil |
| | `CLAY` | Clay / Alkali / Badlands | Heavy/cracking clay, claypan, alkali flats, badlands |
| | `SILT` | Silty / Alluvial Soil | Floodplain silt, river terraces, loess bluffs |
| | `CALC` | Calcareous / Chalk / Gypsum | Limestone-derived, caliche, marl, gypsum soil |
| **`DIST`** | `DIST` | Disturbed Bare Soil | Graded earth, construction, tilled fields, eroded cutbanks, waste ground |
| | `ROAD` | Roadside / Trail / Ballast | Road shoulders, crushed gravel verges, ditches, trail edges, rail ballast |
| | `URBN` | Urban Hardscape / Crack | Sidewalk cracks, pavement seams, walls, curbs, lawns |
| | `BURN` | Burned / Post-Fire Soil | Post-fire ash beds, charred soil, scorched duff |
| **`ORGN`** | `DUFF` | Forest Duff / Leaf Litter | Woodland leaf litter, conifer needle duff, humus |
| | `WOOD` | Dead Wood / Rotting Log | Fallen logs, nurse logs, rotting stumps |
| | `BARK` | Living Bark / Epiphytic | Tree trunks and living canopy branches |
| | `MOSS` | Moss Mat / Bryophyte Cushion | Thick moss carpets and bryophyte cushions |
| | `PEAT` | Peat / Bog / Fen | Sphagnum bog mats, fens, organic histosols |
| **`WETL`** | `MUDD` | Mud / Muck / Drawdown Flat | Tidal mudflats, pond muck, vernal pool beds |
| | `WETB` | Streambank / Seep / Riparian | Creek margins, wet seeps, springs, riparian bars |
| | `AQTQ` | Aquatic | Submerged, floating, or emergent in standing/flowing water |
| **`UNKN`** | `UNKN` | Unknown / Not Visible | Tight floral macro or obscured ground |

View the full taxonomy anytime with `plant-ag-enet list-substrates`.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[radar,dev]"
```

*(The `radar` backend decodes MRMS and Stage IV GRIB files in-process via `libeccodes` — install with `brew install eccodes` on macOS or `apt install libeccodes0` on Linux.)*

### 1. Initialize the database & load all US plant species (~35k+ accepted US taxa + synonyms)

```bash
plant-ag-enet init-db
plant-ag-enet sync-species --save-raw data/plantlst.txt
```

### 2. Ingest iNaturalist US plant observations gradually in resumable batches

```bash
# Fetch 5 batches of 200 research-grade US plant observations (cursor is saved automatically)
plant-ag-enet ingest-inat --batch-size 200 --max-batches 5

# Or scope to a state, species, or phenology-annotated observations
plant-ag-enet ingest-inat --state CO --phenology-only --batch-size 100 --max-batches 2
plant-ag-enet ingest-inat --species "Eriogonum umbellatum" --batch-size 100 --max-batches 1
```

Re-running the same `ingest-inat` command automatically resumes from the stored `last_inat_id` cursor without re-fetching earlier observations or hitting iNaturalist's 10,000-result pagination cap.

### 3. Classify substrates & enrich with gNATSGO + preceding rainfall

```bash
# Extract substrates from observer descriptions & tags
plant-ag-enet classify-notes --limit 1000

# Classify visible substrates in photos
# Option A (fastest & best calibrated): Local two-head ConvNeXt (+ DINOv2) CNN (~60-85 img/s on Apple Silicon)
plant-ag-enet train-cnn --labels data/training_v2/teacher_labels_combined.jsonl --output-dir data/cnn_substrate
plant-ag-enet classify-photos --provider cnn --model data/cnn_substrate/model.joblib --limit 5000
# Option B: Local Apple Silicon MLX Qwen2.5-VL-3B (with optional LoRA adapter)
plant-ag-enet classify-photos --provider mlx --adapter-path data/lora_substrate --limit 200
# Option C: Cloud vision API (auto-detects GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY)
export GEMINI_API_KEY="..."
plant-ag-enet classify-photos --provider auto --limit 100

# Enrich exact-coordinate observations with live NRCS gNATSGO/SSURGO soil attributes
plant-ag-enet enrich-gnatsgo --limit 200

# Enrich observations with 365-day preceding rainfall & temperature
# (MRMS CONUS/AK/HI/CARIB 2015+ / Stage IV 2002-2015 + GridMET temp/ET0)
plant-ag-enet enrich-rainfall --limit 5000

# Compute materialized species-level substrate, gNATSGO, and rainfall×phenology statistics
plant-ag-enet compute-stats
```

Or run a complete incremental batch in one command:

```bash
plant-ag-enet run-pipeline --state CO --phenology-only --batch-size 50 --enrich-limit 50
```

Or run resilient continuous batches overnight (with `caffeinate -is` on macOS to prevent idle sleep while running):

```bash
caffeinate -is plant-ag-enet run-overnight --hours 9 --batch-size 50 --enrich-limit 50 --photo-provider cnn --rainfall-every 10
# Monitor live progress:
tail -f data/overnight.log
# Stop cleanly at any time (finishes current step & refreshes stats):
kill -TERM "$(cat data/overnight.pid)"
```

### 4. Inspect, explore locally & export results

```bash
# Start the local web explorer (Species, Families & Genera, Observations & Photos)
plant-ag-enet serve --port 8787

plant-ag-enet status
plant-ag-enet report --top 15
plant-ag-enet report --species "Quercus"

plant-ag-enet export species_substrate_stats data/species_substrate_stats.csv
plant-ag-enet export species_rainfall_phenology_stats data/species_rainfall_phenology_stats.csv
plant-ag-enet export v_observation_overview data/observations_overview.jsonl
```

For Parquet exports, install the optional `export` extra: `pip install -e ".[export]"`.

---

## Testing

```bash
pytest
```

## License

MIT
