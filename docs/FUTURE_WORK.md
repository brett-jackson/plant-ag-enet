# Future Work & Research Roadmap — `plant-ag-enet`

This document tracks high-value ecological, statistical, and ML extensions planned for `plant-ag-enet`.

---

## 1. Upper-Level Taxonomic Rollups & Cluster-Penalized Phylogenetic Distance Weighting

Currently, the local explorer aggregates species up to **Genus** and **Family** (from USDA PLANTS) using observation-level pooling. Future versions should support **arbitrary clades** (Order, Class, Clade, Subfamily, Tribe, Section) with statistically rigorous phylogenetic weighting.

### 1.1 Taxon Closure Table (`taxa` + `taxon_ancestors`)
- Persist full iNaturalist taxonomic lineages returned in `taxon.ancestor_ids` into:
  - `taxa (inat_taxon_id PK, name, rank, rank_level, parent_taxon_id, ott_id)`
  - `taxon_ancestors (ancestor_taxon_id, descendant_taxon_id, depth)` (pre-expanded closure table)
- Enables instant O(1)-join SQL aggregation over any clade (e.g., *Polypodiopsida* ferns, *Liliopsida* monocots, *Ericales*, *Poales*, *Astereae*) without recursive CTEs.
- Materialize upper-level summary tables (`taxon_substrate_stats`, `taxon_rainfall_phenology_stats`) alongside species stats during `compute-stats`.

### 1.2 Three Complementary Clade Weighting Schemes
When rolling up substrate preferences, soil chemistry (gNATSGO pH, sand/clay %, OM), and phenology-stratified rainfall across a genus, family, or order, report three complementary estimators:

1. **Observation-weighted** — weights every observation equally; captures landscape encounter frequency (naturally dominated by widespread/common species).
2. **Species-weighted** — averages per-species summaries (for species with $n \ge N_{\min}$); weights every species in the clade equally regardless of iNat sampling intensity.
3. **Cluster-penalized phylogenetic distance weighting** — corrects for uneven evolutionary branching and recent species radiations (so 50 closely related *Carex* or *Astragalus* sister species do not swamp 5 deep, evolutionarily distinct lineages in the same clade):
   - **PGLS / Brownian-motion phylogenetic weights**: given an $n \times n$ phylogenetic covariance matrix $V$ (shared branch length from clade root to MRCA of species $i, j$), compute normalized weights:
     $$w = \frac{V^{-1}\mathbf{1}}{\mathbf{1}^\top V^{-1}\mathbf{1}}$$
   - **Sequence/patristic distance kernel weights** (Altschul–Carroll–Lipman / Gerstein–Sonnhammer–Chothia style): given pairwise sequence or patristic distances $D_{ij}$ and a phylogenetic bandwidth $\tau$:
     $$w_i \propto \left(\sum_{j=1}^{n} \exp\!\left(-\frac{D_{ij}}{\tau}\right)\right)^{-1}$$
     Tightly clustered sister species ($D_{ij} \ll \tau$) split a single effective vote, while evolutionarily isolated species receive full weight.
   - **Clade niche conservatism metric**: compare within-species vs. between-species variance in substrate group, soil pH, and flowering rainfall (or Pagel's $\lambda$ / Blomberg's $K$ where branch lengths exist) to distinguish edaphically conserved clades from ecologically radiating ones.

### 1.3 Practical Phylogenetic & Sequence Data Sources
- **Open Tree of Life (`api.opentreeoflife.org`)**: TNRS name matching (`usda_symbol` → `ott_id`) + synthetic induced subtrees for any US plant clade.
- **Dated Mega-Phylogenies**: Smith & Brown (2018) *ALLMB* seed-plant tree (covers the vast majority of US vascular flora with calibrated branch lengths).
- **Molecular Barcodes (NCBI GenBank / BOLD)**: `rbcL`, `matK`, `trnL-F`, and `ITS` sequences for clades where fine-scale patristic / genetic distances are needed inside large genera.

---

## 2. Photo Substrate Classification Scaling & Vision Backbones

### 2.1 Calibrated Uncertainty & Active Learning Loop
- Replace self-reported JSON confidence floats with **token-level softmax probabilities** and **top-1 vs. top-2 margin** from model logits.
- Target human/teacher review on:
  1. Low-probability predictions ($p(\text{top-1}) < 0.75$) or small top-2 margins,
  2. Cross-modal disagreements where `photo_vision` contradicts `gnatsgo_inferred` or `notes_nlp`,
  3. Underrepresented ecological classes (`CRAG`, `PAVE`, `CALC`, `BURN`, `WOOD`, `BARK`, `MOSS`, `PEAT`).

### 2.2 Dedicated Vision Backbone (CNN / ViT) & Two-Stage Cascade
Once the teacher-labeled dataset reaches ~1,500–5,000+ balanced photos across the 22 substrate classes:
- Train a lightweight **pretrained CNN or ViT classifier** — specifically a frozen or fine-tuned **ConvNeXt-Small / DINOv2-Base / SigLIP** backbone with a 22-class classification head (plus multi-label head for `secondary_code` and a dedicated binary `substrate_visible` head).
- **Expected advantages over a 3B generative VLM**:
  - **50–100× faster inference** (~20–50 photos/sec on Apple Silicon Metal → 30,000 photos in ~10–20 minutes, 1M photos in a few hours).
  - **Natively calibrated 22-way softmax probabilities** (easily temperature-scaled on a held-out calibration split).
  - **Higher closed-set accuracy** once sufficient per-class training data exists.
- **Two-stage cascade architecture**:
  - Stage 1 (ConvNeXt / DINOv2): classifies every observation photo at high speed.
  - Stage 2 (LoRA Qwen2.5-VL or cloud VLM): only inspects uncertain Stage-1 photos (low softmax confidence or high entropy) and generates human-readable visual rationales.

### 2.3 Multi-Photo Observation Fusion
- On iNaturalist, `photo_index = 0` is frequently a tight floral macro (`UNKN`) while `photo_index = 1` or `2` shows the whole plant and ground habitat.
- Add an observation-level fusion pass that classifies `photo_index = 1, 2` whenever `photo_index = 0` returns `UNKN`, dramatically increasing substrate recall per observation.

---

## 3. Additional Ecological & Spatial Data Extensions

- **Topographic covariates (USGS 3DEP DEM)**: elevation, slope, aspect (heat load index), and topographic wetness index (TWI) — especially important for separating `CRAG` cliff/ridge microsites from `WETB`/`MUDD` valley bottoms.
- **Ecoregion & land-cover stratification**: EPA Level III/IV Ecoregions + NLCD / USDA CDL to separate natural vs. anthropogenic (`DIST`/`ROAD`/`URBN`) context.
- **Local gNATSGO / SSURGO raster option**: optional local GeoTIFF/FileGDB point extraction for multi-million-observation runs without hitting NRCS SDA HTTP endpoints.
- **Historical climate anomalies**: compute 30d/90d/365d **rainfall anomaly (% of 30-year PRISM/GridMET normal)** alongside raw mm so arid desert pulses and mesic woodland rains are directly comparable across regions.

---

## 4. Multi-Source US Botanical & Soil-Linked Data Integration

While iNaturalist provides massive in-situ photo volume for the `ConvNeXt+DINOv2` substrate classifier, combining it with **botanist-curated herbarium specimens**, **federal vegetation/soil plots**, and **standardized phenology networks** fills critical taxonomic, habitat-note, wetland/arid-substrate, and phenology gaps.

### 4.1 Tier 1 — Highest-ROI External Sources

| Source | Scale & Geographic Strength | Key Fields & Ecological Value | Programmatic Access & License |
| :--- | :--- | :--- | :--- |
| **SEINet / Shared Symbiota Network** *(SEINet, SERNEC, TORCH, Midwest, Mid-Atlantic, IRHN)* | 548 collections on one shared Symbiota DB (~9.42M US Plantae on GBIF; >123k post-2002 specimens in `ASU`+`ARIZ` alone; ~97k post-2002 in `SEINet GenObs`) | Botanist-authored `habitat` notes (70–86% filled), dedicated Symbiota `substrate` column (89–94% in BLM NM / SW Seed Partnership; **dropped by GBIF**), `reproductiveCondition`, and `"imageType": "field image"` vs. pressed sheets | Open Symbiota REST API v2 (`/api/v2/occurrence?collid=...&eventDateMin=...&eventDateMax=...`, custom `User-Agent` required) + static per-herbarium DwC-A `.zip` RSS feeds (`/content/dwca/rss.xml`) |
| **BLM Terrestrial AIM / Landscape Data Commons (`TerrADat`)** | ~40k+ BLM public plots (>85k total plots in LDC) across the arid/semi-arid West | **Direct field-measured substrate ground truth**: Line-Point Intercept `SoilSurface` codes (`BR` bedrock, `GR` gravel, `R` rock, `S` bare soil, `LC` lichen, `M` moss, biocrust, litter) + **field-excavated soil pit horizons** (98% of plots), exact NAD83 GPS & `DateVisited` | Open REST API (`https://api.landscapedatacommons.org/api/v1/` — `header`, `speciesinventory`, `lpidetail`, `soilhorizons`), `.gdb`, GEE; **US Public Domain** |
| **USA-NPN** *(incl. NEON phenology mirror)* | 35M–50M phenophase rows across 1,544 US plant species & 52,751 stations | **Gold-standard phenology**: 205 standardized phenophases with **both presence and true absence (`0`/`1`)** + intensity, exact station WGS84 coords & `YYYY-MM-DD`, plus `Wild`/`Watering` flags to exclude irrigated backyard plants | Open REST API (`https://services.usanpn.org/npn_portal/`, no API key needed); **CC0 1.0** |
| **EPA NWCA** *(National Wetland Condition Assessment)* | ~5,000 US wetland sites (2011, 2016, 2021) | Complete vascular species cover + **co-located hydric soil profiles, organic/peat layers, texture, pH, bulk density** — fills the `PEAT`/`WETL`/`MUDD` gap | Bulk flat CSVs (`epa.gov/national-aquatic-resource-surveys`); **US Public Domain** |
| **NEON** (`DP1.10058.001` + `DP1.10055.001` + soils) | 47 US terrestrial sites (~1,200+ plots, multi-year since ~2014) | Sub-meter GPS, 1m² `otherVariables` ground-surface substrate cover (rock, bare soil, litter, standing water, moss, lichen, downed wood), co-located lab soils, and tagged-individual phenology | Open REST API (`https://data.neonscience.org/api/v0/`); **CC0** |
| **GBIF `DWCA` (`PRESERVED_SPECIMEN`)** | 4.84M US Plantae specimens (1980–2026 w/ valid coords + exact `YYYY-MM-DD`; 834k non-vascular) | National herbarium backbone (NYBG, NMNH, CAS, Harvard, CCH2 `PPO_*` phenology via `ExtendedMeasurementOrFact`, CPNWH, CNH, ~90–95% of SEINet) with `habitat` (~71%), `occurrenceRemarks` (~61%), `reproductiveCondition` (~26%) | Async GBIF `DWCA` Download API (free account; pass `verbatimExtensions` for `ExtendedMeasurementOrFact`). 59% `CC0`/`CC-BY`. |

### 4.2 Tier 2 — Additional Field Photos & Specialized Portals

- **Pl@ntNet Community (via GBIF `datasetKey=7a3679ef-5582-4aaa-81f0-8c2545cafc81`)**: 125,427 US field-photo observations (median 12 m GPS accuracy, exact dates, `CC BY 4.0`) with organ/phenology tags (`flower`, `fruit`, `leaf`, `bark`, `habit`) inside `media[].title`. Mostly close-up organs, so run behind our ConvNeXt+DINOv2 `UNKN` visibility gate.
- **VegBank (v2.0 API `https://api.vegbank.org`)**: ~142k US vegetation plots (strong in Eastern/Southeastern forests via CVS + NPS) with `% rock`, `% bare soil`, `% litter`, `surficial_deposits`, and `soils` horizon tables (filter out rare-species fuzzed plots).
- **Consortium of Bryophyte Herbaria (CNABH)** (`bryophyteportal.org/portal/content/dwca/rss.xml`): 100 static DwC-A feeds; ~49% of records carry Symbiota's `substrate` column dropped by GBIF.
- **Calflora (CA only)**: Not mirrored on GBIF; unique California field observations with exact coords (`georef=a`), `habitat`, `orig_notes`, structured `phenology`, and linked field photos (research `X-API-Key` via `info@calflora.org`, or CSV/GeoJSON export excluding iNat & CCH).
- **Niche CC0/CC-BY GBIF Human-Observation Photo Sets**: Prairie Fen Biodiversity Project (14.5k CC0 wetland records), USFWS Alaska/Kenai NWR (17.3k CC0), Vanderbilt Bioimages (3.5k CC-BY), Marc Kummel CA (5k CC-BY).

### 4.3 Verified Traps & Sources to Skip

- **Legacy iDigBio API v2 (`search.idigbio.org/v2/`)**: Officially **retired**; >98% of former US providers migrated directly to GBIF (`idigbio.gbif.us` is a GBIF Hosted Portal).
- **GBIF AWS/Azure Open Parquet (`SIMPLE_PARQUET`)**: Only 50 columns — **omits `habitat`, `reproductiveCondition`, `occurrenceRemarks`, `associatedTaxa`, and image URLs**. Always use GBIF `DWCA` (or `SQL_TSV_ZIP` if images/extensions aren't needed).
- **USFS FIA (`P2VEG_SUBP_SPP`) & USDA NRCS NRI**: Public FIA coordinates are randomly fuzzed **0.5–1.0 mi** and swapped across counties (breaks 10–30 m gNATSGO soil polygon joins); NRI point coordinates are legally confidential under `7 U.S.C. § 2276`.
- **CalPhotos / Observation.org / Wikimedia / Flickr / County-Atlas Portals**: CalPhotos lacks an API/bulk export and prohibits scraping; Observation.org has only ~1.2k US plant photos; Wikimedia/Flickr are heavily garden/cultivated-biased; LBJ Wildflower Center, Flora of Virginia, Go Botany, and WildflowerSearch are species profiles or county checklists without point-level observation dates.

### 4.4 Cross-Source Join Hygiene & Deduplication

1. **Multi-source primary keys**: Preserve `observations.inat_id` as an internal signed 64-bit integer key (`> 0` for iNaturalist, deterministic negative hash for non-iNat sources) paired with `data_source` + `source_record_id` (`UNIQUE(data_source, source_record_id)`), keeping all downstream gNATSGO, MRMS/Stage IV/GridMET rainfall, substrate, phenology, and species stats pipelines 100% unified.
2. **Coordinate accuracy gating for gNATSGO**: Only join herbarium records to 10–30 m gNATSGO soil map units when coordinates are not obscured/generalized and uncertainty is low (`coordinate_uncertainty_m <= 250 m` or explicit GPS georeferencing; exclude county/locality centroids). Coarser records (`<= 4,000 m`) remain valid for 4 km GridMET / Stage IV rainfall.
3. **Biological duplicate-sheet deduplication**: For herbarium specimens (`PRESERVED_SPECIMEN`), deduplicate or down-weight duplicate sheets pressed from the same individual across institutions using `(normalized recordedBy, recordNumber, eventDate, species_symbol)`.
4. **Substrate provenance hierarchy**: Weight `field_measured` (BLM AIM LPI / soil pits, NEON 1m² cover, EPA NWCA hydric pits) and `manual` highest (`1.5`), followed by `photo_vision` (`1.2`), `notes_nlp` / botanist habitat text (`1.0`), and `gnatsgo_inferred` (`0.8`).

---

## 5. Fungal Analog Database (`fungi-ag-enet`)

Build a parallel US macrofungi / mycology analog sharing the same spatial-environmental enrichment infrastructure (gNATSGO soils, MRMS/Stage IV antecedent rainfall, GridMET temperature/VPD/soil-moisture proxies, and photo/text substrate ML) tailored to fungal ecology:

- **Taxonomic Backbone**: Replace USDA PLANTS with a unified US fungal taxonomy backbone from **MyCoPortal / Index Fungorum / GBIF Fungi + iNaturalist Kingdom Fungi (`taxon_id=47170`)**, linking accepted names, synonyms, and ITS/LSU sequence-validated clades (e.g., MyCoPortal + FunDiS / North American Mycoflora Project voucher records).
- **Fungal-Specific Substrate Taxonomy**: Expand the hierarchical substrate enum to capture primary fungal niches — decaying/living wood (`WOOD_CONIFER`, `WOOD_HARDWOOD`, `WOOD_BURIED`, `BARK_LIVE`), organic/duff/litter (`HUMU`, `DUFF`, `MOSS`, `DUNG`, `BURN` / pyrophilous post-fire), mineral soils (`LOAM`, `SAND`, `CLAY`, `CALC`), and parasitic/fungicolous substrates (`FUNG` / `INSE`).
- **Host Tree & Plant-Community Co-Occurrence Join**: Directly join fungal observations against **this `plant-ag-enet` database** (and USFS/LANDFIRE/iNat tree layers) to infer obligate mycorrhizal and saprobic host associations (e.g., *Quercus*, *Pinus*, *Pseudotsuga*, *Tsuga*, *Populus*) — turning the plant + fungi databases into a joint ecological graph.
- **Short-Window Fruiting Weather Triggers**: Fungal fruiting is even more tightly coupled to antecedent weather than vascular plant phenology. Extend the rainfall/temperature pipeline with **3-day, 7-day, 14-day, and 30-day cumulative rainfall, recent dry-to-wet shock transitions, night-minimum / frost-trigger temperatures, and GridMET VPD/relative humidity** preceding each fruiting body observation.
- **Multi-Source Fungal Data**: Combine iNaturalist Fungi (research-grade + ITS-sequenced observations), **MyCoPortal** (Symbiota v2 — exact same API architecture as SEINet, with rich collector `substrate` and `associatedTaxa` fields!), **Mushroom Observer** (open API with detailed substrate/habitat notes), and **GBIF Fungi DwC-A**.

---

## 6. Ecologically Grounded Outlier Detection Axes

Short-window weather z-scores (30d/365d rainfall and 30d temperature) were removed from `observation_outliers` because transient storms, unmodeled microtopography/hydrology, and year-round observation of woody/perennial species dominate variance without indicating site unsuitability. More informative replacement axes to build next:

1. **Elevation / Altitude Outliers (USGS 3DEP & State LiDAR DEMs)**
   - Enrich exact-coordinate observations with elevation (plus local **Topographic Wetness Index / TWI**, slope, and aspect) from **USGS 3DEP** (10 m nationwide COG / 1 m LiDAR where available) and high-resolution state DEMs (e.g., **MNTOPO / Minnesota 1 m LiDAR**).
   - Score altitude anomalies per species — ideally **latitude-adjusted (bioclimatic elevation)** using a regional lapse rate (~100–130 m elevation drop per +1° latitude) so alpine/montane species found at lower elevation in the north aren't false-flagged while genuine elevation mis-IDs or mis-geocodes stand out sharply.

2. **Spatial / Geographic Cluster Anomalies (`lat`, `lon`)**
   - Because many plant species have genuinely disjunct or multi-region ranges (e.g., coastal + montane, or eastern + relict midwestern populations), simple centroid-distance z-scores fail badly.
   - Use density- or point-process-based spatial outlier detection per species — e.g., **Local Outlier Factor (LOF)** on great-circle / projected coordinates (spatially deduplicated to ~1–5 km cells so urban observer density doesn't distort local reachability) or **Neyman-Scott cluster point-process models** (fitting parent population clusters + offspring dispersal kernel) to flag isolated range disjuncts, mis-geocoded herbarium records, and cultivated escapes cleanly.

3. **Temporal Phenology Outliers (Latitude-Conditioned Circular DOY)**
   - Leverage the `3.45M+` `observation_phenology` annotations (`FLOWERING`, `FRUITING`, `FLOWER_BUDDING`, `NO_FLOWERS_OR_FRUITS`) to detect biologically anomalous reproductive timing — e.g., temperate-latitude oaks bearing acorns or native orchids flowering in February.
   - Model each `(species, phenology_stage)` with **circular day-of-year statistics (von Mises / circular MAD)** conditioned on **latitude (and elevation / GDD)** via a simple linear/GAM phenology-by-latitude trend (`expected_doy(lat, elev)`), flagging large circular residuals (`|Δ DOY|`) as phenological anomalies (catching misdated photos, misidentifications, warm-microclimate escapes, or genuine phenological shifts).

4. **Topography- & Phenology-Conditioned Moisture Anomalies**
   - If moisture outliers are revisited later, pair **TWI + gNATSGO drainage/water-table depth** with either **phenology-conditioned antecedent rainfall** (e.g., desert annuals flowering with near-zero preceding 60–90d moisture) or **30-year PRISM climate normals** rather than single-year weather snapshots.

