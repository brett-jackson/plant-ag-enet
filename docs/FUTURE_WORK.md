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
