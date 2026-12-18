"""Hierarchical substrate taxonomy and plant phenology enums.

Substrates are organized into a 2-level hierarchy:
    SubstrateGroup (coarse ecological parent) -> SubstrateCode (fine visible/edaphic class)

This allows both fine-grained classification (e.g. CRAG, TALU, ROAD, DUFF) and
hierarchical aggregation (e.g. ROCK, SOIL, DIST, ORGN, WETL, UNKN).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SubstrateGroup(StrEnum):
    """Top-level ecological substrate groups for hierarchical aggregation."""

    ROCK = "ROCK"  # Lithic / rocky substrates (outcrops, crags, talus, gravel)
    SOIL = "SOIL"  # Natural mineral soils (sand, loam, clay, silt, calcareous)
    DIST = "DIST"  # Disturbed & anthropogenic substrates (disturbed earth, roadside, urban, burn)
    ORGN = "ORGN"  # Organic & biotic substrates (duff, dead wood, bark, moss, peat)
    WETL = "WETL"  # Wetland, riparian & aquatic substrates (mud, streambank, aquatic)
    UNKN = "UNKN"  # Substrate not visible or indeterminate


class SubstrateCode(StrEnum):
    """Fine-grained substrate enum codes.

    Every code maps cleanly to a parent SubstrateGroup via SUBSTRATE_SPECS.
    """

    # --- ROCK (Lithic / Rocky) ---
    CRAG = "CRAG"  # Craggy rock, cliff ledges, rock crevices, fissures, outcrops
    TALU = "TALU"  # Talus, scree, loose boulders & cobble slopes
    GRAV = "GRAV"  # Gravel, rocky alluvium, coarse pebbles, cobble bars
    PAVE = "PAVE"  # Bedrock slab, slickrock, limestone pavement, glade rock

    # --- SOIL (Natural Mineral Soils) ---
    SAND = "SAND"  # Sandy soil, dunes, coastal or desert sand
    LOAM = "LOAM"  # Loamy / mesic topsoil, meadow or woodland mineral soil
    CLAY = "CLAY"  # Clay, heavy compacted/cracking clay, badlands, alkali flats
    SILT = "SILT"  # Silty / fine alluvial, floodplain, or loess soil
    CALC = "CALC"  # Calcareous, chalky, limestone-derived, or gypsum soil

    # --- DIST (Disturbed / Anthropogenic) ---
    DIST = "DIST"  # Disturbed bare soil (graded, eroded, tilled, construction, waste ground)
    ROAD = "ROAD"  # Roadside, gravel shoulder, ditch, trail edge, railroad ballast
    URBN = "URBN"  # Urban hardscape (sidewalk cracks, pavement, walls, masonry, lawns)
    BURN = "BURN"  # Burned / post-fire soil, ash, charcoal, scorched duff

    # --- ORGN (Organic & Biotic) ---
    DUFF = "DUFF"  # Forest floor, leaf litter, conifer needle duff, humus
    WOOD = "WOOD"  # Dead wood, rotting log, stump, fallen timber (lignicolous)
    BARK = "BARK"  # Living bark, tree trunk, canopy branches (epiphytic)
    MOSS = "MOSS"  # Moss mat, bryophyte cushion, lichen/moss hummock
    PEAT = "PEAT"  # Peat, sphagnum bog, fen histosol, deep organic muck

    # --- WETL (Wetland & Aquatic) ---
    MUDD = "MUDD"  # Mud, tidal flat, muddy shoreline, vernal pool drawdown
    WETB = "WETB"  # Streambank, riparian margin, wet seep, spring edge
    AQTQ = "AQTQ"  # Aquatic (submerged, floating, or emergent in standing/flowing water)

    # --- UNKN (Not Visible / Indeterminate) ---
    UNKN = "UNKN"  # Substrate not visible (e.g. tight floral macro) or indeterminate

    @property
    def group(self) -> SubstrateGroup:
        return SUBSTRATE_SPECS[self].group

    @property
    def spec(self) -> SubstrateSpec:
        return SUBSTRATE_SPECS[self]


@dataclass(frozen=True, slots=True)
class SubstrateSpec:
    """Metadata and hierarchy definition for a SubstrateCode."""

    code: SubstrateCode
    group: SubstrateGroup
    label: str
    description: str
    visual_cues: str


SUBSTRATE_SPECS: dict[SubstrateCode, SubstrateSpec] = {
    # ROCK
    SubstrateCode.CRAG: SubstrateSpec(
        code=SubstrateCode.CRAG,
        group=SubstrateGroup.ROCK,
        label="Craggy Rock / Crevice",
        description="Growing between craggy rocks, rock crevices, fissures, cliff faces, or rocky outcrops.",
        visual_cues="Jagged bedrock, fractured rock faces, narrow clefts/crevices holding pockets of soil, cliff ledges.",
    ),
    SubstrateCode.TALU: SubstrateSpec(
        code=SubstrateCode.TALU,
        group=SubstrateGroup.ROCK,
        label="Talus / Scree / Boulders",
        description="Loose angular rock fragments, scree slopes, boulder fields, or cobble aprons.",
        visual_cues="Unconsolidated piles of angular stones, scree, cobbles, or boulders on a slope.",
    ),
    SubstrateCode.GRAV: SubstrateSpec(
        code=SubstrateCode.GRAV,
        group=SubstrateGroup.ROCK,
        label="Gravel / Rocky Alluvium",
        description="Coarse gravel, pebbles, rocky washes, or stony desert pavement.",
        visual_cues="Small rounded or sub-angular stones and coarse grit dominating the ground surface.",
    ),
    SubstrateCode.PAVE: SubstrateSpec(
        code=SubstrateCode.PAVE,
        group=SubstrateGroup.ROCK,
        label="Bedrock Slab / Slickrock",
        description="Exposed flat or gently sloping bedrock, slickrock, granite domes, or limestone glades.",
        visual_cues="Continuous exposed stone slab or flat rocky shelf with thin soil pockets.",
    ),
    # SOIL
    SubstrateCode.SAND: SubstrateSpec(
        code=SubstrateCode.SAND,
        group=SubstrateGroup.SOIL,
        label="Sandy Soil / Dunes",
        description="Loose coarse-to-fine sand, dunes, coastal beach sand, or sandy desert flats.",
        visual_cues="Granular pale/tan/reddish loose sand grains, wind ripples, dune surfaces.",
    ),
    SubstrateCode.LOAM: SubstrateSpec(
        code=SubstrateCode.LOAM,
        group=SubstrateGroup.SOIL,
        label="Loamy / Mesic Soil",
        description="Natural friable dark/brown mineral topsoil in meadows, prairies, or open woodlands.",
        visual_cues="Dark brown crumbly soil intermixed with natural grass/forb roots, minimal human disturbance.",
    ),
    SubstrateCode.CLAY: SubstrateSpec(
        code=SubstrateCode.CLAY,
        group=SubstrateGroup.SOIL,
        label="Clay / Alkali / Badlands",
        description="Heavy compacted or mud-cracked clay soil, claypan, alkali flats, or barren badlands.",
        visual_cues="Smooth, dense, baked, or polygonally cracked pale/gray/reddish clay surface.",
    ),
    SubstrateCode.SILT: SubstrateSpec(
        code=SubstrateCode.SILT,
        group=SubstrateGroup.SOIL,
        label="Silty / Alluvial Soil",
        description="Fine-textured silty soil on floodplains, river terraces, or loess bluffs.",
        visual_cues="Powdery, smooth fine-grained alluvial earth without coarse sand or gravel.",
    ),
    SubstrateCode.CALC: SubstrateSpec(
        code=SubstrateCode.CALC,
        group=SubstrateGroup.SOIL,
        label="Calcareous / Chalk / Gypsum",
        description="Pale chalky, caliche, limestone-derived, marl, or gypsum mineral soil.",
        visual_cues="White or pale gray chalky/gypsiferous crust or powdery carbonate-rich earth.",
    ),
    # DIST
    SubstrateCode.DIST: SubstrateSpec(
        code=SubstrateCode.DIST,
        group=SubstrateGroup.DIST,
        label="Disturbed Bare Soil",
        description="Recently disturbed or exposed earth: graded lots, tilled fields, eroded cutbanks, construction, waste ground.",
        visual_cues="Churning, scraped, excavated, plowed, or compacted bare dirt with ruderal weeds or debris.",
    ),
    SubstrateCode.ROAD: SubstrateSpec(
        code=SubstrateCode.ROAD,
        group=SubstrateGroup.DIST,
        label="Roadside / Trail / Ballast",
        description="Roadside shoulders, crushed gravel verges, drainage ditches, compacted trail edges, or rail ballast.",
        visual_cues="Crushed road gravel, asphalt edge, tire tracks, trail tread, or roadside ditch.",
    ),
    SubstrateCode.URBN: SubstrateSpec(
        code=SubstrateCode.URBN,
        group=SubstrateGroup.DIST,
        label="Urban Hardscape / Crack",
        description="Sidewalk cracks, pavement seams, brick/stone walls, concrete curbs, mulched beds, or mowed turf.",
        visual_cues="Concrete, asphalt, bricks, pavers, mortar joints, fences, or manicured urban ground.",
    ),
    SubstrateCode.BURN: SubstrateSpec(
        code=SubstrateCode.BURN,
        group=SubstrateGroup.DIST,
        label="Burned / Post-Fire Soil",
        description="Fire-charred soil, ash beds, blackened woody debris, or scorched duff.",
        visual_cues="Blackened charcoal, white/gray ash, charred stems or burnt conifer needles.",
    ),
    # ORGN
    SubstrateCode.DUFF: SubstrateSpec(
        code=SubstrateCode.DUFF,
        group=SubstrateGroup.ORGN,
        label="Forest Duff / Leaf Litter",
        description="Organic woodland floor covered in fallen leaves, pine needles, twigs, and humus.",
        visual_cues="Continuous layer of dry or damp dead leaves, conifer needles, and decaying woodland litter.",
    ),
    SubstrateCode.WOOD: SubstrateSpec(
        code=SubstrateCode.WOOD,
        group=SubstrateGroup.ORGN,
        label="Dead Wood / Rotting Log",
        description="Fallen logs, rotting stumps, nurse logs, decaying snags, or coarse woody debris.",
        visual_cues="Plant rooted directly on decaying timber, weathered log, or rotting tree stump.",
    ),
    SubstrateCode.BARK: SubstrateSpec(
        code=SubstrateCode.BARK,
        group=SubstrateGroup.ORGN,
        label="Living Bark / Epiphytic",
        description="Living tree trunks, branches, or canopy limbs (epiphytic growth).",
        visual_cues="Plant attached directly to living tree bark or branch.",
    ),
    SubstrateCode.MOSS: SubstrateSpec(
        code=SubstrateCode.MOSS,
        group=SubstrateGroup.ORGN,
        label="Moss Mat / Bryophyte Cushion",
        description="Thick moss carpets, bryophyte cushions, or lichen-moss mats over rock or soil.",
        visual_cues="Dense green/golden carpet of moss enveloping the plant base.",
    ),
    SubstrateCode.PEAT: SubstrateSpec(
        code=SubstrateCode.PEAT,
        group=SubstrateGroup.ORGN,
        label="Peat / Bog / Fen",
        description="Saturated organic peat, sphagnum hummocks, bog mat, or deep organic histosol.",
        visual_cues="Spongy sphagnum moss or dark fibrous saturated peat in a bog or fen.",
    ),
    # WETL
    SubstrateCode.MUDD: SubstrateSpec(
        code=SubstrateCode.MUDD,
        group=SubstrateGroup.WETL,
        label="Mud / Muck / Drawdown Flat",
        description="Wet saturated mud, tidal mudflat, pond margin muck, or vernal pool bed.",
        visual_cues="Glistening wet dark mud, silty muck, or saturated pond/marsh shoreline.",
    ),
    SubstrateCode.WETB: SubstrateSpec(
        code=SubstrateCode.WETB,
        group=SubstrateGroup.WETL,
        label="Streambank / Seep / Riparian",
        description="Wet streambank, creek margin, rocky seep, spring edge, or riparian gravel/sand bar.",
        visual_cues="Flowing water, wet rocks/sand/bank immediately adjacent to a stream, creek, or seep.",
    ),
    SubstrateCode.AQTQ: SubstrateSpec(
        code=SubstrateCode.AQTQ,
        group=SubstrateGroup.WETL,
        label="Aquatic (Submerged / Emergent)",
        description="Growing directly in standing or flowing water (submerged, floating, or emergent).",
        visual_cues="Plant stems/leaves rising directly out of open water or floating on the water surface.",
    ),
    # UNKN
    SubstrateCode.UNKN: SubstrateSpec(
        code=SubstrateCode.UNKN,
        group=SubstrateGroup.UNKN,
        label="Unknown / Not Visible",
        description="Ground/substrate is not visible in the photo (e.g. tight close-up) or cannot be determined.",
        visual_cues="Only foliage, flowers, or sky/blurred background visible; no substrate in frame.",
    ),
}


def parse_substrate_code(raw: str | None) -> SubstrateCode:
    """Safely parse a string into a SubstrateCode, defaulting to UNKN."""
    if not raw:
        return SubstrateCode.UNKN
    cleaned = raw.strip().upper()
    try:
        return SubstrateCode(cleaned)
    except ValueError:
        return SubstrateCode.UNKN


def format_taxonomy_for_prompt() -> str:
    """Format the full hierarchical substrate taxonomy for vision LLM prompts."""
    lines: list[str] = []
    by_group: dict[SubstrateGroup, list[SubstrateSpec]] = {g: [] for g in SubstrateGroup}
    for spec in SUBSTRATE_SPECS.values():
        by_group[spec.group].append(spec)

    for group, specs in by_group.items():
        lines.append(f"## Group {group.value}")
        for spec in specs:
            lines.append(
                f"- {spec.code.value} ({spec.label}): {spec.description} "
                f"Visual cues: {spec.visual_cues}"
            )
    return "\n".join(lines)


class PhenologyStage(StrEnum):
    """Normalized plant phenology stages mapped from iNaturalist controlled terms."""

    # Reproductive (iNat controlled_attribute_id = 12: Flowers and Fruits)
    BUDDING = "BUDDING"                    # value_id = 15 (Flower Buds)
    FLOWERING = "FLOWERING"                # value_id = 13 (Flowers)
    FRUITING = "FRUITING"                  # value_id = 14 (Fruits or Seeds)
    NO_FLOWERS_FRUITS = "NO_FLOWERS_FRUITS"  # value_id = 21 (No Flowers or Fruits)

    # Foliar (iNat controlled_attribute_id = 36: Leaves)
    BREAKING_LEAF_BUDS = "BREAKING_LEAF_BUDS"  # value_id = 37
    GREEN_LEAVES = "GREEN_LEAVES"              # value_id = 38
    COLORED_LEAVES = "COLORED_LEAVES"          # value_id = 39
    NO_LIVE_LEAVES = "NO_LIVE_LEAVES"          # value_id = 40

    # Fallback when no phenology annotation is present
    UNANNOTATED = "UNANNOTATED"


# Official iNaturalist (controlled_attribute_id, controlled_value_id) -> (PhenologyStage, category)
INAT_PHENOLOGY_MAP: dict[tuple[int, int], tuple[PhenologyStage, str]] = {
    (12, 13): (PhenologyStage.FLOWERING, "reproductive"),
    (12, 14): (PhenologyStage.FRUITING, "reproductive"),
    (12, 15): (PhenologyStage.BUDDING, "reproductive"),
    (12, 21): (PhenologyStage.NO_FLOWERS_FRUITS, "reproductive"),
    (36, 37): (PhenologyStage.BREAKING_LEAF_BUDS, "foliar"),
    (36, 38): (PhenologyStage.GREEN_LEAVES, "foliar"),
    (36, 39): (PhenologyStage.COLORED_LEAVES, "foliar"),
    (36, 40): (PhenologyStage.NO_LIVE_LEAVES, "foliar"),
}

INAT_ALIVE_DEAD_MAP: dict[int, str] = {
    18: "alive",
    19: "dead",
    20: "cannot_be_determined",
}
