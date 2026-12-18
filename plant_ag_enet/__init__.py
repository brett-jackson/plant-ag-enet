"""plant-ag-enet: US plant species database with iNaturalist observations,
hierarchical substrate classification, gNATSGO soils, and rainfall-phenology stats.
"""

__version__ = "0.1.0"

from plant_ag_enet.taxonomy import (
    SUBSTRATE_SPECS,
    PhenologyStage,
    SubstrateCode,
    SubstrateGroup,
    SubstrateSpec,
)

__all__ = [
    "SUBSTRATE_SPECS",
    "PhenologyStage",
    "SubstrateCode",
    "SubstrateGroup",
    "SubstrateSpec",
    "__version__",
]
