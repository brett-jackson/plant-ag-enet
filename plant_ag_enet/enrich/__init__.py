"""Spatial and temporal enrichment modules (NRCS gNATSGO, MRMS/Stage IV/GridMET, Open-Meteo)."""

from plant_ag_enet.enrich.gnatsgo import GnatsgoEnricher, GnatsgoEnrichResult
from plant_ag_enet.enrich.rainfall import (
    RainfallEnricher,
    RainfallEnrichResult,
    compute_preceding_rainfall_metrics,
)

__all__ = [
    "GnatsgoEnrichResult",
    "GnatsgoEnricher",
    "RainfallEnrichResult",
    "RainfallEnricher",
    "compute_preceding_rainfall_metrics",
]
