"""Configuration constants and defaults for plant-ag-enet."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DB_PATH = Path(os.environ.get("PLANT_AG_ENET_DB", "data/plant_ag_enet.db"))

USER_AGENT = "plant-ag-enet/0.1.0 (https://github.com/brett-jackson/plant-ag-enet)"

# External API endpoints
USDA_PLANTS_LIST_URL = (
    "https://plants.sc.egov.usda.gov/DocumentLibrary/Txt/plantlst.txt"
)
INAT_API_BASE = "https://api.inaturalist.org/v1"
INAT_PLANTAE_TAXON_ID = 47126
INAT_US_PLACE_ID = 1

NRCS_SDA_URL = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Rate-limiting defaults (seconds between requests)
INAT_MIN_INTERVAL_S = 1.05  # iNat recommends <= 60 req/min
SDA_MIN_INTERVAL_S = 0.5
OPEN_METEO_MIN_INTERVAL_S = 1.5  # Stay under Open-Meteo 600 weighted calls/min burst cap

# Spatial cache grid resolutions
# ~11 km grid (~0.1 deg) matches ERA5-Land / Open-Meteo archive resolution (~9-11 km)
WEATHER_GRID_DECIMALS = 1
# ~11 m grid (4 decimals) for gNATSGO point cache deduplication
GNATSGO_COORD_DECIMALS = 4

# iNaturalist US state place_ids (useful for state-scoped batching)
US_STATE_INAT_PLACE_IDS: dict[str, int] = {
    "AL": 19, "AK": 6, "AZ": 40, "AR": 36, "CA": 14,
    "CO": 34, "CT": 49, "DE": 4, "FL": 21, "GA": 23,
    "HI": 11, "ID": 22, "IL": 35, "IN": 20, "IA": 24,
    "KS": 25, "KY": 26, "LA": 27, "ME": 17, "MD": 39,
    "MA": 2, "MI": 29, "MN": 38, "MS": 37, "MO": 28,
    "MT": 16, "NE": 3, "NV": 50, "NH": 41, "NJ": 51,
    "NM": 9, "NY": 48, "NC": 30, "ND": 13, "OH": 31,
    "OK": 12, "OR": 10, "PA": 42, "RI": 8, "SC": 43,
    "SD": 44, "TN": 45, "TX": 18, "UT": 52, "VT": 47,
    "VA": 7, "WA": 46, "WV": 33, "WI": 32, "WY": 15,
    "DC": 5,
}
