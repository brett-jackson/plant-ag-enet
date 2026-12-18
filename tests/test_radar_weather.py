"""Unit tests for MRMS / Stage IV / GridMET routing, GRIB point sampling, and CONUS bounds."""

from datetime import date

import numpy as np

from plant_ag_enet.enrich.grib_reader import EcCodesReader, GribGrid
from plant_ag_enet.enrich.radar_weather import (
    _pick_closest_12z,
    detect_mrms_region,
    is_conus,
    select_radar_source_for_date,
)


def test_select_radar_source_date_boundaries():
    assert select_radar_source_for_date(date(2001, 12, 31)) is None
    assert select_radar_source_for_date(date(2002, 1, 1)) == "stage4_24h"
    assert select_radar_source_for_date(date(2015, 4, 30)) == "stage4_24h"
    assert select_radar_source_for_date(date(2015, 5, 1)) == "mrms_iem_24h"
    assert select_radar_source_for_date(date(2020, 10, 13)) == "mrms_iem_24h"
    assert select_radar_source_for_date(date(2020, 10, 14)) == "mrms_aws_24h"
    assert select_radar_source_for_date(date(2026, 12, 1)) == "mrms_aws_24h"


def test_is_conus():
    assert is_conus(40.5, -105.1) is True   # Colorado
    assert is_conus(25.8, -80.2) is True    # South Florida
    assert is_conus(61.2, -149.9) is False  # Anchorage, AK
    assert is_conus(21.3, -157.8) is False  # Honolulu, HI
    assert is_conus(18.4, -66.1) is False   # San Juan, PR

    assert detect_mrms_region(40.5, -105.1) == "CONUS"
    assert detect_mrms_region(61.2, -149.9) == "ALASKA"
    assert detect_mrms_region(21.3, -157.8) == "HAWAII"
    assert detect_mrms_region(18.4, -66.1) == "CARIB"


def test_pick_closest_12z():
    keys = [
        "prefix/MRMS_20251115-000000.grib2.gz",
        "prefix/MRMS_20251115-110000.grib2.gz",
        "prefix/MRMS_20251115-120000.grib2.gz",
        "prefix/MRMS_20251115-130000.grib2.gz",
    ]
    assert _pick_closest_12z(keys) == "prefix/MRMS_20251115-120000.grib2.gz"

    keys_no_12 = [
        "prefix/MRMS_20251115-060000.grib2.gz",
        "prefix/MRMS_20251115-110000.grib2.gz",
    ]
    assert _pick_closest_12z(keys_no_12) == "prefix/MRMS_20251115-110000.grib2.gz"


def test_regular_ll_grib_sampling_and_sentinels():
    # Small 3x4 regular_ll grid using 0..360 lon convention (like MRMS)
    vals = np.array(
        [
            [1.0, 2.0, -3.0, 9999.0],   # lat=42.0
            [5.5, 12.2, 0.0, 4.0],      # lat=41.0
            [7.0, 8.0, 9.0, 10.0],      # lat=40.0
        ],
        dtype=np.float64,
    )
    grid = GribGrid(
        values=vals,
        missing_value=9999.0,
        grid_type="regular_ll",
        ni=4,
        nj=3,
        lat_first=42.0,
        lon_first=254.0,  # -106.0 deg
        di_deg=1.0,
        dj_deg=1.0,
        j_scans_positively=0,
        i_scans_negatively=0,
    )
    reader = EcCodesReader.__new__(EcCodesReader)
    reader._polar_cache = {}

    lats = np.array([41.0, 42.0, 42.0, 50.0])
    lons = np.array([-105.0, -104.0, -103.0, -105.0])
    out = reader.sample_points(grid, lats, lons)

    assert out[0] == 12.2        # row=1, col=1 (-105 -> 255)
    assert np.isnan(out[1])      # -3.0 MRMS sentinel rejected
    assert np.isnan(out[2])      # 9999.0 missingValue rejected
    assert np.isnan(out[3])      # out of bounds
