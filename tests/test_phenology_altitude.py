"""Tests for intraspecies phenology timing vs. altitude (Hopkins' Law) analytics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from plant_ag_enet.db.schema import Database
from plant_ag_enet.stats.phenology_altitude import (
    _circular_unwrap_doy,
    _fit_species_stage,
    compute_phenology_altitude_stats,
)
from plant_ag_enet.web import ExplorerQueries


def test_circular_unwrap_doy_handles_winter_wrap() -> None:
    doys = np.array([350.0, 360.0, 5.0, 15.0, 20.0])
    unwrapped, cmean = _circular_unwrap_doy(doys)
    # Differences should be monotonically ordered across year boundary (~35 days total span, not 345!)
    assert (np.max(unwrapped) - np.min(unwrapped)) < 40.0
    assert 0.0 <= cmean < 366.0


def test_fit_species_stage_recovers_elevation_and_latitude_slopes() -> None:
    rng = np.random.default_rng(7)
    n = 120
    elevs = rng.uniform(100.0, 2100.0, size=n).astype(np.float32)
    lats = rng.uniform(32.0, 44.0, size=n).astype(np.float32)
    # True model: DOY = 40 + 3.0 * (elev/100) + 2.5 * lat + small noise
    doys = (40.0 + 3.0 * (elevs / 100.0) + 2.5 * lats + rng.normal(0.0, 2.0, size=n)).astype(np.float32)
    fit = _fit_species_stage(elevs, doys, lats)
    assert fit is not None
    assert abs(fit["adj_slope_days_per_100m"] - 3.0) < 0.25
    assert abs(fit["adj_slope_days_per_deg_lat"] - 2.5) < 0.25
    assert fit["adj_p_value_elev"] < 1e-4
    assert fit["r2_multivariate"] > 0.95
    assert len(fit["elev_bins"]) >= 4


def test_compute_and_query_phenology_altitude(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.init_db()
    rng = np.random.default_rng(123)
    with db.session() as conn:
        conn.execute(
            "INSERT INTO species (usda_symbol, scientific_name, common_name, family, genus, updated_at) "
            "VALUES ('AQUFO', 'Aquilegia formosa', 'Western Columbine', 'Ranunculaceae', 'Aquilegia', '2026-01-01')"
        )
        for i in range(60):
            oid = 10000 + i
            elev = 200.0 + i * 35.0
            lat = 36.0 + (i % 6) * 1.5
            doy = round(100.0 + 2.5 * (elev / 100.0) + 2.0 * (lat - 36.0) + float(rng.normal(0, 1.5)))
            conn.execute(
                """
                INSERT INTO observations (
                    inat_id, url, species_symbol, scientific_name, observed_on, observed_doy,
                    latitude, longitude, obscured, state_code, ingested_at
                ) VALUES (?, ?, 'AQUFO', 'Aquilegia formosa', '2025-06-01', ?, ?, -120.0, 0, 'CA', '2026-01-01')
                """,
                (oid, f"https://www.inaturalist.org/observations/{oid}", doy, lat),
            )
            conn.execute(
                "INSERT INTO observation_topography (inat_id, elev_m, slope_deg, aspect_deg, enriched_at) "
                "VALUES (?, ?, 5.0, 180.0, '2026-01-01')",
                (oid, elev),
            )
            conn.execute(
                "INSERT INTO observation_phenology (inat_id, phenology_stage, phenology_category) "
                "VALUES (?, 'FLOWERING', 'plant_phenology')",
                (oid,),
            )

    res = compute_phenology_altitude_stats(db, min_obs=20, min_elev_span_m=150.0)
    assert res.species_stage_rows == 1
    assert res.distinct_species == 1
    assert res.median_adj_days_per_100m is not None
    assert abs(res.median_adj_days_per_100m - 2.5) < 0.3

    from plant_ag_enet.stats.compute import compute_all_stats

    compute_all_stats(db)
    q = ExplorerQueries(db)
    summary = q.get_phenology_altitude(stage="FLOWERING", min_obs=20, min_span=150.0)
    assert summary["available"] is True
    assert summary["total"] == 1
    assert abs(summary["items"][0]["adj_slope_days_per_100m"] - 2.5) < 0.3

    detail = q.get_species_detail("AQUFO")
    assert detail is not None
    assert len(detail["phenology_altitude"]) == 1
    assert len(detail["phenology_altitude_points"]["FLOWERING"]) == 60
