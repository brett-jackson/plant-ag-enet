"""Sync external botanical trait reference tables: USDA PLANTS Characteristics & USACE NWPL.

1. **USDA PLANTS Characteristics** (`plantsservices.sc.egov.usda.gov`):
   Curated soil pH min/max, annual precipitation min/max (mm), min temperature (°C),
   soil texture adaptation (coarse/medium/fine), drought/salinity/CaCO3/anaerobic/shade
   tolerances, bloom period, and full ~80-field characteristic JSON for ~2,186 US species.
2. **USACE 2022 National Wetland Plant List (NWPL)** (`nwpl.sec.usace.army.mil`):
   Official regional wetland indicator status (`OBL`, `FACW`, `FAC`, `FACU`, `UPL`)
   across all 10 USACE regions (`AGCP`, `AW`, `CB`, `EMP`, `GP`, `HI`, `MW`, `NCNE`,
   `WMVC`, `AK`) for ~8,114 US wetland-associated species.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database, utc_now_iso
from plant_ag_enet.ingest.common import SpeciesMatcher

logger = logging.getLogger(__name__)

USDA_CHAR_LIST_URL = "https://plantsservices.sc.egov.usda.gov/api/characteristicSearchResults"
USDA_CHAR_DETAIL_URL = "https://plantsservices.sc.egov.usda.gov/api/PlantCharacteristics/{plant_id}"
NWPL_2022_NATIONAL_URL = "https://nwpl.sec.usace.army.mil/static/reports/2022_NWPL_National.xlsx"

NWPL_REGIONS: tuple[str, ...] = ("AGCP", "AW", "CB", "EMP", "GP", "HI", "MW", "NCNE", "WMVC", "AK")
NWPL_STATUS_SCORE: dict[str, float] = {
    "OBL": 1.0,
    "FACW": 2.0,
    "FAC": 3.0,
    "FACU": 4.0,
    "UPL": 5.0,
}
_VALID_NWPL = frozenset(NWPL_STATUS_SCORE.keys())
_CELL_COL_RE = re.compile(r"^([A-Z]+)")


@dataclass(slots=True)
class UsdaCharacteristicsSyncResult:
    listed_species: int
    matched_in_db: int
    fetched: int
    stored: int
    skipped_existing: int
    errors: int


@dataclass(slots=True)
class NwplSyncResult:
    rows_parsed: int
    matched_in_db: int
    stored: int
    unmatched: int


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(str(val).strip())
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return round(f) if f is not None else None


def _to_yes_no_int(val: Any) -> int | None:
    s = str(val or "").strip().lower()
    if s == "yes":
        return 1
    if s == "no":
        return 0
    return None


def parse_usda_characteristics_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract normalized numeric & categorical soil/weather traits from USDA PlantCharacteristics JSON."""
    kv: dict[str, str] = {}
    for row in items:
        k = str(row.get("PlantCharacteristicName") or "").strip()
        v = str(row.get("PlantCharacteristicValue") or "").strip()
        if k and v:
            kv[k] = v

    p_min_in = _to_float(kv.get("Precipitation, Minimum"))
    p_max_in = _to_float(kv.get("Precipitation, Maximum"))
    t_min_f = _to_float(kv.get("Temperature, Minimum (°F)"))
    root_in = _to_float(kv.get("Root Depth, Minimum (inches)"))

    return {
        "ph_min": _to_float(kv.get("pH, Minimum")),
        "ph_max": _to_float(kv.get("pH, Maximum")),
        "precip_min_mm": round(p_min_in * 25.4, 1) if p_min_in is not None else None,
        "precip_max_mm": round(p_max_in * 25.4, 1) if p_max_in is not None else None,
        "temp_min_c": round((t_min_f - 32.0) * 5.0 / 9.0, 1) if t_min_f is not None else None,
        "frost_free_days_min": _to_int(kv.get("Frost Free Days, Minimum")),
        "root_depth_min_cm": round(root_in * 2.54, 1) if root_in is not None else None,
        "adapted_coarse_soil": _to_yes_no_int(kv.get("Adapted to Coarse Textured Soils")),
        "adapted_medium_soil": _to_yes_no_int(kv.get("Adapted to Medium Textured Soils")),
        "adapted_fine_soil": _to_yes_no_int(kv.get("Adapted to Fine Textured Soils")),
        "drought_tolerance": kv.get("Drought Tolerance"),
        "moisture_use": kv.get("Moisture Use"),
        "salinity_tolerance": kv.get("Salinity Tolerance"),
        "caco3_tolerance": kv.get("CaCO3 Tolerance"),
        "anaerobic_tolerance": kv.get("Anaerobic Tolerance"),
        "fertility_requirement": kv.get("Fertility Requirement"),
        "shade_tolerance": kv.get("Shade Tolerance"),
        "fire_tolerance": kv.get("Fire Tolerance"),
        "active_growth_period": kv.get("Active Growth Period"),
        "bloom_period": kv.get("Bloom Period"),
        "raw_characteristics_json": json.dumps(kv, ensure_ascii=False, sort_keys=True),
    }


def sync_usda_characteristics(
    db: Database,
    *,
    max_workers: int = 10,
    limit: int | None = None,
    only_missing: bool = True,
    timeout: int = 20,
) -> UsdaCharacteristicsSyncResult:
    """Download official USDA PLANTS Characteristics for all available US species."""
    db.init_db()
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    resp = requests.get(USDA_CHAR_LIST_URL, headers=headers, timeout=timeout)
    resp.raise_for_status()
    listing = resp.json()
    if not isinstance(listing, list):
        raise TypeError("Unexpected response from USDA characteristicSearchResults")

    with db.session() as conn:
        known_symbols = {
            r[0] for r in conn.execute("SELECT usda_symbol FROM species").fetchall()
        }
        syn_map = {
            r[0].upper(): r[1]
            for r in conn.execute(
                "SELECT synonym_symbol, accepted_usda_symbol FROM species_synonyms WHERE synonym_symbol IS NOT NULL"
            ).fetchall()
        }
        existing = {
            r[0] for r in conn.execute("SELECT species_symbol FROM species_usda_characteristics").fetchall()
        }

    targets: list[tuple[str, int]] = []
    skipped_existing = 0
    matched = 0
    seen_sym: set[str] = set()
    for entry in listing:
        if entry.get("isSynonym"):
            continue
        sym_raw = str(entry.get("symbol") or "").strip().upper()
        pid = entry.get("id")
        if not sym_raw or pid is None:
            continue
        sym = sym_raw if sym_raw in known_symbols else syn_map.get(sym_raw)
        if not sym or sym in seen_sym:
            continue
        seen_sym.add(sym)
        matched += 1
        if only_missing and sym in existing:
            skipped_existing += 1
            continue
        targets.append((sym, int(pid)))

    if limit is not None and limit > 0:
        targets = targets[:limit]

    def _fetch_one(pair: tuple[str, int]) -> tuple[str, int, dict[str, Any] | None]:
        sym, pid = pair
        url = USDA_CHAR_DETAIL_URL.format(plant_id=pid)
        for attempt in range(3):
            try:
                r = requests.get(url, headers=headers, timeout=timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep((2 ** attempt) * 1.0)
                    continue
                r.raise_for_status()
                raw_items = r.json()
                if isinstance(raw_items, list) and raw_items:
                    return (sym, pid, parse_usda_characteristics_items(raw_items))
                return (sym, pid, None)
            except requests.RequestException:
                if attempt == 2:
                    return (sym, pid, None)
                time.sleep((2 ** attempt) * 1.0)
        return (sym, pid, None)

    results: list[tuple[str, int, dict[str, Any] | None]] = []
    if targets:
        with ThreadPoolExecutor(max_workers=max(1, min(16, max_workers))) as pool:
            results = list(pool.map(_fetch_one, targets))

    now = utc_now_iso()
    rows_to_upsert: list[dict[str, Any]] = []
    errors = 0
    for sym, pid, parsed in results:
        if parsed is None:
            errors += 1
            continue
        rows_to_upsert.append(
            {
                "species_symbol": sym,
                "usda_plant_id": pid,
                **parsed,
                "synced_at": now,
            }
        )

    if rows_to_upsert:
        with db.session() as conn:
            conn.executemany(
                """
                INSERT INTO species_usda_characteristics (
                    species_symbol, usda_plant_id, ph_min, ph_max,
                    precip_min_mm, precip_max_mm, temp_min_c, frost_free_days_min,
                    root_depth_min_cm, adapted_coarse_soil, adapted_medium_soil, adapted_fine_soil,
                    drought_tolerance, moisture_use, salinity_tolerance, caco3_tolerance,
                    anaerobic_tolerance, fertility_requirement, shade_tolerance, fire_tolerance,
                    active_growth_period, bloom_period, raw_characteristics_json, synced_at
                ) VALUES (
                    :species_symbol, :usda_plant_id, :ph_min, :ph_max,
                    :precip_min_mm, :precip_max_mm, :temp_min_c, :frost_free_days_min,
                    :root_depth_min_cm, :adapted_coarse_soil, :adapted_medium_soil, :adapted_fine_soil,
                    :drought_tolerance, :moisture_use, :salinity_tolerance, :caco3_tolerance,
                    :anaerobic_tolerance, :fertility_requirement, :shade_tolerance, :fire_tolerance,
                    :active_growth_period, :bloom_period, :raw_characteristics_json, :synced_at
                )
                ON CONFLICT(species_symbol) DO UPDATE SET
                    usda_plant_id = excluded.usda_plant_id,
                    ph_min = excluded.ph_min,
                    ph_max = excluded.ph_max,
                    precip_min_mm = excluded.precip_min_mm,
                    precip_max_mm = excluded.precip_max_mm,
                    temp_min_c = excluded.temp_min_c,
                    frost_free_days_min = excluded.frost_free_days_min,
                    root_depth_min_cm = excluded.root_depth_min_cm,
                    adapted_coarse_soil = excluded.adapted_coarse_soil,
                    adapted_medium_soil = excluded.adapted_medium_soil,
                    adapted_fine_soil = excluded.adapted_fine_soil,
                    drought_tolerance = excluded.drought_tolerance,
                    moisture_use = excluded.moisture_use,
                    salinity_tolerance = excluded.salinity_tolerance,
                    caco3_tolerance = excluded.caco3_tolerance,
                    anaerobic_tolerance = excluded.anaerobic_tolerance,
                    fertility_requirement = excluded.fertility_requirement,
                    shade_tolerance = excluded.shade_tolerance,
                    fire_tolerance = excluded.fire_tolerance,
                    active_growth_period = excluded.active_growth_period,
                    bloom_period = excluded.bloom_period,
                    raw_characteristics_json = excluded.raw_characteristics_json,
                    synced_at = excluded.synced_at
                """,
                rows_to_upsert,
            )

    return UsdaCharacteristicsSyncResult(
        listed_species=len(listing),
        matched_in_db=matched,
        fetched=len(targets),
        stored=len(rows_to_upsert),
        skipped_existing=skipped_existing,
        errors=errors,
    )


def _col_letters_to_idx(col: str) -> int:
    idx = 0
    for ch in col:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def parse_nwpl_xlsx_bytes(xlsx_bytes: bytes) -> list[dict[str, Any]]:
    """Parse the USACE 2022 NWPL National `.xlsx` workbook using stdlib zipfile + ElementTree."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in ss_root.findall("m:si", ns)]
        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))

    rows_el = sheet_root.findall(".//m:sheetData/m:row", ns)
    if not rows_el:
        return []

    def _extract_row(row_el: ET.Element) -> dict[int, str]:
        cells: dict[int, str] = {}
        for c in row_el.findall("m:c", ns):
            ref = c.attrib.get("r", "")
            m = _CELL_COL_RE.match(ref)
            if not m:
                continue
            col_idx = _col_letters_to_idx(m.group(1))
            t = c.attrib.get("t")
            v = c.find("m:v", ns)
            if v is None or v.text is None:
                continue
            val = shared[int(v.text)] if t == "s" else v.text
            cells[col_idx] = val.replace("\xa0", " ").strip()
        return cells

    header_map = _extract_row(rows_el[0])
    col_by_name = {v.strip(): k for k, v in header_map.items()}
    sci_col = col_by_name.get("Scientific Name")
    if sci_col is None:
        raise ValueError(f"Expected 'Scientific Name' column in NWPL xlsx; got {list(col_by_name)}")
    region_cols = {reg: col_by_name[reg] for reg in NWPL_REGIONS if reg in col_by_name}

    parsed: list[dict[str, Any]] = []
    for r_el in rows_el[1:]:
        cells = _extract_row(r_el)
        sci = cells.get(sci_col, "").strip()
        if not sci:
            continue
        regions: dict[str, str] = {}
        for reg, cidx in region_cols.items():
            st = cells.get(cidx, "").strip().upper()
            if st in _VALID_NWPL:
                regions[reg] = st
        if not regions:
            continue
        counts = Counter(regions.values())
        modal_status = counts.most_common(1)[0][0]
        scores = [NWPL_STATUS_SCORE[v] for v in regions.values()]
        wetland_index = round(sum(scores) / len(scores), 2)
        parsed.append(
            {
                "scientific_name": sci,
                "modal_status": modal_status,
                "wetland_index": wetland_index,
                "regions": regions,
            }
        )
    return parsed


def sync_nwpl(
    db: Database,
    *,
    local_file: Path | None = None,
    url: str = NWPL_2022_NATIONAL_URL,
    timeout: int = 30,
) -> NwplSyncResult:
    """Download and join the official USACE 2022 National Wetland Plant List onto `species`."""
    db.init_db()
    if local_file is not None:
        raw = Path(local_file).read_bytes()
    else:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        raw = resp.content

    records = parse_nwpl_xlsx_bytes(raw)
    now = utc_now_iso()

    with db.session() as conn:
        matcher = SpeciesMatcher(conn)
        rows_by_sym: dict[str, dict[str, Any]] = {}
        unmatched = 0
        for rec in records:
            sym = matcher.resolve(scientific_name=rec["scientific_name"])
            if not sym:
                unmatched += 1
                continue
            rows_by_sym[sym] = {
                "species_symbol": sym,
                "scientific_name": rec["scientific_name"],
                "nwpl_version": "2022",
                "modal_status": rec["modal_status"],
                "wetland_index": rec["wetland_index"],
                "regions_json": json.dumps(rec["regions"], sort_keys=True),
                "synced_at": now,
            }

        if rows_by_sym:
            conn.executemany(
                """
                INSERT INTO species_nwpl (
                    species_symbol, scientific_name, nwpl_version,
                    modal_status, wetland_index, regions_json, synced_at
                ) VALUES (
                    :species_symbol, :scientific_name, :nwpl_version,
                    :modal_status, :wetland_index, :regions_json, :synced_at
                )
                ON CONFLICT(species_symbol) DO UPDATE SET
                    scientific_name = excluded.scientific_name,
                    nwpl_version = excluded.nwpl_version,
                    modal_status = excluded.modal_status,
                    wetland_index = excluded.wetland_index,
                    regions_json = excluded.regions_json,
                    synced_at = excluded.synced_at
                """,
                list(rows_by_sym.values()),
            )

    return NwplSyncResult(
        rows_parsed=len(records),
        matched_in_db=len(rows_by_sym),
        stored=len(rows_by_sym),
        unmatched=unmatched,
    )
