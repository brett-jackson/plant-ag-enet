"""Shared helpers for multi-source US botanical ingestion (SEINet, BLM AIM, USA-NPN, etc.)."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date

from plant_ag_enet.taxonomy import PhenologyStage

US_STATE_NAME_TO_CODE: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
    "puerto rico": "PR", "virgin islands": "VI", "guam": "GU",
}
VALID_US_STATE_CODES: frozenset[str] = frozenset(US_STATE_NAME_TO_CODE.values())
US_STATE_CODE_TO_NAME: dict[str, str] = {
    code: ("District of Columbia" if code == "DC" else name.title())
    for name, code in US_STATE_NAME_TO_CODE.items()
}

_ISO_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_PHENO_RULES: tuple[tuple[re.Pattern[str], PhenologyStage, str], ...] = (
    (
        re.compile(r"\b(no\s+flowers|sterile|vegetative\s+only|non-?reproductive)\b", re.IGNORECASE),
        PhenologyStage.NO_FLOWERS_FRUITS,
        "reproductive",
    ),
    (
        re.compile(
            r"\b(open\s+flowers?|flowering|in\s+bloom|anthesis|fl\.?|fls\.?|pollen\s+release)\b"
            r"|\bflowers?\b(?!\s+or\s+flower\s+buds?\b)(?!\s+buds?\b)",
            re.IGNORECASE,
        ),
        PhenologyStage.FLOWERING,
        "reproductive",
    ),
    (
        re.compile(r"\b(flower\s+buds?|floral\s+buds?|budding|unopened\s+flowers?|young\s+cones?)\b|(?<!leaf\s)(?<!needle\s)\bbuds?\b", re.IGNORECASE),
        PhenologyStage.BUDDING,
        "reproductive",
    ),
    (
        re.compile(r"\b(fruiting|fruits?|ripe\s+fruits?|seed\s+drop|seeds?|fruiting\s+bodies|fr\.?|frs\.?|cones?)\b", re.IGNORECASE),
        PhenologyStage.FRUITING,
        "reproductive",
    ),
    (
        re.compile(r"\b(breaking\s+leaf\s+buds?|breaking\s+needle\s+buds?|emerging\s+leaves?|unfolding\s+leaves?)\b", re.IGNORECASE),
        PhenologyStage.BREAKING_LEAF_BUDS,
        "foliar",
    ),
    (
        re.compile(r"\b(colored\s+leaves?|colored\s+needles?|senesc|autumn\s+color)\b", re.IGNORECASE),
        PhenologyStage.COLORED_LEAVES,
        "foliar",
    ),
    (
        re.compile(r"\b(falling\s+leaves?|leafless|no\s+live\s+leaves?|dormant)\b", re.IGNORECASE),
        PhenologyStage.NO_LIVE_LEAVES,
        "foliar",
    ),
    (
        re.compile(r"\b(leaves|increasing\s+leaf\s+size|green\s+leaves?|needles|initial\s+growth)\b", re.IGNORECASE),
        PhenologyStage.GREEN_LEAVES,
        "foliar",
    ),
)


@dataclass(slots=True)
class ExternalIngestResult:
    source: str
    cursor_key: str
    records_fetched: int
    observations_stored: int
    species_matched: int
    phenology_stored: int
    substrates_stored: int
    next_offset: int
    exhausted: bool


def normalize_state_code(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if len(s) == 2 and s.upper() in VALID_US_STATE_CODES:
        return s.upper()
    cleaned = re.sub(r"^US[-_\s]+", "", s, flags=re.IGNORECASE).strip()
    if len(cleaned) == 2 and cleaned.upper() in VALID_US_STATE_CODES:
        return cleaned.upper()
    return US_STATE_NAME_TO_CODE.get(cleaned.lower())


def parse_iso_date(raw: str | None) -> tuple[str | None, int | None]:
    """Return `(YYYY-MM-DD, day_of_year)` if `raw` starts with a valid ISO date."""
    if not raw:
        return (None, None)
    m = _ISO_DATE_RE.match(str(raw).strip())
    if not m:
        return (None, None)
    iso = m.group(1)
    try:
        d = date.fromisoformat(iso)
        return (iso, d.timetuple().tm_yday)
    except ValueError:
        return (None, None)


def parse_phenology_text(text: str | None) -> list[tuple[PhenologyStage, str]]:
    """Map Darwin Core `reproductiveCondition` or USA-NPN phenophase strings to canonical stages."""
    if not text or not text.strip():
        return []
    found: list[tuple[PhenologyStage, str]] = []
    seen: set[PhenologyStage] = set()
    for pattern, stage, category in _PHENO_RULES:
        if pattern.search(text) and stage not in seen:
            seen.add(stage)
            found.append((stage, category))
    return found


class SpeciesMatcher:
    """In-memory USDA PLANTS matcher resolving symbols, accepted names, binomials & synonyms."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.symbols: set[str] = set()
        self.by_name: dict[str, str] = {}
        self.by_synonym: dict[str, str] = {}
        self.common_by_symbol: dict[str, str | None] = {}
        self.sci_by_symbol: dict[str, str] = {}

        for row in conn.execute(
            "SELECT usda_symbol, scientific_name, common_name FROM species"
        ).fetchall():
            sym = row["usda_symbol"]
            sci = row["scientific_name"]
            self.symbols.add(sym)
            self.sci_by_symbol[sym] = sci
            self.common_by_symbol[sym] = row["common_name"]
            self.by_name[sci.lower()] = sym

        for row in conn.execute(
            "SELECT synonym_scientific_name, synonym_symbol, accepted_usda_symbol FROM species_synonyms"
        ).fetchall():
            acc = row["accepted_usda_symbol"]
            if row["synonym_scientific_name"]:
                self.by_synonym.setdefault(row["synonym_scientific_name"].lower(), acc)
            if row["synonym_symbol"]:
                self.by_synonym.setdefault(f"sym:{row['synonym_symbol'].upper()}", acc)

    def resolve(
        self,
        *,
        usda_symbol: str | None = None,
        scientific_name: str | None = None,
    ) -> str | None:
        if usda_symbol:
            sym = usda_symbol.strip().upper()
            if sym in self.symbols:
                return sym
            if f"sym:{sym}" in self.by_synonym:
                return self.by_synonym[f"sym:{sym}"]

        if not scientific_name:
            return None
        cleaned = " ".join(scientific_name.strip().split())
        low = cleaned.lower()
        if low in self.by_name:
            return self.by_name[low]
        if low in self.by_synonym:
            return self.by_synonym[low]

        # Try binomial fallback (strip var./subsp./authorship)
        parts = cleaned.split()
        if len(parts) >= 2:
            binomial = f"{parts[0]} {parts[1]}".lower()
            if binomial in self.by_name:
                return self.by_name[binomial]
            if binomial in self.by_synonym:
                return self.by_synonym[binomial]
        return None
