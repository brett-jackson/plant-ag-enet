"""USDA PLANTS master checklist downloader and parser.

Downloads the official USDA NRCS PLANTS Database checklist (`plantlst.txt`),
parses accepted US plant taxa and synonyms, normalizes botanical names (stripping
taxonomic authorities), and upserts them into the SQLite `species` and
`species_synonyms` tables.
"""

from __future__ import annotations

import csv
import io
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from plant_ag_enet.config import (
    INAT_API_BASE,
    INAT_MIN_INTERVAL_S,
    INAT_PLANTAE_TAXON_ID,
    USDA_PLANTS_LIST_URL,
    USER_AGENT,
)
from plant_ag_enet.db.schema import Database, utc_now_iso

# Matches infraspecific rank markers and captures the epithet immediately after them.
_INFRA_RE = re.compile(
    r"\b(ssp\.|subsp\.|var\.|subvar\.|f\.|forma)\s+([a-z][a-z\-]+)\b"
)
# Matches a lowercase botanical epithet (possibly with hybrid marker × or x).
_EPITHET_RE = re.compile(r"^[×x]?[a-z][a-z\-]+$")


def parse_usda_scientific_name(raw: str) -> tuple[str, str, str]:
    """Parse a USDA 'Scientific Name with Author' into (canonical_name, genus, rank).

    Examples:
        "Acer rubrum L." -> ("Acer rubrum", "Acer", "species")
        "Abies concolor (Gord. & Glend.) Lindl. ex Hildebr. var. lowiana (Gord.) Lemmon"
            -> ("Abies concolor var. lowiana", "Abies", "variety")
        "Abies Mill." -> ("Abies", "Abies", "genus")
        "Quercus ×bebbiana C.K. Schneid." -> ("Quercus ×bebbiana", "Quercus", "hybrid")
    """
    text = " ".join((raw or "").strip().split())
    if not text:
        return ("", "", "unknown")

    tokens = text.split(" ")
    genus = tokens[0].lstrip("×")

    if len(tokens) == 1:
        return (genus, genus, "genus")

    # Handle intergeneric or interspecific hybrid notation: "Genus × epithet" or "Genus ×epithet"
    is_hybrid = False
    epithet = ""
    rest_start = 1

    if tokens[1] in ("×", "x", "X") and len(tokens) >= 3 and _EPITHET_RE.match(tokens[2]):
        is_hybrid = True
        epithet = f"×{tokens[2]}"
        rest_start = 3
    elif tokens[1].startswith("×") and _EPITHET_RE.match(tokens[1]):
        is_hybrid = True
        epithet = tokens[1]
        rest_start = 2
    elif _EPITHET_RE.match(tokens[1]) and tokens[1] not in ("ex", "in", "et", "sensu", "auct.", "hort."):
        epithet = tokens[1]
        rest_start = 2
    else:
        # Second token is an author name (e.g. "Abies Mill.", "Quercus L.")
        return (genus, genus, "genus")

    base_name = f"{genus} {epithet}"
    remainder = " ".join(tokens[rest_start:])

    infra_match = _INFRA_RE.search(remainder)
    if infra_match:
        marker = infra_match.group(1)
        infra_epithet = infra_match.group(2)
        if marker in ("ssp.", "subsp."):
            return (f"{base_name} subsp. {infra_epithet}", genus, "subspecies")
        if marker in ("var.", "subvar."):
            return (f"{base_name} var. {infra_epithet}", genus, "variety")
        return (f"{base_name} f. {infra_epithet}", genus, "forma")

    rank = "hybrid" if is_hybrid else "species"
    return (base_name, genus, rank)


@dataclass(slots=True)
class SyncSpeciesResult:
    accepted_count: int
    synonym_count: int
    species_rank_count: int
    source_path_or_url: str


def sync_usda_plants(
    db: Database,
    *,
    local_file: str | Path | None = None,
    save_copy_to: str | Path | None = None,
    url: str = USDA_PLANTS_LIST_URL,
    include_genera: bool = False,
    timeout: int = 60,
) -> SyncSpeciesResult:
    """Download (or read local) USDA PLANTS `plantlst.txt` and populate `species` + `species_synonyms`.

    Args:
        db: Target Database instance.
        local_file: Optional path to an already-downloaded `plantlst.txt`.
        save_copy_to: Optional path to cache the downloaded raw text file.
        url: USDA PLANTS checklist URL.
        include_genera: If False (default), skip genus-only entries (e.g. `Abies Mill.`)
            so the table focuses on species, hybrids, subspecies, varieties, and forms.
        timeout: HTTP timeout in seconds.
    """
    db.init_db()

    if local_file is not None:
        raw_text = Path(local_file).read_text(encoding="utf-8-sig", errors="replace")
        source_desc = str(local_file)
    else:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        raw_text = resp.content.decode("utf-8-sig", errors="replace")
        source_desc = url
        if save_copy_to is not None:
            dest = Path(save_copy_to)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(raw_text, encoding="utf-8")

    reader = csv.DictReader(io.StringIO(raw_text))
    now = utc_now_iso()

    accepted_rows: dict[str, tuple[str, str, str, str, str, str, str, str, str]] = {}
    synonym_rows: list[tuple[str, str, str]] = []

    for row in reader:
        symbol = (row.get("Symbol") or "").strip()
        syn_symbol = (row.get("Synonym Symbol") or "").strip()
        sci_with_author = (row.get("Scientific Name with Author") or "").strip()
        common_name = (row.get("Common Name") or "").strip()
        family = (row.get("Family") or "").strip()

        if not symbol or not sci_with_author:
            continue

        sci_name, genus, rank = parse_usda_scientific_name(sci_with_author)
        if not sci_name:
            continue

        if not syn_symbol:
            if not include_genera and rank == "genus":
                continue
            accepted_rows[symbol] = (
                symbol,
                sci_name,
                sci_with_author,
                common_name or None,
                family or None,
                genus or None,
                rank,
                "usda_plants",
                now,
            )
        else:
            synonym_rows.append((sci_name, syn_symbol, symbol))

    # Keep only synonyms whose accepted symbol is present in accepted_rows
    valid_synonyms = [
        (syn_name, syn_sym, acc_sym)
        for (syn_name, syn_sym, acc_sym) in synonym_rows
        if acc_sym in accepted_rows
    ]

    species_rank_count = sum(
        1 for rec in accepted_rows.values() if rec[6] in ("species", "hybrid")
    )

    with db.session() as conn:
        conn.executemany(
            """
            INSERT INTO species (
                usda_symbol, scientific_name, scientific_name_with_author,
                common_name, family, genus, taxon_rank, source, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(usda_symbol) DO UPDATE SET
                scientific_name = excluded.scientific_name,
                scientific_name_with_author = excluded.scientific_name_with_author,
                common_name = COALESCE(excluded.common_name, species.common_name),
                family = COALESCE(excluded.family, species.family),
                genus = COALESCE(excluded.genus, species.genus),
                taxon_rank = excluded.taxon_rank,
                updated_at = excluded.updated_at
            """,
            list(accepted_rows.values()),
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO species_synonyms (
                synonym_scientific_name, synonym_symbol, accepted_usda_symbol
            )
            VALUES (?, ?, ?)
            """,
            valid_synonyms,
        )

    return SyncSpeciesResult(
        accepted_count=len(accepted_rows),
        synonym_count=len(valid_synonyms),
        species_rank_count=species_rank_count,
        source_path_or_url=source_desc,
    )


def resolve_inat_taxon_ids(
    db: Database,
    *,
    limit: int = 100,
    min_interval_s: float = INAT_MIN_INTERVAL_S,
) -> int:
    """Resolve `inat_taxon_id` for US plant species currently missing one via iNat `/v1/taxa`.

    Prioritizes species-rank records. Rate-limited to respect iNaturalist API guidelines.
    """
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT usda_symbol, scientific_name
            FROM species
            WHERE inat_taxon_id IS NULL
              AND taxon_rank IN ('species', 'subspecies', 'variety', 'hybrid')
            ORDER BY CASE taxon_rank WHEN 'species' THEN 0 ELSE 1 END, scientific_name
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    resolved = 0
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for row in rows:
        symbol = row["usda_symbol"]
        sci_name = row["scientific_name"]
        try:
            resp = session.get(
                f"{INAT_API_BASE}/taxa",
                params={
                    "q": sci_name,
                    "taxon_id": INAT_PLANTAE_TAXON_ID,
                    "is_active": "true",
                    "per_page": 5,
                },
                timeout=20,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except requests.RequestException:
            time.sleep(min_interval_s)
            continue

        matched_id: int | None = None
        for item in results:
            if (item.get("name") or "").lower() == sci_name.lower():
                matched_id = int(item["id"])
                break

        if matched_id is not None:
            with db.session() as conn:
                # Avoid unique constraint collision if two symbols map to the same iNat taxon
                existing = conn.execute(
                    "SELECT usda_symbol FROM species WHERE inat_taxon_id = ?",
                    (matched_id,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "UPDATE species SET inat_taxon_id = ?, updated_at = ? WHERE usda_symbol = ?",
                        (matched_id, utc_now_iso(), symbol),
                    )
                    resolved += 1

        time.sleep(min_interval_s)

    return resolved
