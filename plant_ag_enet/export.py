"""Export SQLite tables and views to CSV, JSONL, or Parquet."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from plant_ag_enet.db.schema import Database

EXPORTABLE_RELATIONS: frozenset[str] = frozenset(
    {
        "species",
        "species_synonyms",
        "observations",
        "observation_photos",
        "observation_phenology",
        "observation_substrates",
        "gnatsgo_mapunits",
        "observation_gnatsgo",
        "observation_rainfall",
        "species_substrate_stats",
        "species_rainfall_phenology_stats",
        "substrate_taxonomy",
        "v_observation_overview",
    }
)


def export_relation(
    db: Database,
    relation: str,
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> int:
    """Export an allowlisted SQLite table or view to CSV, JSONL, or Parquet."""
    if relation not in EXPORTABLE_RELATIONS:
        raise ValueError(
            f"Unknown export relation '{relation}'. Choose from: {sorted(EXPORTABLE_RELATIONS)}"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = (fmt or out.suffix.lstrip(".")).lower()

    with db.session() as conn:
        cur = conn.execute(f"SELECT * FROM {relation}")
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchall()

    if resolved_fmt == "csv":
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            for row in rows:
                writer.writerow([row[c] for c in columns])
    elif resolved_fmt in ("jsonl", "ndjson"):
        with out.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    elif resolved_fmt == "parquet":
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Parquet export requires optional dependency `pyarrow`. "
                "Install with: pip install 'plant-ag-enet[export]'"
            ) from exc
        col_data = {c: [row[c] for row in rows] for c in columns}
        table = pa.table(col_data)
        pq.write_table(table, out)
    else:
        raise ValueError(f"Unsupported export format '{resolved_fmt}'. Use csv, jsonl, or parquet.")

    return len(rows)
