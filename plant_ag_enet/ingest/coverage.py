"""Date-range coverage tracking and gap planning to prevent redundant re-harvesting.

Tracks exhausted `[d1, d2]` intervals per `(data_source, scope_key)` in
`harvest_coverage` (and also reads legacy exhausted `ingest_cursors` rows) so
widening or repeating a date window automatically skips already-completed dates
and queries only uncovered gaps.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from plant_ag_enet.db.schema import Database, utc_now_iso


def make_scope_key(
    data_source: str,
    *,
    state: str | None = None,
    phenology_only: bool = False,
    user_login: str | None = None,
    seinet_collid: int | None = None,
    npn_species_ids: list[int] | None = None,
    species_name: str | None = None,
) -> str:
    """Canonical scope identifier (independent of d1/d2) for date-range deduplication."""
    st = (state or "ALL").strip().upper()
    if data_source == "inaturalist":
        u = (user_login or "*").strip().lstrip("@") or "*"
        sp = (species_name or "*").strip().lower() or "*"
        return f"st={st}:pheno={int(phenology_only)}:user={u}:sp={sp}"
    if data_source == "seinet":
        return f"coll={seinet_collid or 102}:st={st}"
    if data_source == "blm_aim":
        return f"st={st}"
    if data_source == "usa_npn":
        sp_tag = ",".join(str(x) for x in sorted(npn_species_ids)) if npn_species_ids else "ALL"
        return f"st={st}:sp={sp_tag}"
    return f"st={st}"


def _parse_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw[:10])
    except (TypeError, ValueError):
        return None


def _merge_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda ab: (ab[0], ab[1]))
    merged: list[tuple[date, date]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + timedelta(days=1):
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _merge_intervals_with_counts(
    intervals: list[tuple[date, date, int]],
) -> list[tuple[date, date, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: list[tuple[date, date, int]] = [ordered[0]]
    for start, end, cnt in ordered[1:]:
        prev_s, prev_e, prev_cnt = merged[-1]
        if start <= prev_e + timedelta(days=1):
            merged[-1] = (prev_s, max(prev_e, end), min(1_000_000_000, max(0, prev_cnt) + max(0, cnt)))
        else:
            merged.append((start, end, min(1_000_000_000, max(0, cnt))))
    return merged


def record_covered_range(
    db: Database,
    *,
    data_source: str,
    scope_key: str,
    d1: str,
    d2: str,
    obs_count: int = 0,
    status: str = "exhausted",
) -> None:
    """Persist an exhausted/covered date interval and coalesce adjacent exhausted intervals."""
    s = _parse_date(d1)
    e = _parse_date(d2)
    if s is None or e is None or s > e:
        return
    now = utc_now_iso()
    clean_obs = min(1_000_000_000, max(0, int(obs_count)))
    with db.session() as conn:
        if status == "exhausted":
            existing = conn.execute(
                """
                SELECT d1, d2, obs_count FROM harvest_coverage
                WHERE data_source = ? AND scope_key = ? AND status = 'exhausted'
                """,
                (data_source, scope_key),
            ).fetchall()
            intervals: list[tuple[date, date, int]] = [(s, e, clean_obs)]
            for row in existing:
                rs = _parse_date(row["d1"])
                re_ = _parse_date(row["d2"])
                if rs and re_:
                    rc = min(1_000_000_000, max(0, int(row["obs_count"] or 0)))
                    intervals.append((rs, re_, rc))
            merged = _merge_intervals_with_counts(intervals)
            conn.execute(
                "DELETE FROM harvest_coverage WHERE data_source = ? AND scope_key = ? AND status = 'exhausted'",
                (data_source, scope_key),
            )
            for ms, me, mcnt in merged:
                conn.execute(
                    """
                    INSERT INTO harvest_coverage (data_source, scope_key, d1, d2, status, obs_count, updated_at)
                    VALUES (?, ?, ?, ?, 'exhausted', ?, ?)
                    """,
                    (data_source, scope_key, ms.isoformat(), me.isoformat(), mcnt, now),
                )
        else:
            conn.execute(
                """
                INSERT INTO harvest_coverage (data_source, scope_key, d1, d2, status, obs_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(data_source, scope_key, d1, d2) DO UPDATE SET
                    status = excluded.status,
                    obs_count = harvest_coverage.obs_count + excluded.obs_count,
                    updated_at = excluded.updated_at
                """,
                (data_source, scope_key, s.isoformat(), e.isoformat(), status, obs_count, now),
            )


def _legacy_exhausted_intervals(
    db: Database,
    data_source: str,
    scope_key: str,
) -> list[tuple[date, date]]:
    """Inspect legacy `ingest_cursors` rows marked `exhausted` matching `(data_source, scope_key)`."""
    out: list[tuple[date, date]] = []
    with db.session() as conn:
        rows = conn.execute(
            "SELECT cursor_key, params_json FROM ingest_cursors WHERE status = 'exhausted'"
        ).fetchall()
    for row in rows:
        try:
            params = json.loads(row["params_json"] or "{}")
        except json.JSONDecodeError:
            continue
        ck = str(row["cursor_key"])
        src = params.get("source")
        if src is None:
            src = "inaturalist" if ck.startswith("inat:") else None
        if src != data_source:
            continue
        d1_s = params.get("d1")
        d2_s = params.get("d2")
        if not d1_s or not d2_s:
            continue
        if data_source == "usa_npn":
            cand_scope = make_scope_key(
                "usa_npn",
                state=params.get("state"),
                npn_species_ids=params.get("species_ids"),
            )
        elif data_source == "seinet":
            cand_scope = make_scope_key(
                "seinet",
                state=params.get("state"),
                seinet_collid=params.get("collid"),
            )
        elif data_source == "blm_aim":
            cand_scope = make_scope_key("blm_aim", state=params.get("state"))
        else:
            cand_scope = make_scope_key(
                "inaturalist",
                state=params.get("state"),
                phenology_only=bool(params.get("term_id") == 12),
                user_login=params.get("user_login"),
            )
        if cand_scope != scope_key:
            continue
        s = _parse_date(str(d1_s))
        e = _parse_date(str(d2_s))
        if s and e and s <= e:
            out.append((s, e))
    return out


def subtract_covered_ranges(
    db: Database,
    *,
    data_source: str,
    scope_key: str,
    d1: str,
    d2: str,
) -> list[tuple[str, str]]:
    """Return uncovered `(gap_d1, gap_d2)` sub-ranges inside `[d1, d2]`."""
    req_s = _parse_date(d1)
    req_e = _parse_date(d2)
    if req_s is None or req_e is None or req_s > req_e:
        return []

    covered: list[tuple[date, date]] = []
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT d1, d2 FROM harvest_coverage
            WHERE data_source = ? AND scope_key = ? AND status = 'exhausted'
            """,
            (data_source, scope_key),
        ).fetchall()
        for r in rows:
            s = _parse_date(r["d1"])
            e = _parse_date(r["d2"])
            if s and e and s <= e:
                covered.append((s, e))

    covered.extend(_legacy_exhausted_intervals(db, data_source, scope_key))
    merged = _merge_intervals(covered)

    gaps: list[tuple[date, date]] = []
    cur = req_s
    for cs, ce in merged:
        if ce < cur:
            continue
        if cs > req_e:
            break
        if cs > cur:
            gaps.append((cur, min(req_e, cs - timedelta(days=1))))
        cur = max(cur, ce + timedelta(days=1))
        if cur > req_e:
            break
    if cur <= req_e:
        gaps.append((cur, req_e))

    return [(a.isoformat(), b.isoformat()) for a, b in gaps]


def get_db_date_coverage_summary(db: Database) -> dict[str, Any]:
    """Summarize existing observation date ranges and exhausted intervals per data source."""
    with db.read_session() as conn:
        obs_ranges = [
            dict(r)
            for r in conn.execute(
                """
                SELECT COALESCE(data_source, 'inaturalist') AS data_source,
                       COUNT(*) AS n_obs,
                       MIN(observed_on) AS min_date,
                       MAX(observed_on) AS max_date
                FROM observations
                WHERE observed_on IS NOT NULL
                GROUP BY COALESCE(data_source, 'inaturalist')
                """
            ).fetchall()
        ]
        exhausted = [
            dict(r)
            for r in conn.execute(
                """
                SELECT data_source, scope_key, d1, d2, obs_count
                FROM harvest_coverage
                WHERE status = 'exhausted'
                ORDER BY data_source, d1
                """
            ).fetchall()
        ]
    return {
        "by_source": {r["data_source"]: r for r in obs_ranges},
        "exhausted_ranges": exhausted,
    }
