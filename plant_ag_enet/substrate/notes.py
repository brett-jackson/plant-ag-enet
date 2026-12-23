"""Extract hierarchical substrate enum labels from observer notes and tags."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from plant_ag_enet.db.schema import PENDING_NOTES, Database, clear_pending_bits, utc_now_iso
from plant_ag_enet.taxonomy import SubstrateCode


@dataclass(frozen=True, slots=True)
class NotesExtraction:
    primary_code: SubstrateCode
    secondary_code: SubstrateCode | None
    confidence: float
    evidence_text: str


# Weighted regex patterns per SubstrateCode. Higher weights reflect more specific cues.
_SUBSTRATE_PATTERNS: list[tuple[SubstrateCode, float, re.Pattern[str]]] = [
    # ROCK
    (
        SubstrateCode.CRAG,
        0.92,
        re.compile(
            r"\b(cragg?y|rock\s+crevice|crevices?|rock\s+fissure|cliff\s+ledge|cliff\s+face|"
            r"rock\s+outcrop|outcrops?|cleft\s+in\s+rock|between\s+(?:the\s+)?rocks?|chasmophyte|"
            r"(?:granite|granitic|limestone|basalt|sandstone|rhyolite|quartzite|schist)\s+"
            r"(?:outcrops?|bluffs?|cliffs?|ledges?|faces?|walls?|ridges?|crags?)|"
            r"rock\s+(?:wall|face|ledges?)|canyon\s+wall|boulder\s+crevice|bedrock\s+(?:crevice|ledge|crack))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.TALU,
        0.90,
        re.compile(
            r"\b(talus|scree|boulder\s+field|rockslide|rock\s+slide|loose\s+boulders?|"
            r"cobble\s+slope|rocky\s+(?:slope|hill(?:side)?|ridge|canyon|mesa|knob|ground|soil|mountain)|"
            r"stony\s+(?:slope|hill(?:side)?|ridge)|felsenmeer|"
            r"(?:among|between)\s+(?:\w+\s+)?boulders?|"
            r"(?:granitic|basalt(?:ic)?|volcanic|rhyolit(?:e|ic))\s+(?:hills?|slopes?|boulders?|tuff|rubble))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.PAVE,
        0.88,
        re.compile(
            r"\b(slickrock|bedrock\s+slab|rock\s+slab|granite\s+dome|limestone\s+glade|"
            r"cedar\s+glade|alvar|rock\s+pavement|flat\s+bedrock|exposed\s+bedrock)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.GRAV,
        0.82,
        re.compile(
            r"\b(gravel(?:ly)?(?:\s+(?:soil|wash|bar|flat|slope|alluvium|bench|bajada|hills?|loam|sand))?|"
            r"decomposed\s+granite|granitic\s+gravel|grus|pebbl(?:e|y)|shingle\s+beach|"
            r"stony\s+soil|desert\s+pavement|cobble\s+bar|cobbly\s+soil|"
            r"alluvial\s+fan|bajada|scoria|volcanic\s+cinders?|channery|chert\s+(?:slope|soil|gravel))\b",
            re.IGNORECASE,
        ),
    ),
    # DIST
    (
        SubstrateCode.BURN,
        0.92,
        re.compile(
            r"\b(burn\s+scar|post[\-\s]?fire|burned\s+(?:soil|ground|area|forest|slope)|"
            r"charred\s+(?:soil|wood|ground)|ash\s+bed|wildfire\s+area|recently\s+burned)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.ROAD,
        0.88,
        re.compile(
            r"\b(road\s?side|road\s+shoulder|highway\s+shoulder|road\s+verge|road\s+cut|"
            r"railroad\s+(?:ballast|tracks?|right[\-\s]of[\-\s]way)|trail\s?side|trail\s+edge|"
            r"(?:along|near|beside)\s+(?:the\s+)?(?:road|highway|trail|path|dirt\s+road|forest\s+road)|"
            r"roadside\s+ditch|borrow\s+pit|canalside)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.URBN,
        0.88,
        re.compile(
            r"\b(sidewalk\s+crack|pavement\s+crack|concrete\s+(?:crack|curb|wall)|"
            r"asphalt\s+edge|parking\s+lot|brick\s+wall|masonry|stone\s+wall|"
            r"urban\s+lot|vacant\s+lot|mowed\s+lawn|garden\s+bed|mulch(?:ed)?\s+bed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.DIST,
        0.85,
        re.compile(
            r"\b(disturbed\s+(?:soil|ground|site|area|earth|habitat)|bare\s+(?:soil|dirt|ground)|"
            r"waste\s+(?:ground|place|area)|construction\s+site|graded\s+(?:soil|lot)|"
            r"tilled|plowed|fallow\s+field|old\s+field|eroded\s+bank|cut\s?bank|fill\s+dirt|spoil\s+pile)\b",
            re.IGNORECASE,
        ),
    ),
    # ORGN
    (
        SubstrateCode.BARK,
        0.92,
        re.compile(
            r"\b(epiphyt(?:e|ic)|growing\s+on\s+(?:tree\s+)?(?:bark|trunk|branch|limb)|"
            r"on\s+living\s+(?:oak|tree|bark)|canopy\s+branch|on\s+bark\s+of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.WOOD,
        0.92,
        re.compile(
            r"\b(rotting\s+(?:log|wood|stump)|decaying\s+(?:log|wood|stump)|nurse\s+log|"
            r"fallen\s+(?:log|tree|timber)|dead\s+wood|old\s+stump|coarse\s+woody\s+debris)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.PEAT,
        0.90,
        re.compile(
            r"\b(sphagnum\s+(?:bog|mat|moss|hummock)|peat\s+(?:bog|moss|soil|fen)|"
            r"bog\s+mat|quaking\s+bog|acidic\s+bog|poor\s+fen|histosol)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.MOSS,
        0.84,
        re.compile(
            r"\b(moss\s+(?:mat|carpet|cushion|bed|hummock)|bryophyte\s+mat|"
            r"growing\s+in\s+moss|mossy\s+(?:rock|bank|floor|log))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.DUFF,
        0.84,
        re.compile(
            r"\b(leaf\s+litter|needle\s+duff|pine\s+duff|forest\s+duff|forest\s+floor|"
            r"woodland\s+floor|rich\s+humus|decaying\s+leaves|understory\s+litter|conifer\s+litter|pine\s+needles)\b",
            re.IGNORECASE,
        ),
    ),
    # WETL
    (
        SubstrateCode.AQTQ,
        0.92,
        re.compile(
            r"\b(submerged|floating\s+in\s+(?:water|pond|lake)|emergent\s+in\s+(?:water|shallow)|"
            r"standing\s+water|open\s+water|shallow\s+water|aquatic\s+bed|in\s+the\s+(?:pond|lake|canal))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.MUDD,
        0.88,
        re.compile(
            r"\b(mud\s?flat|tidal\s+flat|muddy\s+(?:bank|shore|margin|soil|bottom)|"
            r"saturated\s+mud|vernal\s+pool|drawdown\s+zone|muck(?:y)?\s+(?:soil|shore)|"
            r"salt\s+marsh\s+mud|playa\s+(?:bed|bottom|lake))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.WETB,
        0.85,
        re.compile(
            r"\b(stream\s?bank|creek\s?bank|river\s?bank|streamside|creekside|riparian(?:\s+(?:bar|bank|margin|zone|corridor|woodland|wash))?|"
            r"(?:wet\s+)?seep(?:s|age)?|(?:subterranean\s+|hot\s+|cold\s+|mountain\s+)?spring(?:s|\s+margin)?|"
            r"cienega|wet\s+meadow|marsh(?:\s+edge)?|fen\b|waterfall\s+spray|wet\s+ditch|"
            r"pond\s+edge|shoreline|creek\s+bed|stream\s+bed|canyon\s+bottom)\b",
            re.IGNORECASE,
        ),
    ),
    # SOIL
    (
        SubstrateCode.CALC,
        0.90,
        re.compile(
            r"\b(calcareous|chalky\s+soil|gypsum(?:\s+(?:soil|flat|dune|outcrop|hills?))?|"
            r"limestone(?:\s+(?:soil|hills?|slopes?|ridges?|outcrops?|gravel|canyon))?|"
            r"dolomit(?:e|ic)|travertine|caliche|marl\s+prairie|karst|serpentine|"
            r"alkali(?:ne)?\s+(?:soil|flat|sink|meadow)|saline\s+(?:soil|flat))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.SAND,
        0.86,
        re.compile(
            r"\b(sand\s+dunes?|coastal\s+dunes?|beach\s+sand|"
            r"sandy(?:\s+(?:soil|loam|wash|flat|bank|pine|barrens|prairie|bajada|arroyo|canyon|slope|hill|bench|gravel|clay))?|"
            r"sandhills?|deep\s+sand|loose\s+sand|desert\s+sand|granitic\s+sand|"
            r"(?:of|in|on)\s+sand\b|\bsand\s+and\s+gravel\b|\bsandstone\s+(?:soil|sand|hills?|slopes?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.CLAY,
        0.86,
        re.compile(
            r"\b(clay(?:ey)?(?:\s+(?:soil|loam|flat|pan|bank|bluff|bottomland|hills?|slopes?))?|"
            r"heavy\s+clay|adobe(?:\s+clay)?|alkali\s+clay|cracked\s+clay|gumbo(?:\s+clay)?|"
            r"badlands|shale(?:\s+(?:hills?|slopes?|flats?|soil|barrens))?|bentonite|vertisol|playa)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.SILT,
        0.82,
        re.compile(
            r"\b(silt(?:y)?(?:\s+(?:soil|loam|alluvium|flat|bank|clay))?|loess(?:\s+(?:hills?|bluffs?|soil))?|"
            r"alluvi(?:um|al\s+(?:soil|terrace|plain|flat|wash|bottom))|floodplain\s+soil)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SubstrateCode.LOAM,
        0.78,
        re.compile(
            r"\b(loam(?:y)?(?:\s+(?:soil|clay|sand|silt|slopes?|flats?))?|rich\s+loam|"
            r"mesic\s+(?:soil|meadow|prairie|woods)|blackland\s+prairie|fertile\s+topsoil|"
            r"meadow\s+soil|prairie\s+soil|basaltic\s+soils?|volcanic\s+soils?)\b",
            re.IGNORECASE,
        ),
    ),
]


class NotesSubstrateExtractor:
    """Rule-based botanical/edaphic substrate extractor for observer descriptions and tags."""

    def extract(
        self,
        description: str | None,
        tags: list[str] | None = None,
        place_guess: str | None = None,
    ) -> NotesExtraction | None:
        """Extract primary (and optional secondary) SubstrateCode from observer text.

        Returns None when no clear substrate cue is found.
        """
        chunks: list[str] = []
        if description:
            chunks.append(description)
        if tags:
            chunks.append(" ".join(str(t) for t in tags))
        # Only use place_guess as a weak fallback if description/tags are empty,
        # because place names like "Sand Creek" or "Clay County" can be misleading.
        text = " | ".join(chunks).strip()
        if not text:
            return None

        matches: list[tuple[float, SubstrateCode, str]] = []
        for code, weight, pattern in _SUBSTRATE_PATTERNS:
            found = pattern.findall(text)
            if found:
                # Boost confidence slightly when multiple distinct mentions occur
                score = min(0.98, weight + 0.02 * (len(found) - 1))
                m = pattern.search(text)
                snippet = _excerpt(text, m.start(), m.end()) if m else str(found[0])
                matches.append((score, code, snippet))

        if not matches:
            return None

        matches.sort(key=lambda x: x[0], reverse=True)
        primary_score, primary_code, primary_snippet = matches[0]
        secondary_code: SubstrateCode | None = None
        for _, code, _ in matches[1:]:
            if code != primary_code:
                secondary_code = code
                break

        return NotesExtraction(
            primary_code=primary_code,
            secondary_code=secondary_code,
            confidence=round(primary_score, 3),
            evidence_text=primary_snippet,
        )


def _excerpt(text: str, start: int, end: int, pad: int = 45) -> str:
    lo = max(0, start - pad)
    hi = min(len(text), end + pad)
    snippet = " ".join(text[lo:hi].split())
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(text):
        snippet = snippet + "..."
    return snippet


def classify_notes_batch(
    db: Database,
    *,
    limit: int = 1000,
    reclassify: bool = False,
    backend: str = "auto",
    model_path: str | None = None,
) -> tuple[int, int]:
    """Classify substrate from observer/herbarium notes, habitat_text, substrate_raw, and tags.

    Args:
        backend: `'auto'` (uses trained `data/text_substrate/model.joblib` if present,
            else regex), `'ml'` (requires trained model), or `'regex'`.

    Returns:
        (processed_count, classified_count)
    """
    from pathlib import Path

    ml_clf = None
    if backend in ("auto", "ml"):
        mpath = Path(model_path) if model_path else Path("data/text_substrate/model.joblib")
        if mpath.exists():
            from plant_ag_enet.substrate.text_ml import TextSubstrateClassifier

            ml_clf = TextSubstrateClassifier.load(mpath)
        elif backend == "ml":
            raise FileNotFoundError(f"Trained text substrate model not found at {mpath}")

    extractor = NotesSubstrateExtractor()
    where_extra = "" if reclassify else """
        AND o.pending_mask IS NOT NULL AND (o.pending_mask & 4) != 0
        AND NOT EXISTS (
            SELECT 1 FROM observation_substrates s
            WHERE s.inat_id = o.inat_id AND s.source = 'notes_nlp' AND s.photo_id = 0
        )
    """
    with db.read_session() as conn:
        rows = conn.execute(
            f"""
            SELECT o.inat_id, o.description, o.tags_json, o.place_guess,
                   o.habitat_text, o.substrate_raw
            FROM observations o
            WHERE (
                o.description IS NOT NULL
                OR o.habitat_text IS NOT NULL
                OR o.substrate_raw IS NOT NULL
                OR o.tags_json IS NOT NULL
            )
            {where_extra}
            ORDER BY o.inat_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    processed = len(rows)
    classified = 0
    now = utc_now_iso()

    combined_texts: list[str] = []
    parsed_tags: list[list[str] | None] = []
    for row in rows:
        tags = json.loads(row["tags_json"]) if row["tags_json"] else None
        parsed_tags.append(tags)
        text_parts = [
            part.strip()
            for part in (row["substrate_raw"], row["habitat_text"], row["description"])
            if part and str(part).strip()
        ]
        base = " ; ".join(text_parts)
        if tags:
            base = f"{base} | tags: {', '.join(str(t) for t in tags)}" if base else f"tags: {', '.join(str(t) for t in tags)}"
        combined_texts.append(base)

    if ml_clf is not None:
        predictions = ml_clf.predict_batch(combined_texts)
        model_label = ml_clf.model_name
    else:
        predictions = [
            extractor.extract(
                " ; ".join(
                    part.strip()
                    for part in (row["substrate_raw"], row["habitat_text"], row["description"])
                    if part and str(part).strip()
                )
                or None,
                tags=tags,
                place_guess=row["place_guess"],
            )
            for row, tags in zip(rows, parsed_tags, strict=True)
        ]
        model_label = "notes-regex-v1"

    with db.session() as conn:
        for row, res in zip(rows, predictions, strict=True):
            if res is None:
                # Mark as UNKN (conf=0.0) so non-substrate notes are not infinitely re-classified
                conn.execute(
                    """
                    INSERT INTO observation_substrates (
                        inat_id, source, substrate_code, substrate_group,
                        secondary_code, confidence, model_name, evidence_text,
                        photo_id, classified_at
                    )
                    VALUES (?, 'notes_nlp', 'UNKN', 'UNKN', NULL, 0.0, ?, NULL, 0, ?)
                    ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                        substrate_code = 'UNKN',
                        substrate_group = 'UNKN',
                        secondary_code = NULL,
                        confidence = 0.0,
                        model_name = excluded.model_name,
                        evidence_text = NULL,
                        classified_at = excluded.classified_at
                    """,
                    (row["inat_id"], model_label, now),
                )
                continue
            conn.execute(
                """
                INSERT INTO observation_substrates (
                    inat_id, source, substrate_code, substrate_group,
                    secondary_code, confidence, model_name, evidence_text,
                    photo_id, classified_at
                )
                VALUES (?, 'notes_nlp', ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                    substrate_code = excluded.substrate_code,
                    substrate_group = excluded.substrate_group,
                    secondary_code = excluded.secondary_code,
                    confidence = excluded.confidence,
                    model_name = excluded.model_name,
                    evidence_text = excluded.evidence_text,
                    classified_at = excluded.classified_at
                """,
                (
                    row["inat_id"],
                    res.primary_code.value,
                    res.primary_code.group.value,
                    res.secondary_code.value if res.secondary_code else None,
                    res.confidence,
                    model_label,
                    res.evidence_text,
                    now,
                ),
            )
            classified += 1
        clear_pending_bits(conn, [int(r["inat_id"]) for r in rows], PENDING_NOTES)

    return (processed, classified)
