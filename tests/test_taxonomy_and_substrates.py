"""Unit tests for hierarchical substrate taxonomy, notes extraction, vision parser, and gNATSGO inference."""

from plant_ag_enet.substrate.gnatsgo_infer import infer_substrate_from_gnatsgo
from plant_ag_enet.substrate.notes import NotesSubstrateExtractor
from plant_ag_enet.substrate.vision import HeuristicStubClassifier, parse_llm_json_response
from plant_ag_enet.taxonomy import (
    SUBSTRATE_SPECS,
    SubstrateCode,
    SubstrateGroup,
    format_taxonomy_for_prompt,
    parse_substrate_code,
)


def test_every_substrate_code_has_spec_and_group():
    for code in SubstrateCode:
        assert code in SUBSTRATE_SPECS
        spec = SUBSTRATE_SPECS[code]
        assert spec.code == code
        assert isinstance(spec.group, SubstrateGroup)
        assert code.group == spec.group

    assert SubstrateCode.CRAG.group == SubstrateGroup.ROCK
    assert SubstrateCode.DIST.group == SubstrateGroup.DIST
    assert SubstrateCode.ROAD.group == SubstrateGroup.DIST
    assert SubstrateCode.DUFF.group == SubstrateGroup.ORGN
    assert SubstrateCode.WETB.group == SubstrateGroup.WETL
    assert parse_substrate_code(" crag ") == SubstrateCode.CRAG
    assert parse_substrate_code("invalid_code") == SubstrateCode.UNKN


def test_prompt_taxonomy_includes_groups_and_codes():
    text = format_taxonomy_for_prompt()
    assert "## Group ROCK" in text
    assert "- CRAG (" in text
    assert "- DIST (" in text


def test_notes_substrate_extractor():
    ext = NotesSubstrateExtractor()

    r1 = ext.extract("Growing between craggy granite rocks on a steep cliff ledge.")
    assert r1 is not None
    assert r1.primary_code == SubstrateCode.CRAG
    assert r1.confidence >= 0.9

    r2 = ext.extract("Abundant weed in disturbed soil at a construction site near roadside ditch.")
    assert r2 is not None
    assert {r2.primary_code, r2.secondary_code} == {SubstrateCode.ROAD, SubstrateCode.DIST}

    r3 = ext.extract("Rooted on a rotting nurse log in dense hemlock forest leaf litter.")
    assert r3 is not None
    assert r3.primary_code == SubstrateCode.WOOD
    assert r3.secondary_code == SubstrateCode.DUFF

    r4 = ext.extract("Sphagnum bog mat in acidic peat fen.")
    assert r4 is not None
    assert r4.primary_code == SubstrateCode.PEAT

    assert ext.extract("Pretty yellow flower!") is None


def test_vision_json_parser():
    raw = (
        '```json\n'
        '{"primary_code": "CRAG", "secondary_code": "MOSS", '
        '"confidence": 0.87, "rationale": "Rooted in fractured granite crevice with moss."}\n'
        '```'
    )
    res = parse_llm_json_response(raw, "gemini:test")
    assert res.primary_code == SubstrateCode.CRAG
    assert res.secondary_code == SubstrateCode.MOSS
    assert res.confidence == 0.87
    assert res.model_name == "gemini:test"

    bad = parse_llm_json_response("not json at all", "gemini:test")
    assert bad.primary_code == SubstrateCode.UNKN
    assert bad.confidence == 0.0


def test_heuristic_stub_classifier():
    clf = HeuristicStubClassifier()
    r1 = clf.classify_photo("https://example.org/img.jpg", observer_notes="In sidewalk crack")
    assert r1.primary_code == SubstrateCode.URBN
    r2 = clf.classify_photo("https://example.org/img.jpg", observer_notes=None)
    assert r2.primary_code == SubstrateCode.UNKN


def test_gnatsgo_substrate_inference():
    # Rock outcrop on steep slope -> CRAG
    inf1 = infer_substrate_from_gnatsgo(
        {"mukey": "1", "muname": "Rock outcrop-Catamount complex, 15 to 45 percent slopes", "slope_pct": 30}
    )
    assert inf1.primary_code == SubstrateCode.CRAG

    # Histosol -> PEAT
    inf2 = infer_substrate_from_gnatsgo(
        {"mukey": "2", "muname": "Rifle mucky peat", "taxorder": "Histosols", "organic_matter_pct": 65.0}
    )
    assert inf2.primary_code == SubstrateCode.PEAT

    # Well-drained upland forest O-horizon -> DUFF (not PEAT!)
    inf2b = infer_substrate_from_gnatsgo(
        {
            "mukey": "2b",
            "muname": "Leighcan family, 15 to 40 percent slopes",
            "taxorder": "Inceptisols",
            "drclassdcd": "Well drained",
            "texture_desc": "Slightly decomposed plant material",
            "organic_matter_pct": 75.0,
        }
    )
    assert inf2b.primary_code == SubstrateCode.DUFF

    # Sandy dune -> SAND
    inf3 = infer_substrate_from_gnatsgo(
        {"mukey": "3", "muname": "Valent sand, rolling", "texture_desc": "Sand", "sand_pct": 91.0, "clay_pct": 4.0}
    )
    assert inf3.primary_code == SubstrateCode.SAND

    # Heavy clay -> CLAY
    inf4 = infer_substrate_from_gnatsgo(
        {"mukey": "4", "muname": "Houston Black clay", "taxorder": "Vertisols", "texture_desc": "Clay", "clay_pct": 55.0}
    )
    assert inf4.primary_code == SubstrateCode.CLAY

    # Urban land -> URBN
    inf5 = infer_substrate_from_gnatsgo(
        {"mukey": "5", "muname": "Urban land-Nunn complex"}
    )
    assert inf5.primary_code == SubstrateCode.URBN

    # Very gravelly colluvium on steep slope -> TALU
    inf6 = infer_substrate_from_gnatsgo(
        {"mukey": "6", "muname": "Leighcan stony loam", "pmkind": "Colluvium", "slope_pct": 35.0, "rock_frag_vol_pct": 50.0}
    )
    assert inf6.primary_code == SubstrateCode.TALU
