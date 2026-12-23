"""Infer hierarchical SubstrateCode labels from gNATSGO/SSURGO soil properties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plant_ag_enet.taxonomy import SubstrateCode


@dataclass(frozen=True, slots=True)
class GnatsgoSubstrateInference:
    primary_code: SubstrateCode
    secondary_code: SubstrateCode | None
    confidence: float
    rationale: str


def _f(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _s(val: Any) -> str:
    return str(val or "").strip().lower()


def infer_substrate_from_gnatsgo(soil: dict[str, Any]) -> GnatsgoSubstrateInference:
    """Map a gNATSGO/SSURGO mapunit + component + surface horizon dict to SubstrateCode."""
    muname = _s(soil.get("muname"))
    compname = _s(soil.get("compname"))
    taxorder = _s(soil.get("taxorder"))
    taxclname = _s(soil.get("taxclname"))
    geomdesc = _s(soil.get("geomdesc"))
    pmkind = _s(soil.get("pmkind"))
    pmorigin = _s(soil.get("pmorigin"))
    drclass = _s(soil.get("drclassdcd"))
    flodfreq = _s(soil.get("flodfreqdcd"))
    texdesc = _s(soil.get("texture_desc") or soil.get("texdesc"))

    pondfreq = _f(soil.get("pondfreqprs"))
    slope = _f(soil.get("slope_pct") if "slope_pct" in soil else soil.get("slopegraddcp"))
    bedrock = _f(soil.get("bedrock_depth_cm") if "bedrock_depth_cm" in soil else soil.get("brockdepmin"))
    sand = _f(soil.get("sand_pct") if "sand_pct" in soil else soil.get("sandtotal_r"))
    silt = _f(soil.get("silt_pct") if "silt_pct" in soil else soil.get("silttotal_r"))
    clay = _f(soil.get("clay_pct") if "clay_pct" in soil else soil.get("claytotal_r"))
    om = _f(soil.get("organic_matter_pct") if "organic_matter_pct" in soil else soil.get("om_r"))
    fragvol = _f(soil.get("rock_frag_vol_pct") if "rock_frag_vol_pct" in soil else soil.get("fragvol_pct"))

    all_text = f"{muname} {compname} {taxclname} {geomdesc} {pmkind} {pmorigin} {texdesc}"

    # 1. Open water
    if compname == "water" or muname.startswith("water"):
        return GnatsgoSubstrateInference(
            SubstrateCode.AQTQ, None, 0.90, f"gNATSGO mapunit is Water ({soil.get('muname')})"
        )

    # 2. Urban / disturbed anthropogenic mapunits
    if "urban land" in muname or "urban land" in compname:
        return GnatsgoSubstrateInference(
            SubstrateCode.URBN, None, 0.85, f"gNATSGO Urban land mapunit ({soil.get('muname')})"
        )
    if any(k in all_text for k in ("udorthent", "arents", "dumps", "pits", "quarries", "cut and fill", "mine spoil", "spoil")):
        return GnatsgoSubstrateInference(
            SubstrateCode.DIST, None, 0.80, f"gNATSGO disturbed/anthropogenic soil ({soil.get('muname')})"
        )

    # 3. Organic peat/bog histosols vs upland forest floor O-horizon (duff/litter)
    is_wet_drainage = drclass in ("very poorly drained", "poorly drained")
    if taxorder == "histosols" or any(k in texdesc for k in ("muck", "peat", "mucky peat")) or (
        om is not None and om >= 20.0 and is_wet_drainage
    ):
        return GnatsgoSubstrateInference(
            SubstrateCode.PEAT,
            SubstrateCode.MUDD if is_wet_drainage else None,
            0.88,
            f"gNATSGO organic Histosol / wet peat ({soil.get('taxorder')}, {drclass}, OM={om}%)",
        )
    if (
        any(k in texdesc for k in ("plant material", "leaf", "needle", "duff"))
        or (om is not None and om >= 20.0 and not is_wet_drainage)
    ):
        return GnatsgoSubstrateInference(
            SubstrateCode.DUFF,
            SubstrateCode.LOAM if (sand is not None or clay is not None) else None,
            0.80,
            f"gNATSGO upland forest O-horizon / organic litter ({texdesc or 'O horizon'}, {drclass}, OM={om}%)",
        )

    # 4. Lithic / rock outcrop / shallow bedrock / talus
    if "rock outcrop" in muname or "rock outcrop" in compname:
        code = SubstrateCode.PAVE if (slope is not None and slope < 10) else SubstrateCode.CRAG
        return GnatsgoSubstrateInference(
            code, SubstrateCode.TALU if (slope and slope >= 25) else None, 0.85,
            f"gNATSGO Rock outcrop ({soil.get('muname')}, slope={slope}%)",
        )
    if "talus" in all_text or ("scree" in all_text) or (
        "colluvium" in pmkind and (fragvol or 0) >= 35 and (slope or 0) >= 20
    ):
        return GnatsgoSubstrateInference(
            SubstrateCode.TALU, SubstrateCode.GRAV, 0.80,
            f"gNATSGO steep rocky colluvium/talus (slope={slope}%, frag={fragvol}%)",
        )
    if bedrock is not None and bedrock <= 25:
        code = SubstrateCode.PAVE if (slope is not None and slope < 8) else SubstrateCode.CRAG
        return GnatsgoSubstrateInference(
            code, SubstrateCode.GRAV if (fragvol or 0) >= 20 else None, 0.78,
            f"gNATSGO very shallow bedrock ({bedrock} cm, slope={slope}%)",
        )

    # 5. Wetland / hydric / riparian (never classify >=80% quartz sand flatwoods/spodosols as MUDD)
    is_wet = drclass in ("very poorly drained", "poorly drained") or (pondfreq is not None and pondfreq >= 15)
    is_very_sandy = (sand is not None and sand >= 80.0) or texdesc in (
        "sand",
        "fine sand",
        "coarse sand",
        "very fine sand",
    )
    if is_wet:
        if any(k in all_text for k in ("flood plain", "floodplain", "stream", "riparian", "drainageway")):
            return GnatsgoSubstrateInference(
                SubstrateCode.WETB,
                SubstrateCode.SAND if is_very_sandy else SubstrateCode.MUDD,
                0.78,
                f"gNATSGO wet riparian/floodplain ({drclass}, {geomdesc})",
            )
        if is_very_sandy and (clay is None or clay < 10.0):
            if drclass == "poorly drained" and (pondfreq is None or pondfreq < 15):
                return GnatsgoSubstrateInference(
                    SubstrateCode.SAND,
                    SubstrateCode.WETB,
                    0.80,
                    f"gNATSGO poorly drained sandy soil ({texdesc or 'sand'}, sand={sand}%, {drclass})",
                )
            return GnatsgoSubstrateInference(
                SubstrateCode.WETB,
                SubstrateCode.SAND,
                0.78,
                f"gNATSGO very wet/ponded sandy wetland ({texdesc or 'sand'}, sand={sand}%, {drclass}, pond={pondfreq}%)",
            )
        return GnatsgoSubstrateInference(
            SubstrateCode.MUDD, SubstrateCode.WETB, 0.78,
            f"gNATSGO poorly/very poorly drained or ponded ({drclass}, pond={pondfreq}%)",
        )
    if flodfreq in ("frequent", "very frequent") and any(
        k in all_text for k in ("flood plain", "floodplain", "stream", "channel", "bar")
    ):
        return GnatsgoSubstrateInference(
            SubstrateCode.WETB, SubstrateCode.SILT if (silt or 0) >= 45 else None, 0.75,
            f"gNATSGO frequently flooded riparian soil ({flodfreq}, {geomdesc})",
        )

    # 6. Coarse gravel / cobble
    if (fragvol is not None and fragvol >= 35) or any(
        k in texdesc for k in ("very gravelly", "extremely gravelly", "very cobbly", "extremely cobbly", "very stony")
    ):
        return GnatsgoSubstrateInference(
            SubstrateCode.GRAV,
            SubstrateCode.SAND if (sand or 0) >= 65 else None,
            0.78,
            f"gNATSGO coarse gravelly/cobbly horizon ({texdesc}, frag={fragvol}%)",
        )

    # 7. Calcareous / gypsum / badlands
    if any(k in all_text for k in ("gypsid", "gypsum", "calcid", "calcareous", "marl", "chalk")):
        return GnatsgoSubstrateInference(
            SubstrateCode.CALC, None, 0.78,
            f"gNATSGO calcareous/gypsiferous taxonomy ({soil.get('taxclname') or soil.get('muname')})",
        )
    if "badland" in muname or "badland" in compname:
        return GnatsgoSubstrateInference(
            SubstrateCode.CLAY, SubstrateCode.CRAG, 0.80,
            f"gNATSGO Badland mapunit ({soil.get('muname')})",
        )

    # 8. Dominant mineral texture classes
    if (sand is not None and sand >= 70.0) or "dune" in all_text or texdesc in ("sand", "fine sand", "coarse sand", "loamy sand", "loamy fine sand"):
        return GnatsgoSubstrateInference(
            SubstrateCode.SAND,
            SubstrateCode.GRAV if (fragvol or 0) >= 15 else None,
            0.80,
            f"gNATSGO sandy texture ({texdesc or 'sand'}, sand={sand}%)",
        )
    if (clay is not None and clay >= 40.0) or taxorder == "vertisols" or "clay" in texdesc.split():
        return GnatsgoSubstrateInference(
            SubstrateCode.CLAY, None, 0.78,
            f"gNATSGO clay-rich soil ({texdesc or taxorder}, clay={clay}%)",
        )
    if (silt is not None and silt >= 50.0) or "silt" in texdesc or "loess" in pmkind:
        return GnatsgoSubstrateInference(
            SubstrateCode.SILT, SubstrateCode.LOAM, 0.75,
            f"gNATSGO silty/loess soil ({texdesc or pmkind}, silt={silt}%)",
        )
    if texdesc or sand is not None or silt is not None or clay is not None:
        return GnatsgoSubstrateInference(
            SubstrateCode.LOAM,
            SubstrateCode.GRAV if (fragvol or 0) >= 15 else None,
            0.72,
            f"gNATSGO mineral loam ({texdesc or 'mineral'}, sand={sand}%, silt={silt}%, clay={clay}%)",
        )

    return GnatsgoSubstrateInference(
        SubstrateCode.UNKN, None, 0.0, f"Insufficient gNATSGO soil attributes for mukey={soil.get('mukey')}"
    )


def reclassify_gnatsgo_substrates(db: Any) -> dict[str, int]:
    """Re-apply `infer_substrate_from_gnatsgo` locally across all existing `gnatsgo_inferred` rows."""
    from plant_ag_enet.db.schema import utc_now_iso

    db.init_db()
    now = utc_now_iso()
    total = 0
    updated = 0
    with db.session() as conn:
        mu_rows = conn.execute("SELECT * FROM gnatsgo_mapunits").fetchall()
        inferred_by_mu = {
            str(r["mukey"]): infer_substrate_from_gnatsgo(dict(r)) for r in mu_rows
        }
        obs_rows = conn.execute(
            """
            SELECT s.inat_id, s.photo_id, s.substrate_code, s.secondary_code, og.mukey
            FROM observation_substrates s
            INNER JOIN observation_gnatsgo og ON og.inat_id = s.inat_id
            WHERE s.source = 'gnatsgo_inferred' AND og.status = 'ok' AND og.mukey IS NOT NULL
            """
        ).fetchall()
        updates: list[tuple[Any, ...]] = []
        for r in obs_rows:
            total += 1
            inf = inferred_by_mu.get(str(r["mukey"]))
            if inf is None:
                continue
            sec_val = inf.secondary_code.value if inf.secondary_code else None
            if inf.primary_code.value != r["substrate_code"] or sec_val != r["secondary_code"]:
                updates.append(
                    (
                        inf.primary_code.value,
                        inf.primary_code.group.value,
                        sec_val,
                        inf.confidence,
                        inf.rationale,
                        now,
                        int(r["inat_id"]),
                        int(r["photo_id"]),
                    )
                )
        if updates:
            conn.executemany(
                """
                UPDATE observation_substrates
                SET substrate_code = ?, substrate_group = ?, secondary_code = ?,
                    confidence = ?, evidence_text = ?, classified_at = ?
                WHERE inat_id = ? AND source = 'gnatsgo_inferred' AND photo_id = ?
                """,
                updates,
            )
            updated = len(updates)
    return {"total": total, "updated": updated}
