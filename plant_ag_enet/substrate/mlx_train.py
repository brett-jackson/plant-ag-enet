"""Local Apple Silicon MLX-VLM training, dataset preparation, and evaluation utilities.

Workflow:
  1. `sample_training_photos()` draws a stratified, species-diverse sample of iNat
     primary photos across substrate strata and downloads medium-res JPEGs locally.
  2. Teacher model (e.g. Gemini Helium or human review) labels the sampled photos
     into `teacher_labels.jsonl`.
  3. `prepare_mlx_dataset()` validates labels and writes stratified `train.jsonl`
     and `valid.jsonl` formatted for `mlx_vlm.train --task vlm --algorithm sft`.
  4. `train_mlx_lora()` runs QLoRA fine-tuning on Apple Silicon (e.g. Qwen2.5-VL-3B-4bit).
  5. `evaluate_photo_classifier()` measures exact code accuracy, hierarchical group
     accuracy, visible-vs-UNKN precision/recall, and throughput on `valid.jsonl`.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import Database
from plant_ag_enet.substrate.vision import (
    COMPACT_VISION_SYSTEM_PROMPT,
    BasePhotoSubstrateClassifier,
)
from plant_ag_enet.taxonomy import SubstrateCode, parse_substrate_code

DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


@dataclass(slots=True)
class SamplePhotosResult:
    requested: int
    downloaded: int
    failed: int
    manifest_path: Path
    photos_dir: Path


def _download_photo_file(url: str, dest: Path, timeout: int = 25) -> bool:
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        if len(resp.content) < 1024:
            return False
        dest.write_bytes(resp.content)
        return True
    except requests.RequestException:
        return False


def sample_training_photos(
    db: Database,
    output_dir: str | Path,
    *,
    count: int = 200,
    seed: int = 42,
    max_per_species: int = 3,
    workers: int = 8,
    photo_indices: tuple[int, ...] = (0,),
    exclude_inat_ids: set[int] | None = None,
) -> SamplePhotosResult:
    """Draw a stratified, species-diverse sample of iNat photos and download locally."""
    out = Path(output_dir)
    photos_dir = out / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    seen_inat: set[int] = set(exclude_inat_ids or ())
    species_counts: Counter[str] = Counter()
    idx_sql = ",".join(str(int(i)) for i in photo_indices)

    def _try_add(row: dict[str, Any], stratum: str) -> bool:
        iid = int(row["inat_id"])
        sp = str(row["species_symbol"] or row["scientific_name"])
        if iid in seen_inat or species_counts[sp] >= max_per_species:
            return False
        seen_inat.add(iid)
        species_counts[sp] += 1
        selected.append(
            {
                "inat_id": iid,
                "photo_id": int(row["photo_id"]),
                "photo_url": row["photo_url"],
                "scientific_name": row["scientific_name"],
                "common_name": row["common_name"],
                "species_symbol": row["species_symbol"],
                "description": row["description"],
                "place_guess": row["place_guess"],
                "stratum": stratum,
                "hint_code": row["substrate_code"],
            }
        )
        return True

    with db.session() as conn:
        # 1. Prioritize rare/high-signal observer-note classes first (up to 6 per code)
        notes_rows = conn.execute(
            f"""
            SELECT o.inat_id, p.photo_id,
                   COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url,
                   o.scientific_name, o.common_name, o.species_symbol,
                   o.description, o.place_guess, s.substrate_code
            FROM observation_substrates s
            INNER JOIN observations o ON o.inat_id = s.inat_id
            INNER JOIN observation_photos p ON p.inat_id = o.inat_id AND p.photo_index IN ({idx_sql})
            WHERE s.source = 'notes_nlp'
              AND COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
            """
        ).fetchall()

        by_notes_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in notes_rows:
            by_notes_code[r["substrate_code"]].append(dict(r))

        for code, candidates in sorted(by_notes_code.items()):
            rng.shuffle(candidates)
            added = 0
            for c in candidates:
                if len(selected) >= count or added >= 6:
                    break
                if _try_add(c, f"notes:{code}"):
                    added += 1

        # 2. Fill remaining quota evenly across all gNATSGO-inferred substrate codes
        gnatsgo_codes = [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT substrate_code
                FROM observation_substrates
                WHERE source = 'gnatsgo_inferred'
                ORDER BY substrate_code
                """
            ).fetchall()
        ]
        if gnatsgo_codes and len(selected) < count:
            per_code_target = max(4, (count - len(selected)) // len(gnatsgo_codes) + 2)
            for code in gnatsgo_codes:
                if len(selected) >= count:
                    break
                rows = conn.execute(
                    f"""
                    SELECT o.inat_id, p.photo_id,
                           COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url,
                           o.scientific_name, o.common_name, o.species_symbol,
                           o.description, o.place_guess, s.substrate_code
                    FROM observation_substrates s
                    INNER JOIN observations o ON o.inat_id = s.inat_id
                    INNER JOIN observation_photos p ON p.inat_id = o.inat_id AND p.photo_index IN ({idx_sql})
                    WHERE s.source = 'gnatsgo_inferred'
                      AND s.substrate_code = ?
                      AND COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
                    ORDER BY RANDOM()
                    LIMIT ?
                    """,
                    (code, per_code_target * 4),
                ).fetchall()
                added = 0
                for r in rows:
                    if len(selected) >= count or added >= per_code_target:
                        break
                    if _try_add(dict(r), f"gnatsgo:{code}"):
                        added += 1

        # 3. Top up with random primary photos if still under requested count
        if len(selected) < count:
            extra_rows = conn.execute(
                """
                SELECT o.inat_id, p.photo_id,
                       COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url,
                       o.scientific_name, o.common_name, o.species_symbol,
                       o.description, o.place_guess, 'UNKN' AS substrate_code
                FROM observations o
                INNER JOIN observation_photos p ON p.inat_id = o.inat_id AND p.photo_index = 0
                WHERE COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
                ORDER BY RANDOM()
                LIMIT ?
                """,
                ((count - len(selected)) * 3,),
            ).fetchall()
            for r in extra_rows:
                if len(selected) >= count:
                    break
                _try_add(dict(r), "random")

    # Download medium-res JPEGs in parallel
    downloaded_items: list[dict[str, Any]] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {}
        for item in selected:
            dest = photos_dir / f"{item['photo_id']}.jpg"
            futs[pool.submit(_download_photo_file, item["photo_url"], dest)] = (item, dest)
        for fut in as_completed(futs):
            item, dest = futs[fut]
            if fut.result():
                item["image_path"] = str(dest.resolve())
                item["rel_image_path"] = f"photos/{item['photo_id']}.jpg"
                downloaded_items.append(item)
            else:
                failed += 1

    downloaded_items.sort(key=lambda x: x["photo_id"])
    manifest_path = out / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for item in downloaded_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return SamplePhotosResult(
        requested=count,
        downloaded=len(downloaded_items),
        failed=failed,
        manifest_path=manifest_path,
        photos_dir=photos_dir,
    )


def build_user_prompt(species_name: str | None = None) -> str:
    """Canonical short user prompt shared across MLX training and inference."""
    text = "Classify the visible growing substrate in this plant photograph."
    if species_name:
        text += f" Species: {species_name}."
    return text


def format_target_json(
    primary_code: SubstrateCode,
    secondary_code: SubstrateCode | None,
    confidence: float,
    rationale: str,
) -> str:
    """Format canonical assistant JSON target for SFT training."""
    sec = secondary_code.value if (secondary_code and secondary_code not in (SubstrateCode.UNKN, primary_code)) else None
    payload = {
        "primary_code": primary_code.value,
        "secondary_code": sec,
        "confidence": round(max(0.0, min(1.0, float(confidence))), 2),
        "rationale": rationale.strip()[:160],
    }
    return json.dumps(payload, ensure_ascii=False)


@dataclass(slots=True)
class PrepareDatasetResult:
    total_valid: int
    train_count: int
    valid_count: int
    class_counts: dict[str, int]
    output_dir: Path


def _resize_image_copy(src_path: Path, dst_path: Path, max_side: int) -> Path:
    from PIL import Image  # type: ignore[import-not-found]

    if dst_path.exists() and dst_path.stat().st_size > 256:
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_side, max_side))
        rgb.save(dst_path, format="JPEG", quality=90)
    return dst_path


def prepare_mlx_dataset(
    labels_jsonl: str | Path,
    output_dir: str | Path,
    *,
    val_fraction: float = 0.2,
    max_image_side: int | None = 384,
    max_unkn_train_fraction: float | None = None,
    fixed_valid_photo_ids: set[int] | None = None,
    seed: int = 42,
) -> PrepareDatasetResult:
    """Convert teacher_labels.jsonl into stratified `train.jsonl` and `valid.jsonl` for `mlx_vlm.train`.

    When `max_unkn_train_fraction` is set (e.g. 0.30), excess `UNKN` rows are
    downsampled in `train.jsonl` only so the model does not over-predict `UNKN`,
    while leaving `valid.jsonl` untouched.
    """
    src = Path(labels_jsonl)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    resized_dir = out / f"images_{max_image_side}" if max_image_side else None

    rows_by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0

    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        img_path = raw.get("image_path")
        if not img_path or not Path(img_path).exists():
            continue

        resolved_img = Path(img_path).resolve()
        if resized_dir is not None and max_image_side is not None:
            resolved_img = _resize_image_copy(
                resolved_img, resized_dir / resolved_img.name, max_image_side
            ).resolve()

        primary = parse_substrate_code(raw.get("primary_code"))
        sec_raw = raw.get("secondary_code")
        secondary = parse_substrate_code(sec_raw) if sec_raw else None
        if secondary in (SubstrateCode.UNKN, primary):
            secondary = None
        conf = float(raw.get("confidence", 0.85))
        rationale = str(raw.get("rationale") or "").strip()
        species_name = raw.get("scientific_name") or raw.get("species_name")

        record = {
            "images": [str(resolved_img)],
            "messages": [
                {"role": "system", "content": COMPACT_VISION_SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(species_name)},
                {
                    "role": "assistant",
                    "content": format_target_json(primary, secondary, conf, rationale),
                },
            ],
            "meta": {
                "inat_id": raw.get("inat_id"),
                "photo_id": raw.get("photo_id"),
                "scientific_name": species_name,
                "primary_code": primary.value,
                "primary_group": primary.group.value,
                "secondary_code": secondary.value if secondary else None,
            },
        }
        rows_by_code[primary.value].append(record)
        total += 1

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    if fixed_valid_photo_ids is not None:
        for _code, group in sorted(rows_by_code.items()):
            for rec in group:
                pid = rec["meta"].get("photo_id")
                if pid in fixed_valid_photo_ids:
                    valid_rows.append(rec)
                else:
                    train_rows.append(rec)
    else:
        for _code, group in sorted(rows_by_code.items()):
            rng.shuffle(group)
            if len(group) == 1:
                train_rows.extend(group)
            else:
                n_val = max(1, round(len(group) * val_fraction))
                n_val = min(n_val, len(group) - 1)
                valid_rows.extend(group[:n_val])
                train_rows.extend(group[n_val:])

    if max_unkn_train_fraction is not None and 0.0 < max_unkn_train_fraction < 1.0:
        non_unkn = [r for r in train_rows if r["meta"]["primary_code"] != "UNKN"]
        unkn = [r for r in train_rows if r["meta"]["primary_code"] == "UNKN"]
        max_unkn = int(len(non_unkn) * (max_unkn_train_fraction / (1.0 - max_unkn_train_fraction)))
        if len(unkn) > max_unkn:
            rng.shuffle(unkn)
            unkn = unkn[: max(1, max_unkn)]
        train_rows = non_unkn + unkn

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    def _write_split(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write_split(out / "train.jsonl", train_rows)
    _write_split(out / "valid.jsonl", valid_rows)

    return PrepareDatasetResult(
        total_valid=total,
        train_count=len(train_rows),
        valid_count=len(valid_rows),
        class_counts={k: len(v) for k, v in sorted(rows_by_code.items(), key=lambda kv: -len(kv[1]))},
        output_dir=out,
    )


def train_mlx_lora(
    data_dir: str | Path,
    output_path: str | Path,
    *,
    model: str = DEFAULT_MLX_MODEL,
    epochs: int | None = 2,
    iters: int | None = None,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 2,
    steps_per_eval: int = 60,
    val_batches: int = 15,
    clear_cache_gb: float = 4.0,
    max_memory_gb: float = 14.5,
    max_seq_length: int = 1024,
    seed: int = 42,
) -> Path:
    """Invoke `mlx_vlm.train` for memory-safe QLoRA SFT on Apple Silicon."""
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_vlm.train",
        "--task",
        "vlm",
        "--algorithm",
        "sft",
        "--train-type",
        "lora",
        "--model",
        model,
        "--data",
        str(Path(data_dir).resolve()),
        "--output-path",
        str(out.resolve()),
        "--batch-size",
        str(batch_size),
        "--gradient-accumulation-steps",
        str(grad_accum),
        "--learning-rate",
        str(learning_rate),
        "--lora-rank",
        str(lora_rank),
        "--lora-alpha",
        str(lora_alpha),
        "--grad-checkpoint",
        "--train-on-completions",
        "--max-seq-length",
        str(max_seq_length),
        "--clear-cache-threshold",
        str(int(clear_cache_gb * (1024 ** 3))),
        "--max-memory-gb",
        str(max_memory_gb),
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        str(steps_per_eval),
        "--val-batches",
        str(val_batches),
        "--seed",
        str(seed),
    ]
    if iters is not None:
        cmd.extend(["--iters", str(iters)])
    elif epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    subprocess.run(cmd, check=True)
    return out


@dataclass(slots=True)
class EvalResult:
    n_samples: int
    exact_accuracy: float
    group_accuracy: float
    unkn_precision: float
    unkn_recall: float
    elapsed_seconds: float
    photos_per_second: float
    top_confusions: list[tuple[str, str, int]]
    predictions: list[dict[str, Any]]


def evaluate_photo_classifier(
    valid_jsonl: str | Path,
    classifier: BasePhotoSubstrateClassifier,
    *,
    max_samples: int | None = None,
) -> EvalResult:
    """Evaluate any BasePhotoSubstrateClassifier on a prepared valid.jsonl split."""
    rows = [
        json.loads(line)
        for line in Path(valid_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_samples is not None:
        rows = rows[:max_samples]

    t0 = time.monotonic()
    exact_ok = 0
    group_ok = 0
    tp_unkn = fp_unkn = fn_unkn = 0
    confusions: Counter[tuple[str, str]] = Counter()
    preds: list[dict[str, Any]] = []

    for row in rows:
        img_path = row["images"][0]
        meta = row.get("meta") or {}
        true_code = parse_substrate_code(meta.get("primary_code"))
        species_name = meta.get("scientific_name")

        pred = classifier.classify_photo(img_path, species_name=species_name)
        p_code = pred.primary_code

        if p_code == true_code:
            exact_ok += 1
        else:
            confusions[(true_code.value, p_code.value)] += 1

        if p_code.group == true_code.group:
            group_ok += 1

        if true_code == SubstrateCode.UNKN and p_code == SubstrateCode.UNKN:
            tp_unkn += 1
        elif true_code != SubstrateCode.UNKN and p_code == SubstrateCode.UNKN:
            fp_unkn += 1
        elif true_code == SubstrateCode.UNKN and p_code != SubstrateCode.UNKN:
            fn_unkn += 1

        preds.append(
            {
                "photo_id": meta.get("photo_id"),
                "scientific_name": species_name,
                "true_code": true_code.value,
                "pred_code": p_code.value,
                "true_group": true_code.group.value,
                "pred_group": p_code.group.value,
                "confidence": pred.confidence,
                "rationale": pred.rationale,
            }
        )

    elapsed = max(0.001, time.monotonic() - t0)
    n = len(rows)
    unkn_prec = tp_unkn / (tp_unkn + fp_unkn) if (tp_unkn + fp_unkn) > 0 else 1.0
    unkn_rec = tp_unkn / (tp_unkn + fn_unkn) if (tp_unkn + fn_unkn) > 0 else 1.0

    return EvalResult(
        n_samples=n,
        exact_accuracy=round(exact_ok / n, 4) if n else 0.0,
        group_accuracy=round(group_ok / n, 4) if n else 0.0,
        unkn_precision=round(unkn_prec, 4),
        unkn_recall=round(unkn_rec, 4),
        elapsed_seconds=round(elapsed, 2),
        photos_per_second=round(n / elapsed, 2) if n else 0.0,
        top_confusions=[(t, p, c) for (t, p), c in confusions.most_common(10)],
        predictions=preds,
    )
