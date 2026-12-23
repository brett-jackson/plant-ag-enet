"""Fast two-head pretrained vision classifier (ConvNeXt-Small / ConvNeXt+DINOv2) for photo substrates.

Uses frozen pretrained image embeddings with two regularized logistic regression heads:
  - Head 1 (binary): `P(substrate_visible | image)` (`1 - P(UNKN)`)
  - Head 2 (multinomial): `P(substrate_code | substrate_visible, image)`

Provides:
  - ~60–85 photos/sec inference on Apple Silicon MPS (100x+ faster than 3B VLM)
  - Calibrated probabilities for targeted active-learning review (`p < 0.60`)
  - ~5–15 second retraining when new Helium/human labels are added
  - Parallel HTTP downloading + batched GPU inference for classifying thousands of DB photos
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import PENDING_PHOTO, Database, clear_pending_bits, utc_now_iso
from plant_ag_enet.substrate.vision import (
    BasePhotoSubstrateClassifier,
    SubstrateClassification,
)
from plant_ag_enet.taxonomy import SubstrateCode, parse_substrate_code

logger = logging.getLogger(__name__)

SUPPORTED_BACKBONES: tuple[str, ...] = ("convnext", "convnext+dinov2")
DEFAULT_CNN_MODEL_PATH = Path("data/cnn_substrate/model.joblib")


def _require_cnn_deps() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import joblib  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
        from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
        from sklearn.preprocessing import normalize  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "CNN substrate classification requires `torch`, `torchvision`, `scikit-learn`, and `pillow`. "
            "Install with: pip install 'plant-ag-enet[cnn]'"
        ) from exc
    return (torch, Image, joblib, LogisticRegression, normalize)


def _select_device(torch_mod: Any) -> Any:
    if torch_mod.backends.mps.is_available():
        return torch_mod.device("mps")
    if torch_mod.cuda.is_available():
        return torch_mod.device("cuda")
    return torch_mod.device("cpu")


class _BackboneExtractor:
    """Frozen pretrained feature extractor (ConvNeXt-Small, optionally + DINOv2-Base)."""

    def __init__(self, backbone: str = "convnext", *, use_fp16: bool | None = None) -> None:
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}")
        torch, _Image, _joblib, _LR, normalize = _require_cnn_deps()
        from torchvision import models  # type: ignore[import-not-found]

        self.backbone = backbone
        self._torch = torch
        self._normalize = normalize
        self.device = _select_device(torch)
        self.use_fp16 = (
            self.device.type in ("mps", "cuda") if use_fp16 is None else bool(use_fp16)
        )
        self._dtype = torch.float16 if self.use_fp16 else torch.float32

        # Always load ConvNeXt-Small (768-d)
        weights = models.ConvNeXt_Small_Weights.DEFAULT
        self._cnn_tf = weights.transforms()
        cnn = models.convnext_small(weights=weights)
        cnn.classifier = torch.nn.Sequential(cnn.classifier[0], cnn.classifier[1])
        self._cnn = cnn.eval().to(self.device)
        if self.use_fp16:
            self._cnn = self._cnn.half()

        # Optionally load DINOv2-Base (768-d) for sharper visibility & calibration
        self._dino_proc = None
        self._dino_model = None
        if backbone == "convnext+dinov2":
            from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

            self._dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            self._dino_model = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(self.device)
            if self.use_fp16:
                self._dino_model = self._dino_model.half()

        # Persistent CPU worker pool for parallel PIL resize/tensor normalization overlapping MPS GPU
        self._prep_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="cnn-prep")

    def embed_pil_images(
        self,
        images: list[Any],
        *,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(head1_features, head2_features)` L2-normalized per backbone.

        For `convnext`: both are 768-d ConvNeXt embeddings.
        For `convnext+dinov2`: head1 uses 1536-d concatenated [ConvNeXt, DINOv2] for
        strongest visibility separation; head2 uses 768-d ConvNeXt (or full 1536-d
        when `head2_use_concat=True` at larger sample sizes).
        """
        torch = self._torch
        use_parallel_prep = len(images) >= 8

        # Pre-kick DINOv2 CPU preprocessing in parallel so it overlaps with ConvNeXt MPS execution
        dino_bs = min(64 if self.use_fp16 else 16, batch_size)
        dino_futures: list[Any] = []
        if self._dino_model is not None and self._dino_proc is not None and use_parallel_prep:
            for i in range(0, len(images), dino_bs):
                sl = images[i : i + dino_bs]
                dino_futures.append(
                    self._prep_pool.submit(self._dino_proc, images=sl, return_tensors="pt")
                )

        if use_parallel_prep:
            cnn_tensors = list(self._prep_pool.map(self._cnn_tf, images))
        else:
            cnn_tensors = [self._cnn_tf(img) for img in images]

        cnn_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(cnn_tensors), batch_size):
                batch = torch.stack(cnn_tensors[i : i + batch_size]).to(
                    self.device, dtype=self._dtype
                )
                cnn_chunks.append(self._cnn(batch).float().cpu().numpy())
        cnn_emb = self._normalize(np.vstack(cnn_chunks).astype(np.float32))

        if self._dino_model is None or self._dino_proc is None:
            return (cnn_emb, cnn_emb)

        dino_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            if dino_futures:
                for fut in dino_futures:
                    inp = fut.result()
                    inp = {
                        k: (
                            v.to(self.device, dtype=self._dtype)
                            if v.is_floating_point()
                            else v.to(self.device)
                        )
                        for k, v in inp.items()
                    }
                    out = self._dino_model(**inp).last_hidden_state[:, 0]
                    dino_chunks.append(out.float().cpu().numpy())
            else:
                for i in range(0, len(images), dino_bs):
                    inp = self._dino_proc(images=images[i : i + dino_bs], return_tensors="pt")
                    inp = {
                        k: (
                            v.to(self.device, dtype=self._dtype)
                            if v.is_floating_point()
                            else v.to(self.device)
                        )
                        for k, v in inp.items()
                    }
                    out = self._dino_model(**inp).last_hidden_state[:, 0]
                    dino_chunks.append(out.float().cpu().numpy())
        dino_emb = self._normalize(np.vstack(dino_chunks).astype(np.float32))
        concat_emb = np.hstack([cnn_emb, dino_emb])
        return (concat_emb, cnn_emb)


_PERMANENT_HTTP_STATUSES = frozenset({400, 401, 403, 404, 410, 451})
_TLS_SESSIONS = threading.local()


def _get_thread_session() -> requests.Session:
    sess = getattr(_TLS_SESSIONS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS_SESSIONS.session = sess
    return sess


def _fetch_pil_image(url_or_path: str, timeout: int = 20) -> tuple[Any | None, str | None]:
    """Download/open a photo as RGB PIL Image, distinguishing permanent vs transient errors.

    Returns:
        `(pil_image, permanent_error_reason)` where `permanent_error_reason` is non-None
        only for unrecoverable failures (HTTP 400/401/403/404/410/451, missing local file,
        or corrupt/unreadable image bytes) so batch runners can mark them UNKN once instead
        of infinitely retrying dead URLs.
    """
    _torch, Image, _joblib, _LR, _norm = _require_cnn_deps()
    try:
        if url_or_path.startswith(("http://", "https://")):
            sess = _get_thread_session()
            resp = sess.get(url_or_path, timeout=timeout)
            if resp.status_code in _PERMANENT_HTTP_STATUSES:
                return (None, f"HTTP {resp.status_code}")
            resp.raise_for_status()
            try:
                with Image.open(io.BytesIO(resp.content)) as im:
                    return (im.convert("RGB"), None)
            except Exception as exc:  # noqa: BLE001
                return (None, f"unreadable_image:{type(exc).__name__}")
        p = Path(url_or_path)
        if not p.exists():
            return (None, "file_not_found")
        try:
            with Image.open(p) as im:
                return (im.convert("RGB"), None)
        except Exception as exc:  # noqa: BLE001
            return (None, f"unreadable_image:{type(exc).__name__}")
    except requests.RequestException:
        return (None, None)
    except Exception:  # noqa: BLE001
        return (None, None)


def _load_pil_image(url_or_path: str, timeout: int = 20) -> Any | None:
    img, _err = _fetch_pil_image(url_or_path, timeout=timeout)
    return img


def _make_logistic_regression(lr_cls: Any, *, inv_reg: float) -> Any:
    """Construct L2 LogisticRegression cleanly across scikit-learn <1.10 and >=1.10."""
    params = lr_cls.__init__.__code__.co_varnames
    if "alpha" in params:
        return lr_cls(alpha=1.0 / inv_reg, max_iter=1000)
    return lr_cls(C=inv_reg, max_iter=1000)


@dataclass(slots=True)
class TrainCnnResult:
    model_path: Path
    backbone: str
    train_count: int
    valid_count: int
    exact_accuracy: float
    group_accuracy: float
    unkn_precision: float
    unkn_recall: float
    acc_at_p60: float
    n_at_p60: int
    mean_conf_right: float
    mean_conf_wrong: float
    elapsed_seconds: float


def train_cnn_classifier(
    labels_jsonl: str | Path,
    output_dir: str | Path,
    *,
    backbone: str = "convnext",
    val_fraction: float = 0.2,
    fixed_valid_jsonl: str | Path | None = None,
    vis_threshold: float = 0.50,
    seed: int = 42,
) -> TrainCnnResult:
    """Train two-head CNN substrate classifier from teacher_labels.jsonl and persist `model.joblib`."""
    _torch, Image, joblib, LogisticRegression, _norm = _require_cnn_deps()
    t0 = time.monotonic()

    src = Path(labels_jsonl)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        img_p = raw.get("image_path")
        if not img_p or not Path(img_p).exists():
            continue
        pid = int(raw.get("photo_id", len(rows)))
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        rows.append(
            {
                "photo_id": pid,
                "image_path": str(Path(img_p).resolve()),
                "primary_code": parse_substrate_code(raw.get("primary_code")).value,
            }
        )

    if len(rows) < 10:
        raise ValueError(f"Need at least 10 valid labeled images to train CNN (got {len(rows)}).")

    # Split into train / valid
    if fixed_valid_jsonl is not None and Path(fixed_valid_jsonl).exists():
        v_ids = {
            int(json.loads(line)["meta"]["photo_id"])
            for line in Path(fixed_valid_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        train_rows = [r for r in rows if r["photo_id"] not in v_ids]
        val_rows = [r for r in rows if r["photo_id"] in v_ids]
    else:
        import random
        from collections import defaultdict

        rng = random.Random(seed)
        by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_code[r["primary_code"]].append(r)
        train_rows, val_rows = [], []
        for grp in by_code.values():
            rng.shuffle(grp)
            if len(grp) == 1:
                train_rows.extend(grp)
            else:
                nv = min(len(grp) - 1, max(1, round(len(grp) * val_fraction)))
                val_rows.extend(grp[:nv])
                train_rows.extend(grp[nv:])

    extractor = _BackboneExtractor(backbone=backbone)

    tr_imgs = [Image.open(r["image_path"]).convert("RGB") for r in train_rows]
    va_imgs = [Image.open(r["image_path"]).convert("RGB") for r in val_rows]

    X1_tr, X2_tr = extractor.embed_pil_images(tr_imgs)
    X1_va, X2_va = extractor.embed_pil_images(va_imgs)

    y_tr = np.array([r["primary_code"] for r in train_rows])
    y_va = np.array([r["primary_code"] for r in val_rows])
    y_va_grp = np.array([parse_substrate_code(c).group.value for c in y_va])

    # Head 1: binary visibility (substrate visible vs UNKN)
    clf_vis = _make_logistic_regression(LogisticRegression, inv_reg=1.5)
    clf_vis.fit(X1_tr, (y_tr != "UNKN").astype(int))

    # Head 2: substrate class conditioned on visible
    # Use full concat for Head 2 once >= 350 visible training samples exist; else 768-d ConvNeXt
    vis_mask = y_tr != "UNKN"
    head2_use_concat = backbone == "convnext+dinov2" and int(np.sum(vis_mask)) >= 350
    X2_tr_eff = X1_tr if head2_use_concat else X2_tr
    X2_va_eff = X1_va if head2_use_concat else X2_va

    clf_sub = _make_logistic_regression(LogisticRegression, inv_reg=3.0)
    clf_sub.fit(X2_tr_eff[vis_mask], y_tr[vis_mask])

    # Evaluate on held-out validation split
    p_vis = clf_vis.predict_proba(X1_va)[:, 1]
    p_sub = clf_sub.predict_proba(X2_va_eff)
    preds, confs = [], []
    for i in range(len(val_rows)):
        if p_vis[i] < vis_threshold:
            preds.append("UNKN")
            confs.append(float(1.0 - p_vis[i]))
        else:
            j = int(np.argmax(p_sub[i]))
            preds.append(str(clf_sub.classes_[j]))
            confs.append(float(p_vis[i] * p_sub[i, j]))

    preds_arr = np.array(preds)
    confs_arr = np.array(confs)
    pgrp_arr = np.array([parse_substrate_code(c).group.value for c in preds_arr])

    exact_acc = float(np.mean(preds_arr == y_va)) if len(y_va) else 0.0
    group_acc = float(np.mean(pgrp_arr == y_va_grp)) if len(y_va) else 0.0
    tp_u = int(np.sum((y_va == "UNKN") & (preds_arr == "UNKN")))
    fp_u = int(np.sum((y_va != "UNKN") & (preds_arr == "UNKN")))
    fn_u = int(np.sum((y_va == "UNKN") & (preds_arr != "UNKN")))
    u_prec = tp_u / (tp_u + fp_u) if (tp_u + fp_u) else 1.0
    u_rec = tp_u / (tp_u + fn_u) if (tp_u + fn_u) else 1.0

    right_c = confs_arr[preds_arr == y_va]
    wrong_c = confs_arr[preds_arr != y_va]
    hi60 = confs_arr >= 0.60
    acc60 = float(np.mean(preds_arr[hi60] == y_va[hi60])) if np.any(hi60) else 0.0

    # Retrain final heads on ALL labeled rows? Keep train-only or option: save train-fitted heads
    # plus train metrics so held-out eval remains honest; users can retrain on full data anytime.
    model_path = out / "model.joblib"
    artifact = {
        "version": 1,
        "backbone": backbone,
        "head2_use_concat": head2_use_concat,
        "vis_threshold": float(vis_threshold),
        "clf_vis": clf_vis,
        "clf_sub": clf_sub,
        "trained_at": utc_now_iso(),
        "train_count": len(train_rows),
        "valid_count": len(val_rows),
    }
    joblib.dump(artifact, model_path)

    elapsed = round(time.monotonic() - t0, 2)
    metrics = {
        "backbone": backbone,
        "head2_use_concat": head2_use_concat,
        "vis_threshold": vis_threshold,
        "train_count": len(train_rows),
        "valid_count": len(val_rows),
        "exact_accuracy": round(exact_acc, 4),
        "group_accuracy": round(group_acc, 4),
        "unkn_precision": round(u_prec, 4),
        "unkn_recall": round(u_rec, 4),
        "acc_at_p60": round(acc60, 4),
        "n_at_p60": int(np.sum(hi60)),
        "mean_conf_right": round(float(right_c.mean()), 4) if right_c.size else 0.0,
        "mean_conf_wrong": round(float(wrong_c.mean()), 4) if wrong_c.size else 0.0,
        "elapsed_seconds": elapsed,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    return TrainCnnResult(
        model_path=model_path,
        backbone=backbone,
        train_count=len(train_rows),
        valid_count=len(val_rows),
        exact_accuracy=metrics["exact_accuracy"],
        group_accuracy=metrics["group_accuracy"],
        unkn_precision=metrics["unkn_precision"],
        unkn_recall=metrics["unkn_recall"],
        acc_at_p60=metrics["acc_at_p60"],
        n_at_p60=metrics["n_at_p60"],
        mean_conf_right=metrics["mean_conf_right"],
        mean_conf_wrong=metrics["mean_conf_wrong"],
        elapsed_seconds=elapsed,
    )


class ConvNeXtSubstrateClassifier(BasePhotoSubstrateClassifier):
    """Pluggable two-head ConvNeXt (+ optional DINOv2) substrate classifier."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CNN_MODEL_PATH,
        *,
        use_fp16: bool | None = None,
    ) -> None:
        _torch, _Image, joblib, _LR, _norm = _require_cnn_deps()
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(
                f"CNN model artifact not found at {p}. Train one first with: plant-ag-enet train-cnn"
            )
        art = joblib.load(p)
        self.model_path = p
        self.backbone: str = art["backbone"]
        self.head2_use_concat: bool = bool(art.get("head2_use_concat", False))
        self.vis_threshold: float = float(art.get("vis_threshold", 0.50))
        self._clf_vis = art["clf_vis"]
        self._clf_sub = art["clf_sub"]
        self._extractor = _BackboneExtractor(backbone=self.backbone, use_fp16=use_fp16)
        self.model_name = f"cnn:{self.backbone}"

    def predict_pil_batch(self, images: list[Any], *, batch_size: int = 32) -> list[SubstrateClassification]:
        """Fast batched MPS/GPU inference returning calibrated SubstrateClassifications."""
        if not images:
            return []
        X1, X2 = self._extractor.embed_pil_images(images, batch_size=batch_size)
        X2_eff = X1 if self.head2_use_concat else X2
        p_vis = self._clf_vis.predict_proba(X1)[:, 1]
        p_sub = self._clf_sub.predict_proba(X2_eff)
        classes = self._clf_sub.classes_

        results: list[SubstrateClassification] = []
        for i in range(len(images)):
            pv = float(p_vis[i])
            if pv < self.vis_threshold:
                conf = round(1.0 - pv, 4)
                results.append(
                    SubstrateClassification(
                        primary_code=SubstrateCode.UNKN,
                        secondary_code=None,
                        confidence=conf,
                        rationale=f"p_vis={pv:.2f} < {self.vis_threshold:.2f} (substrate not clearly visible)",
                        model_name=self.model_name,
                    )
                )
            else:
                order = np.argsort(p_sub[i])[::-1]
                top1_idx = int(order[0])
                top1_code = parse_substrate_code(str(classes[top1_idx]))
                top1_p = float(p_sub[i, top1_idx])
                joint_conf = round(pv * top1_p, 4)

                sec_code: SubstrateCode | None = None
                sec_note = ""
                if len(order) > 1:
                    top2_idx = int(order[1])
                    top2_p = float(p_sub[i, top2_idx])
                    top2_code = parse_substrate_code(str(classes[top2_idx]))
                    if top2_p >= 0.20 and top2_code not in (SubstrateCode.UNKN, top1_code):
                        sec_code = top2_code
                    sec_note = f", {top2_code.value}({top2_p:.2f})"

                results.append(
                    SubstrateClassification(
                        primary_code=top1_code,
                        secondary_code=sec_code,
                        confidence=joint_conf,
                        rationale=f"p_vis={pv:.2f} | top: {top1_code.value}({top1_p:.2f}){sec_note}",
                        model_name=self.model_name,
                    )
                )
        return results

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        img = _load_pil_image(photo_url)
        if img is None:
            return SubstrateClassification(
                primary_code=SubstrateCode.UNKN,
                secondary_code=None,
                confidence=0.0,
                rationale="Image download/decode failed.",
                model_name=self.model_name,
            )
        return self.predict_pil_batch([img], batch_size=1)[0]


def classify_photos_cnn_batch(
    db: Database,
    classifier: ConvNeXtSubstrateClassifier,
    *,
    limit: int = 5000,
    first_photo_only: bool = True,
    reclassify: bool = False,
    download_workers: int = 24,
    gpu_batch_size: int = 64,
) -> tuple[int, int]:
    """High-throughput batched photo classification (double-buffered HTTP prefetch + MPS/GPU fp16)."""
    idx_filter = "AND p.photo_index = 0" if first_photo_only else ""
    reclass_filter = "" if reclassify else """
        AND NOT EXISTS (
            SELECT 1 FROM observation_substrates s
            WHERE s.inat_id = p.inat_id
              AND s.source = 'photo_vision'
              AND s.photo_id = p.photo_id
        )
    """
    with db.read_session() as conn:
        if not reclassify and first_photo_only:
            rows = conn.execute(
                f"""
                SELECT p.photo_id, p.inat_id,
                       COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url
                FROM observations o
                INNER JOIN observation_photos p ON p.inat_id = o.inat_id AND p.photo_index = 0
                WHERE o.pending_mask IS NOT NULL AND (o.pending_mask & 8) != 0
                  AND COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
                  {reclass_filter}
                ORDER BY o.inat_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT p.photo_id, p.inat_id,
                       COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url
                FROM observation_photos p
                WHERE COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
                {idx_filter}
                {reclass_filter}
                ORDER BY p.inat_id ASC, p.photo_index ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    attempted = len(rows)
    if not rows:
        return (0, 0)

    succeeded = 0
    # 64-photo chunks give crisp double-buffering overlap even on 200-obs batches
    chunk_size = max(gpu_batch_size * 2, 64)
    chunks = [rows[start : start + chunk_size] for start in range(0, len(rows), chunk_size)]

    def _download_chunk(chunk_rows: list[Any], pool: ThreadPoolExecutor) -> list[tuple[Any | None, str | None]]:
        urls = [r["photo_url"] for r in chunk_rows]
        return list(pool.map(_fetch_pil_image, urls))

    with (
        ThreadPoolExecutor(max_workers=max(1, download_workers)) as dl_pool,
        ThreadPoolExecutor(max_workers=1) as prefetch_coord,
    ):
        next_future = prefetch_coord.submit(_download_chunk, chunks[0], dl_pool)

        for idx, chunk in enumerate(chunks):
            fetched = next_future.result()
            # Immediately kick off chunk N+1 downloads while MPS GPU + SQLite process chunk N
            if idx + 1 < len(chunks):
                next_future = prefetch_coord.submit(_download_chunk, chunks[idx + 1], dl_pool)

            valid_pairs = [(r, im) for r, (im, _err) in zip(chunk, fetched) if im is not None]
            perm_failed = [(r, err) for r, (im, err) in zip(chunk, fetched) if im is None and err is not None]

            now = utc_now_iso()
            db_rows: list[tuple[Any, ...]] = []
            if valid_pairs:
                preds = classifier.predict_pil_batch(
                    [im for _, im in valid_pairs], batch_size=gpu_batch_size
                )
                for (r, _), pred in zip(valid_pairs, preds):
                    db_rows.append(
                        (
                            int(r["inat_id"]),
                            pred.primary_code.value,
                            pred.primary_code.group.value,
                            pred.secondary_code.value if pred.secondary_code else None,
                            pred.confidence,
                            pred.model_name,
                            pred.rationale,
                            int(r["photo_id"]),
                            now,
                        )
                    )
                succeeded += len(valid_pairs)

            # Persist permanent URL/decode failures as UNKN (conf=0.0) so they are not infinitely retried
            for r, err_reason in perm_failed:
                db_rows.append(
                    (
                        int(r["inat_id"]),
                        SubstrateCode.UNKN.value,
                        SubstrateCode.UNKN.group.value,
                        None,
                        0.0,
                        classifier.model_name,
                        f"Photo permanently unavailable ({err_reason})",
                        int(r["photo_id"]),
                        now,
                    )
                )

            if db_rows:
                with db.session() as conn:
                    conn.executemany(
                        """
                        INSERT INTO observation_substrates (
                            inat_id, source, substrate_code, substrate_group,
                            secondary_code, confidence, model_name, evidence_text,
                            photo_id, classified_at
                        )
                        VALUES (?, 'photo_vision', ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(inat_id, source, photo_id) DO UPDATE SET
                            substrate_code = excluded.substrate_code,
                            substrate_group = excluded.substrate_group,
                            secondary_code = excluded.secondary_code,
                            confidence = excluded.confidence,
                            model_name = excluded.model_name,
                            evidence_text = excluded.evidence_text,
                            classified_at = excluded.classified_at
                        """,
                        db_rows,
                    )
                    clear_pending_bits(conn, [int(r[0]) for r in db_rows], PENDING_PHOTO)

    return (attempted, succeeded)
