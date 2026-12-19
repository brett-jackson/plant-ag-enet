"""Fast, calibrated local two-head ML text substrate classifier (distilled from Helium labels).

Combines four complementary text representations into a lightweight two-head
calibrated scikit-learn classifier:
  1. Word n-grams (`1..3`, sublinear TF-IDF)
  2. Character n-grams (`3..5`, captures geology/edaphic stems & typos)
  3. Pretrained dense semantic embeddings (`BAAI/bge-small-en-v1.5`, 384-d on MPS/CPU)
  4. Domain regex-prior indicators (22-dim) + text-length/boilerplate meta features

Two calibrated heads:
  - Head 1 (binary): `has_substrate` (explicit site substrate present vs `UNKN`/boilerplate)
  - Head 2 (21-class): specific `SubstrateCode` + calibrated `secondary_code`

Runs 100% offline and scriptably at ~200–400 notes/sec with BGE embeddings on
Apple Silicon MPS (or ~10,000 notes/sec in TF-IDF-only mode).
"""

from __future__ import annotations

import inspect
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion

from plant_ag_enet.substrate.notes import NotesExtraction, NotesSubstrateExtractor
from plant_ag_enet.taxonomy import SubstrateCode

DEFAULT_TEXT_MODEL_PATH = Path("data/text_substrate/model.joblib")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
NON_UNKN_CODES: tuple[str, ...] = tuple(
    c.value for c in SubstrateCode if c != SubstrateCode.UNKN
)
_CODE_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(NON_UNKN_CODES)}

_EMBEDDER_CACHE: dict[str, Any] = {}
_CLASSIFIER_CACHE: dict[str, tuple[float, TextSubstrateClassifier]] = {}


def _make_logreg(*, inv_reg: float, max_iter: int = 2000) -> LogisticRegression:
    """Create a LogisticRegression compatible with scikit-learn 1.6 through 1.10+."""
    sig = inspect.signature(LogisticRegression.__init__)
    kwargs: dict[str, Any] = {
        "max_iter": max_iter,
        "class_weight": "balanced",
    }
    if "alpha" in sig.parameters:
        kwargs["alpha"] = 1.0 / inv_reg
    else:
        kwargs["C"] = inv_reg
    return LogisticRegression(**kwargs)


def _encode_bge(texts: list[str], model_id: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 64) -> np.ndarray:
    """Encode strings with cached `BAAI/bge-small-en-v1.5` (CLS pooling, L2 normalized)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    cached = _EMBEDDER_CACHE.get(model_id)
    if cached is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_id)
        enc = AutoModel.from_pretrained(model_id).to(device).eval()
        cached = (tok, enc, device)
        _EMBEDDER_CACHE[model_id] = cached
    else:
        tok, enc, device = cached

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            out = enc(**batch).last_hidden_state[:, 0]
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
            chunks.append(out.cpu().numpy().astype(np.float32))
    return np.vstack(chunks) if chunks else np.zeros((0, 384), dtype=np.float32)


def _text_meta_features(texts: list[str]) -> np.ndarray:
    """Compact structural features helping separate copy-pasted encyclopedia text from field notes."""
    out = np.zeros((len(texts), 4), dtype=np.float32)
    for i, t in enumerate(texts):
        n = len(t)
        out[i, 0] = np.log1p(n)
        out[i, 1] = t.count(".") / max(1.0, n / 100.0)
        out[i, 2] = 1.0 if n > 500 else 0.0
        low = t.lower()
        out[i, 3] = 1.0 if ("wikipedia" in low or "native to" in low or "is a species of" in low) else 0.0
    return out


class RegexPriorTransformer(BaseEstimator, TransformerMixin):
    """Extract a 22-dim sparse domain-prior vector from `NotesSubstrateExtractor`."""

    def fit(self, X: list[str], y: Any = None) -> RegexPriorTransformer:
        return self

    def transform(self, X: list[str]) -> sparse.csr_matrix:
        extractor = NotesSubstrateExtractor()
        n = len(X)
        mat = np.zeros((n, len(NON_UNKN_CODES) + 1), dtype=np.float32)
        for i, text in enumerate(X):
            res = extractor.extract(text)
            if res is None:
                mat[i, -1] = 1.0
            else:
                idx = _CODE_TO_IDX.get(res.primary_code.value)
                if idx is not None:
                    mat[i, idx] = float(res.confidence)
                if res.secondary_code is not None:
                    sidx = _CODE_TO_IDX.get(res.secondary_code.value)
                    if sidx is not None:
                        mat[i, sidx] = max(mat[i, sidx], 0.5)
        return sparse.csr_matrix(mat)


@dataclass(slots=True)
class TextTrainSummary:
    model_path: Path
    model_name: str
    n_train: int
    n_val: int
    exact_accuracy: float
    group_accuracy: float
    unkn_precision: float
    unkn_recall: float
    regex_exact_accuracy: float
    regex_group_accuracy: float
    high_conf_accuracy: float
    high_conf_coverage: float
    mean_conf_right: float
    mean_conf_wrong: float
    vis_threshold: float
    elapsed_seconds: float
    top_confusions: list[tuple[str, str, int]]


def _build_vectorizer(*, include_regex_prior: bool = True) -> FeatureUnion:
    transformers: list[tuple[str, Any]] = [
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 3),
                sublinear_tf=True,
                min_df=2,
                max_features=12_000,
                strip_accents="unicode",
                token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9'-]+\b",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=3,
                max_features=20_000,
                strip_accents="unicode",
            ),
        ),
    ]
    if include_regex_prior:
        transformers.append(("regex_prior", RegexPriorTransformer()))
    return FeatureUnion(transformers)


def _assemble_features(
    texts: list[str],
    vectorizer: FeatureUnion,
    *,
    fit: bool = False,
    embedding_model: str | None = None,
    embedding_weight: float = 1.5,
    include_meta: bool = True,
    precomputed_embeddings: np.ndarray | None = None,
) -> sparse.csr_matrix:
    X_sp = vectorizer.fit_transform(texts) if fit else vectorizer.transform(texts)
    blocks: list[sparse.csr_matrix] = [X_sp]
    if embedding_model:
        emb = precomputed_embeddings if precomputed_embeddings is not None else _encode_bge(texts, embedding_model)
        blocks.append(sparse.csr_matrix(emb * embedding_weight))
    if include_meta:
        meta = _text_meta_features(texts)
        blocks.append(sparse.csr_matrix(meta * 0.25))
    return sparse.hstack(blocks).tocsr()


def _group_of(code: str) -> str:
    try:
        return SubstrateCode(code).group.value
    except ValueError:
        return "UNKN"


class TextSubstrateClassifier:
    """Loaded two-head ML text substrate classifier."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.vectorizer: FeatureUnion = artifact["vectorizer"]
        self.head_vis: LogisticRegression = artifact["head_vis"]
        self.head_cls: LogisticRegression = artifact["head_cls"]
        self.vis_threshold: float = float(artifact.get("vis_threshold", 0.50))
        self.embedding_model: str | None = artifact.get("embedding_model")
        self.embedding_weight: float = float(artifact.get("embedding_weight", 1.5))
        self.include_meta: bool = bool(artifact.get("include_meta", False))
        self.classes: list[str] = list(self.head_cls.classes_)
        self.model_name: str = str(artifact.get("model_name", "text-ml-v1"))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TEXT_MODEL_PATH) -> TextSubstrateClassifier:
        p = Path(path).resolve()
        mtime = p.stat().st_mtime
        cached = _CLASSIFIER_CACHE.get(str(p))
        if cached is not None and cached[0] == mtime:
            return cached[1]
        inst = cls(joblib.load(p))
        _CLASSIFIER_CACHE[str(p)] = (mtime, inst)
        return inst

    def _transform(self, texts: list[str]) -> sparse.csr_matrix:
        return _assemble_features(
            texts,
            self.vectorizer,
            fit=False,
            embedding_model=self.embedding_model,
            embedding_weight=self.embedding_weight,
            include_meta=self.include_meta,
        )

    def predict_batch(self, texts: list[str]) -> list[NotesExtraction | None]:
        """Classify a batch of habitat/note strings, returning `None` for UNKN."""
        if not texts:
            return []
        X = self._transform(texts)
        p_vis = self.head_vis.predict_proba(X)[:, 1]
        p_cls_mat = self.head_cls.predict_proba(X)

        out: list[NotesExtraction | None] = []
        for i, text in enumerate(texts):
            pv = float(p_vis[i])
            if pv < self.vis_threshold:
                out.append(None)
                continue
            probs = p_cls_mat[i]
            order = np.argsort(probs)[::-1]
            top1_idx = int(order[0])
            top1_code = SubstrateCode(self.classes[top1_idx])
            top1_prob = float(probs[top1_idx])

            sec_code: SubstrateCode | None = None
            if len(order) > 1 and float(probs[int(order[1])]) >= 0.18:
                cand = SubstrateCode(self.classes[int(order[1])])
                if cand != top1_code:
                    sec_code = cand

            conf = round(max(0.05, min(0.99, pv * top1_prob)), 3)
            snippet = " ".join(text.split())[:160]
            out.append(
                NotesExtraction(
                    primary_code=top1_code,
                    secondary_code=sec_code,
                    confidence=conf,
                    evidence_text=snippet,
                )
            )
        return out

    def predict_batch_raw(self, texts: list[str]) -> list[tuple[str, str | None, float]]:
        """Predict `(code, secondary_code, confidence)` including explicit `'UNKN'`."""
        if not texts:
            return []
        X = self._transform(texts)
        p_vis = self.head_vis.predict_proba(X)[:, 1]
        p_cls_mat = self.head_cls.predict_proba(X)

        out: list[tuple[str, str | None, float]] = []
        for i in range(len(texts)):
            pv = float(p_vis[i])
            if pv < self.vis_threshold:
                out.append(("UNKN", None, round(1.0 - pv, 4)))
                continue
            probs = p_cls_mat[i]
            order = np.argsort(probs)[::-1]
            c1 = str(self.classes[int(order[0])])
            p1 = float(probs[int(order[0])])
            c2 = (
                str(self.classes[int(order[1])])
                if (len(order) > 1 and float(probs[int(order[1])]) >= 0.18)
                else None
            )
            out.append((c1, c2, round(pv * p1, 4)))
        return out


def train_text_classifier(
    labels_jsonl: Path,
    *,
    output_dir: Path = Path("data/text_substrate"),
    val_fraction: float = 0.2,
    include_regex_prior: bool = True,
    use_embeddings: bool = True,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    seed: int = 42,
) -> TextTrainSummary:
    """Train and evaluate the two-head text substrate classifier on Helium-labeled notes."""
    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    valid_codes = {c.value for c in SubstrateCode}
    with labels_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            code = str(rec.get("substrate_code") or "").strip().upper()
            text = str(rec.get("combined_text") or "").strip()
            if code in valid_codes and text:
                rows.append({"text": text, "code": code})

    if len(rows) < 30:
        raise ValueError(f"Need at least 30 labeled notes to train, found {len(rows)}")

    texts = [r["text"] for r in rows]
    labels = [r["code"] for r in rows]

    counts = Counter(labels)
    strat_labels = [lbl if counts[lbl] >= 2 else "__RARE__" for lbl in labels]
    if Counter(strat_labels).get("__RARE__", 0) < 2:
        strat_labels = [lbl if counts[lbl] >= 2 else labels[0] for lbl in labels]

    idx_all = np.arange(len(rows))
    train_idx, val_idx = train_test_split(
        idx_all,
        test_size=val_fraction,
        random_state=seed,
        stratify=strat_labels,
    )

    tr_texts = [texts[i] for i in train_idx]
    tr_labels = [labels[i] for i in train_idx]
    va_texts = [texts[i] for i in val_idx]
    va_labels = [labels[i] for i in val_idx]

    active_emb_model: str | None = embedding_model if use_embeddings else None
    all_embs = _encode_bge(texts, active_emb_model) if active_emb_model else None

    vec = _build_vectorizer(include_regex_prior=include_regex_prior)
    X_tr = _assemble_features(
        tr_texts,
        vec,
        fit=True,
        embedding_model=active_emb_model,
        precomputed_embeddings=(all_embs[train_idx] if all_embs is not None else None),
    )

    # Head 1: binary visibility (non-UNKN vs UNKN) — tune C + threshold via 5-fold CV on train
    y_tr_vis = np.array([0 if c == "UNKN" else 1 for c in tr_labels], dtype=int)
    n_vis_splits = min(5, max(2, int(min(np.sum(y_tr_vis == 0), np.sum(y_tr_vis == 1)))))
    skf = StratifiedKFold(n_splits=n_vis_splits, shuffle=True, random_state=seed)
    best_vis_c = 2.0
    best_vis_score = -1.0
    best_oof = np.zeros(len(tr_labels), dtype=np.float64)
    for c_cand in (0.5, 1.0, 2.0, 4.0, 8.0):
        oof = np.zeros(len(tr_labels), dtype=np.float64)
        for f_tr, f_va in skf.split(X_tr, y_tr_vis):
            m = _make_logreg(inv_reg=c_cand)
            m.fit(X_tr[f_tr], y_tr_vis[f_tr])
            oof[f_va] = m.predict_proba(X_tr[f_va])[:, 1]
        acc = float(np.mean((oof >= 0.5).astype(int) == y_tr_vis))
        if acc > best_vis_score:
            best_vis_score = acc
            best_vis_c = c_cand
            best_oof = oof

    best_thr = 0.50
    best_thr_acc = -1.0
    for thr in np.linspace(0.32, 0.68, 19):
        acc = float(np.mean((best_oof >= thr).astype(int) == y_tr_vis))
        if acc > best_thr_acc:
            best_thr_acc = acc
            best_thr = float(round(thr, 3))

    head_vis = _make_logreg(inv_reg=best_vis_c)
    head_vis.fit(X_tr, y_tr_vis)

    # Head 2: 21-class substrate classifier on non-UNKN train rows — tune C via CV
    vis_mask = [i for i, c in enumerate(tr_labels) if c != "UNKN"]
    X_tr_cls = X_tr[vis_mask]
    y_tr_cls = np.array([tr_labels[i] for i in vis_mask])
    cls_counts = Counter(y_tr_cls)
    best_cls_c = 4.0
    eligible_splits = [n for n in (5, 4, 3, 2) if sum(1 for v in cls_counts.values() if v >= n) >= 3]
    if eligible_splits:
        n_splits = eligible_splits[0]
        cv_idx = [i for i, y in enumerate(y_tr_cls) if cls_counts[y] >= n_splits]
        if len(cv_idx) >= 20:
            X_cv = X_tr_cls[cv_idx]
            y_cv = y_tr_cls[cv_idx]
            skf2 = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            best_cls_acc = -1.0
            for c_cand in (1.0, 2.0, 4.0, 8.0, 16.0):
                preds = np.empty(len(y_cv), dtype=object)
                for f_tr, f_va in skf2.split(X_cv, y_cv):
                    m = _make_logreg(inv_reg=c_cand)
                    m.fit(X_cv[f_tr], y_cv[f_tr])
                    preds[f_va] = m.predict(X_cv[f_va])
                acc = float(np.mean(preds == y_cv))
                if acc > best_cls_acc:
                    best_cls_acc = acc
                    best_cls_c = c_cand

    head_cls = _make_logreg(inv_reg=best_cls_c)
    head_cls.fit(X_tr_cls, y_tr_cls)

    model_label = "text-ml:bge+tfidf" if active_emb_model else "text-ml:tfidf"

    # Evaluate on held-out validation split (reusing precomputed embeddings for speed)
    X_va = _assemble_features(
        va_texts,
        vec,
        fit=False,
        embedding_model=active_emb_model,
        precomputed_embeddings=(all_embs[val_idx] if all_embs is not None else None),
    )
    p_vis_va = head_vis.predict_proba(X_va)[:, 1]
    p_cls_va = head_cls.predict_proba(X_va)

    exact_ok = 0
    group_ok = 0
    tp_u = fp_u = fn_u = 0
    conf_right: list[float] = []
    conf_wrong: list[float] = []
    hi_ok = hi_n = 0
    confusions: Counter[tuple[str, str]] = Counter()

    for i, truth in enumerate(va_labels):
        pv = float(p_vis_va[i])
        if pv < best_thr:
            pred = "UNKN"
            conf = 1.0 - pv
        else:
            j = int(np.argmax(p_cls_va[i]))
            pred = str(head_cls.classes_[j])
            conf = pv * float(p_cls_va[i][j])

        if pred == truth:
            exact_ok += 1
            conf_right.append(conf)
        else:
            conf_wrong.append(conf)
            confusions[(truth, pred)] += 1
        if _group_of(pred) == _group_of(truth):
            group_ok += 1
        if pred == "UNKN" and truth == "UNKN":
            tp_u += 1
        elif pred == "UNKN" and truth != "UNKN":
            fp_u += 1
        elif pred != "UNKN" and truth == "UNKN":
            fn_u += 1
        if conf >= 0.60:
            hi_n += 1
            if pred == truth:
                hi_ok += 1

    # Compare head-to-head with regex baseline on exact same validation split
    regex = NotesSubstrateExtractor()
    rx_exact = 0
    rx_group = 0
    for truth, text in zip(va_labels, va_texts, strict=True):
        r = regex.extract(text)
        r_code = r.primary_code.value if r else "UNKN"
        if r_code == truth:
            rx_exact += 1
        if _group_of(r_code) == _group_of(truth):
            rx_group += 1

    # Refit final production model on 100% of labeled data using tuned hyperparams
    vec_full = _build_vectorizer(include_regex_prior=include_regex_prior)
    X_full = _assemble_features(
        texts,
        vec_full,
        fit=True,
        embedding_model=active_emb_model,
        precomputed_embeddings=all_embs,
    )
    y_full_vis = np.array([0 if c == "UNKN" else 1 for c in labels], dtype=int)
    head_vis_full = _make_logreg(inv_reg=best_vis_c)
    head_vis_full.fit(X_full, y_full_vis)

    full_vis_mask = [i for i, c in enumerate(labels) if c != "UNKN"]
    head_cls_full = _make_logreg(inv_reg=best_cls_c)
    head_cls_full.fit(X_full[full_vis_mask], np.array([labels[i] for i in full_vis_mask]))

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(
        {
            "vectorizer": vec_full,
            "head_vis": head_vis_full,
            "head_cls": head_cls_full,
            "vis_threshold": best_thr,
            "embedding_model": active_emb_model,
            "embedding_weight": 1.5,
            "include_meta": True,
            "model_name": model_label,
            "n_trained": len(rows),
            "val_exact_accuracy": exact_ok / len(va_labels),
            "val_group_accuracy": group_ok / len(va_labels),
        },
        model_path,
    )

    n_val = len(va_labels)
    unkn_prec = tp_u / (tp_u + fp_u) if (tp_u + fp_u) > 0 else 0.0
    unkn_rec = tp_u / (tp_u + fn_u) if (tp_u + fn_u) > 0 else 0.0
    return TextTrainSummary(
        model_path=model_path,
        model_name=model_label,
        n_train=len(tr_labels),
        n_val=n_val,
        exact_accuracy=exact_ok / n_val,
        group_accuracy=group_ok / n_val,
        unkn_precision=unkn_prec,
        unkn_recall=unkn_rec,
        regex_exact_accuracy=rx_exact / n_val,
        regex_group_accuracy=rx_group / n_val,
        high_conf_accuracy=(hi_ok / hi_n) if hi_n > 0 else 0.0,
        high_conf_coverage=hi_n / n_val,
        mean_conf_right=float(np.mean(conf_right)) if conf_right else 0.0,
        mean_conf_wrong=float(np.mean(conf_wrong)) if conf_wrong else 0.0,
        vis_threshold=best_thr,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        top_confusions=[(t, p, c) for (t, p), c in confusions.most_common(10)],
    )
