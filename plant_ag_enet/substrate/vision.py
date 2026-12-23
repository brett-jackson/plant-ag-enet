"""Pluggable vision classifier for identifying visible substrate in iNaturalist photos.

Supports:
- Gemini Vision REST API (`GEMINI_API_KEY`)
- Anthropic Claude Vision REST API (`ANTHROPIC_API_KEY`)
- OpenAI Vision REST API (`OPENAI_API_KEY`)
- HeuristicStubClassifier (offline fallback / dry-run testing)

All providers share the same ecological taxonomy prompt and return structured
`SubstrateClassification` results validated against `SubstrateCode`.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

from plant_ag_enet.config import USER_AGENT
from plant_ag_enet.db.schema import PENDING_PHOTO, Database, clear_pending_bits, utc_now_iso
from plant_ag_enet.substrate.notes import NotesSubstrateExtractor
from plant_ag_enet.taxonomy import (
    SubstrateCode,
    format_taxonomy_for_prompt,
    parse_substrate_code,
)

COMPACT_VISION_SYSTEM_PROMPT = (
    "You classify the physical growing substrate visibly surrounding a plant's base in photos.\n"
    "Choose one primary_code (and optional secondary_code or null) strictly from these 22 codes:\n"
    "ROCK: CRAG (craggy rock/crevice/cliff/outcrop), TALU (talus/scree/boulders), "
    "GRAV (gravel/pebbles/rocky wash), PAVE (flat bedrock slab/slickrock/glade)\n"
    "SOIL: SAND (sandy soil/dunes/beach), LOAM (natural mesic dark/brown topsoil/meadow), "
    "CLAY (heavy/cracked clay/alkali/badlands), SILT (fine alluvial/floodplain silt), "
    "CALC (chalky/gypsum/limestone soil)\n"
    "DIST: DIST (disturbed bare/graded/tilled dirt), ROAD (roadside/gravel shoulder/trail/ballast), "
    "URBN (concrete/pavement/sidewalk crack/wall/lawn), BURN (charred/ash post-fire soil)\n"
    "ORGN: DUFF (forest floor leaf/needle litter), WOOD (rotting log/stump/dead wood), "
    "BARK (epiphytic on living tree bark/branch), MOSS (moss mat/bryophyte cushion), "
    "PEAT (sphagnum bog/fen/peat)\n"
    "WETL: MUDD (wet mud/muck/mudflat), WETB (streambank/creek margin/seep), "
    "AQTQ (submerged/floating/emergent in water)\n"
    "UNKN: UNKN (ground/substrate NOT visible in frame, e.g. tight floral/leaf close-up)\n"
    "Return ONLY JSON: {\"primary_code\":\"CODE\",\"secondary_code\":null,\"confidence\":0.0,\"rationale\":\"short visual reason\"}"
)

VISION_SYSTEM_PROMPT = (
    "You are an expert field botanist and soil ecologist classifying the physical "
    "growing substrate visible in plant photographs from iNaturalist.\n\n"
    "Classify the substrate immediately surrounding the plant's roots/base into one "
    "primary enum code (and optional secondary code) from the hierarchical taxonomy below.\n"
    "If the ground/substrate is not visible (e.g., tight macro of a flower or leaf against sky), "
    "return UNKN.\n\n"
    f"{format_taxonomy_for_prompt()}\n\n"
    "Respond ONLY with a valid JSON object matching this schema:\n"
    '{"primary_code": "<4-letter code>", "secondary_code": "<4-letter code or null>", '
    '"confidence": 0.0-1.0, "rationale": "<brief visual description of visible substrate>"}'
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_PRIMARY_CODE_SPAN_RE = re.compile(r'"primary_code"\s*:\s*"([A-Za-z_]+)"')


def _extract_primary_code_prob(
    text: str,
    token_spans: list[tuple[int, int, float]],
) -> float | None:
    """Compute exact joint softmax probability of the generated `primary_code` value from token logprobs."""
    m = _PRIMARY_CODE_SPAN_RE.search(text or "")
    if not m or not token_spans:
        return None
    val_start, val_end = m.span(1)
    logp_sum = 0.0
    matched = 0
    for start, end, lp in token_spans:
        if end > val_start and start < val_end:
            logp_sum += lp
            matched += 1
    if matched == 0:
        return None
    return round(max(0.0, min(1.0, math.exp(logp_sum))), 4)


@dataclass(frozen=True, slots=True)
class SubstrateClassification:
    primary_code: SubstrateCode
    secondary_code: SubstrateCode | None
    confidence: float
    rationale: str
    model_name: str


def parse_llm_json_response(text: str, model_name: str) -> SubstrateClassification:
    """Extract and validate a SubstrateClassification from model JSON output."""
    match = _JSON_BLOCK_RE.search(text or "")
    if not match:
        return SubstrateClassification(
            primary_code=SubstrateCode.UNKN,
            secondary_code=None,
            confidence=0.0,
            rationale=f"Unparseable response: {(text or '')[:120]}",
            model_name=model_name,
        )
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return SubstrateClassification(
            primary_code=SubstrateCode.UNKN,
            secondary_code=None,
            confidence=0.0,
            rationale=f"Malformed JSON: {match.group(0)[:120]}",
            model_name=model_name,
        )

    primary = parse_substrate_code(payload.get("primary_code"))
    sec_raw = payload.get("secondary_code")
    secondary = parse_substrate_code(sec_raw) if sec_raw else None
    if secondary in (SubstrateCode.UNKN, primary):
        secondary = None

    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5

    rationale = str(payload.get("rationale") or "").strip()[:300]
    return SubstrateClassification(
        primary_code=primary,
        secondary_code=secondary,
        confidence=round(confidence, 3),
        rationale=rationale,
        model_name=model_name,
    )


def _download_image_b64(url: str, timeout: int = 25) -> tuple[str, str]:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
    if not content_type.startswith("image/"):
        content_type = "image/jpeg"
    return (base64.b64encode(resp.content).decode("ascii"), content_type)


class BasePhotoSubstrateClassifier(ABC):
    """Abstract base class for pluggable photo substrate classifiers."""

    model_name: str = "base"

    @abstractmethod
    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        """Classify the visible substrate in a single plant observation photo."""


class GeminiVisionClassifier(BasePhotoSubstrateClassifier):
    """Google Gemini multimodal REST API classifier (requires GEMINI_API_KEY)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout: int = 45,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GeminiVisionClassifier requires GEMINI_API_KEY or GOOGLE_API_KEY")
        self.model = model
        self.model_name = f"gemini:{model}"
        self.timeout = timeout

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        b64, mime = _download_image_b64(photo_url)
        user_text = "Classify the visible substrate in this plant photograph."
        if species_name:
            user_text += f" Species: {species_name}."
        if observer_notes:
            user_text += f" Observer note (context only; prioritize what is visible): {observer_notes[:200]}"

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": VISION_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "parts": [
                        {"text": user_text},
                        {"inline_data": {"mime_type": mime, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(endpoint, json=body, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return parse_llm_json_response(text, self.model_name)


class AnthropicVisionClassifier(BasePhotoSubstrateClassifier):
    """Anthropic Claude Vision REST API classifier (requires ANTHROPIC_API_KEY)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-haiku-4-5",
        timeout: int = 45,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("AnthropicVisionClassifier requires ANTHROPIC_API_KEY")
        self.model = model
        self.model_name = f"anthropic:{model}"
        self.timeout = timeout

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        b64, mime = _download_image_b64(photo_url)
        user_text = "Classify the visible substrate in this plant photograph."
        if species_name:
            user_text += f" Species: {species_name}."
        if observer_notes:
            user_text += f" Observer note (context only): {observer_notes[:200]}"

        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 256,
                "temperature": 0.1,
                "system": VISION_SYSTEM_PROMPT,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": mime, "data": b64},
                            },
                            {"type": "text", "text": user_text},
                        ],
                    }
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return parse_llm_json_response(text, self.model_name)


class OpenAIVisionClassifier(BasePhotoSubstrateClassifier):
    """OpenAI Vision REST API classifier (requires OPENAI_API_KEY)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout: int = 45,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAIVisionClassifier requires OPENAI_API_KEY")
        self.model = model
        self.model_name = f"openai:{model}"
        self.timeout = timeout

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        user_text = "Classify the visible substrate in this plant photograph."
        if species_name:
            user_text += f" Species: {species_name}."
        if observer_notes:
            user_text += f" Observer note (context only): {observer_notes[:200]}"

        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": photo_url}},
                        ],
                    },
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return parse_llm_json_response(text, self.model_name)


class HeuristicStubClassifier(BasePhotoSubstrateClassifier):
    """Offline fallback classifier (never downloads images; uses notes if present else UNKN).

    Intended for pipeline dry-runs, unit tests, and environments without vision API keys.
    """

    model_name = "heuristic-stub-v1"

    def __init__(self) -> None:
        self._notes = NotesSubstrateExtractor()

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        extracted = self._notes.extract(observer_notes)
        if extracted:
            return SubstrateClassification(
                primary_code=extracted.primary_code,
                secondary_code=extracted.secondary_code,
                confidence=round(extracted.confidence * 0.6, 3),
                rationale=f"Offline heuristic fallback from notes: {extracted.evidence_text}",
                model_name=self.model_name,
            )
        return SubstrateClassification(
            primary_code=SubstrateCode.UNKN,
            secondary_code=None,
            confidence=0.0,
            rationale="Offline stub: configure GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY for visual classification.",
            model_name=self.model_name,
        )


class MlxVisionClassifier(BasePhotoSubstrateClassifier):
    """Local Apple Silicon Vision-Language classifier via `mlx-vlm` (supports LoRA adapters)."""

    DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        adapter_path: str | Path | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        resize_shape: tuple[int, int] = (384, 384),
    ) -> None:
        try:
            from mlx_vlm import load as mlx_load  # type: ignore[import-not-found]
            from mlx_vlm import (
                stream_generate as mlx_stream_generate,  # type: ignore[import-not-found]
            )
            from mlx_vlm.prompt_utils import (
                apply_chat_template,  # type: ignore[import-not-found]
            )
        except ImportError as exc:
            raise RuntimeError(
                "MlxVisionClassifier requires `mlx-vlm` on Apple Silicon. "
                "Install with: pip install 'plant-ag-enet[mlx]'"
            ) from exc

        self._mlx_stream_generate = mlx_stream_generate
        self._apply_chat_template = apply_chat_template
        self.model_id = model
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.resize_shape = resize_shape
        adapter_tag = f"+lora:{Path(self.adapter_path).name}" if self.adapter_path else ""
        self.model_name = f"mlx:{model}{adapter_tag}"

        self._model, self._processor = mlx_load(
            self.model_id,
            adapter_path=self.adapter_path,
        )
        self._config = getattr(self._model, "config", {})

    def _resolve_image_path(self, photo_url_or_path: str) -> tuple[str, Path | None]:
        if not photo_url_or_path.startswith(("http://", "https://")):
            return (photo_url_or_path, None)
        resp = requests.get(photo_url_or_path, headers={"User-Agent": USER_AGENT}, timeout=25)
        resp.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(resp.content)
            p = Path(tmp.name)
        return (str(p), p)

    def classify_photo(
        self,
        photo_url: str,
        *,
        species_name: str | None = None,
        observer_notes: str | None = None,
    ) -> SubstrateClassification:
        img_path, tmp_path = self._resolve_image_path(photo_url)
        try:
            user_text = "Classify the visible growing substrate in this plant photograph."
            if species_name:
                user_text += f" Species: {species_name}."

            messages = [
                {"role": "system", "content": COMPACT_VISION_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]
            prompt = self._apply_chat_template(
                self._processor,
                self._config,
                messages,
                num_images=1,
            )
            pieces: list[str] = []
            token_spans: list[tuple[int, int, float]] = []
            cursor = 0
            for chunk in self._mlx_stream_generate(
                self._model,
                self._processor,
                prompt,
                image=[img_path],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                resize_shape=self.resize_shape,
            ):
                piece = chunk.text or ""
                if piece:
                    start = cursor
                    cursor += len(piece)
                    pieces.append(piece)
                    if chunk.logprobs is not None and chunk.token is not None:
                        try:
                            lp = float(chunk.logprobs[chunk.token])
                            token_spans.append((start, cursor, lp))
                        except (IndexError, TypeError, ValueError):
                            pass

            text = "".join(pieces)
            parsed = parse_llm_json_response(text, self.model_name)
            logit_prob = _extract_primary_code_prob(text, token_spans)
            if logit_prob is not None:
                return SubstrateClassification(
                    primary_code=parsed.primary_code,
                    secondary_code=parsed.secondary_code,
                    confidence=logit_prob,
                    rationale=parsed.rationale,
                    model_name=parsed.model_name,
                )
            return parsed
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def get_photo_classifier(
    provider: str = "auto",
    *,
    model: str | None = None,
    adapter_path: str | Path | None = None,
) -> BasePhotoSubstrateClassifier:
    """Instantiate a photo substrate classifier by provider name.

    provider='auto' selects Gemini, Anthropic, or OpenAI based on set env vars,
    falling back to HeuristicStubClassifier if none are configured.
    """
    p = provider.strip().lower()
    if p == "auto":
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            p = "gemini"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            p = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            p = "openai"
        else:
            p = "heuristic"

    if p == "gemini":
        return GeminiVisionClassifier(model=model or "gemini-2.5-flash")
    if p == "anthropic":
        return AnthropicVisionClassifier(model=model or "claude-haiku-4-5")
    if p == "openai":
        return OpenAIVisionClassifier(model=model or "gpt-4o-mini")
    if p == "mlx":
        return MlxVisionClassifier(
            model=model or MlxVisionClassifier.DEFAULT_MODEL,
            adapter_path=adapter_path,
        )
    if p == "cnn":
        from plant_ag_enet.substrate.cnn import (
            DEFAULT_CNN_MODEL_PATH,
            ConvNeXtSubstrateClassifier,
        )

        return ConvNeXtSubstrateClassifier(model_path=model or DEFAULT_CNN_MODEL_PATH)
    if p in ("heuristic", "stub"):
        return HeuristicStubClassifier()
    raise ValueError(f"Unsupported photo classifier provider: {provider}")


def classify_photos_batch(
    db: Database,
    classifier: BasePhotoSubstrateClassifier,
    *,
    limit: int = 50,
    first_photo_only: bool = True,
    delay_s: float = 0.25,
    reclassify: bool = False,
) -> tuple[int, int]:
    """Classify observation photos in batches and persist to `observation_substrates`.

    Uses parallel HTTP downloads + GPU batching automatically for `ConvNeXtSubstrateClassifier`.

    Returns:
        (attempted_count, succeeded_count)
    """
    if classifier.model_name.startswith("cnn:"):
        from plant_ag_enet.substrate.cnn import (
            ConvNeXtSubstrateClassifier,
            classify_photos_cnn_batch,
        )

        if isinstance(classifier, ConvNeXtSubstrateClassifier):
            return classify_photos_cnn_batch(
                db,
                classifier,
                limit=limit,
                first_photo_only=first_photo_only,
                reclassify=reclassify,
            )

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
        rows = conn.execute(
            f"""
            SELECT p.photo_id, p.inat_id, COALESCE(p.url_medium, p.url_large, p.url_square) AS photo_url,
                   o.scientific_name, o.description
            FROM observation_photos p
            INNER JOIN observations o ON o.inat_id = p.inat_id
            WHERE COALESCE(p.url_medium, p.url_large, p.url_square) IS NOT NULL
            {idx_filter}
            {reclass_filter}
            ORDER BY p.inat_id ASC, p.photo_index ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    attempted = 0
    succeeded = 0
    for row in rows:
        attempted += 1
        try:
            result = classifier.classify_photo(
                row["photo_url"],
                species_name=row["scientific_name"],
                observer_notes=row["description"],
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("Photo classification failed for photo_id=%s: %s", row["photo_id"], exc)
            continue

        with db.session() as conn:
            conn.execute(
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
                (
                    row["inat_id"],
                    result.primary_code.value,
                    result.primary_code.group.value,
                    result.secondary_code.value if result.secondary_code else None,
                    result.confidence,
                    result.model_name,
                    result.rationale,
                    row["photo_id"],
                    utc_now_iso(),
                ),
            )
            clear_pending_bits(conn, [int(row["inat_id"])], PENDING_PHOTO)
        succeeded += 1
        if delay_s > 0:
            time.sleep(delay_s)

    return (attempted, succeeded)
