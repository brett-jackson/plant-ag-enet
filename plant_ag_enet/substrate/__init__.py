"""Substrate classification from observer notes, observation photos, and gNATSGO soil data."""

from plant_ag_enet.substrate.gnatsgo_infer import infer_substrate_from_gnatsgo
from plant_ag_enet.substrate.notes import (
    NotesSubstrateExtractor,
    classify_notes_batch,
)
from plant_ag_enet.substrate.vision import (
    AnthropicVisionClassifier,
    BasePhotoSubstrateClassifier,
    GeminiVisionClassifier,
    HeuristicStubClassifier,
    MlxVisionClassifier,
    OpenAIVisionClassifier,
    SubstrateClassification,
    classify_photos_batch,
    get_photo_classifier,
)

__all__ = [
    "AnthropicVisionClassifier",
    "BasePhotoSubstrateClassifier",
    "GeminiVisionClassifier",
    "HeuristicStubClassifier",
    "MlxVisionClassifier",
    "NotesSubstrateExtractor",
    "OpenAIVisionClassifier",
    "SubstrateClassification",
    "classify_notes_batch",
    "classify_photos_batch",
    "get_photo_classifier",
    "infer_substrate_from_gnatsgo",
]
