"""Pictures taken to remember something rather than to keep: receipts, documents, screenshots, signs, whiteboards.

CLIP compares each photo with short descriptions: the one-off kinds and a wide range of ordinary photo scenes. The
softmax over all of them (CLIP's own scale) gives the probability that the photo is a one-off. On a folder of 446
holiday photos the highest ordinary photo scored 0.90, receipts and documents 1.00; hence the 0.95 threshold. These
suggestions need no ratings, so they appear from the first photo on; once enough photos are rated, the model
learned from your ratings decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from lazyrate.embeddings import ImageEmbedder

ONE_OFF_DESCRIPTIONS = (
    "a photo of a receipt",
    "a photo of a document",
    "a photo of a printed page of text",
    "a screenshot",
    "a screenshot of a phone screen",
    "a photo of a whiteboard",
    "a photo of a sign with information",
    "a photo of a price tag",
    "a photo of a ticket",
    "a photo of a label",
    "a photo of a computer screen",
    "a diagram",
)
SCENE_DESCRIPTIONS = (
    "a photo of people",
    "a portrait of a person",
    "a photo of children playing",
    "a group photo",
    "a selfie",
    "a landscape photo",
    "a photo of mountains",
    "a photo of a forest",
    "a photo of a hiking trail",
    "a photo of the sea",
    "a photo of a beach",
    "a photo of a city street",
    "a photo of a building",
    "a photo of a church interior",
    "a photo of a room",
    "a photo of food",
    "a photo of an animal",
    "a photo of a car",
    "a photo of a sunset",
    "a photo of sports",
    "a photo of plants and flowers",
    "a night photo",
    "a photo of a garden",
)
"""Ordinary photos the one-off kinds compete with; without them, any photo resembles some one-off kind most."""


@dataclass(frozen=True, slots=True)
class OneOffDetector:
    """Probability per photo of being a one-off, from its CLIP embedding."""

    description_vectors: np.ndarray
    """Unit text embeddings: the one-off descriptions first, then the scenes."""
    one_off_count: int

    CLIP_LOGIT_SCALE: ClassVar[float] = 100.0
    """CLIP's learned temperature for comparing an image with text."""
    THRESHOLD: ClassVar[float] = 0.95

    @classmethod
    def build(cls, embedder: ImageEmbedder) -> OneOffDetector:
        """Embeds the descriptions (a fraction of a second once the model is loaded)."""
        descriptions = [*ONE_OFF_DESCRIPTIONS, *SCENE_DESCRIPTIONS]
        return cls(
            description_vectors=np.stack([embedder.embed_text(description) for description in descriptions]),
            one_off_count=len(ONE_OFF_DESCRIPTIONS),
        )

    def score(self, image_vectors: np.ndarray) -> np.ndarray:
        """Shape (n,): probability that each photo (unit embedding rows) is a one-off."""
        if len(image_vectors) == 0:
            return np.zeros(0)
        logits = self.CLIP_LOGIT_SCALE * image_vectors.astype(np.float64) @ self.description_vectors.T
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities[:, : self.one_off_count].sum(axis=1)
