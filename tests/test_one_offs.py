from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from lazyrate.embeddings import EmbeddingMatrix
from lazyrate.fingerprints import measure_sharpness
from lazyrate.learning import ONE_OFF_REASON, train_and_predict
from lazyrate.one_offs import OneOffDetector
from lazyrate.ratings import REJECTED


def build_detector() -> OneOffDetector:
    """Two one-off descriptions (axes 0 and 1) and two scenes (axes 2 and 3)."""
    return OneOffDetector(description_vectors=np.eye(4)[:4], one_off_count=2)


def test_photo_close_to_a_one_off_description_is_a_one_off() -> None:
    image_vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5, 0.0, 0.5, 0.0]])

    probabilities = build_detector().score(image_vectors)

    assert probabilities[0] > OneOffDetector.THRESHOLD
    assert probabilities[1] < 0.01
    assert probabilities[2] == np.float64(0.5)


def test_one_offs_are_suggested_for_rejection_before_any_rating() -> None:
    embedding_matrix = EmbeddingMatrix(relative_paths=["receipt.jpg", "beach.jpg"], vectors=np.eye(2, 4))

    result = train_and_predict(
        embedding_matrix=embedding_matrix, ratings={}, one_off_probabilities=np.array([0.99, 0.40])
    )

    assert list(result.suggestions) == ["receipt.jpg"]
    suggestion = result.suggestions["receipt.jpg"]
    assert (suggestion.suggested_rating, suggestion.reason) == (REJECTED, ONE_OFF_REASON)


def test_blurred_photo_is_less_sharp() -> None:
    sharp_image = Image.effect_noise((400, 300), 60).convert("L")

    blurred_sharpness = measure_sharpness(sharp_image.filter(ImageFilter.GaussianBlur(2)))

    assert blurred_sharpness < measure_sharpness(sharp_image) / 10


def test_sharp_subject_before_blurred_background_counts_as_sharp() -> None:
    sharp_image = Image.effect_noise((400, 300), 60).convert("L")
    portrait_like_image = sharp_image.filter(ImageFilter.GaussianBlur(4))
    portrait_like_image.paste(sharp_image.crop((100, 75, 300, 225)), (100, 75))  # covers the middle 2 x 2 tiles

    sharpness = measure_sharpness(portrait_like_image)

    assert sharpness > measure_sharpness(sharp_image) / 2
