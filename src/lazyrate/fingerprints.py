"""Perceptual fingerprints (difference hash), sharpness and capture times: for near-duplicate detection, the
sharpest shot of a burst, and date sorting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
from PIL import ExifTags, Image

from lazyrate.photo_files import PHOTO_READ_ERRORS, open_photo, orient_photo, read_photo_exif

if TYPE_CHECKING:
    from pathlib import Path

HASH_WIDTH = 8
HASH_HEIGHT = 8
SHARPNESS_EDGE_PX = 512
"""Sharpness is measured at this size (longest edge), so photos of different resolution compare fairly."""
SHARPNESS_TILE_COUNT = 4
"""Per side: the sharpest of 4 x 4 tiles counts, so a sharp subject before a blurred background is sharp."""
EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Fingerprint of one file, valid as long as size and modification time are unchanged.

    ``capture_timestamp`` is the EXIF capture time interpreted as UTC (EXIF has no zone); it is only
    used for ordering and for "taken within N minutes" comparisons, where a constant offset does not matter.
    ``difference_hash`` is ``None`` if the image could not be decoded.
    """

    relative_path: str
    size_bytes: int
    modified_timestamp_utc: float
    difference_hash: int | None
    capture_timestamp: float | None
    sharpness: float | None = None
    """See :func:`measure_sharpness`; ``None`` for fingerprints from before it was measured (or undecodable files)."""


@dataclass(frozen=True, slots=True)
class ImageSignature:
    difference_hash: int | None
    capture_timestamp: float | None
    sharpness: float | None


def compute_image_signature(path: Path) -> ImageSignature:
    """64-bit dHash (grayscale 9x8 thumbnail, one bit per "left pixel brighter than right pixel") and sharpness,
    from one reduced-size decode."""
    try:
        capture_timestamp = read_capture_timestamp(read_photo_exif(path))
        with open_photo(path) as source_image:
            source_image.draft("L", (SHARPNESS_EDGE_PX, SHARPNESS_EDGE_PX))
            gray_image = orient_photo(source_image).convert("L")
        gray_image.thumbnail((SHARPNESS_EDGE_PX, SHARPNESS_EDGE_PX), Image.Resampling.BILINEAR)
        small_image = gray_image.resize((HASH_WIDTH + 1, HASH_HEIGHT), Image.Resampling.LANCZOS)
    except PHOTO_READ_ERRORS:
        return ImageSignature(difference_hash=None, capture_timestamp=None, sharpness=None)
    pixels = small_image.tobytes()  # mode "L": one byte per pixel, row-major
    difference_hash = 0
    for row_index in range(HASH_HEIGHT):
        row_offset = row_index * (HASH_WIDTH + 1)
        for column_index in range(HASH_WIDTH):
            is_brighter = pixels[row_offset + column_index] > pixels[row_offset + column_index + 1]
            difference_hash = (difference_hash << 1) | int(is_brighter)
    return ImageSignature(
        difference_hash=difference_hash, capture_timestamp=capture_timestamp, sharpness=measure_sharpness(gray_image)
    )


def measure_sharpness(gray_image: Image.Image) -> float:
    """Variance of the Laplacian (edge contrast) of the sharpest tile.

    Only meaningful between shots of the same scene (a burst): across different scenes it mostly measures how much
    texture there is (calm sea and fog score low, though in focus).
    """
    pixels = np.asarray(gray_image, dtype=np.float32)
    if min(pixels.shape) < 3 * SHARPNESS_TILE_COUNT:
        return 0.0
    laplacian = pixels[1:-1, :-2] + pixels[1:-1, 2:] + pixels[:-2, 1:-1] + pixels[2:, 1:-1] - 4 * pixels[1:-1, 1:-1]
    tile_height = laplacian.shape[0] // SHARPNESS_TILE_COUNT
    tile_width = laplacian.shape[1] // SHARPNESS_TILE_COUNT
    return float(
        max(
            laplacian[
                row * tile_height : (row + 1) * tile_height, column * tile_width : (column + 1) * tile_width
            ].var()
            for row in range(SHARPNESS_TILE_COUNT)
            for column in range(SHARPNESS_TILE_COUNT)
        )
    )


def read_capture_timestamp(exif: Image.Exif) -> float | None:
    captured_at_text = exif.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal) or exif.get(
        ExifTags.Base.DateTime
    )
    if not captured_at_text:
        return None
    try:
        captured_at = datetime.strptime(str(captured_at_text).strip("\x00 "), EXIF_DATETIME_FORMAT)
    except ValueError:
        return None
    return captured_at.replace(tzinfo=UTC).timestamp()


def count_differing_bits(first_hash: int, second_hash: int) -> int:
    return (first_hash ^ second_hash).bit_count()
