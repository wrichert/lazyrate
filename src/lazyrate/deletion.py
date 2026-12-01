"""Moving photos to the Trash (never deleting them for good): the photo files and their XMP sidecars.

Callers pass the photos to remove, RAW twins included. A sidecar named after the whole file (``DSC_1.NEF.xmp``,
darktable) goes with its photo. One named after the base name (``DSC_1.xmp``, Lightroom) is shared by all files of
that name, so it goes only when none of them stays.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from send2trash import send2trash

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

SIDECAR_SUFFIX = ".xmp"


@dataclass(frozen=True, slots=True)
class PlannedPhoto:
    relative_path: str
    file_paths: tuple[Path, ...]
    """The photo file first, then its sidecars."""


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    photos: tuple[PlannedPhoto, ...]
    total_size_bytes: int

    @property
    def file_count(self) -> int:
        return sum(len(photo.file_paths) for photo in self.photos)


@dataclass(frozen=True, slots=True)
class TrashFailure:
    path: Path
    message: str


@dataclass(frozen=True, slots=True)
class TrashResult:
    trashed_relative_paths: tuple[str, ...]
    """Photos whose file is in the Trash now (forget them in the database)."""
    trashed_file_count: int
    failures: tuple[TrashFailure, ...]


def count_photos(count: int) -> str:
    """``1 photo``, ``2 photos``, ``1,234 photos``."""
    return f"{count:,} photo" if count == 1 else f"{count:,} photos"


def plan_deletion(*, root: Path, relative_paths: Sequence[str]) -> DeletionPlan:
    """The files to move for ``relative_paths`` (photos missing on disk are left out)."""
    photo_paths = {relative_path: root / relative_path for relative_path in relative_paths}
    deleted_paths = set(photo_paths.values())
    photos: list[PlannedPhoto] = []
    claimed_sidecars: set[Path] = set()
    for relative_path, photo_path in photo_paths.items():
        if not photo_path.is_file():
            continue
        sidecars = [
            sidecar
            for sidecar in find_sidecars(photo_path, deleted_paths=deleted_paths)
            if sidecar not in claimed_sidecars
        ]
        claimed_sidecars.update(sidecars)
        photos.append(PlannedPhoto(relative_path=relative_path, file_paths=(photo_path, *sidecars)))
    total_size_bytes = sum(path.stat().st_size for photo in photos for path in photo.file_paths)
    return DeletionPlan(photos=tuple(photos), total_size_bytes=total_size_bytes)


def find_sidecars(photo_path: Path, *, deleted_paths: set[Path]) -> list[Path]:
    """Existing sidecars that belong to ``photo_path`` alone, or only to files that are deleted too."""
    sidecars: list[Path] = []
    full_name_sidecar = photo_path.with_name(photo_path.name + SIDECAR_SUFFIX)
    if full_name_sidecar.is_file():
        sidecars.append(full_name_sidecar)
    base_name_sidecar = photo_path.with_suffix(SIDECAR_SUFFIX)
    if base_name_sidecar.is_file() and not has_remaining_namesakes(base_name_sidecar, deleted_paths=deleted_paths):
        sidecars.append(base_name_sidecar)
    return sidecars


def has_remaining_namesakes(base_name_sidecar: Path, *, deleted_paths: set[Path]) -> bool:
    """Whether a file sharing the sidecar's base name (``DSC_1.JPG`` for ``DSC_1.xmp``) is not being deleted."""
    pattern = glob.escape(str(base_name_sidecar.with_suffix(""))) + ".*"
    return any(
        path not in deleted_paths and path.suffix.lower() != SIDECAR_SUFFIX for path in map(Path, glob.glob(pattern))
    )


def move_to_trash(plan: DeletionPlan, *, on_progress: Callable[[int, int], None] | None = None) -> TrashResult:
    """Move every planned file to the Trash, the photo first; a photo whose file cannot be moved keeps its sidecars."""
    trashed_relative_paths: list[str] = []
    failures: list[TrashFailure] = []
    trashed_file_count = 0
    for done_count, photo in enumerate(plan.photos, start=1):
        for file_path in photo.file_paths:
            try:
                send2trash(file_path)
            except OSError as error:
                failures.append(TrashFailure(path=file_path, message=str(error)))
                break  # the photo stays, so its sidecars stay with it
            trashed_file_count += 1
            if file_path == photo.file_paths[0]:
                trashed_relative_paths.append(photo.relative_path)
        if on_progress is not None:
            on_progress(done_count, len(plan.photos))
    return TrashResult(
        trashed_relative_paths=tuple(trashed_relative_paths),
        trashed_file_count=trashed_file_count,
        failures=tuple(failures),
    )
