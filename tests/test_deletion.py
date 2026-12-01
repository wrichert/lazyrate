from __future__ import annotations

import io
import shutil
from typing import TYPE_CHECKING

import pytest
from conftest import save_fake_raw
from PIL import Image

from lazyrate import deletion
from lazyrate.cli import main
from lazyrate.deletion import move_to_trash, plan_deletion
from lazyrate.ratings import REJECTED
from lazyrate.store import RatingStore

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def trash_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system Trash replaced by a folder: files moved there by name."""
    folder = tmp_path / "trash"
    folder.mkdir()
    monkeypatch.setattr(deletion, "send2trash", lambda path: shutil.move(path, folder / path.name))
    return folder


@pytest.fixture
def shoot_root(tmp_path: Path) -> Path:
    """A RAW+JPEG pair with a shared Lightroom sidecar, a JPEG with darktable sidecar, and a keeper."""
    root = tmp_path / "shoot"
    root.mkdir()
    Image.new("RGB", (60, 40), (200, 50, 50)).save(root / "DSC_0001.JPG")
    save_fake_raw(root / "DSC_0001.NEF")
    (root / "DSC_0001.xmp").write_text("<x/>")
    Image.new("RGB", (60, 40), (50, 200, 50)).save(root / "DSC_0002.JPG")
    (root / "DSC_0002.JPG.xmp").write_text("<x/>")
    Image.new("RGB", (60, 40), (50, 50, 200)).save(root / "DSC_0003.JPG")
    return root


def refuse_to_trash(path: Path) -> None:
    raise PermissionError(f"read-only: {path}")


def rate(root: Path, ratings: dict[str, int]) -> None:
    store = RatingStore(root / RatingStore.DEFAULT_FILE_NAME)
    for relative_path, rating in ratings.items():
        store.set_rating(relative_path=relative_path, rating=rating)
    store.close()


def load_ratings(root: Path) -> dict[str, int]:
    store = RatingStore(root / RatingStore.DEFAULT_FILE_NAME)
    ratings = store.load_ratings()
    store.close()
    return ratings


def test_plan_takes_sidecars_but_keeps_a_shared_one_while_a_namesake_stays(shoot_root: Path) -> None:
    plan = plan_deletion(root=shoot_root, relative_paths=["DSC_0001.JPG", "DSC_0002.JPG"])

    files = {photo.relative_path: [path.name for path in photo.file_paths] for photo in plan.photos}
    assert files == {"DSC_0001.JPG": ["DSC_0001.JPG"], "DSC_0002.JPG": ["DSC_0002.JPG", "DSC_0002.JPG.xmp"]}


def test_plan_takes_the_shared_sidecar_once_when_all_namesakes_go(shoot_root: Path) -> None:
    plan = plan_deletion(root=shoot_root, relative_paths=["DSC_0001.JPG", "DSC_0001.NEF"])

    assert [path.name for photo in plan.photos for path in photo.file_paths] == [
        "DSC_0001.JPG",
        "DSC_0001.xmp",
        "DSC_0001.NEF",
    ]


def test_a_photo_that_cannot_be_moved_keeps_its_sidecar(shoot_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deletion, "send2trash", refuse_to_trash)
    plan = plan_deletion(root=shoot_root, relative_paths=["DSC_0002.JPG"])

    result = move_to_trash(plan)

    assert result.trashed_relative_paths == ()
    assert [failure.path.name for failure in result.failures] == ["DSC_0002.JPG"]
    assert (shoot_root / "DSC_0002.JPG.xmp").exists()


def test_delete_dry_run_lists_photos_and_raw_twins_and_moves_nothing(
    shoot_root: Path, trash_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rate(shoot_root, {"DSC_0001.JPG": REJECTED, "DSC_0001.NEF": REJECTED, "DSC_0003.JPG": 5})

    exit_code = main(["delete", str(shoot_root), "--rating", "0", "--dry-run"])

    assert exit_code == 0
    assert capsys.readouterr().out == "DSC_0001.JPG\nDSC_0001.NEF\n"
    assert list(trash_folder.iterdir()) == []


def test_delete_moves_rejects_with_twin_and_sidecar_to_the_trash_and_forgets_them(
    shoot_root: Path, trash_folder: Path
) -> None:
    rate(shoot_root, {"DSC_0001.JPG": REJECTED, "DSC_0001.NEF": REJECTED, "DSC_0003.JPG": 5})

    exit_code = main(["delete", str(shoot_root), "--rating", "0", "--yes"])

    assert exit_code == 0
    assert sorted(path.name for path in trash_folder.iterdir()) == ["DSC_0001.JPG", "DSC_0001.NEF", "DSC_0001.xmp"]
    assert load_ratings(shoot_root) == {"DSC_0003.JPG": 5}


def test_delete_without_a_terminal_needs_yes(
    shoot_root: Path, trash_folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rate(shoot_root, {"DSC_0003.JPG": REJECTED})
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    exit_code = main(["delete", str(shoot_root), "--rating", "0"])

    assert exit_code == 2
    assert "--yes" in capsys.readouterr().err
    assert (shoot_root / "DSC_0003.JPG").exists()
