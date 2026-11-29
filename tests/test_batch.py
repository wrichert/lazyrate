from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import pytest
from conftest import save_fake_raw, save_photo_with_camera
from PIL import Image

from lazyrate import batch
from lazyrate.cli import main
from lazyrate.ratings import REJECTED
from lazyrate.store import RatingStore
from lazyrate.suggestions import Suggestion

if TYPE_CHECKING:
    from pathlib import Path


def open_store(root: Path) -> RatingStore:
    return RatingStore(root / RatingStore.DEFAULT_FILE_NAME)


def read_json_lines(text: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in text.splitlines() if line]


@pytest.fixture
def raw_pair_root(tmp_path: Path) -> Path:
    root = tmp_path / "shoot"
    root.mkdir()
    Image.new("RGB", (60, 40), (200, 50, 50)).save(root / "DSC_0001.JPG")
    save_fake_raw(root / "DSC_0001.NEF")
    return root


def test_set_rates_the_given_photos_and_their_raw_twin(raw_pair_root: Path) -> None:
    exit_code = main(["set", "--root", str(raw_pair_root), "--rating", "4", "DSC_0001.JPG"])

    store = open_store(raw_pair_root)
    assert exit_code == 0
    assert store.load_ratings() == {"DSC_0001.JPG": 4, "DSC_0001.NEF": 4}
    store.close()


def test_set_reads_nul_separated_paths_from_stdin(photo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("2023/a.jpg\x002023/sub/c.png\x00"))

    main(["set", "--root", str(photo_root), "--rating", "0", "-0"])

    store = open_store(photo_root)
    assert store.load_ratings() == {"2023/a.jpg": REJECTED, "2023/sub/c.png": REJECTED}
    store.close()


def test_set_changes_nothing_if_a_path_is_unknown(photo_root: Path) -> None:
    exit_code = main(["set", "--root", str(photo_root), "--rating", "5", "2023/a.jpg", "missing.jpg"])

    store = open_store(photo_root)
    assert exit_code == 2
    assert store.load_ratings() == {}
    store.close()


def test_set_dry_run_only_reports(photo_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["set", "--root", str(photo_root), "--rating", "5", "2023/a.jpg", "--dry-run", "--json"])

    store = open_store(photo_root)
    assert read_json_lines(capsys.readouterr().out) == [{"path": "2023/a.jpg", "previous_rating": None, "rating": 5}]
    assert store.load_ratings() == {}
    store.close()


def test_list_json_describes_unrated_photos_matching_a_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "mixed"
    root.mkdir()
    save_photo_with_camera(root / "nikon.jpg", maker="NIKON CORPORATION", model="NIKON Z 6_2", lens="NIKKOR Z 24-70mm")
    save_photo_with_camera(root / "phone.jpg", maker="Apple", model="iPhone 15 Pro", lens=None)

    exit_code = main(["list", str(root), "--unrated", "--query", "camera:nikon", "--json"])

    photos = read_json_lines(capsys.readouterr().out)
    assert exit_code == 0
    assert [(photo["path"], photo["rating"], photo["camera"]) for photo in photos] == [
        ("nikon.jpg", None, "NIKON Z 6_2")
    ]


def test_duplicates_keep_best_rejects_only_unrated_others(burst_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = open_store(burst_root)
    store.set_rating(relative_path="burst/sunrise_3.jpg", rating=4)
    store.close()
    main(["duplicates", str(burst_root), "--json"])
    sunrise_group = next(
        group for group in read_json_lines(capsys.readouterr().out) if str(group["best"]).startswith("burst/sunrise")
    )
    member_paths = [member["path"] for member in sunrise_group["members"]]  # type: ignore[union-attr]
    best_path = sunrise_group["best"]

    main(["duplicates", str(burst_root), "--keep-best"])

    store = open_store(burst_root)
    ratings = store.load_ratings()
    store.close()
    expected_ratings = {
        path: 4 if path == "burst/sunrise_3.jpg" else REJECTED for path in member_paths if path != best_path
    }
    assert {path: ratings[path] for path in expected_ratings} == expected_ratings
    assert best_path == "burst/sunrise_3.jpg" or best_path not in ratings


def test_suggestions_are_filtered_by_kind_confidence_and_rating() -> None:
    suggestions = {
        "receipt.jpg": Suggestion(junk_probability=0.98, star_probabilities=None, reason="document"),
        "blurry.jpg": Suggestion(junk_probability=0.6, star_probabilities=None),
        "rated.jpg": Suggestion(junk_probability=0.99, star_probabilities=None),
        "keeper.jpg": Suggestion(junk_probability=0.05, star_probabilities=(0.0, 0.0, 0.1, 0.2, 0.7)),
    }

    selected = batch.select_suggestions(suggestions, ratings={"rated.jpg": 3}, kind="reject", min_confidence=0.9)

    assert list(selected) == ["receipt.jpg"]


def test_suggestions_without_the_ai_extra_explain_how_to_install(
    photo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(batch, "is_embedding_available", lambda: False)

    exit_code = main(["suggestions", str(photo_root)])

    assert exit_code == 2
    assert "lazyrate[ml]" in capsys.readouterr().err


def test_index_fingerprints_photos_with_sharpness(photo_root: Path) -> None:
    exit_code = main(["index", str(photo_root), "--no-ai"])

    store = open_store(photo_root)
    fingerprints = store.load_fingerprints()
    store.close()
    assert exit_code == 0
    assert fingerprints["2023/a.jpg"].sharpness is not None


def test_set_on_the_raw_file_of_a_pair_rates_both(raw_pair_root: Path) -> None:
    main(["set", "--root", str(raw_pair_root), "--rating", "0", "DSC_0001.NEF"])

    store = open_store(raw_pair_root)
    assert store.load_ratings() == {"DSC_0001.JPG": REJECTED, "DSC_0001.NEF": REJECTED}
    store.close()


def test_list_json_marks_the_raw_file_of_a_pair(raw_pair_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["list", str(raw_pair_root), "--unrated", "--json"])

    photos = read_json_lines(capsys.readouterr().out)
    assert [(photo["path"], photo["raw_of"]) for photo in photos] == [
        ("DSC_0001.JPG", None),
        ("DSC_0001.NEF", "DSC_0001.JPG"),
    ]


def test_sheet_draws_the_photos_and_numbers_them(
    photo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet_path = tmp_path / "sheet.jpg"
    photo_paths = ["2023/a.jpg", "2023/sub/c.png", "2024/d.jpg"]

    exit_code = main(
        ["sheet", "--root", str(photo_root), "-o", str(sheet_path), "--columns", "2", "--tile-px", "100", *photo_paths]
    )

    assert exit_code == 0
    assert capsys.readouterr().out == "1\t2023/a.jpg\n2\t2023/sub/c.png\n3\t2024/d.jpg\n"
    with Image.open(sheet_path) as sheet:
        assert sheet.size == (2 * 106 + 6, 2 * 106 + 6)
