"""Commands for scripts and agents: index, set, duplicates, suggestions, accept, and ``list`` with JSON and queries.

They do what the TUI's keys do (ratings go through the same session: RAW twins follow, XMP is written if switched
on), print results to stdout (``--json``: one JSON object per line) and progress and summaries to stderr.
"""

from __future__ import annotations

import functools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from lazyrate.cli import (
    ML_INSTALL_HINT,
    SearchError,
    index_embeddings,
    index_locations,
    print_progress,
    resolve_search,
    scan_and_relocate,
)
from lazyrate.deletion import DeletionPlan, count_photos, move_to_trash, plan_deletion
from lazyrate.embeddings import ClipEmbedder, is_embedding_available
from lazyrate.export import select_export_ratings
from lazyrate.fingerprints import Fingerprint, compute_image_signature
from lazyrate.learning import build_current_embedding_matrix, train_and_predict
from lazyrate.one_offs import OneOffDetector
from lazyrate.preview import load_preview
from lazyrate.ratings import MAX_STARS, REJECTED
from lazyrate.session import RatingChange, RatingSession

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterable

    from lazyrate.locations import PhotoLocation
    from lazyrate.media import MediaFile, ScanResult
    from lazyrate.store import RatingStore
    from lazyrate.suggestions import Suggestion

FINGERPRINT_WORKER_COUNT = 4
SHEET_GAP_PX = 6
SHEET_BACKGROUND = (32, 32, 32)
SHEET_MIN_FONT_PX = 14
SHEET_FONT_DIVISOR = 10
"""Tile number height: a tenth of the tile edge."""
SHEET_LABEL_STROKE_PX = 2
BYTES_PER_MB = 1024 * 1024


class BatchError(Exception):
    """A command that cannot run as asked (unknown paths, missing AI extra); the message is shown as is."""


@dataclass(frozen=True, slots=True)
class RatingSelection:
    """Which photos ``list`` prints: these ratings, or the unrated ones."""

    ratings: frozenset[int]
    is_unrated: bool

    def matches(self, rating: int | None) -> bool:
        return rating is None if self.is_unrated else rating in self.ratings


# ------------------------------------------------------------------ commands


def run_index(*, root: Path, store: RatingStore, is_ai_enabled: bool) -> int:
    """Everything the TUI computes in the background: fingerprints and sharpness, camera / date / GPS, AI data."""
    scan_result = scan_and_relocate(root=root, store=store)
    session = RatingSession(scan_result=scan_result, store=store)
    fingerprint_count = index_fingerprints(session=session, store=store)
    locations = index_locations(root=root, store=store, scan_result=scan_result)
    embedded_count = 0
    if is_ai_enabled and is_embedding_available():
        embedded_count = len(
            index_embeddings(root=root, store=store, scan_result=scan_result, embedder=ClipEmbedder()).relative_paths
        )
    ai_text = f"{embedded_count:,} with AI data" if embedded_count else "no AI data (needs lazyrate[ml])"
    print(
        f"{len(scan_result.files):,} files: {fingerprint_count:,} fingerprinted now, {len(locations):,} with metadata, "
        f"{ai_text}",
        file=sys.stderr,
    )
    return 0


def run_set(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """Rate the given photos (arguments, else stdin) like the TUI's keys; RAW twins follow, XMP is written if on."""
    rating = None if parsed.unrate else parsed.rating
    if rating is not None and not REJECTED <= rating <= MAX_STARS:
        raise BatchError(f"--rating must be {REJECTED}..{MAX_STARS}")
    requested_paths = parsed.paths or read_paths(sys.stdin.read(), is_nul_separated=parsed.null)
    session = RatingSession(scan_result=scan_and_relocate(root=root, store=store), store=store)
    media_files = resolve_media_files(session=session, root=root, requested_paths=requested_paths)
    changes = [
        preview_change(session, media_file, rating=rating)
        if parsed.dry_run
        else session.rate(media_file, rating=rating)
        for media_file in media_files
    ]
    print_rating_changes(changes, is_json=parsed.json)
    finish_rating_command(session=session, change_count=len(changes), is_dry_run=parsed.dry_run)
    return 0


def run_list(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """Paths of the selected photos that are in the folder now, relative to ``root``, sorted."""
    selection = build_rating_selection(parsed)
    scan_result = scan_and_relocate(root=root, store=store)
    pair_images = find_pair_images(RatingSession(scan_result=scan_result, store=store))
    ratings = store.load_ratings()
    locations = index_locations(root=root, store=store, scan_result=scan_result) if parsed.json or parsed.query else {}
    relative_paths = find_selected_paths(
        PhotoSelectionContext(root=root, store=store, scan_result=scan_result, ratings=ratings, locations=locations),
        selection=selection,
        query=parsed.query,
    )
    if parsed.json:
        print_json_lines(
            describe_photo(
                relative_path=path,
                rating=ratings.get(path),
                location=locations.get(path),
                raw_of=pair_images[path].relative_path if path in pair_images else None,
            )
            for path in relative_paths
        )
    else:
        separator = "\0" if parsed.print0 else "\n"
        sys.stdout.write("".join(relative_path + separator for relative_path in relative_paths))
    print(f"{len(relative_paths):,} photos", file=sys.stderr)
    return 0


def run_duplicates(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """Near-duplicate groups with their best member; ``--keep-best`` rejects the unrated others."""
    session = RatingSession(scan_result=scan_and_relocate(root=root, store=store), store=store)
    index_fingerprints(session=session, store=store)
    session.set_suggestions(compute_stored_suggestions(session=session, store=store))
    session.set_duplicates_mode(is_duplicates_mode=True)
    groups = [describe_group(session=session, section_index=index) for index in range(len(session.sections))]
    changes: list[RatingChange] = []
    if parsed.keep_best:
        to_reject = [
            media_file for group in groups if group.best_path is not None for media_file in group.unrated_others
        ]
        changes = (
            [preview_change(session, media_file, rating=REJECTED) for media_file in to_reject]
            if parsed.dry_run
            else [session.rate(media_file, rating=REJECTED) for media_file in to_reject]
        )
        print_rating_changes(changes, is_json=parsed.json)
        finish_rating_command(session=session, change_count=len(changes), is_dry_run=parsed.dry_run)
        return 0
    if parsed.json:
        print_json_lines(group.as_json() for group in groups)
    else:
        for group in groups:
            print("\n".join(group.as_lines()), end="\n\n")
    print(f"{len(groups):,} groups", file=sys.stderr)
    return 0


def run_suggestions(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """AI suggestions for unrated photos: suggested rating, confidence, reason."""
    suggestions = select_suggestions(
        compute_fresh_suggestions(root=root, store=store),
        ratings=store.load_ratings(),
        kind=parsed.kind,
        min_confidence=parsed.min_confidence,
    )
    if parsed.json:
        print_json_lines(describe_suggestion(path, suggestion) for path, suggestion in suggestions.items())
    else:
        for relative_path, suggestion in suggestions.items():
            print(f"{format_rating(suggestion.suggested_rating)}\t{suggestion.confidence:.0%}\t{relative_path}")
    print(f"{len(suggestions):,} suggestions", file=sys.stderr)
    return 0


def run_accept(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """Rate unrated photos as suggested (what ``y`` / ``Y`` do), above a confidence."""
    suggestions = select_suggestions(
        compute_fresh_suggestions(root=root, store=store),
        ratings=store.load_ratings(),
        kind=parsed.kind,
        min_confidence=parsed.min_confidence,
    )
    session = RatingSession(scan_result=scan_and_relocate(root=root, store=store), store=store)
    files_by_path = {media_file.relative_path: media_file for media_file in session.all_files}
    accepted = [
        (files_by_path[path], suggestion.suggested_rating)
        for path, suggestion in suggestions.items()
        if path in files_by_path and suggestion.suggested_rating is not None
    ]
    changes = [
        preview_change(session, media_file, rating=rating)
        if parsed.dry_run
        else session.rate(media_file, rating=rating)
        for media_file, rating in accepted
    ]
    print_rating_changes(changes, is_json=parsed.json)
    finish_rating_command(session=session, change_count=len(changes), is_dry_run=parsed.dry_run)
    return 0


def run_sheet(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """A numbered contact sheet of the given photos for a model to look at; prints number -> path."""
    requested_paths = parsed.paths or read_paths(sys.stdin.read(), is_nul_separated=parsed.null)
    session = RatingSession(scan_result=scan_and_relocate(root=root, store=store), store=store)
    media_files = resolve_media_files(session=session, root=root, requested_paths=requested_paths)
    if not media_files:
        raise BatchError("no photos given")
    contact_sheet = build_contact_sheet(
        [session.resolve_path(media_file) for media_file in media_files],
        tile_edge_px=parsed.tile_px,
        column_count=parsed.columns,
    )
    contact_sheet.save(parsed.output, quality=85)
    for number, media_file in enumerate(media_files, start=1):
        if parsed.json:
            print(json.dumps({"number": number, "path": media_file.relative_path}, ensure_ascii=False))
        else:
            print(f"{number}\t{media_file.relative_path}")
    print(f"{len(media_files):,} photos on {parsed.output}", file=sys.stderr)
    return 0


# ------------------------------------------------------------------- helpers


def build_contact_sheet(paths: list[Path], *, tile_edge_px: int, column_count: int) -> Image.Image:
    """Tiles of ``tile_edge_px`` (photos upright, RAW through their preview), each numbered from 1 in its corner."""
    row_count = -(-len(paths) // column_count)
    font = ImageFont.load_default(size=max(SHEET_MIN_FONT_PX, tile_edge_px // SHEET_FONT_DIVISOR))
    cell_edge_px = tile_edge_px + SHEET_GAP_PX
    sheet = Image.new(
        "RGB",
        (column_count * cell_edge_px + SHEET_GAP_PX, row_count * cell_edge_px + SHEET_GAP_PX),
        SHEET_BACKGROUND,
    )
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        left_px = SHEET_GAP_PX + (index % column_count) * cell_edge_px
        top_px = SHEET_GAP_PX + (index // column_count) * cell_edge_px
        preview = load_preview(path, max_edge_px=tile_edge_px)
        if preview.image is not None:
            sheet.paste(
                preview.image,
                (
                    left_px + (tile_edge_px - preview.image.width) // 2,
                    top_px + (tile_edge_px - preview.image.height) // 2,
                ),
            )
        draw.text(
            (left_px + SHEET_GAP_PX, top_px + SHEET_GAP_PX),
            str(index + 1),
            font=font,
            fill="white",
            stroke_width=SHEET_LABEL_STROKE_PX,
            stroke_fill="black",
        )
    return sheet


def index_fingerprints(*, session: RatingSession, store: RatingStore) -> int:
    """Fingerprint (and measure the sharpness of) new or changed photos; returns how many."""
    pending_files = session.find_files_missing_fingerprints()
    if not pending_files:
        return 0
    with ThreadPoolExecutor(max_workers=FINGERPRINT_WORKER_COUNT) as executor:
        signatures = executor.map(compute_image_signature, [session.resolve_path(file) for file in pending_files])
        fingerprints: list[Fingerprint] = []
        for done_count, (media_file, signature) in enumerate(zip(pending_files, signatures, strict=True), start=1):
            fingerprints.append(
                Fingerprint(
                    relative_path=media_file.relative_path,
                    size_bytes=media_file.size_bytes,
                    modified_timestamp_utc=media_file.modified_timestamp_utc,
                    difference_hash=signature.difference_hash,
                    capture_timestamp=signature.capture_timestamp,
                    sharpness=signature.sharpness,
                )
            )
            print_progress("Fingerprints", done_count, len(pending_files))
    print(file=sys.stderr)
    store.save_fingerprints(fingerprints)
    session.add_fingerprints(fingerprints)
    session.rebuild_duplicate_groups()
    return len(fingerprints)


def read_paths(text: str, *, is_nul_separated: bool) -> list[str]:
    separator = "\0" if is_nul_separated else "\n"
    return [path for path in text.split(separator) if path.strip()]


def resolve_media_files(*, session: RatingSession, root: Path, requested_paths: list[str]) -> list[MediaFile]:
    """Paths relative to ``root`` (or absolute inside it) to scanned files; all unknown ones in one error."""
    files_by_path = {media_file.relative_path: media_file for media_file in session.all_files}
    pair_images = find_pair_images(session)
    resolved_root = root.resolve()
    media_files: list[MediaFile] = []
    unknown_paths: list[str] = []
    for requested_path in requested_paths:
        relative_path = to_relative_path(requested_path.strip(), root=resolved_root)
        media_file = files_by_path.get(relative_path) if relative_path is not None else None
        if media_file is None:
            unknown_paths.append(requested_path)
        else:
            media_files.append(pair_images.get(media_file.relative_path, media_file))
    if unknown_paths:
        raise BatchError(f"not photos in {root}: " + ", ".join(unknown_paths[:10]))
    return list({media_file.relative_path: media_file for media_file in media_files}.values())


def find_pair_images(session: RatingSession) -> dict[str, MediaFile]:
    """RAW file of a RAW+JPEG pair -> the JPEG (or HEIC) it belongs to; rating the JPEG rates both."""
    return {
        companion.relative_path: media_file
        for media_file in session.all_files
        for companion in session.get_raw_companions(media_file)
    }


def to_relative_path(path_text: str, *, root: Path) -> str | None:
    """``None`` for an absolute path outside ``root``."""
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        return path.as_posix().removeprefix("./")
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(root):
        return None
    return resolved_path.relative_to(root).as_posix()


def preview_change(session: RatingSession, media_file: MediaFile, *, rating: int | None) -> RatingChange:
    """The change a rating would make, without making it (``--dry-run``)."""
    return RatingChange(
        relative_path=media_file.relative_path, previous_rating=session.get_rating(media_file), new_rating=rating
    )


def finish_rating_command(*, session: RatingSession, change_count: int, is_dry_run: bool) -> None:
    verb = "would rate" if is_dry_run else "rated"
    print(f"{verb} {change_count:,} photos (RAW twins follow)", file=sys.stderr)
    session.wait_for_rating_files()


def print_rating_changes(changes: Iterable[RatingChange], *, is_json: bool) -> None:
    for change in changes:
        if is_json:
            print(
                json.dumps(
                    {
                        "path": change.relative_path,
                        "previous_rating": change.previous_rating,
                        "rating": change.new_rating,
                    }
                )
            )
        else:
            print(
                f"{format_rating(change.previous_rating)} -> {format_rating(change.new_rating)}\t{change.relative_path}"
            )


def format_rating(rating: int | None) -> str:
    if rating is None:
        return "unrated"
    return "rejected" if rating == REJECTED else f"{rating} stars"


def run_delete(*, root: Path, store: RatingStore, parsed: argparse.Namespace) -> int:
    """Move the selected photos (with RAW twins and XMP sidecars) to the Trash and forget them."""
    selection = build_rating_selection(parsed)
    scan_result = scan_and_relocate(root=root, store=store)
    session = RatingSession(scan_result=scan_result, store=store)
    locations = index_locations(root=root, store=store, scan_result=scan_result) if parsed.query else {}
    selected_paths = find_selected_paths(
        PhotoSelectionContext(
            root=root, store=store, scan_result=scan_result, ratings=store.load_ratings(), locations=locations
        ),
        selection=selection,
        query=parsed.query,
    )
    plan = plan_deletion(root=root, relative_paths=add_raw_twins(selected_paths, pair_images=find_pair_images(session)))
    sys.stdout.write("".join(photo.relative_path + "\n" for photo in plan.photos))
    summary = describe_deletion_plan(plan)
    if parsed.dry_run or not plan.photos:
        print(f"{summary} would be moved to the Trash (dry run)" if plan.photos else "No photos match", file=sys.stderr)
        return 0
    if not parsed.yes and not confirm(f"Move {summary} to the Trash? [y/N] "):
        print("Nothing deleted", file=sys.stderr)
        return 1
    result = move_to_trash(plan, on_progress=functools.partial(print_progress, "Moving to the Trash"))
    print(file=sys.stderr)
    store.delete_file_records(result.trashed_relative_paths)
    for failure in result.failures:
        print(f"lazyrate: could not move {failure.path}: {failure.message}", file=sys.stderr)
    print(
        f"Moved {count_photos(len(result.trashed_relative_paths))} ({result.trashed_file_count:,} files) to the Trash",
        file=sys.stderr,
    )
    return 1 if result.failures else 0


def confirm(question: str) -> bool:
    """Ask on the terminal; without one (scripts, agents) the caller must pass ``--yes``."""
    if not sys.stdin.isatty():
        raise BatchError("not asking without a terminal: add --yes (after checking with --dry-run)")
    print(question, end="", file=sys.stderr, flush=True)
    return input().strip().lower() in {"y", "yes"}


def describe_deletion_plan(plan: DeletionPlan) -> str:
    size_mb = plan.total_size_bytes / BYTES_PER_MB
    return f"{count_photos(len(plan.photos))} ({plan.file_count:,} files, {size_mb:,.1f} MB)"


def add_raw_twins(relative_paths: list[str], *, pair_images: dict[str, MediaFile]) -> list[str]:
    """``relative_paths`` plus the RAW file of each RAW+JPEG pair among them, sorted."""
    selected = set(relative_paths)
    twins = {raw_path for raw_path, image in pair_images.items() if image.relative_path in selected}
    return sorted(selected | twins)


@dataclass(frozen=True, slots=True)
class PhotoSelectionContext:
    root: Path
    store: RatingStore
    scan_result: ScanResult
    ratings: dict[str, int]
    locations: dict[str, PhotoLocation]


def find_selected_paths(context: PhotoSelectionContext, *, selection: RatingSelection, query: str | None) -> list[str]:
    """Photos in the folder now whose rating matches, narrowed to a search's matches if ``query`` is given."""
    candidate_paths = {media_file.relative_path for media_file in context.scan_result.files}
    if query:
        candidate_paths &= find_query_paths(
            query=query,
            root=context.root,
            store=context.store,
            scan_result=context.scan_result,
            locations=context.locations,
        )
    return sorted(path for path in candidate_paths if selection.matches(context.ratings.get(path)))


def build_rating_selection(parsed: argparse.Namespace) -> RatingSelection:
    if parsed.unrated:
        return RatingSelection(ratings=frozenset(), is_unrated=True)
    ratings = select_export_ratings(min_rating=parsed.min_rating, exact_ratings=parsed.ratings)
    if not ratings:
        raise BatchError(f"--rating must be {REJECTED}..{MAX_STARS}, --min-rating must be 1..{MAX_STARS}")
    return RatingSelection(ratings=ratings, is_unrated=False)


def find_query_paths(
    *, query: str, root: Path, store: RatingStore, scan_result: ScanResult, locations: dict[str, PhotoLocation]
) -> set[str]:
    try:
        result = resolve_search(query=query, root=root, store=store, scan_result=scan_result, locations=locations)
    except SearchError as error:
        raise BatchError(str(error)) from error
    return set(result.result.scores)


def describe_photo(
    *, relative_path: str, rating: int | None, location: PhotoLocation | None, raw_of: str | None
) -> dict[str, object]:
    """``raw_of``: the JPEG this RAW file belongs to (RAW+JPEG pair), else None."""
    captured_timestamp_utc = None if location is None else location.captured_timestamp_utc
    coordinates = None if location is None else location.coordinates
    place = None if location is None else location.place
    return {
        "path": relative_path,
        "rating": rating,
        "captured_at": None
        if captured_timestamp_utc is None
        else datetime.fromtimestamp(captured_timestamp_utc, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S"),
        "camera": None if location is None else location.camera,
        "lens": None if location is None else location.lens,
        "place": None if place is None else {"town": place.town, "region": place.region, "country": place.country},
        "latitude": None if coordinates is None else coordinates.latitude_deg,
        "longitude": None if coordinates is None else coordinates.longitude_deg,
        "raw_of": raw_of,
    }


def print_json_lines(objects: Iterable[dict[str, object]]) -> None:
    for json_object in objects:
        print(json.dumps(json_object, ensure_ascii=False))


@dataclass(frozen=True, slots=True)
class DuplicateGroupReport:
    paths: list[str]
    ratings: list[int | None]
    sharpness_values: list[float | None]
    best_path: str | None
    unrated_others: list[MediaFile]
    """Members that ``--keep-best`` rejects: unrated and not the best (rated ones are never changed)."""

    def as_json(self) -> dict[str, object]:
        return {
            "best": self.best_path,
            "members": [
                {"path": path, "rating": rating, "sharpness": None if sharpness is None else round(sharpness, 1)}
                for path, rating, sharpness in zip(self.paths, self.ratings, self.sharpness_values, strict=True)
            ],
        }

    def as_lines(self) -> list[str]:
        return [
            f"{'best' if path == self.best_path else '    '}\t{format_rating(rating)}\t{path}"
            for path, rating in zip(self.paths, self.ratings, strict=True)
        ]


def describe_group(*, session: RatingSession, section_index: int) -> DuplicateGroupReport:
    section = session.sections[section_index]
    members = session.visible_files[section.start_index : section.end_index]
    best_index = session.find_suggested_best_index(section)
    best_path = None if best_index is None else session.visible_files[best_index].relative_path
    return DuplicateGroupReport(
        paths=[media_file.relative_path for media_file in members],
        ratings=[session.get_rating(media_file) for media_file in members],
        sharpness_values=[session.get_sharpness(media_file) for media_file in members],
        best_path=best_path,
        unrated_others=[
            media_file
            for media_file in members
            if media_file.relative_path != best_path and session.get_rating(media_file) is None
        ],
    )


def compute_stored_suggestions(*, session: RatingSession, store: RatingStore) -> dict[str, Suggestion]:
    """Suggestions from AI data already computed (no model loading); empty without any."""
    embeddings = store.load_embeddings(ClipEmbedder.MODEL_NAME)
    if not embeddings:
        return {}
    embedding_matrix = build_current_embedding_matrix(files=session.all_files, embeddings=embeddings)
    return train_and_predict(embedding_matrix=embedding_matrix, ratings=session.ratings).suggestions


def compute_fresh_suggestions(*, root: Path, store: RatingStore) -> dict[str, Suggestion]:
    """Index new photos with CLIP, then train and predict, receipts and documents included."""
    if not is_embedding_available():
        raise BatchError(f"AI suggestions need the AI extra; {ML_INSTALL_HINT}")
    scan_result = scan_and_relocate(root=root, store=store)
    embedder = ClipEmbedder()
    embedding_matrix = index_embeddings(root=root, store=store, scan_result=scan_result, embedder=embedder)
    return train_and_predict(
        embedding_matrix=embedding_matrix,
        ratings=store.load_ratings(),
        one_off_probabilities=OneOffDetector.build(embedder).score(embedding_matrix.vectors),
    ).suggestions


def select_suggestions(
    suggestions: dict[str, Suggestion], *, ratings: dict[str, int], kind: str, min_confidence: float
) -> dict[str, Suggestion]:
    """Unrated photos' suggestions of ``kind`` (``reject``, ``stars``, ``all``) and confidence, surest first."""
    selected = {
        relative_path: suggestion
        for relative_path, suggestion in suggestions.items()
        if relative_path not in ratings
        and suggestion.confidence >= min_confidence
        and matches_kind(suggestion, kind=kind)
    }
    return dict(sorted(selected.items(), key=lambda item: (-item[1].confidence, item[0])))


def matches_kind(suggestion: Suggestion, *, kind: str) -> bool:
    if kind == "reject":
        return suggestion.suggested_rating == REJECTED
    if kind == "stars":
        return suggestion.suggested_rating is not None and suggestion.suggested_rating != REJECTED
    return True


def describe_suggestion(relative_path: str, suggestion: Suggestion) -> dict[str, object]:
    return {
        "path": relative_path,
        "suggested_rating": suggestion.suggested_rating,
        "confidence": round(suggestion.confidence, 3),
        "reason": suggestion.reason,
        "reject_probability": round(suggestion.junk_probability, 3),
        "expected_stars": round(suggestion.expected_stars, 2),
    }
