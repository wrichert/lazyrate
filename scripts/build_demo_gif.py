"""Render the README animation: drive the real app headless through its main features, draw every frame as the
terminal would show it, and join the frames into a GIF with ffmpeg.

Each frame is Textual's screen (the same cells a terminal gets) drawn with a monospace font, with the photo previews
pasted where the image widgets are, the way terminals with the kitty graphics protocol (Ghostty, kitty, WezTerm) show
them; a caption strip below names the feature.

Usage: uv run --extra ml python scripts/build_demo_gif.py DEMO_FOLDER OUTPUT.gif
(DEMO_FOLDER from scripts/build_demo_photos.py, indexed with ``lazyrate index``; the scenes rate photos, so run it on
a copy if you want to render again from the same state.)
"""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont
from rich.console import Console

from lazyrate.app import ImageRaterApp
from lazyrate.embeddings import ClipEmbedder
from lazyrate.media import scan_media_files
from lazyrate.session import RatingSession, SortOrder
from lazyrate.store import RatingStore
from lazyrate.terminal_images import ImageWidget

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.segment import Segment
    from textual.pilot import Pilot

TERMINAL_COLUMNS = 150
TERMINAL_ROWS = 44
FONT_PATH = "/System/Library/Fonts/Menlo.ttc"
CAPTION_FONT_PATH = "/System/Library/Fonts/SFNS.ttf"
FONT_SIZE_PX = 15
CELL_WIDTH_PX = 9
CELL_HEIGHT_PX = 19
CAPTION_HEIGHT_PX = 46
CAPTION_FONT_SIZE_PX = 22
CAPTION_BACKGROUND = (24, 24, 28)
CAPTION_COLOR = (235, 235, 235)
DEFAULT_FOREGROUND = (220, 220, 220)
DEFAULT_BACKGROUND = (12, 12, 12)
OUTPUT_WIDTH_PX = 1200
GIF_COLOR_COUNT = 256
SETTLE_POLL_SECONDS = 0.1
MAX_SETTLE_SECONDS = 20.0
AI_READY_TIMEOUT_SECONDS = 120.0
MAX_VIEW_KEY_PRESSES = 10


@dataclass(frozen=True, slots=True)
class Scene:
    caption: str
    keys: tuple[str, ...]
    """Key names for Textual's pilot; ``text:...`` types the text."""
    duration_seconds: float
    settle_seconds: float = 1.0
    sort_order: SortOrder | None = None
    """Press ``s`` until the view is sorted like this (the available orders depend on the state)."""
    section_containing: str | None = None
    """Then press ``J`` until the current section's label contains this."""


RATING_CAPTION = "Rate with one key: 1\u20135 stars, 0 or x rejects"
SCENES = (
    Scene("All photos of a folder tree as a grid, one section per folder", ("s", "s"), 3.0),
    Scene(RATING_CAPTION, ("right", "5"), 1.6),
    Scene(RATING_CAPTION, ("x",), 1.6),
    Scene("Big preview, with camera, lens, date and place", ("p",), 3.0),
    Scene("A map of where the photos were taken", ("m",), 3.0),
    Scene("Full view, one key per photo", ("m", "enter"), 2.6),
    Scene("Bursts and copies grouped; the sharpest shot is marked best?", ("escape", "d"), 3.4),
    Scene("Search by place …", ("d", "slash", "text:madeira", "enter"), 3.0),
    Scene("… or by what is in the photo (AI, on your machine)", ("escape", "slash", "text:yellow tram", "enter"), 3.0),
    Scene(
        "Receipts and documents suggested for rejection, from the first photo on (AI)",
        ("escape",),
        3.6,
        sort_order=SortOrder.SUGGESTED,
        section_containing="suggested rejected",
    ),
)


@dataclass(frozen=True, slots=True)
class Frame:
    image: Image.Image
    duration_seconds: float


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    demo_root = Path(sys.argv[1]).expanduser().resolve()
    output_path = Path(sys.argv[2]).expanduser().resolve()
    frames = asyncio.run(record_frames(demo_root))
    write_gif(frames, output_path=output_path)
    print(f"{len(frames)} frames -> {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
    return 0


async def record_frames(demo_root: Path) -> list[Frame]:
    """Runs inside ``demo_root`` with relative paths, so the sidebar shows ``.lazyrate.sqlite``, not where the demo
    folder happens to be."""
    os.chdir(demo_root)
    database_path = Path(RatingStore.DEFAULT_FILE_NAME)
    store = RatingStore(database_path)
    session = RatingSession(scan_result=scan_media_files(Path()), store=store)
    app = ImageRaterApp(session=session, database_path=database_path, embedder_factory=ClipEmbedder)
    fonts = Fonts.load()
    frames: list[Frame] = []
    async with app.run_test(size=(TERMINAL_COLUMNS, TERMINAL_ROWS)) as pilot:
        await wait_until(pilot, lambda: app._session.suggestion_count > 0, timeout_seconds=AI_READY_TIMEOUT_SECONDS)
        for scene in SCENES:
            await press_keys(pilot, scene.keys)
            await reach_view(pilot, app, scene=scene)
            await settle(pilot, app, extra_seconds=scene.settle_seconds)
            frame_image = render_frame(app, fonts=fonts, caption=scene.caption)
            frames.append(Frame(image=frame_image, duration_seconds=scene.duration_seconds))
    store.close()
    return frames


async def press_keys(pilot: Pilot, keys: tuple[str, ...]) -> None:
    for key in keys:
        if key.startswith("text:"):
            await pilot.press(*key.removeprefix("text:"))
        else:
            await pilot.press(key)
        await pilot.pause(0.15)


async def reach_view(pilot: Pilot, app: ImageRaterApp, *, scene: Scene) -> None:
    for _ in range(MAX_VIEW_KEY_PRESSES):
        if scene.sort_order is None or app._session.sort_order is scene.sort_order:
            break
        await press_keys(pilot, ("s",))
    if scene.section_containing is not None:
        await press_keys(pilot, ("home",))
    for _ in range(MAX_VIEW_KEY_PRESSES):
        section_position = app._session.current_section_position
        if scene.section_containing is None or (
            section_position is not None and scene.section_containing in section_position.section.label
        ):
            break
        await press_keys(pilot, ("J",))


async def settle(pilot: Pilot, app: ImageRaterApp, *, extra_seconds: float) -> None:
    """Until every shown image widget has its picture (previews decode in the background), then a little longer."""
    await wait_until(pilot, lambda: all_images_loaded(app), timeout_seconds=MAX_SETTLE_SECONDS)
    await pilot.pause(extra_seconds)


async def wait_until(pilot: Pilot, is_done: Callable[[], bool], *, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not is_done() and time.monotonic() < deadline:
        await pilot.pause(SETTLE_POLL_SECONDS)


def all_images_loaded(app: ImageRaterApp) -> bool:
    placeholders = [widget for widget in app.query("#placeholder") if widget.display and widget.region.area > 0]
    return not any("loading" in str(widget.render()) for widget in placeholders)


@dataclass(frozen=True, slots=True)
class Fonts:
    terminal: ImageFont.FreeTypeFont
    terminal_bold: ImageFont.FreeTypeFont
    caption: ImageFont.FreeTypeFont

    @classmethod
    def load(cls) -> Fonts:
        return cls(
            terminal=ImageFont.truetype(FONT_PATH, FONT_SIZE_PX, index=0),
            terminal_bold=ImageFont.truetype(FONT_PATH, FONT_SIZE_PX, index=1),
            caption=ImageFont.truetype(CAPTION_FONT_PATH, CAPTION_FONT_SIZE_PX),
        )


def render_frame(app: ImageRaterApp, *, fonts: Fonts, caption: str) -> Image.Image:
    width_px = TERMINAL_COLUMNS * CELL_WIDTH_PX
    height_px = TERMINAL_ROWS * CELL_HEIGHT_PX
    frame = Image.new("RGB", (width_px, height_px + CAPTION_HEIGHT_PX), DEFAULT_BACKGROUND)
    draw_cells(ImageDraw.Draw(frame), segments=record_screen_segments(app), fonts=fonts)
    paste_images(frame, app)
    draw_caption(ImageDraw.Draw(frame), caption=caption, top_px=height_px, width_px=width_px, font=fonts.caption)
    return frame


def record_screen_segments(app: ImageRaterApp) -> list[Segment]:
    """The cells Textual sends to the terminal, as in ``App.export_screenshot``."""
    console = Console(
        width=TERMINAL_COLUMNS,
        height=TERMINAL_ROWS,
        file=io.StringIO(),
        force_terminal=True,
        color_system="truecolor",
        record=True,
        legacy_windows=False,
        safe_box=False,
    )
    screen_render = app.screen._compositor.render_update(full=True, screen_stack=app._background_screens)
    console.print(screen_render)
    return list(console._record_buffer)


def draw_cells(draw: ImageDraw.ImageDraw, *, segments: list[Segment], fonts: Fonts) -> None:
    column = 0
    row = 0
    for segment in segments:
        if segment.control:
            continue
        style = segment.style
        foreground = to_rgb(style.color if style else None, default=DEFAULT_FOREGROUND)
        background = to_rgb(style.bgcolor if style else None, default=DEFAULT_BACKGROUND)
        if style is not None and style.reverse:
            foreground, background = background, foreground
        font = fonts.terminal_bold if style is not None and style.bold else fonts.terminal
        for character in segment.text:
            if character == "\n":
                column, row = 0, row + 1
                continue
            left_px, top_px = column * CELL_WIDTH_PX, row * CELL_HEIGHT_PX
            draw.rectangle((left_px, top_px, left_px + CELL_WIDTH_PX - 1, top_px + CELL_HEIGHT_PX - 1), fill=background)
            if character.strip():
                draw.text((left_px, top_px + 1), character, font=font, fill=foreground)
            column += 1


def to_rgb(color: object, *, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if color is None or getattr(color, "is_default", True):
        return default
    triplet = color.get_truecolor()  # type: ignore[attr-defined]
    return (triplet.red, triplet.green, triplet.blue)


def paste_images(frame: Image.Image, app: ImageRaterApp) -> None:
    """Each visible image widget's picture over its cells, fitted like the terminal fits it."""
    for widget in app.query(ImageWidget):
        image = widget.image
        region = widget.content_region
        if not isinstance(image, Image.Image) or not widget.display or region.area == 0:
            continue
        box_width_px = region.width * CELL_WIDTH_PX
        box_height_px = region.height * CELL_HEIGHT_PX
        fitted_image = image.convert("RGB").resize((box_width_px, box_height_px), Image.Resampling.LANCZOS)
        frame.paste(fitted_image, (region.x * CELL_WIDTH_PX, region.y * CELL_HEIGHT_PX))


def draw_caption(
    draw: ImageDraw.ImageDraw, *, caption: str, top_px: int, width_px: int, font: ImageFont.FreeTypeFont
) -> None:
    draw.rectangle((0, top_px, width_px, top_px + CAPTION_HEIGHT_PX), fill=CAPTION_BACKGROUND)
    text_width_px = draw.textlength(caption, font=font)
    draw.text(
        ((width_px - text_width_px) / 2, top_px + (CAPTION_HEIGHT_PX - CAPTION_FONT_SIZE_PX) / 2 - 2),
        caption,
        font=font,
        fill=CAPTION_COLOR,
    )


def write_gif(frames: list[Frame], *, output_path: Path) -> None:
    """ffmpeg with one palette for all frames (photos need it) and each frame's own duration."""
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to write the GIF")
    with tempfile.TemporaryDirectory() as temporary_folder:
        folder = Path(temporary_folder)
        concat_lines: list[str] = []
        for index, frame in enumerate(frames):
            frame_path = folder / f"frame_{index:03d}.png"
            frame.image.save(frame_path)
            concat_lines += [f"file '{frame_path}'", f"duration {frame.duration_seconds}"]
        concat_lines.append(f"file '{folder / f'frame_{len(frames) - 1:03d}.png'}'")
        concat_path = folder / "frames.txt"
        concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        filter_graph = (
            f"scale={OUTPUT_WIDTH_PX}:-1:flags=lanczos,split[a][b];"
            f"[a]palettegen=max_colors={GIF_COLOR_COUNT}:stats_mode=full[p];"
            "[b][p]paletteuse=dither=sierra2_4a"
        )
        subprocess.run(
            [
                *("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_path)),
                *("-filter_complex", filter_graph, "-loop", "0", str(output_path)),
            ],
            check=True,
        )


if __name__ == "__main__":
    sys.exit(main())
