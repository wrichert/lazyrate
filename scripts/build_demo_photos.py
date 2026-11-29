"""Build a demo photo folder from public-domain / CC0 photos (Openverse), for the README animation.

Photos found on the web rarely keep their camera data and GPS, so each trip sets them on purpose: place, camera and
date, so that the map, places, camera filters and date sorting have something to show. Bursts are made from one
photo by small crops, one of them blurred (for the sharpest-of-burst hint). A few photos of receipts and documents
show the one-off detection. Sources and licences are written to ``CREDITS.json`` in the folder.

Usage: uv run python scripts/build_demo_photos.py DEMO_FOLDER
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from PIL import ExifTags, Image, ImageFilter

OPENVERSE_SEARCH_URL = "https://api.openverse.org/v1/images/"
USER_AGENT = "demo-image-fetch/1.0"
LICENSES = "cc0,pdm"
MAX_EDGE_PX = 1600
MIN_EDGE_PX = 700
REQUEST_PAUSE_SECONDS = 1.5
WIKIMEDIA_UPLOAD_PREFIX = "https://upload.wikimedia.org/wikipedia/commons/"
WIKIMEDIA_THUMBNAIL_WIDTH_PX = 1280
"""One of Wikimedia's standard thumbnail sizes; full-size downloads get rate-limited."""
RANDOM_SEED = 7
BURST_SHOT_COUNT = 3
BURST_CROP_RATIO = 0.04
BURST_BLUR_RADIUS_PX = 4
GPS_JITTER_DEG = 0.03


@dataclass(frozen=True, slots=True)
class Camera:
    maker: str
    model: str
    lens: str | None


@dataclass(frozen=True, slots=True)
class Trip:
    folder: str
    queries: tuple[str, ...]
    photos_per_query: int
    camera: Camera
    start: datetime
    latitude_deg: float | None
    longitude_deg: float | None
    burst_count: int


@dataclass(frozen=True, slots=True)
class FoundPhoto:
    url: str
    title: str
    creator: str | None
    license: str
    source_page: str


NIKON = Camera(maker="NIKON CORPORATION", model="NIKON Z 6_2", lens="NIKKOR Z 24-70mm f/4 S")
IPHONE = Camera(maker="Apple", model="iPhone 15 Pro", lens="iPhone 15 Pro back triple camera 6.86mm f/1.78")
TRIPS = (
    Trip(
        folder="2024-08 Madeira",
        queries=("madeira island", "funchal", "madeira levada", "madeira coast"),
        photos_per_query=6,
        camera=NIKON,
        start=datetime(2024, 8, 12, 9, 0),
        latitude_deg=32.70,
        longitude_deg=-16.95,
        burst_count=2,
    ),
    Trip(
        folder="2024-06 Lisbon",
        queries=("lisbon tram", "lisbon street", "lisbon"),
        photos_per_query=5,
        camera=IPHONE,
        start=datetime(2024, 6, 3, 10, 0),
        latitude_deg=38.71,
        longitude_deg=-9.14,
        burst_count=1,
    ),
    Trip(
        folder="2025-01 Alps",
        queries=("swiss alps snow", "mountain winter"),
        photos_per_query=6,
        camera=NIKON,
        start=datetime(2025, 1, 4, 11, 0),
        latitude_deg=46.02,
        longitude_deg=7.75,
        burst_count=1,
    ),
    Trip(
        folder="2025-03 Phone",
        queries=("dog", "cat sleeping", "breakfast", "garden flowers", "receipt", "printed document page"),
        photos_per_query=3,
        camera=IPHONE,
        start=datetime(2025, 3, 2, 8, 0),
        latitude_deg=None,
        longitude_deg=None,
        burst_count=0,
    ),
)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    demo_root = Path(sys.argv[1]).expanduser()
    demo_root.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(RANDOM_SEED)
    credits: list[dict[str, str | None]] = []
    seen_urls: set[str] = set()
    for trip in TRIPS:
        credits.extend(build_trip(trip, demo_root=demo_root, randomizer=randomizer, seen_urls=seen_urls))
    (demo_root / "CREDITS.json").write_text(json.dumps(credits, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(credits)} photos in {demo_root}", file=sys.stderr)
    return 0


def build_trip(
    trip: Trip, *, demo_root: Path, randomizer: random.Random, seen_urls: set[str]
) -> list[dict[str, str | None]]:
    trip_folder = demo_root / trip.folder
    trip_folder.mkdir(exist_ok=True)
    credits: list[dict[str, str | None]] = []
    captured_at = trip.start
    photo_number = 1
    for query in trip.queries:
        for found_photo in search_photos(query, count=trip.photos_per_query, seen_urls=seen_urls):
            image = download_image(found_photo.url)
            if image is None:
                continue
            captured_at += timedelta(minutes=randomizer.randint(20, 240))
            is_burst = len([c for c in credits if c["burst"]]) < trip.burst_count * BURST_SHOT_COUNT and (
                photo_number % 4 == 2
            )
            shots = build_burst(image) if is_burst else [image]
            for shot_index, shot in enumerate(shots):
                file_name = f"DSC_{photo_number:04d}.jpg"
                save_with_metadata(
                    shot,
                    trip_folder / file_name,
                    trip=trip,
                    captured_at=captured_at + timedelta(seconds=shot_index),
                    randomizer=randomizer,
                )
                credits.append(
                    {
                        "file": f"{trip.folder}/{file_name}",
                        "title": found_photo.title,
                        "creator": found_photo.creator,
                        "license": found_photo.license,
                        "source": found_photo.source_page,
                        "burst": "yes" if is_burst else None,
                    }
                )
                photo_number += 1
    print(f"{trip.folder}: {photo_number - 1} photos", file=sys.stderr)
    return credits


def search_photos(query: str, *, count: int, seen_urls: set[str]) -> list[FoundPhoto]:
    parameters = urllib.parse.urlencode(
        {"q": query, "license": LICENSES, "page_size": count * 3, "mature": "false", "category": "photograph"}
    )
    request = urllib.request.Request(f"{OPENVERSE_SEARCH_URL}?{parameters}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        results = json.load(response)["results"]
    time.sleep(REQUEST_PAUSE_SECONDS)
    found_photos: list[FoundPhoto] = []
    for result in results:
        is_too_small = min(result.get("width") or 0, result.get("height") or 0) < MIN_EDGE_PX
        is_jpeg = result["url"].lower().endswith((".jpg", ".jpeg"))
        if result["url"] in seen_urls or is_too_small or not is_jpeg:
            continue
        seen_urls.add(result["url"])
        found_photos.append(
            FoundPhoto(
                url=result["url"],
                title=result.get("title") or "",
                creator=result.get("creator"),
                license=result["license"],
                source_page=result.get("foreign_landing_url") or result["url"],
            )
        )
        if len(found_photos) == count:
            break
    return found_photos


def download_image(url: str) -> Image.Image | None:
    request = urllib.request.Request(to_download_url(url), headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (OSError, ValueError) as error:
        print(f"skipped {url}: {error}", file=sys.stderr)
        return None
    time.sleep(REQUEST_PAUSE_SECONDS)
    image.thumbnail((MAX_EDGE_PX, MAX_EDGE_PX), Image.Resampling.LANCZOS)
    return image


def to_download_url(url: str) -> str:
    """Wikimedia files as a standard-size thumbnail (``.../thumb/a/ab/Name.jpg/1280px-Name.jpg``)."""
    if not url.startswith(WIKIMEDIA_UPLOAD_PREFIX) or "/thumb/" in url:
        return url
    file_path = url.removeprefix(WIKIMEDIA_UPLOAD_PREFIX)
    file_name = file_path.rsplit("/", 1)[-1]
    return f"{WIKIMEDIA_UPLOAD_PREFIX}thumb/{file_path}/{WIKIMEDIA_THUMBNAIL_WIDTH_PX}px-{file_name}"


def build_burst(image: Image.Image) -> list[Image.Image]:
    """Three shots a second apart: slightly different crops, the last one blurred (camera shake)."""
    width_px, height_px = image.size
    shots: list[Image.Image] = []
    for shot_index in range(BURST_SHOT_COUNT):
        offset_px = round(shot_index * BURST_CROP_RATIO * width_px / 2)
        shot = image.crop((offset_px, 0, width_px - round(BURST_CROP_RATIO * width_px) + offset_px, height_px))
        if shot_index == BURST_SHOT_COUNT - 1:
            shot = shot.filter(ImageFilter.GaussianBlur(BURST_BLUR_RADIUS_PX))
        shots.append(shot)
    return shots


def save_with_metadata(
    image: Image.Image, path: Path, *, trip: Trip, captured_at: datetime, randomizer: random.Random
) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = trip.camera.maker
    exif[ExifTags.Base.Model] = trip.camera.model
    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    exif_ifd[ExifTags.Base.DateTimeOriginal] = captured_at.strftime("%Y:%m:%d %H:%M:%S")
    if trip.camera.lens is not None:
        exif_ifd[ExifTags.Base.LensModel] = trip.camera.lens
    if trip.latitude_deg is not None and trip.longitude_deg is not None:
        latitude_deg = trip.latitude_deg + randomizer.uniform(-GPS_JITTER_DEG, GPS_JITTER_DEG) * 4
        longitude_deg = trip.longitude_deg + randomizer.uniform(-GPS_JITTER_DEG, GPS_JITTER_DEG) * 6
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps_ifd[ExifTags.GPS.GPSLatitudeRef] = "N" if latitude_deg >= 0 else "S"
        gps_ifd[ExifTags.GPS.GPSLatitude] = to_degrees_minutes_seconds(latitude_deg)
        gps_ifd[ExifTags.GPS.GPSLongitudeRef] = "E" if longitude_deg >= 0 else "W"
        gps_ifd[ExifTags.GPS.GPSLongitude] = to_degrees_minutes_seconds(longitude_deg)
    image.save(path, quality=88, exif=exif)


def to_degrees_minutes_seconds(value_deg: float) -> tuple[float, float, float]:
    absolute_deg = abs(value_deg)
    degrees = int(absolute_deg)
    minutes = int((absolute_deg - degrees) * 60)
    seconds = round(((absolute_deg - degrees) * 60 - minutes) * 60, 2)
    return (float(degrees), float(minutes), seconds)


if __name__ == "__main__":
    sys.exit(main())
