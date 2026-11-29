from __future__ import annotations

import urllib.error
import urllib.request
from typing import TYPE_CHECKING

import pytest

from lazyrate.map_server import MapServer

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def map_server(tmp_path: Path) -> Iterator[MapServer]:
    root = tmp_path / "photos"
    (root / "2024 trip").mkdir(parents=True)
    (root / "2024 trip" / "a b.jpg").write_bytes(b"jpeg bytes")
    (tmp_path / "secret.txt").write_text("not a photo")
    page_path = root / ".lazyrate-map.html"
    page_path.write_text("<html>map</html>")
    server = MapServer(root=root, page_path=page_path).start()
    yield server
    server.stop()


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read()


def fetch_status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def test_serves_the_page_on_the_loopback_interface(map_server: MapServer) -> None:
    page = fetch(map_server.url)

    assert map_server.url.startswith("http://127.0.0.1:")
    assert page == b"<html>map</html>"


def test_serves_photos_by_path_relative_to_the_page(map_server: MapServer) -> None:
    photo_url = map_server.url.replace("map.html", "photo/2024%20trip/a%20b.jpg")

    photo = fetch(photo_url)

    assert photo == b"jpeg bytes"


@pytest.mark.parametrize("relative_url", ["photo/../../secret.txt", "photo/%2E%2E/%2E%2E/secret.txt", "other.html"])
def test_nothing_outside_the_photo_folder_is_served(map_server: MapServer, relative_url: str) -> None:
    status = fetch_status(map_server.url.replace("map.html", relative_url))

    assert status == 404


def test_urls_without_the_token_are_refused(map_server: MapServer) -> None:
    port_url = map_server.url.rsplit("/", 2)[0]

    status = fetch_status(f"{port_url}/map.html")

    assert status == 404
