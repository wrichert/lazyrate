"""Serves the browser map on ``http://127.0.0.1`` instead of opening it as a ``file://`` page.

OpenStreetMap blocks tile requests without a ``Referer`` header, and browsers send none from ``file://`` pages
(Firefox gets the "Access blocked" tiles). From a local web server they send ``http://127.0.0.1:PORT/``, which OSM
accepts. The server also hands out the photos the map links to (browsers do not follow ``file://`` links from web
pages). It listens on the loopback interface only, and every URL carries a random token.
"""

from __future__ import annotations

import mimetypes
import secrets
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from pathlib import Path


class MapRequestHandler(BaseHTTPRequestHandler):
    """``/TOKEN/map.html``: the page; ``/TOKEN/photo/RELATIVE/PATH``: a photo inside the root; else 404."""

    server: MapHttpServer
    PAGE_NAME: ClassVar[str] = "map.html"
    PHOTO_PREFIX: ClassVar[str] = "photo/"

    def do_GET(self) -> None:
        prefix = f"/{self.server.token}/"
        request_path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if not request_path.startswith(prefix):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        name = request_path.removeprefix(prefix)
        if name == self.PAGE_NAME:
            self._send_file(self.server.page_path, content_type="text/html; charset=utf-8")
            return
        if not name.startswith(self.PHOTO_PREFIX):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        photo_path = (self.server.root / name.removeprefix(self.PHOTO_PREFIX)).resolve()
        if not photo_path.is_relative_to(self.server.root) or not photo_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(photo_path.name)[0] or "application/octet-stream"
        self._send_file(photo_path, content_type=content_type)

    def log_message(self, format: str, *args: object) -> None:
        """Silent: the terminal belongs to the UI."""

    def _send_file(self, path: Path, *, content_type: str) -> None:
        try:
            content = path.read_bytes()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)


class MapHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *, root: Path, page_path: Path) -> None:
        super().__init__((MapServer.HOST, 0), MapRequestHandler)
        self.root = root.resolve()
        self.page_path = page_path
        self.token = secrets.token_urlsafe(16)


class MapServer:
    """The map page and its photos on a free local port, served from a background thread until ``stop()``."""

    HOST = "127.0.0.1"

    def __init__(self, *, root: Path, page_path: Path) -> None:
        self._http_server = MapHttpServer(root=root, page_path=page_path)
        self._thread = threading.Thread(target=self._http_server.serve_forever, name="map-server", daemon=True)

    def __repr__(self) -> str:
        return f"MapServer({self.url})"

    @property
    def url(self) -> str:
        port = self._http_server.server_address[1]
        return f"http://{self.HOST}:{port}/{self._http_server.token}/{MapRequestHandler.PAGE_NAME}"

    def start(self) -> MapServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread.is_alive():
            self._http_server.shutdown()
        self._http_server.server_close()

    def serve_until_interrupted(self) -> None:
        """For ``lazyrate map``: serve in the foreground until Ctrl+C."""
        try:
            self._http_server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._http_server.server_close()
