"""HTTP server hosting the ``APIRouter`` via Python's built-in ``ThreadingHTTPServer``."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from delhivery_delay.api.router import APIRouter
from delhivery_delay.config.settings import AppSettings
from delhivery_delay.core.logging import get_logger

logger = get_logger(__name__)


def _make_handler(router: APIRouter) -> type[BaseHTTPRequestHandler]:
    """Bind an ``APIRouter`` instance into a ``BaseHTTPRequestHandler`` subclass."""

    class DelayRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return None
            raw = self.rfile.read(length).decode("utf-8")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            response = router.dispatch("GET", self.path)
            self._send_json(response.status_code, response.body)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            response = router.dispatch("POST", self.path, body)
            self._send_json(response.status_code, response.body)

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("HTTP request: " + format, *args)

    return DelayRequestHandler


class DelayAPIServer:
    """Manages lifecycle of the threaded HTTP inference API server."""

    def __init__(self, settings: AppSettings | None = None, router: APIRouter | None = None) -> None:
        self.settings = settings or AppSettings.get_instance()
        self.router = router or APIRouter(self.settings)
        self._httpd: ThreadingHTTPServer | None = None
        self._lock = threading.Lock()
        self._serve_thread_id: int | None = None

    def start(self) -> tuple[str, int]:
        """Bind and start the HTTP server without blocking (useful for embedded/test runs)."""
        handler_cls = _make_handler(self.router)
        self._httpd = ThreadingHTTPServer(
            (self.settings.api.host, self.settings.api.port), handler_cls
        )
        host, port = self._httpd.server_address[0], int(self._httpd.server_address[1])
        logger.info(
            "Delay Prediction API listening",
            extra={"extra_fields": {"host": host, "port": port}},
        )
        return str(host), port

    def serve_forever(self) -> None:
        """Start the server and block until interrupted."""
        if self._httpd is None:
            self.start()
        assert self._httpd is not None
        self._serve_thread_id = threading.get_ident()
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            logger.info("Shutting down API server")
        finally:
            self.stop()

    def stop(self) -> None:
        """Gracefully shut down and close the underlying HTTP socket thread-safely."""
        with self._lock:
            httpd = self._httpd
            serve_thread_id = self._serve_thread_id
            self._httpd = None
            self._serve_thread_id = None
        if httpd is not None:
            if serve_thread_id is not None and threading.get_ident() != serve_thread_id:
                httpd.shutdown()
            httpd.server_close()
