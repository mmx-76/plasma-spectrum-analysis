"""Shared fixtures: a tiny HTTP server that honours Range requests (like Zenodo)."""
from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class RangeServer:
    """Serves in-memory files with HTTP Range support and optional injected faults."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.fail_after: dict[str, int] = {}     # path -> cut the connection after N bytes (once)
        self.requests: list[tuple[str, str]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # keep pytest output clean
                pass

            def do_GET(self):
                path = self.path
                server.requests.append((path, self.headers.get("Range", "")))
                data = server.files.get(path)
                if data is None:
                    self.send_error(404)
                    return
                start, end = 0, len(data) - 1
                m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else len(data) - 1
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:end + 1]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                cut = server.fail_after.pop(path, None)
                if cut is not None and cut < len(body):
                    self.wfile.write(body[:cut])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def range_server():
    servers = []

    def make(files: dict[str, bytes]) -> RangeServer:
        s = RangeServer(files)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()
