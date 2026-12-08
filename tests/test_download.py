"""The downloader must resume after interruptions and reject corrupted parts."""
from __future__ import annotations

import hashlib
import os

import pytest

from plasma_oes.download import DownloadError, download_parts


def _manifest(server, files: dict[str, bytes], md5_override: dict[str, str] | None = None) -> dict:
    md5_override = md5_override or {}
    return {"files": [
        {"key": name.strip("/"), "size": len(data), "url": server.url + name,
         "md5": md5_override.get(name, hashlib.md5(data).hexdigest())}
        for name, data in files.items()
    ]}


def test_download_resumes_and_verifies(tmp_path, range_server):
    seg = 4 << 20
    files = {"/part00": os.urandom(8 << 20), "/part01": os.urandom(123_457)}  # 2 segments
    server = range_server(files)
    server.fail_after["/part00"] = (2 << 20) + 5   # first request for part00 dies mid-stream
    manifest = _manifest(server, files)

    paths = download_parts(manifest, tmp_path, connections=3, segment_size=seg,
                           min_free_bytes=0, reserve_bytes=0, log=lambda m: None)

    for p, (name, data) in zip(paths, files.items()):
        assert p.read_bytes() == data
        assert (tmp_path / f"{name.strip('/')}.verified.json").exists()
        assert not (tmp_path / f"{name.strip('/')}.segments").exists()
    # the interrupted segment was resumed with a Range request that starts part-way into
    # the segment (after the whole 1 MiB chunks already saved), not from its beginning
    starts = [int(r.split("=")[1].split("-")[0]) for path, r in server.requests if path == "/part00"]
    assert any(s % seg != 0 for s in starts), server.requests

    # a second call is a no-op: nothing is fetched again
    n_before = len(server.requests)
    download_parts(manifest, tmp_path, min_free_bytes=0, reserve_bytes=0, log=lambda m: None)
    assert len(server.requests) == n_before


def test_download_rejects_bad_checksum(tmp_path, range_server):
    files = {"/part00": os.urandom(50_000)}
    server = range_server(files)
    manifest = _manifest(server, files, md5_override={"/part00": "0" * 32})
    with pytest.raises(DownloadError, match="md5"):
        download_parts(manifest, tmp_path, connections=2, segment_size=20_000, max_attempts=2,
                       min_free_bytes=0, reserve_bytes=0, log=lambda m: None)
    assert not (tmp_path / "part00").exists()


def test_download_refuses_when_disk_too_small(tmp_path, range_server):
    files = {"/part00": b"x" * 1000}
    server = range_server(files)
    manifest = _manifest(server, files)
    with pytest.raises(DownloadError, match="disk space"):
        download_parts(manifest, tmp_path, reserve_bytes=1 << 62, log=lambda m: None)
