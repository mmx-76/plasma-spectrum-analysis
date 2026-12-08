"""Resumable, checksum-verified download of the Zenodo archive parts.

Each part is fetched as fixed-size byte-range segments over a few parallel HTTP
connections (Zenodo throttles single connections to a few MB/s). A segment is a
plain file whose size *is* its progress, so an interrupted download resumes
where it stopped with no bookkeeping. When every segment of a part has arrived
they are concatenated into the part file while its md5 is computed in the same
pass; the part is only accepted if the md5 matches the Zenodo manifest.

Free disk space is checked before starting and again while downloading.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

from .config import MANIFEST_PATH

USER_AGENT = "plasma-oes-analysis/1.0 (python-requests; reproducible research download)"
CHUNK = 1 << 20                     # 1 MiB network read size
GiB = 1 << 30


class DownloadError(RuntimeError):
    """Raised when a download cannot complete (checksum, disk space, HTTP)."""


# ------------------------------------------------------------------ helpers --
def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    """The committed copy of the Zenodo file list (names, sizes, md5, URLs)."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def refresh_manifest(record_url: str, timeout: float = 60) -> dict:
    """Fetch the live record from the Zenodo API (used to detect a changed record)."""
    r = requests.get(record_url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    rec = r.json()
    return {f["key"]: {"size": f["size"], "md5": f["checksum"].split(":", 1)[1]} for f in rec["files"]}


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def md5_file(path: Path, chunk: int = 8 * CHUNK) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:,.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def http_get_range(session: requests.Session, url: str, start: int, end: int, sink,
                   *, timeout=(30, 120), on_bytes: Callable[[int], None] | None = None) -> int:
    """Stream bytes [start, end] (inclusive) of ``url`` into ``sink.write``. Returns bytes written."""
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
    with session.get(url, headers=headers, stream=True, timeout=timeout) as r:
        if r.status_code == 200 and start == 0:
            pass                                  # server ignored Range but this is the whole file
        elif r.status_code != 206:
            raise DownloadError(f"HTTP {r.status_code} for {url} bytes={start}-{end}")
        n = 0
        expected = end - start + 1
        for chunk in r.iter_content(CHUNK):
            if not chunk:
                continue
            take = chunk[: expected - n]
            sink.write(take)
            n += len(take)
            if on_bytes:
                on_bytes(len(take))
            if n >= expected:
                break
        return n


# -------------------------------------------------------------- data types --
@dataclass
class Segment:
    part: str
    index: int
    start: int          # inclusive byte offset in the part
    end: int            # inclusive
    path: Path

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def have(self) -> int:
        try:
            return min(self.path.stat().st_size, self.length)
        except FileNotFoundError:
            return 0


@dataclass
class PartJob:
    key: str
    url: str
    size: int
    md5: str
    final: Path
    marker: Path
    segdir: Path
    segments: list[Segment] = field(default_factory=list)
    attempts: int = 0

    def is_verified(self) -> bool:
        if not (self.final.exists() and self.marker.exists()):
            return False
        try:
            info = json.loads(self.marker.read_text())
        except (OSError, ValueError):
            return False
        return info.get("md5") == self.md5 and self.final.stat().st_size == self.size


class _Progress:
    def __init__(self, total: int, already: int, log: Callable[[str], None], every: float = 30.0):
        self.total, self.done, self.start_done = total, already, already
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.log, self.every = log, every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n

    def line(self) -> str:
        with self.lock:
            done = self.done
        dt = max(time.time() - self.t0, 1e-6)
        rate = (done - self.start_done) / dt
        eta = (self.total - done) / rate if rate > 0 else float("inf")
        eta_s = f"{eta / 60:,.0f} min" if eta != float("inf") else "?"
        return (f"[download] {_fmt_bytes(done)} / {_fmt_bytes(self.total)} "
                f"({100 * done / max(self.total, 1):.1f} %) at {_fmt_bytes(rate)}/s, ETA {eta_s}")

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self.log(self.line())

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


# ------------------------------------------------------------ main routine --
def plan_parts(manifest: dict, dest: Path, segment_size: int) -> list[PartJob]:
    jobs = []
    for f in sorted(manifest["files"], key=lambda f: f["key"]):
        key = f["key"]
        job = PartJob(key=key, url=f["url"], size=int(f["size"]), md5=f["md5"],
                      final=dest / key, marker=dest / f"{key}.verified.json",
                      segdir=dest / f"{key}.segments")
        for i, start in enumerate(range(0, job.size, segment_size)):
            end = min(start + segment_size, job.size) - 1
            job.segments.append(Segment(key, i, start, end, job.segdir / f"{i:04d}.seg"))
        jobs.append(job)
    return jobs


def download_parts(manifest: dict, dest: Path, *, connections: int = 6,
                   segment_size: int = 256 * (1 << 20), min_free_bytes: int = 5 * GiB,
                   reserve_bytes: int = 8 * GiB, max_attempts: int = 3,
                   log: Callable[[str], None] = print,
                   session_factory: Callable[[], requests.Session] = requests.Session,
                   progress_every: float = 30.0) -> list[Path]:
    """Download (or resume) every part in ``manifest`` into ``dest``; return the part paths.

    ``reserve_bytes`` is extra headroom kept free for later pipeline stages and the
    concatenation step (one part is briefly stored twice).
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = plan_parts(manifest, dest, segment_size)
    pending = [j for j in jobs if not j.is_verified()]
    total = sum(j.size for j in jobs)
    already = sum(j.size for j in jobs if j not in pending) + sum(s.have() for j in pending for s in j.segments)
    if not pending:
        log(f"[download] all {len(jobs)} parts present and verified ({_fmt_bytes(total)})")
        return [j.final for j in jobs]

    still_needed = total - already
    largest_part = max(j.size for j in pending)
    need = still_needed + largest_part + reserve_bytes
    free = free_bytes(dest)
    log(f"[download] {len(pending)} of {len(jobs)} parts to fetch; {_fmt_bytes(still_needed)} left; "
        f"free disk {_fmt_bytes(free)}; need about {_fmt_bytes(need)} including headroom")
    if free < need:
        raise DownloadError(
            f"Not enough disk space in {dest}: {_fmt_bytes(free)} free, about {_fmt_bytes(need)} needed. "
            "Free some space, point --data-dir at a bigger drive, or use --sample.")

    local = threading.local()
    abort = threading.Event()

    def session() -> requests.Session:
        if not hasattr(local, "s"):
            local.s = session_factory()
        return local.s

    def fetch_segment(job: PartJob, seg: Segment, progress: _Progress) -> None:
        seg.path.parent.mkdir(parents=True, exist_ok=True)
        delay = 2.0
        for attempt in range(1, 9):
            if abort.is_set():
                raise DownloadError("aborted")
            have = seg.have()
            if have >= seg.length:
                return
            if free_bytes(dest) < min_free_bytes:
                abort.set()
                raise DownloadError(f"Disk space fell below {_fmt_bytes(min_free_bytes)}; stopping.")
            try:
                with open(seg.path, "ab") as fh:
                    http_get_range(session(), job.url, seg.start + have, seg.end, fh, on_bytes=progress.add)
                if seg.have() >= seg.length:
                    return
            except (requests.RequestException, DownloadError, OSError) as exc:
                if isinstance(exc, DownloadError) and "Disk space" in str(exc):
                    raise
                log(f"[download] {seg.part} segment {seg.index}: {type(exc).__name__}: {exc} "
                    f"(attempt {attempt}, retrying in {delay:.0f}s)")
                time.sleep(delay)
                delay = min(delay * 2, 120)
        raise DownloadError(f"{seg.part} segment {seg.index} failed after repeated attempts")

    def assemble(job: PartJob) -> bool:
        tmp = job.final.with_name(job.final.name + ".partial")
        h = hashlib.md5()
        with open(tmp, "wb") as out:
            for seg in job.segments:
                if seg.path.stat().st_size != seg.length:
                    raise DownloadError(f"{seg.path} has wrong size")
                with open(seg.path, "rb") as fh:
                    while block := fh.read(8 * CHUNK):
                        h.update(block)
                        out.write(block)
        digest = h.hexdigest()
        if digest != job.md5:
            log(f"[download] md5 MISMATCH for {job.key}: got {digest}, expected {job.md5}; re-downloading")
            tmp.unlink(missing_ok=True)
            shutil.rmtree(job.segdir, ignore_errors=True)
            return False
        tmp.replace(job.final)
        job.marker.write_text(json.dumps({"md5": digest, "size": job.size,
                                          "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        shutil.rmtree(job.segdir, ignore_errors=True)
        log(f"[download] {job.key} complete, md5 verified ({digest})")
        return True

    with _Progress(total, already, log, progress_every) as progress, \
            ThreadPoolExecutor(max_workers=connections, thread_name_prefix="dl") as pool:
        outstanding: dict[Future, PartJob] = {}
        remaining: dict[str, int] = {}

        def submit(job: PartJob) -> None:
            job.attempts += 1
            remaining[job.key] = len(job.segments)
            for seg in job.segments:
                outstanding[pool.submit(fetch_segment, job, seg, progress)] = job

        for job in pending:
            submit(job)
        while outstanding:
            done, _ = wait(list(outstanding), return_when=FIRST_COMPLETED)
            for fut in done:
                job = outstanding.pop(fut)
                exc = fut.exception()
                if exc is not None:
                    abort.set()
                    for other in outstanding:
                        other.cancel()
                    raise DownloadError(f"{job.key}: {exc}") from exc
                remaining[job.key] -= 1
                if remaining[job.key] == 0 and not assemble(job):
                    if job.attempts >= max_attempts:
                        abort.set()
                        raise DownloadError(f"{job.key}: md5 mismatch after {job.attempts} attempts")
                    progress.add(-job.size)
                    submit(job)
        log(progress.line())
    log(f"[download] all {len(jobs)} parts downloaded and verified")
    return [j.final for j in jobs]


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI
    import argparse

    from .config import data_paths

    ap = argparse.ArgumentParser(description="Download the Zenodo archive parts (resumable, md5-verified).")
    ap.add_argument("--data-dir")
    ap.add_argument("--connections", type=int, default=6)
    args = ap.parse_args(argv)
    paths = data_paths(args.data_dir).ensure()
    logfile = open(paths.raw / "download.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    try:
        download_parts(load_manifest(), paths.raw, connections=args.connections, log=log)
    except DownloadError as exc:
        log(f"[download] FAILED: {exc}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
