"""Pull tool vectors and spectra out of the archive in parallel, skipping images.

Every xz block is handed to a worker process, which decompresses and verifies
it, finds the tar headers inside it (512-byte aligned, checksum-validated and
cross-checked against the next header), and keeps only ``tool.npy`` and
``spectra.npy`` payloads. A member that runs past the end of its block is
completed by decoding the start of the next block. Each member is handled by
exactly one worker: the one whose block contains its header.

Outputs in ``<data>/extracted``:
    spectra.npy           float16 (n_frames, 3072), rows in archive order
    frames.npz            per-row key, split, paired id and the 9 tool values
    *_tool_log_*.csv      the three tool-log CSVs, byte for byte
    extract_summary.json  counts, consistency checks and timing
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .config import N_PIXELS, TOOL_COLUMNS
from .xzblocks import ByteSource, XzLayout, decode_block

TAR = 512
WANTED = ("tool.npy", "spectra.npy")


def _round_up(n: int) -> int:
    return (n + TAR - 1) // TAR * TAR


def _parse_header(h: bytes):
    """TarInfo for a valid header, 'END' for a zero block, None otherwise."""
    if len(h) < TAR:
        return None
    if h == b"\0" * TAR:
        return "END"
    if h[257:262] != b"ustar":
        return None
    try:
        return tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
    except tarfile.HeaderError:
        return None


def _npy(payload: bytes) -> np.ndarray:
    return np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)


# --------------------------------------------------------------- worker side --
class _BlockReader:
    """Uncompressed bytes at absolute offsets, decoding (and caching) blocks on demand."""

    def __init__(self, source: ByteSource, layout: XzLayout, available: frozenset[int] | None,
                 cache_dir: Path | None):
        self.source, self.layout, self.available, self.cache_dir = source, layout, available, cache_dir
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.full: dict[int, bytes] = {}
        self.partial: dict[int, bytes] = {}

    def _cache_path(self, k: int) -> Path | None:
        return None if self.cache_dir is None else Path(self.cache_dir) / f"{k:05d}.xzblock"

    def raw(self, k: int) -> tuple[bytes, bool]:
        """Compressed bytes of block ``k`` and whether they came from the (verified) cache."""
        info = self.layout.blocks[k]
        p = self._cache_path(k)
        if p is not None and p.exists() and p.stat().st_size == info.padded_size:
            return p.read_bytes(), True
        return self.source.read(info.offset, info.padded_size), False

    def block(self, k: int) -> bytes:
        """Fully decoded and verified block ``k`` (cached on disk once verified)."""
        if k not in self.full:
            data, cached = self.raw(k)
            self.full[k] = decode_block(data, self.layout.blocks[k], self.layout.check_type)
            p = self._cache_path(k)
            if p is not None and not cached:
                tmp = p.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(p)
        return self.full[k]

    def has(self, k: int) -> bool:
        return self.available is None or k in self.available

    def get(self, offset: int, length: int, home: int) -> bytes | None:
        """Bytes [offset, offset+length) where block ``home`` is fully decoded and
        later blocks are decoded only as far as needed. None if unavailable."""
        out = bytearray()
        k = home
        while length > 0:
            if k >= len(self.layout.blocks):
                return None
            info = self.layout.blocks[k]
            if offset >= info.uncompressed_end:
                k += 1
                continue
            local = offset - info.uncompressed_offset
            n = min(length, info.uncompressed_size - local)
            if k == home or k in self.full:
                chunk = self.block(k)[local:local + n]
            else:
                if not self.has(k):
                    return None
                need = local + n
                buf = self.partial.get(k, b"")
                if len(buf) < need:
                    if need > info.uncompressed_size // 2:
                        buf = self.block(k)
                    else:
                        buf = decode_block(self.raw(k)[0], info, self.layout.check_type,
                                           max_length=max(need, 256 * 1024))
                        self.partial[k] = buf
                chunk = buf[local:local + n]
            out += chunk
            offset += n
            length -= n
            k += 1
        return bytes(out)

    def forget(self, keep: int) -> None:
        self.full = {k: v for k, v in self.full.items() if k == keep}
        self.partial = {}


_W: dict = {}


def _init_worker(source, layout, available, cache_dir) -> None:
    _W["reader"] = _BlockReader(source, layout, available, cache_dir)


def scan_block(k: int, reader: _BlockReader | None = None) -> dict:
    """Find every tar member whose header lies in block ``k`` and keep tool/spectra payloads."""
    reader = reader or _W["reader"]
    layout = reader.layout
    info = layout.blocks[k]
    data = reader.block(k)
    base = info.uncompressed_offset
    result = {"block": k, "keys_tool": [], "tool": [], "keys_spec": [], "spec": [],
              "headers": [], "incomplete": 0, "end": False}

    def header_at(pos: int):
        if pos + TAR <= len(data):
            return _parse_header(data[pos:pos + TAR])
        h = reader.get(base + pos, TAR, k)
        return None if h is None else _parse_header(h)

    # 1) first position where a valid header is followed by another valid header (or the
    #    block end). Zero blocks are not treated as the archive end here: runs of 512 zero
    #    bytes occur inside image data.
    pos = (-base) % TAR
    start = None
    while pos < len(data):
        ti = header_at(pos)
        if ti is not None and ti != "END":
            nxt = pos + TAR + _round_up(ti.size)
            if nxt >= len(data) or header_at(nxt) is not None:
                start = pos
                break
        pos += TAR
    if start is None:
        reader.forget(k)
        return _finish(result)

    # 2) walk the member chain to the end of the block
    pos = start
    long_name = None
    while pos < len(data):
        ti = header_at(pos)
        if ti == "END":
            result["end"] = True
            break
        if ti is None:
            if pos + TAR > len(data):        # header split across blocks, next one not scanned
                break
            raise ValueError(f"block {k}: broken tar chain at uncompressed offset {base + pos}")
        size = ti.size
        data_off = base + pos + TAR
        result["headers"].append((base + pos, size))
        if ti.type in (tarfile.GNUTYPE_LONGNAME, tarfile.XHDTYPE):
            payload = reader.get(data_off, size, k)
            if payload is not None:
                if ti.type == tarfile.GNUTYPE_LONGNAME:
                    long_name = payload.rstrip(b"\0").decode("utf-8", "surrogateescape")
                else:
                    for rec in payload.decode("utf-8", "surrogateescape").split("\n"):
                        if " path=" in rec:
                            long_name = rec.split(" path=", 1)[1]
        else:
            name = long_name or ti.name
            long_name = None
            leaf = name.rsplit("/", 1)[-1]
            if ti.isfile() and leaf in WANTED:
                key = name.rsplit("/", 2)[-2]
                payload = reader.get(data_off, size, k)
                if payload is None:
                    result["incomplete"] += 1
                else:
                    arr = _npy(payload)
                    if leaf == "tool.npy":
                        result["keys_tool"].append(key)
                        result["tool"].append(arr.astype(np.float64).ravel())
                    else:
                        result["keys_spec"].append(key)
                        result["spec"].append(arr.astype(np.float16).ravel())
        pos += TAR + _round_up(size)
    reader.forget(k)
    return _finish(result)


def _finish(result: dict) -> dict:
    result["tool"] = np.array(result["tool"], dtype=np.float64).reshape(-1, len(TOOL_COLUMNS))
    result["spec"] = np.array(result["spec"], dtype=np.float16).reshape(-1, N_PIXELS)
    result["headers"] = np.array(result["headers"], dtype=np.int64).reshape(-1, 2)
    return result


def _scan_job(k: int) -> dict:
    return scan_block(k)


# ---------------------------------------------------------------- main side --
def extract_logs(source: ByteSource, layout: XzLayout, out_dir: Path,
                 cache_dir: Path | None = None, log: Callable[[str], None] = print) -> list[Path]:
    """Sequentially read the archive start and save the tool-log CSVs (they precede the folders)."""
    reader = _BlockReader(source, layout, None, cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    pos = 0
    while True:
        k = layout.block_at(pos).number
        h = reader.get(pos, TAR, k)
        ti = _parse_header(h) if h else None
        if ti is None or ti == "END":
            break
        name = ti.name
        if ti.isfile() and name.endswith(".csv"):
            payload = reader.get(pos + TAR, ti.size, k)
            target = out_dir / Path(name).name
            target.write_bytes(payload)
            saved.append(target)
            log(f"[extract] saved {target.name} ({ti.size / 1e6:.1f} MB)")
            reader.full = {}
        elif not ti.isdir():
            break                                           # first data folder member: logs are done
        pos += TAR + _round_up(ti.size)
    return saved


@dataclass
class ExtractResult:
    n_frames: int
    spectra_path: Path
    frames_path: Path
    summary: dict


def _write_npy_header(fh, n_rows: int) -> None:
    header = {"descr": "<f2", "fortran_order": False, "shape": (n_rows, N_PIXELS)}
    text = repr(header).encode("latin1")
    text = text + b" " * (128 - 10 - 1 - len(text)) + b"\n"
    fh.seek(0)
    fh.write(b"\x93NUMPY\x01\x00" + len(text).to_bytes(2, "little") + text)


def extract_archive(source: ByteSource, layout: XzLayout, out_dir: Path, *,
                    blocks: Iterable[int] | None = None, workers: int | None = None,
                    cache_dir: Path | None = None, log: Callable[[str], None] = print,
                    log_every: int = 200) -> ExtractResult:
    """Extract tool vectors + spectra from ``blocks`` (default: all) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = sorted(set(range(len(layout.blocks)) if blocks is None else blocks))
    available = None if blocks is None else frozenset(todo)
    workers = workers or max(1, min((os.cpu_count() or 2) - 1, 12))
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    spectra_tmp = out_dir / "spectra.npy.partial"
    tools: dict[str, np.ndarray] = {}
    spec_row: dict[str, int] = {}
    headers: list[np.ndarray] = []
    incomplete = 0
    n_rows = 0
    t0 = time.time()
    log(f"[extract] scanning {len(todo)} of {len(layout.blocks)} blocks with {workers} worker processes")
    ctx = get_context("spawn")
    with open(spectra_tmp, "wb") as fh, ctx.Pool(workers, initializer=_init_worker,
                                                 initargs=(source, layout, available, cache_dir)) as pool:
        _write_npy_header(fh, 0)
        for i, res in enumerate(pool.imap(_scan_job, todo, chunksize=2), 1):
            for key, vec in zip(res["keys_tool"], res["tool"]):
                tools[key] = vec
            if len(res["keys_spec"]):
                fh.write(np.ascontiguousarray(res["spec"]).tobytes())
                for key in res["keys_spec"]:
                    spec_row[key] = n_rows
                    n_rows += 1
            headers.append(res["headers"])
            incomplete += res["incomplete"]
            if i % log_every == 0 or i == len(todo):
                dt = time.time() - t0
                log(f"[extract] {i}/{len(todo)} blocks, {n_rows:,} spectra, {dt / 60:.1f} min elapsed, "
                    f"~{(len(todo) - i) * dt / i / 60:.1f} min left")
        _write_npy_header(fh, n_rows)
    spectra_path = out_dir / "spectra.npy"
    spectra_tmp.replace(spectra_path)

    # join tool vectors and spectra on the folder name
    keys = sorted(set(tools) & set(spec_row), key=lambda s: spec_row[s])
    split = np.array([k.split("_paired")[0] for k in keys])
    paired = np.array([int(k.split("_paired")[1]) for k in keys], dtype=np.int64)
    rows = np.array([spec_row[k] for k in keys], dtype=np.int64)
    tool = np.stack([tools[k] for k in keys]) if keys else np.zeros((0, len(TOOL_COLUMNS)))
    frames_path = out_dir / "frames.npz"
    np.savez(frames_path, key=np.array(keys), split=split, paired=paired, row=rows, tool=tool,
             tool_columns=np.array(TOOL_COLUMNS))

    # every header must start exactly where the previous member ended. Checked for
    # consecutive headers in the same or adjacent scanned blocks.
    hdr = np.concatenate(headers) if headers else np.zeros((0, 2), np.int64)
    hdr = hdr[np.argsort(hdr[:, 0])]
    starts = np.array([b.uncompressed_offset for b in layout.blocks])
    covered = np.zeros(len(layout.blocks), bool)
    covered[todo] = True
    gaps = 0
    if len(hdr) > 1:
        o1, s1, o2 = hdr[:-1, 0], hdr[:-1, 1], hdr[1:, 0]
        b1 = np.searchsorted(starts, o1, side="right") - 1
        b2 = np.searchsorted(starts, o2, side="right") - 1
        checkable = covered[b1] & covered[b2] & (b2 - b1 <= 1)
        expected = o1 + TAR + (s1 + TAR - 1) // TAR * TAR
        gaps = int(np.sum(checkable & (expected != o2)))
    summary = {
        "blocks_scanned": len(todo), "blocks_total": len(layout.blocks),
        "tar_members_seen": int(len(hdr)), "chain_breaks": gaps,
        "spectra_rows": n_rows, "tool_vectors": len(tools), "frames_joined": len(keys),
        "unmatched_spectra": n_rows - len(keys), "unmatched_tools": len(tools) - len(keys),
        "members_cut_by_unscanned_blocks": incomplete,
        "by_split": {s: int((split == s).sum()) for s in np.unique(split)},
        "minutes": round((time.time() - t0) / 60, 2),
    }
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[extract] done: {summary}")
    return ExtractResult(len(keys), spectra_path, frames_path, summary)


def select_sample_blocks(layout: XzLayout, fraction: float, seed: int = 0) -> list[int]:
    """A reproducible random subset of blocks (frames are shuffled in the archive,
    so any subset of blocks is a random subset of frames)."""
    n = len(layout.blocks)
    k = max(1, round(fraction * n))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n, size=min(k, n), replace=False).tolist())
