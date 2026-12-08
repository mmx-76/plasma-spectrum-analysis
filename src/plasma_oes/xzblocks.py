"""Random access to a multi-block .xz file, block by block.

``xz -T`` splits its input into independently compressed blocks and lists every
block in an index at the end of the file. Reading that index lets us

* decompress blocks in parallel on all CPU cores, and
* download and verify a subset of blocks over HTTP (``--sample`` mode).

Each block is verified by wrapping it in a minimal single-block .xz stream and
handing that to liblzma (Python's ``lzma`` module), which checks the block
header CRC32, the integrity check stored with the block (CRC64 for the real
archive), and the recorded sizes.

The module also contains a small multi-block writer used to build the
synthetic stand-in archive with exactly the same structure.
"""
from __future__ import annotations

import lzma
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

STREAM_MAGIC = b"\xfd7zXZ\x00"
FOOTER_MAGIC = b"YZ"
CHECK_SIZES = {0x00: 0, 0x01: 4, 0x04: 8, 0x0A: 32}   # none, CRC32, CRC64, SHA-256


class XzFormatError(ValueError):
    pass


# --------------------------------------------------------------- varints --
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value, shift = 0, 0
    for i in range(9):
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7
    raise XzFormatError("varint too long")


def _write_varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


# ------------------------------------------------------------ data types --
@dataclass(frozen=True)
class BlockInfo:
    number: int
    offset: int                 # compressed offset of the block header in the file
    unpadded_size: int          # header + compressed data + check (no padding)
    uncompressed_offset: int
    uncompressed_size: int

    @property
    def padded_size(self) -> int:
        return (self.unpadded_size + 3) & ~3

    @property
    def uncompressed_end(self) -> int:
        return self.uncompressed_offset + self.uncompressed_size


@dataclass(frozen=True)
class XzLayout:
    check_type: int
    blocks: tuple[BlockInfo, ...]
    file_size: int

    @property
    def uncompressed_size(self) -> int:
        return self.blocks[-1].uncompressed_end if self.blocks else 0

    def block_at(self, uncompressed_offset: int) -> BlockInfo:
        lo, hi = 0, len(self.blocks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            b = self.blocks[mid]
            if uncompressed_offset < b.uncompressed_offset:
                hi = mid - 1
            elif uncompressed_offset >= b.uncompressed_end:
                lo = mid + 1
            else:
                return b
        raise IndexError(uncompressed_offset)


class ByteSource(Protocol):
    size: int

    def read(self, offset: int, length: int) -> bytes: ...


# ---------------------------------------------------------------- reading --
def parse_layout(head: bytes, tail: bytes, file_size: int) -> XzLayout:
    """Build the block table from the first 12 bytes and the last bytes of a single-stream file."""
    if head[:6] != STREAM_MAGIC:
        raise XzFormatError("not an .xz file")
    if zlib.crc32(head[6:8]) != struct.unpack("<I", head[8:12])[0]:
        raise XzFormatError("stream header CRC mismatch")
    check_type = head[7] & 0x0F
    end = len(tail)
    while end >= 4 and tail[end - 4:end] == b"\0\0\0\0":     # stream padding
        end -= 4
    footer = tail[end - 12:end]
    if footer[10:12] != FOOTER_MAGIC:
        raise XzFormatError("missing stream footer")
    if zlib.crc32(footer[4:10]) != struct.unpack("<I", footer[0:4])[0]:
        raise XzFormatError("stream footer CRC mismatch")
    backward_size = (struct.unpack("<I", footer[4:8])[0] + 1) * 4
    index = tail[end - 12 - backward_size:end - 12]
    if len(index) != backward_size or index[0] != 0:
        raise XzFormatError("index not found (tail too short or multi-stream file)")
    if zlib.crc32(index[:-4]) != struct.unpack("<I", index[-4:])[0]:
        raise XzFormatError("index CRC mismatch")
    n, pos = _read_varint(index, 1)
    blocks = []
    offset, uoffset = 12, 0
    for i in range(n):
        unpadded, pos = _read_varint(index, pos)
        usize, pos = _read_varint(index, pos)
        blocks.append(BlockInfo(i, offset, unpadded, uoffset, usize))
        offset += (unpadded + 3) & ~3
        uoffset += usize
    stream_end = file_size - (len(tail) - end)
    if offset + backward_size + 12 != stream_end:
        raise XzFormatError("block sizes do not add up to the file size (multi-stream file?)")
    return XzLayout(check_type, tuple(blocks), file_size)


def read_layout(source: ByteSource, tail_bytes: int = 1 << 20) -> XzLayout:
    tail_bytes = min(tail_bytes, source.size)
    return parse_layout(source.read(0, 12), source.read(source.size - tail_bytes, tail_bytes), source.size)


def wrap_block(raw: bytes, info: BlockInfo, check_type: int) -> bytes:
    """A complete one-block .xz stream around ``raw``: the block's ``padded_size`` bytes
    (header, compressed data, 0-3 padding bytes, integrity check)."""
    flags = bytes([0, check_type])
    header = STREAM_MAGIC + flags + struct.pack("<I", zlib.crc32(flags))
    index = bytearray(b"\0") + _write_varint(1) + _write_varint(info.unpadded_size) + _write_varint(info.uncompressed_size)
    index += b"\0" * (-len(index) % 4)
    index += struct.pack("<I", zlib.crc32(index))
    backward = struct.pack("<I", len(index) // 4 - 1) + flags
    footer = struct.pack("<I", zlib.crc32(backward)) + backward + FOOTER_MAGIC
    if len(raw) != info.padded_size:
        raise XzFormatError(f"block {info.number}: got {len(raw)} bytes, expected {info.padded_size}")
    return b"".join((header, raw, bytes(index), footer))


def decode_block(raw: bytes, info: BlockInfo, check_type: int, max_length: int = -1) -> bytes:
    """Decompress one block. With ``max_length < 0`` the whole block is verified
    (integrity check, sizes); otherwise only its first ``max_length`` bytes are returned."""
    stream = wrap_block(raw[: info.padded_size], info, check_type)
    if max_length < 0:
        try:
            data = lzma.decompress(stream, format=lzma.FORMAT_XZ)
        except lzma.LZMAError as exc:
            raise XzFormatError(f"block {info.number} failed verification: {exc}") from exc
        if len(data) != info.uncompressed_size:
            raise XzFormatError(f"block {info.number}: size {len(data)} != {info.uncompressed_size}")
        return data
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    return dec.decompress(stream, max_length=max_length)


# ---------------------------------------------------------------- sources --
class LocalParts:
    """Several part files read as one virtual file (``cat part* > archive``)."""

    def __init__(self, paths: Sequence[Path]):
        self.paths = [Path(p) for p in paths]
        self.sizes = [p.stat().st_size for p in self.paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.size = sum(self.sizes)
        self._handles: dict[int, object] = {}

    def __getstate__(self):                     # file handles do not cross process boundaries
        d = self.__dict__.copy()
        d["_handles"] = {}
        return d

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or offset + length > self.size:
            raise ValueError("read outside the archive")
        out = bytearray()
        i = max(k for k, s in enumerate(self.starts) if s <= offset)
        while length > 0:
            local = offset - self.starts[i]
            n = min(length, self.sizes[i] - local)
            fh = self._handles.get(i)
            if fh is None:
                fh = self._handles[i] = open(self.paths[i], "rb")
            fh.seek(local)
            chunk = fh.read(n)
            if len(chunk) != n:
                raise OSError(f"short read from {self.paths[i]}")
            out += chunk
            offset += n
            length -= n
            i += 1
        return bytes(out)

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


class RemoteParts:
    """The archive parts on Zenodo, read with HTTP range requests (sample mode)."""

    def __init__(self, urls: Sequence[str], sizes: Sequence[int], retries: int = 6):
        self.urls, self.sizes = list(urls), list(sizes)
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.size = sum(self.sizes)
        self.retries = retries
        self._session = None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_session"] = None
        return d

    def read(self, offset: int, length: int) -> bytes:
        import io
        import time

        import requests

        from .download import http_get_range

        if self._session is None:
            self._session = requests.Session()
        out = bytearray()
        i = max(k for k, s in enumerate(self.starts) if s <= offset)
        while length > 0:
            local = offset - self.starts[i]
            n = min(length, self.sizes[i] - local)
            for attempt in range(self.retries):
                buf = io.BytesIO()
                try:
                    got = http_get_range(self._session, self.urls[i], local, local + n - 1, buf)
                    if got == n:
                        break
                except (requests.RequestException, OSError, RuntimeError):
                    pass
                time.sleep(min(2 ** attempt, 60))
            else:
                raise OSError(f"could not fetch bytes {local}-{local + n - 1} of {self.urls[i]}")
            out += buf.getvalue()
            offset += n
            length -= n
            i += 1
        return bytes(out)


# ---------------------------------------------------------------- writing --
def _lzma2_props(dict_size: int) -> int:
    for bits in range(41):
        if bits == 40 or ((2 | (bits & 1)) << (bits // 2 + 11)) >= dict_size:
            return bits
    raise ValueError(dict_size)


def write_multiblock_xz(chunks, out, *, preset: int = 3, dict_size: int = 1 << 20) -> int:
    """Write an .xz stream with one block per chunk (CRC32 check). Returns bytes written.

    Mirrors the structure ``xz -T`` produces, so the reader above can be tested
    on files we generate ourselves.
    """
    check_type = 0x01
    flags = bytes([0, check_type])
    written = out.write(STREAM_MAGIC + flags + struct.pack("<I", zlib.crc32(flags)))
    records = []
    props = _lzma2_props(dict_size)
    for chunk in chunks:
        comp = lzma.LZMACompressor(format=lzma.FORMAT_RAW,
                                   filters=[{"id": lzma.FILTER_LZMA2, "preset": preset, "dict_size": dict_size}])
        data = comp.compress(chunk) + comp.flush()
        body = bytes([0x40 | 0x80]) + _write_varint(len(data)) + _write_varint(len(chunk)) + bytes([0x21, 1, props])
        hsize = (1 + len(body) + 4 + 3) & ~3
        header = bytes([hsize // 4 - 1]) + body
        header += b"\0" * (hsize - 4 - len(header))
        header += struct.pack("<I", zlib.crc32(header))
        check = struct.pack("<I", zlib.crc32(chunk))
        pad = b"\0" * (-len(data) % 4)
        written += out.write(header + data + pad + check)
        records.append((len(header) + len(data) + len(check), len(chunk)))
    index = bytearray(b"\0") + _write_varint(len(records))
    for unpadded, usize in records:
        index += _write_varint(unpadded) + _write_varint(usize)
    index += b"\0" * (-len(index) % 4)
    index += struct.pack("<I", zlib.crc32(index))
    backward = struct.pack("<I", len(index) // 4 - 1) + flags
    written += out.write(bytes(index) + struct.pack("<I", zlib.crc32(backward)) + backward + FOOTER_MAGIC)
    return written
