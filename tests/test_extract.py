"""Archive handling: multi-block xz round trip, block verification, parallel extraction."""
from __future__ import annotations

import io
import json
import lzma

import numpy as np
import pandas as pd
import pytest

from plasma_oes.extract import extract_archive, extract_logs, select_sample_blocks
from plasma_oes.synthetic import make_archive
from plasma_oes.xzblocks import LocalParts, XzFormatError, decode_block, read_layout, write_multiblock_xz


def test_multiblock_xz_round_trip():
    chunks = [bytes([i]) * 5000 + bytes(range(256)) * 7 for i in range(5)]
    buf = io.BytesIO()
    write_multiblock_xz(chunks, buf)
    blob = buf.getvalue()
    assert lzma.decompress(blob) == b"".join(chunks)          # liblzma accepts our container

    class Mem:
        size = len(blob)

        def read(self, off, n):
            return blob[off:off + n]

    layout = read_layout(Mem())
    assert [b.uncompressed_size for b in layout.blocks] == [len(c) for c in chunks]
    for b, c in zip(layout.blocks, chunks):
        raw = blob[b.offset:b.offset + b.padded_size]
        assert decode_block(raw, b, layout.check_type) == c
        corrupt = bytearray(raw)
        corrupt[len(raw) // 2] ^= 0xFF
        with pytest.raises(XzFormatError):
            decode_block(bytes(corrupt), b, layout.check_type)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    manifest = make_archive(raw, n_steps=60, seed=1, block_size=64 * 1024, log=lambda m: None)
    parts = [raw / f["key"] for f in manifest["files"]]
    return raw, manifest, parts


def test_extract_full_archive(synth, tmp_path):
    raw, manifest, parts = synth
    src = LocalParts(parts)
    layout = read_layout(src)
    assert len(layout.blocks) > 5
    logs = extract_logs(src, layout, tmp_path, log=lambda m: None)
    assert sorted(p.name for p in logs) == ["test_tool_log_ar_o2_flour.csv", "train_tool_log_ar_o2_flour.csv",
                                            "val_tool_log_ar_o2_flour.csv"]
    res = extract_archive(src, layout, tmp_path, workers=2, log=lambda m: None)
    s = res.summary
    assert s["chain_breaks"] == 0
    assert s["frames_joined"] == manifest["frames"]
    assert s["unmatched_spectra"] == s["unmatched_tools"] == 0

    z = np.load(res.frames_path)
    csv = pd.concat([pd.read_csv(tmp_path / f"{sp}_tool_log_ar_o2_flour.csv")
                    .assign(split=sp, paired=lambda d: np.arange(len(d))) for sp in ("train", "val", "test")])
    ref = csv.set_index(["split", "paired"]).loc[list(zip(z["split"], z["paired"]))]
    assert np.array_equal(ref["index"].to_numpy(), z["tool"][:, 0])        # chronological index
    assert np.allclose(ref["RF2_NET"].to_numpy(), z["tool"][:, 1])
    spectra = np.load(res.spectra_path, mmap_mode="r")
    assert spectra.shape == (manifest["frames"], 3072) and spectra.dtype == np.float16


def test_extract_sample_of_blocks(synth, tmp_path):
    _, manifest, parts = synth
    src = LocalParts(parts)
    layout = read_layout(src)
    blocks = select_sample_blocks(layout, 0.5, seed=3)
    res = extract_archive(src, layout, tmp_path, blocks=blocks, workers=2, cache_dir=tmp_path / "cache",
                          log=lambda m: None)
    s = res.summary
    assert s["chain_breaks"] == 0
    assert 0.2 * manifest["frames"] < s["frames_joined"] < 0.8 * manifest["frames"]
    assert len(list((tmp_path / "cache").glob("*.xzblock"))) >= len(blocks)   # verified blocks cached
    json.dumps(s)                                                             # summary is serialisable
