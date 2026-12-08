"""A small synthetic stand-in for the Zenodo archive, with the same structure.

It reproduces everything the pipeline relies on:

* six chemistry sessions (Ar, CF4/O2, Ar/O2, O2, SF6/O2 with a CF4 stretch, SF6/O2)
  made of 5-frame recipe steps with random ICP power, table power, pressure and flows;
* tool logs normalised like the real ones (same columns, full-scale factors,
  deadband on small flows in ``tool.npy``, DC-bias ceiling at 1.0, rare plasma-off
  frames, a transient on the first frame of each step);
* spectra on the real 3072-pixel wavelength axis, built from real atomic lines
  (Ar I, O I, F I, S I, H I, C I, N I) plus two broad molecular bands, with
  intensities that follow plausible trends and photon + read noise;
* a random train/val/test split over whole recipe steps, like the authors';
* the same tar layout, packed as a multi-block .xz split into equal parts,
  with a manifest of md5 sums.

Images are tiny (4x4x3) because the pipeline skips them anyway.
It is a software test bed, not a physics model: its numbers say nothing about
real plasmas.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import FRAMES_PER_STEP, PHYSICAL, TOOL_COLUMNS
from .wavelength import pixel_wavelengths
from .xzblocks import write_multiblock_xz

ROOT_NAME = "generative_model-fluorocarbon_data_set"
PART_PREFIX = "synthetic_fluorocarbon_data_set.tar.xz"

# (air wavelength nm, species, relative strength)
LINES = [
    (696.543, "Ar", 0.55), (706.722, "Ar", 0.45), (714.704, "Ar", 0.12), (727.294, "Ar", 0.25),
    (738.398, "Ar", 0.50), (750.387, "Ar", 1.00), (751.465, "Ar", 0.60), (763.511, "Ar", 0.95),
    (772.376, "Ar", 0.45), (794.818, "Ar", 0.50), (800.616, "Ar", 0.40), (801.479, "Ar", 0.45),
    (810.369, "Ar", 0.55), (811.531, "Ar", 0.90), (826.452, "Ar", 0.40), (840.821, "Ar", 0.35),
    (842.465, "Ar", 0.55), (852.144, "Ar", 0.30), (912.297, "Ar", 0.50), (922.450, "Ar", 0.30),
    (965.779, "Ar", 0.25),
    (777.194, "O", 1.00), (777.417, "O", 0.75), (777.539, "O", 0.50), (844.636, "O", 0.70),
    (926.601, "O", 0.20), (615.818, "O", 0.08), (645.598, "O", 0.06), (700.192, "O", 0.05),
    (685.603, "F", 0.90), (690.246, "F", 0.45), (703.747, "F", 1.00), (712.789, "F", 0.55),
    (720.236, "F", 0.35), (731.102, "F", 0.25), (733.197, "F", 0.30), (739.869, "F", 0.25),
    (775.470, "F", 0.15), (623.965, "F", 0.10), (634.851, "F", 0.12),
    (921.286, "S", 0.60), (922.808, "S", 0.45), (923.749, "S", 0.30),
    (656.279, "H", 1.00), (486.135, "H", 0.30),
    (247.856, "C", 0.80), (833.515, "C", 0.20),
    (746.831, "N", 0.40), (821.634, "N", 0.40), (868.028, "N", 0.30),
]
BANDS = [(290.0, 35.0, "CF2", 0.25), (440.0, 6.0, "SiF", 0.10)]   # centre, sigma (nm), carrier, strength

SESSIONS = (("Ar", 1.0), ("CF4/O2", 2.0), ("Ar/O2", 1.5), ("O2", 1.0), ("SF6/O2+", 1.0), ("SF6/O2", 2.0))
FLOW_RANGE = {"Ar": (5, 70), "O2": (2, 50), "CF4": (5, 84), "SF6": (5, 52)}


def simulate_log(n_steps: int, rng: np.random.Generator) -> pd.DataFrame:
    """Chronological tool log (normalised units, CSV conventions) for all sessions."""
    weights = np.array([w for _, w in SESSIONS])
    steps_per = np.maximum(4, np.round(n_steps * weights / weights.sum()).astype(int))
    rows = []
    for (mix, _), ns in zip(SESSIONS, steps_per):
        gases = mix.rstrip("+").split("/")
        for s in range(ns):
            icp = rng.uniform(300, 3000)
            table = rng.uniform(0, 600)
            pres = rng.uniform(4, 90)
            flows = {g: (rng.uniform(*FLOW_RANGE[g]) if g in gases else 0.0) for g in FLOW_RANGE}
            if mix == "SF6/O2+" and s >= ns * 0.75:      # CF4 left on late in the session
                flows["CF4"] = 20.0
            dc = (table / 600) ** 0.8 * (icp / 3000 + 0.15) ** -0.5 * (pres / 100 + 0.2) ** -0.3 * 0.55
            for pos in range(FRAMES_PER_STEP):
                lag = 0.5 if pos == 0 else 0.0
                noise = rng.normal(0, 1, 8)
                rows.append({
                    "RF2_NET": icp / 3000 * (1 + 0.003 * noise[0]),
                    "RF1_NET": table / 600 * (1 - 0.3 * lag) + 0.002 * noise[1],
                    "Ar_FLOW": flows["Ar"] / 140 + 0.0015 + 0.0008 * noise[2],
                    "O2_FLOW": flows["O2"] / 100 + 0.0040 + 0.0008 * noise[3],
                    "CF4_FLOW": flows["CF4"] / 168 - 0.0020 + 0.0008 * noise[4],
                    "SF6_FLOW": flows["SF6"] / 104 + 0.0020 + 0.0008 * noise[5],
                    "APC_PRESSURE": pres / 100 * (1 + 0.15 * lag) + 0.002 * noise[6],
                    "DC_BIAS": dc * (1 - 0.4 * lag) + 0.004 * noise[7],
                })
    df = pd.DataFrame(rows)
    off = (np.arange(len(df)) % FRAMES_PER_STEP == 0) & (rng.random(len(df)) < 0.004)
    df.loc[off, ["RF2_NET", "RF1_NET", "DC_BIAS"]] = [0.01, 0.002, 0.005]
    df["DC_BIAS"] = df["DC_BIAS"].clip(0.0, 1.0)                  # sensor ceiling
    df.insert(0, "index", np.arange(len(df)))
    return df


def simulate_spectra(log: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Spectra (n, 3072) in [0, 1] for each logged frame."""
    wl = pixel_wavelengths()
    phys = {PHYSICAL[c][0]: log[c].to_numpy() * PHYSICAL[c][1] for c in PHYSICAL}
    total = np.maximum(phys["ar_flow"] + phys["o2_flow"] + phys["cf4_flow"] + phys["sf6_flow"], 1.0)
    x = {k: np.clip(phys[f"{k.lower()}_flow"], 0, None) / total for k in ("Ar", "O2", "CF4", "SF6")}
    p_icp = np.clip(phys["icp_power"], 0, None) / 3000
    pres = np.clip(phys["pressure"], 1, None) / 100
    table = np.clip(phys["table_power"], 0, None) / 600
    on = p_icp > 0.05
    ne = p_icp ** 0.8 * (0.3 + pres) ** 0.25 * on
    fluorine = (x["CF4"] + 1.6 * x["SF6"]) * (1 + 1.5 * x["O2"])
    species = {
        "Ar": x["Ar"] * ne * (1.2 - 0.6 * pres),
        "O": x["O2"] * ne * (1 + 0.8 * x["Ar"]) * (1 - 0.5 * x["SF6"]),
        "F": fluorine * ne * 0.8,
        "S": x["SF6"] * ne * 0.5,
        "H": 0.02 * ne,
        "C": x["CF4"] * ne * (1 - x["O2"]) * 0.4,
        "N": 0.03 * ne,
        "CF2": x["CF4"] * ne * (1 - x["O2"]) * (0.5 + pres),
        "SiF": fluorine * ne * table * 0.8,
    }
    sigma_line = 1.2 / 2.355
    basis, weight_of = [], []
    for w, sp, a in LINES:
        basis.append(a * np.exp(-0.5 * ((wl - w) / sigma_line) ** 2))
        weight_of.append(sp)
    for c, sd, sp, a in BANDS:
        basis.append(a * np.exp(-0.5 * ((wl - c) / sd) ** 2))
        weight_of.append(sp)
    basis = np.array(basis)                                         # (n_lines, 3072)
    amp = np.stack([species[sp] for sp in weight_of], axis=1)       # (n, n_lines)
    drift = 1 - 0.15 * (log["index"].to_numpy() / max(len(log), 1))  # slow window clouding
    spec = (amp @ basis) * drift[:, None] * 0.6
    spec += 0.002 + 0.001 * (wl - wl.min()) / np.ptp(wl)
    spec += rng.normal(0, 1, spec.shape) * (np.sqrt(np.clip(spec, 0, None) * 2e-4) + 3e-4)
    return np.clip(spec, 0, 1).astype(np.float32)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _add(tar: tarfile.TarFile, name: str, data: bytes | None = None) -> None:
    ti = tarfile.TarInfo(name)
    ti.mtime = 1_678_000_000
    if data is None:
        ti.type, ti.mode = tarfile.DIRTYPE, 0o755
        tar.addfile(ti)
    else:
        ti.size, ti.mode = len(data), 0o644
        tar.addfile(ti, io.BytesIO(data))


def make_archive(out_dir: Path, *, n_steps: int = 1200, seed: int = 0, n_parts: int = 3,
                 block_size: int = 1 << 20, log: Callable[[str], None] = print) -> dict:
    """Write the synthetic split archive and ``manifest.json`` into ``out_dir``."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full = simulate_log(n_steps, rng)
    spectra = simulate_spectra(full, rng)
    n = len(full)
    step_split = rng.choice(["train", "val", "test"], size=n // 5 + 1, p=[0.8, 0.1, 0.1])
    split = step_split[full["index"].to_numpy() // 5]       # whole 5-frame steps, as in the real split
    tools = full[list(TOOL_COLUMNS)].to_numpy(dtype=np.float64, copy=True)
    flows = tools[:, 3:7]
    tools[:, 3:7] = np.where(flows < 0.01, 0.0, flows)            # deadband, as in the real tool.npy
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        _add(tar, ROOT_NAME)
        orders = {}
        for s in ("train", "test", "val"):
            idx = np.flatnonzero(split == s)
            rng.shuffle(idx)                              # authors' CSV rows are shuffled
            orders[s] = idx
            _add(tar, f"{ROOT_NAME}/{s}_tool_log_ar_o2_flour.csv",
                 full.iloc[idx].to_csv(index=False).encode())
        _add(tar, f"{ROOT_NAME}/data_in_files")
        folders = [(s, i, row) for s in ("train", "test", "val") for i, row in enumerate(orders[s])]
        for j in rng.permutation(len(folders)):          # folders appear shuffled in the archive
            s, i, row = folders[j]
            base = f"{ROOT_NAME}/data_in_files/{s}_paired{i}"
            _add(tar, base)
            _add(tar, f"{base}/tool.npy", _npy_bytes(tools[row]))
            _add(tar, f"{base}/spectra.npy", _npy_bytes(spectra[row].reshape(-1, 1)))
            img = np.full((4, 4, 3), 0.1 + 0.5 * tools[row, 1], dtype=np.float32)
            _add(tar, f"{base}/image.npy", _npy_bytes(img))
    raw = tar_buf.getvalue()
    chunks = [raw[i:i + block_size] for i in range(0, len(raw), block_size)]
    xz_buf = io.BytesIO()
    write_multiblock_xz(chunks, xz_buf)
    blob = xz_buf.getvalue()
    size = len(blob) // n_parts
    files = []
    for p in range(n_parts):
        part = blob[p * size: (p + 1) * size if p < n_parts - 1 else len(blob)]
        key = f"{PART_PREFIX}{p:02d}"
        (out_dir / key).write_bytes(part)
        files.append({"key": key, "size": len(part), "md5": hashlib.md5(part).hexdigest(), "url": None})
    manifest = {"record_id": "synthetic", "note": "synthetic stand-in, see plasma_oes.synthetic",
                "frames": n, "steps": n // FRAMES_PER_STEP, "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"[synthetic] {n:,} frames, tar {len(raw) / 1e6:.1f} MB -> xz {len(blob) / 1e6:.1f} MB "
        f"in {len(chunks)} blocks, {n_parts} parts")
    return manifest
