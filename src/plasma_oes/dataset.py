"""Analysis-ready tables built from the extracted archive.

``processed/frames.npz``  one row per extracted frame (spectrum + tool vector)
``processed/steps.npz``   one row per recipe step (5 frames) from the full CSV logs
``processed/dataset_summary.json``

Columns added here:
    index      chronological frame number (0 ... 812,499)
    step       recipe step = index // 5 (the "run" used for grouped splits)
    pos        frame position inside its step (0 = transition frame)
    block      index // block_frames (5,000 on the real data), for the time-blocked split
    gas_mix    which gases flow (per step, from median flows)
    plasma_on  ICP power above 5 % of full scale
    dc_ok      DC-bias reading below its 1.0 ceiling
    icp_power, table_power, ar_flow, o2_flow, cf4_flow, sf6_flow, pressure, dc_bias
               physical units (W, sccm, mTorr; DC bias normalised)
    o2_fraction  O2 flow / total flow
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import (DC_SATURATION, FRAMES_PER_STEP, GAS_MIX_ORDER, GAS_ON_THRESHOLD, PHYSICAL,
                     PLASMA_OFF_ICP, TOOL_COLUMNS, DataPaths)

GASES = (("Ar", "Ar_FLOW"), ("CF4", "CF4_FLOW"), ("SF6", "SF6_FLOW"), ("O2", "O2_FLOW"))
BLOCK_FRAMES = 5000
MIN_CLASS_SHARE = 0.005


def block_frames(span: int) -> int:
    """Frames per time block: 5,000 on the real timeline (163 blocks). A short timeline (the synthetic
    stand-in) gets smaller blocks of whole steps, so there are still about 160 of them."""
    per = FRAMES_PER_STEP * (span // 160 // FRAMES_PER_STEP)
    return int(min(BLOCK_FRAMES, max(5 * FRAMES_PER_STEP, per)))


# ------------------------------------------------------------ table storage --
def save_table(df: pd.DataFrame, path: Path) -> None:
    arrays = {}
    for c in df.columns:
        v = df[c].to_numpy()
        arrays[f"col__{c}"] = v.astype(str) if v.dtype == object else v
    np.savez(path, __columns__=np.array(list(df.columns)), **arrays)


def load_table(path: Path) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as z:
        return pd.DataFrame({c: z[f"col__{c}"] for c in z["__columns__"]})


# ------------------------------------------------------------------ helpers --
def gas_mix_labels(flows: pd.DataFrame) -> np.ndarray:
    """'Ar', 'O2', 'Ar/O2', 'CF4/O2', 'SF6/O2', 'CF4/SF6/O2', ... from normalised flows."""
    on = {g: flows[c].to_numpy() > GAS_ON_THRESHOLD for g, c in GASES}
    out = np.full(len(flows), "", dtype=object)
    for g, _ in GASES:
        sep = np.where(out == "", "", "/")
        out = np.where(on[g], out + sep + g, out)
    return np.where(out == "", "none", out).astype(str)


def add_physical_units(df: pd.DataFrame) -> pd.DataFrame:
    for col, (name, factor, _) in PHYSICAL.items():
        df[name] = df[col].to_numpy(dtype=float) * factor
    total = df[["ar_flow", "o2_flow", "cf4_flow", "sf6_flow"]].clip(lower=0).sum(axis=1)
    df["o2_fraction"] = np.where(total > 0, df["o2_flow"].clip(lower=0) / total.where(total > 0, 1), 0.0)
    return df


def read_logs(extracted: Path) -> pd.DataFrame:
    """All three CSV tool logs, in chronological order, with the authors' split label."""
    parts = []
    for split in ("train", "val", "test"):
        p = extracted / f"{split}_tool_log_ar_o2_flour.csv"
        d = pd.read_csv(p)
        d["split"] = split
        d["paired"] = np.arange(len(d))
        parts.append(d)
    log = pd.concat(parts, ignore_index=True).sort_values("index").reset_index(drop=True)
    return log


def build_steps(log: pd.DataFrame, block: int = BLOCK_FRAMES) -> pd.DataFrame:
    log = log.assign(step=log["index"] // FRAMES_PER_STEP)
    cols = list(TOOL_COLUMNS[1:])
    steps = log.groupby("step")[cols].median()
    steps["n_frames"] = log.groupby("step").size()
    steps["first_index"] = log.groupby("step")["index"].min()
    steps = steps.reset_index()
    labels = gas_mix_labels(steps)
    share = pd.Series(labels).map(pd.Series(labels).value_counts(normalize=True)).to_numpy()
    labels = np.where(share < MIN_CLASS_SHARE, "other", labels)
    steps["gas_mix"] = labels
    steps["block"] = steps["first_index"] // block
    return add_physical_units(steps)


# --------------------------------------------------------------- main build --
def build_tables(paths: DataPaths, force: bool = False, log: Callable[[str], None] = print) -> None:
    out_frames = paths.processed / "frames.npz"
    out_steps = paths.processed / "steps.npz"
    if not force and out_frames.exists() and out_steps.exists():
        log("[dataset] tables exist, skipping")
        return
    logs = read_logs(paths.extracted)
    bf = block_frames(int(logs["index"].max()) + 1)
    steps = build_steps(logs, bf)
    with np.load(paths.extracted / "frames.npz", allow_pickle=False) as z:
        frames = pd.DataFrame(z["tool"], columns=list(TOOL_COLUMNS))
        frames.insert(0, "row", z["row"])
        frames.insert(1, "split", z["split"].astype(str))
        frames.insert(2, "paired", z["paired"])
    frames["index"] = frames["index"].round().astype(np.int64)
    frames["step"] = frames["index"] // FRAMES_PER_STEP
    frames["pos"] = frames["index"] % FRAMES_PER_STEP
    frames["block"] = frames["index"] // bf
    frames = frames.merge(steps[["step", "gas_mix"]], on="step", how="left")
    frames["plasma_on"] = frames["RF2_NET"] > PLASMA_OFF_ICP
    frames["dc_ok"] = frames["DC_BIAS"] < DC_SATURATION
    frames = add_physical_units(frames)
    frames = frames.sort_values("index").reset_index(drop=True)

    # do any recipe steps straddle the authors' train/test split? (complete CSV logs; none do)
    lg = logs.assign(step=logs["index"] // FRAMES_PER_STEP)
    train_steps = set(lg.loc[lg["split"] == "train", "step"])
    test = lg[lg["split"] == "test"]
    leak = float(test["step"].isin(train_steps).mean())

    save_table(frames, out_frames)
    save_table(steps, out_steps)
    summary = {
        "frames_in_logs": int(len(logs)), "frames_extracted": int(len(frames)),
        "recipe_steps": int(len(steps)), "frames_per_step": FRAMES_PER_STEP,
        "block_frames": bf, "time_blocks": int(steps["block"].nunique()),
        "gas_mix_frames": {k: int(v) for k, v in frames["gas_mix"].value_counts().items()},
        "gas_mix_steps": {k: int(v) for k, v in steps["gas_mix"].value_counts().items()},
        "authors_split_frames": {k: int(v) for k, v in logs["split"].value_counts().items()},
        "authors_test_frames_sharing_a_step_with_train": round(leak, 4),
        "plasma_off_frames": int((~frames["plasma_on"]).sum()),
        "dc_bias_saturated_frames": int((~frames["dc_ok"]).sum()),
        "dc_bias_saturated_fraction": round(float((~frames["dc_ok"]).mean()), 4),
        "ranges": {c: [round(float(frames[c].min()), 2), round(float(frames[c].max()), 2)]
                   for c in ("icp_power", "table_power", "pressure", "ar_flow", "o2_flow", "cf4_flow",
                             "sf6_flow", "dc_bias")},
    }
    (paths.processed / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[dataset] {len(frames):,} frames, {len(steps):,} steps; authors' test frames sharing a "
        f"recipe step with training: {100 * leak:.1f} %")


def load_frames(paths: DataPaths) -> pd.DataFrame:
    return load_table(paths.processed / "frames.npz")


def load_steps(paths: DataPaths) -> pd.DataFrame:
    return load_table(paths.processed / "steps.npz")


def open_spectra(paths: DataPaths) -> np.ndarray:
    """Memory-mapped float16 spectra; index with the ``row`` column of the frames table."""
    return np.load(paths.extracted / "spectra.npy", mmap_mode="r")


def read_rows(spectra: np.ndarray, rows: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """float32 copy of the given rows, read in sorted chunks (fast on a memmap)."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    out = np.empty((len(rows), spectra.shape[1]), dtype=np.float32)
    for i in range(0, len(rows), chunk):
        sel = order[i:i + chunk]
        out[sel] = spectra[rows[sel]]
    return out


def sample_steps(frames: pd.DataFrame, n_steps: int | None, seed: int = 0) -> pd.DataFrame:
    """Plasma-on frames of a random subset of recipe steps (all mixes, proportional).

    Sampling whole steps keeps every run intact, so grouped splits stay valid.
    """
    ok = frames[frames["plasma_on"] & ~frames["gas_mix"].isin(["other", "none"])]
    steps = ok["step"].unique()
    if n_steps is not None and n_steps < len(steps):
        rng = np.random.default_rng(seed)
        steps = rng.choice(steps, n_steps, replace=False)
    return ok[ok["step"].isin(steps)].reset_index(drop=True)


def preprocess(spectra: np.ndarray) -> np.ndarray:
    """Square-root transform: stabilises photon-noise variance and stops the few
    brightest lines from dominating every model."""
    return np.sqrt(np.clip(spectra, 0, None, out=spectra), out=spectra)


def ordered_mixes(labels) -> list[str]:
    present = list(dict.fromkeys(labels))
    known = [m for m in GAS_MIX_ORDER if m in present]
    return known + sorted(m for m in present if m not in known)
