"""Emission-line identification against the NIST ASD, and line-intensity trends.

1. Mean spectrum of each gas mix (steady frames, plasma on).
2. Peaks above a smooth baseline, located to a fraction of a pixel.
3. Wavelength calibration check: strong, isolated NIST lines of the feed-gas
   elements anchor a re-fit of the pixel -> wavelength cubic. The authors' fit
   used seven lines between 615 and 966 nm; the re-fit is adopted only if it
   clearly lowers the residual over the whole range. A constant offset per gas
   mix (the spectrometer drifts by a few tenths of a nm between sessions) is
   estimated from the strongest lines and removed before assignment.
4. Each peak is assigned the most plausible NIST line of an element that can
   be in the chamber (feed gases, Si from the wafer, H/N impurities). The rank
   uses NIST relative intensity, wavelength distance and neutral-before-ion.
   Well-known molecular band heads win over a weak, poorly matching atomic
   line (tentative labels). Peaks with no match are tested as second-order
   images of a stronger peak at half the wavelength.
5. Integrated intensities of key diagnostic lines and the background level for
   every extracted frame, and the rank correlation of each line with each logged
   setting inside each gas mix (only lines detected in that mix).

Every spectrum in the archive was scaled to [0, 1] by the authors (min -> 0,
brightest pixel -> 1), so all intensities here are relative to the brightest line.
"""
from __future__ import annotations

import json
from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from scipy.stats import spearmanr

from .config import DETECTOR_OFFSET
from .dataset import load_frames, open_spectra, ordered_mixes, read_rows
from .nist import load_lines
from .wavelength import authors_calibration, fit_calibration, pixel_wavelengths

# Elements that can emit in each mix: feed gases + Si (etched wafer) + H, N (impurities)
FEED = {"Ar": {"Ar"}, "O2": {"O"}, "CF4": {"C", "F"}, "SF6": {"S", "F"}}
ALWAYS = {"Si", "H", "N"}

# Well-known diagnostic lines tracked through the whole data set (kept if detected)
KEY_LINES = [
    ("Ar I 750.4", "Ar I", 750.3869), ("Ar I 811.5", "Ar I", 811.5311), ("Ar I 763.5", "Ar I", 763.5106),
    ("O I 777.2", "O I", 777.194), ("O I 844.6", "O I", 844.636),
    ("F I 703.7", "F I", 703.7469), ("F I 685.6", "F I", 685.603), ("F I 739.9", "F I", 739.869),
    ("S I 921.3", "S I", 921.286), ("H I 656.3", "H I", 656.279), ("H I 486.1", "H I", 486.135),
    ("C I 247.9", "C I", 247.856), ("Si I 288.2", "Si I", 288.158), ("Si I 251.6", "Si I", 251.611),
    ("N I 746.8", "N I", 746.831),
]

# Band heads (nm) of common molecular emitters, for tentative labels only, with the elements each
# needs (R. W. B. Pearse & A. G. Gaydon, The Identification of Molecular Spectra).
MOLECULAR_HEADS = [
    ("OH A-X (0,0)", 306.4, {"O", "H"}), ("OH A-X (0,0)", 309.0, {"O", "H"}),
    ("N2 C-B (0,0)", 337.1, {"N"}), ("N2 C-B (0,1)", 357.7, {"N"}), ("N2 C-B (0,2)", 380.5, {"N"}),
    ("CN B-X (0,0)", 388.3, {"C", "N"}), ("N2+ B-X (0,0)", 391.4, {"N"}), ("CH A-X (0,0)", 431.4, {"C", "H"}),
    ("CO B-A (0,0)", 451.1, {"C", "O"}), ("CO B-A (0,1)", 483.5, {"C", "O"}), ("CO B-A (0,2)", 519.8, {"C", "O"}),
    ("CO B-A (0,3)", 561.0, {"C", "O"}), ("CO B-A (0,4)", 607.9, {"C", "O"}), ("CO B-A (0,5)", 662.0, {"C", "O"}),
    ("C2 d-a (3,2)", 469.8, {"C"}), ("C2 d-a (2,1)", 471.5, {"C"}), ("C2 d-a (1,0)", 473.7, {"C"}),
    ("C2 d-a (2,2)", 509.8, {"C"}), ("C2 d-a (1,1)", 512.9, {"C"}), ("C2 d-a (0,0)", 516.5, {"C"}),
    ("C2 d-a (2,3)", 554.1, {"C"}), ("C2 d-a (1,2)", 558.6, {"C"}), ("C2 d-a (0,1)", 563.6, {"C"}),
    ("O2+ b-a", 525.8, {"O"}), ("O2+ b-a", 559.7, {"O"}), ("O2+ b-a", 597.3, {"O"}), ("O2+ b-a", 602.6, {"O"}),
]


def molecular_heads(mix: str) -> list[tuple[str, float]]:
    """Band heads of molecules that can form from the elements present in this mix."""
    allowed = allowed_elements(mix)
    return [(name, head) for name, head, need in MOLECULAR_HEADS if need <= allowed]


SETTINGS = ["icp_power", "table_power", "pressure", "ar_flow", "o2_flow", "cf4_flow", "sf6_flow",
            "o2_fraction", "dc_bias"]


def allowed_elements(mix: str) -> set[str]:
    out = set(ALWAYS)
    for gas in mix.split("/"):
        out |= FEED.get(gas, set())
    return out


# ----------------------------------------------------------- spectral tools --
def baseline(spec: np.ndarray, width: int = 31) -> np.ndarray:
    return uniform_filter1d(minimum_filter1d(spec, width, mode="nearest"), width, mode="nearest")


def noise_level(net: np.ndarray) -> float:
    d = np.diff(net, 2)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6))


def find_emission_peaks(spec: np.ndarray, rel_min: float = 0.002, snr_min: float = 8.0,
                        max_peaks: int = 80) -> pd.DataFrame:
    """Peaks of a (mean) spectrum: fractional pixel, net height, prominence, SNR."""
    net = spec - baseline(spec)
    sigma = max(noise_level(net), 1e-12)
    thresh = max(rel_min * net.max(), snr_min * sigma)
    idx, props = find_peaks(net, prominence=thresh, distance=2)
    rows = []
    for i, prom in zip(idx, props["prominences"]):
        if 0 < i < len(net) - 1:
            a, b, c = net[i - 1], net[i], net[i + 1]
            den = a - 2 * b + c
            frac = 0.5 * (a - c) / den if den < 0 else 0.0
        else:
            frac = 0.0
        rows.append((i + float(np.clip(frac, -0.5, 0.5)), float(net[i]), float(prom), float(prom / sigma)))
    df = pd.DataFrame(rows, columns=["pixel", "height", "prominence", "snr"])
    return df.nlargest(max_peaks, "prominence").sort_values("pixel").reset_index(drop=True)


def _interp_wl(pixel: np.ndarray, wl: np.ndarray) -> np.ndarray:
    return np.interp(pixel, np.arange(len(wl)), wl)


# --------------------------------------------------------- line assignment --
def _best_atomic(lam: float, pool: pd.DataFrame, tol: float, sigma: float) -> dict | None:
    c = pool[(pool["wavelength_nm"] - lam).abs() <= tol]
    if not len(c):
        return None
    d = c["wavelength_nm"] - lam
    score = (np.log10(c["rel_intensity"] + 1) - 0.5 * (d / sigma) ** 2 + np.where(c["ion"] == "I", 0.7, 0.0)
             - np.where(c["element"].isin(ALWAYS), 1.0, 0.0))          # feed-gas lines before impurities
    c = c.assign(score=score).sort_values("score", ascending=False)
    best = c.iloc[0]
    alt = c[c["species"] != best["species"]]
    close = c[(c["species"] == best["species"]) & ((c["wavelength_nm"] - best["wavelength_nm"]).abs() < 0.5)]
    return {
        "species": best["species"], "nist_nm": round(float(best["wavelength_nm"]), 4),
        "delta_nm": round(float(lam - best["wavelength_nm"]), 3),
        "nist_rel_int": best["rel_intensity"], "Aki_s-1": best["Aki_s-1"],
        "upper_eV": round(float(best["Ek_eV"]), 2) if np.isfinite(best["Ek_eV"]) else np.nan,
        "blend": bool(len(close) > 1),
        "alternative": (f"{alt.iloc[0]['species']} {alt.iloc[0]['wavelength_nm']:.2f}"
                        if len(alt) and alt.iloc[0]["score"] > best["score"] - 1.0 else ""),
        "kind": "atomic line",
    }


def strongest_line_seen(peak_nm: np.ndarray, nist: pd.DataFrame, lo: float, hi: float,
                        elements: set[str], near: float = 0.8) -> set[str]:
    """Species of these elements whose strongest NIST lines in the spectrometer range (>= 80 % of
    the species' top relative intensity) show up among the peaks. A weak line of a species whose
    strongest line is missing is not credible (a faint H-epsilon line without H-alpha, say)."""
    out = set()
    sub = nist[nist["element"].isin(elements) & nist["wavelength_nm"].between(lo, hi) & (nist["rel_intensity"] > 0)]
    for species, g in sub.groupby("species"):
        top = g.loc[g["rel_intensity"] >= 0.8 * g["rel_intensity"].max(), "wavelength_nm"].to_numpy()
        if len(peak_nm) and np.min(np.abs(peak_nm[:, None] - top[None, :])) <= near:
            out.add(species)
    return out


def assign_peaks(peaks: pd.DataFrame, wl: np.ndarray, nist: pd.DataFrame, mix: str,
                 tol: float = 0.6, sigma: float = 0.25) -> pd.DataFrame:
    """Label each peak: NIST atomic line, molecular band head (tentative), 2nd order, or unassigned.

    `confidence` is "firm" for a neutral feed-gas line within 0.4 nm whose species' strongest line
    is also seen, with no competing species of similar score and no molecular band head within 1 nm;
    "tentative" for every other label (ion lines, impurities, band heads, close calls, 2nd order)."""
    lam_all = _interp_wl(peaks["pixel"].to_numpy(float), wl)
    heights = peaks["height"].to_numpy(float)
    pool = nist[nist["element"].isin(allowed_elements(mix)) & (nist["rel_intensity"] > 0)]
    lo, hi = float(wl.min()), float(wl.max())
    feed = allowed_elements(mix) - ALWAYS
    ok_imp = strongest_line_seen(lam_all, nist, lo, hi, ALWAYS)          # impurities must pass to be used
    ok_feed = strongest_line_seen(lam_all, nist, lo, hi, feed)           # feed gases must pass to be "firm"
    pool = pool[~pool["element"].isin(ALWAYS) | pool["species"].isin(ok_imp)]
    heads = molecular_heads(mix)
    out = []
    for (_, p), lam in zip(peaks.iterrows(), lam_all):
        rec = {"gas_mix": mix, "peak_nm": round(float(lam), 3), "pixel": round(float(p["pixel"]), 2),
               "net_height": p["height"], "snr": round(float(p["snr"]), 1), "species": "", "nist_nm": np.nan,
               "delta_nm": np.nan, "alternative": "", "blend": False, "kind": "unassigned"}
        atomic = _best_atomic(float(lam), pool, tol, sigma)
        mol = sorted((abs(h - lam), n, h) for n, h in heads if abs(h - lam) <= 0.8)
        if mol and (atomic is None or abs(atomic["delta_nm"]) > 0.25):
            rec.update({"species": mol[0][1], "nist_nm": mol[0][2], "delta_nm": round(float(lam - mol[0][2]), 2),
                        "kind": "molecular band head (tentative)",
                        "alternative": f"{atomic['species']} {atomic['nist_nm']:.2f}" if atomic else ""})
        elif atomic is not None:
            rec.update(atomic)
        out.append(rec)
    tbl = pd.DataFrame(out)
    # second diffraction order: a stronger peak must sit at half the wavelength
    for i in np.flatnonzero(tbl["kind"].to_numpy() == "unassigned"):
        parent = np.flatnonzero((np.abs(lam_all - lam_all[i] / 2) <= 0.5) & (heights > heights[i]))
        if len(parent):
            j = parent[np.argmax(heights[parent])]
            label = tbl.at[j, "species"] or f"{lam_all[j]:.1f} nm peak"
            tbl.loc[i, ["species", "kind"]] = [f"{label} (2nd order)", "2nd diffraction order"]
            tbl.loc[i, "nist_nm"] = 2 * tbl.at[j, "nist_nm"] if np.isfinite(tbl.at[j, "nist_nm"]) else np.nan
    element, ion = tbl["species"].str.split(" ").str[0], tbl["species"].str.split(" ").str[1]
    head_nm = np.array([h for _, h in heads]) if heads else np.array([np.inf])
    on_band = np.min(np.abs(lam_all[:, None] - head_nm[None, :]), axis=1) <= 1.0
    firm = ((tbl["kind"] == "atomic line") & element.isin(feed) & (ion == "I") & tbl["species"].isin(ok_feed)
            & (tbl["delta_nm"].abs() <= 0.4) & (tbl["alternative"] == "") & ~on_band)
    tbl["confidence"] = np.where(firm, "firm", np.where(tbl["kind"] == "unassigned", "", "tentative"))
    return tbl


def assign_with_offset(peaks: pd.DataFrame, wl: np.ndarray, nist: pd.DataFrame, mix: str) -> tuple[pd.DataFrame, float]:
    """Assign once, estimate this mix's constant wavelength offset from its strongest clean lines,
    then assign again on the corrected axis."""
    first = assign_peaks(peaks, wl, nist, mix)
    clean = first[(first["kind"] == "atomic line") & (first["alternative"] == "") & ~first["blend"]]
    strong = clean.nlargest(10, "net_height")
    shift = float(np.median(strong["delta_nm"])) if len(strong) >= 3 else 0.0
    tbl = assign_peaks(peaks, wl - shift, nist, mix)
    tbl["axis_offset_nm"] = round(shift, 3)
    return tbl, shift


# -------------------------------------------------------------- calibration --
def refine_calibration(mean_spectra: dict[str, np.ndarray], nist: pd.DataFrame,
                       log: Callable[[str], None] = print) -> tuple[np.ndarray, dict]:
    """Re-fit pixel -> wavelength with strong isolated feed-gas lines; keep it only if clearly better."""
    wl0 = pixel_wavelengths(authors_calibration())
    pairs = []
    for mix, spec in mean_spectra.items():
        peaks = find_emission_peaks(spec, rel_min=0.01, snr_min=30)
        feed = allowed_elements(mix) - ALWAYS
        strong = nist[nist["element"].isin(feed) & (nist["ion"] == "I")]
        for _, p in peaks.iterrows():
            lam = float(_interp_wl(np.array([p["pixel"]]), wl0)[0])
            near = nist[nist["element"].isin(allowed_elements(mix)) & ((nist["wavelength_nm"] - lam).abs() < 1.5)
                        & (nist["rel_intensity"] > 0)]
            c = strong[((strong["wavelength_nm"] - lam).abs() < 1.2)]
            if len(c) == 0:
                continue
            best = c.sort_values("rel_intensity", ascending=False).iloc[0]
            # isolated: every other plausible line within 1.5 nm is >5x weaker, or a blend <0.4 nm away
            others = near[(near["wavelength_nm"] - best["wavelength_nm"]).abs() > 0.4]
            if len(others) and others["rel_intensity"].max() * 5 > best["rel_intensity"]:
                continue
            pairs.append((mix, float(p["pixel"]) + DETECTOR_OFFSET, float(best["wavelength_nm"]), best["species"]))
    df = pd.DataFrame(pairs, columns=["gas_mix", "detector_pixel", "nist_nm", "species"])
    df = df.drop_duplicates(subset=["nist_nm"]).sort_values("nist_nm").reset_index(drop=True)
    info = {"anchor_lines": int(len(df))}
    if len(df) < 8:
        info["adopted"] = "authors"
        log(f"[lines] only {len(df)} anchor lines; keeping the authors' calibration")
        return wl0, info
    poly0 = authors_calibration()
    keep = np.ones(len(df), bool)
    for _ in range(3):
        poly = fit_calibration(df.loc[keep, "detector_pixel"], df.loc[keep, "nist_nm"], 3)
        res = df["nist_nm"] - poly(df["detector_pixel"])
        s = 1.4826 * np.median(np.abs(res[keep]))
        keep = np.abs(res) < max(4 * s, 0.15)
    res_new = (df["nist_nm"] - poly(df["detector_pixel"]))[keep]
    res_old = (df["nist_nm"] - poly0(df["detector_pixel"]))[keep]
    span = float(df.loc[keep, "nist_nm"].max() - df.loc[keep, "nist_nm"].min())
    info.update({
        "anchors_used": int(keep.sum()), "anchor_span_nm": round(span, 1),
        "rms_residual_authors_nm": round(float(np.sqrt(np.mean(res_old ** 2))), 3),
        "rms_residual_refit_nm": round(float(np.sqrt(np.mean(res_new ** 2))), 3),
        "max_abs_residual_authors_nm": round(float(np.abs(res_old).max()), 3),
        "refit_coefficients": [float(x) for x in poly.convert().coef],
        "anchors": df.loc[keep, ["gas_mix", "species", "nist_nm", "detector_pixel"]].round(3).to_dict("records"),
    })
    better = info["rms_residual_refit_nm"] < 0.7 * info["rms_residual_authors_nm"] and span > 300
    info["adopted"] = "refit" if better else "authors"
    log(f"[lines] calibration: {info['anchors_used']} anchors over {span:.0f} nm, RMS residual "
        f"{info['rms_residual_authors_nm']} nm (authors) -> {info['rms_residual_refit_nm']} nm (refit); "
        f"adopted: {info['adopted']}")
    return (pixel_wavelengths(poly) if better else wl0), info


def line_fwhm(spec: np.ndarray, wl: np.ndarray) -> dict:
    """Full width at half maximum of the strongest peak (baseline removed), by linear interpolation."""
    net = spec - baseline(spec)
    i = int(np.argmax(net))
    half = net[i] / 2
    lo = i
    while lo > 0 and net[lo] > half:
        lo -= 1
    hi = i
    while hi < len(net) - 1 and net[hi] > half:
        hi += 1
    left = np.interp(half, [net[lo], net[lo + 1]], [wl[lo], wl[lo + 1]])
    right = np.interp(half, [net[hi], net[hi - 1]], [wl[hi], wl[hi - 1]])
    return {"line_nm": round(float(wl[i]), 2), "fwhm_nm": round(float(right - left), 2),
            "pixel_spacing_nm": round(float(np.median(np.diff(wl))), 3)}


# --------------------------------------------------------- line intensities --
def line_windows(wl: np.ndarray, centres_nm: list[float]) -> list[int]:
    return [int(round(float(np.interp(c, wl, np.arange(len(wl)))))) for c in centres_nm]


def integrate_lines(block: np.ndarray, pix: list[int], half: int = 2, bg: int = 10) -> np.ndarray:
    """Net integrated intensity of each line: sum over +-half px minus the local minimum level.
    +-2 px (about +-0.6 nm) tolerates the small wavelength drift between sessions."""
    out = np.empty((block.shape[0], len(pix)), dtype=np.float32)
    for j, p in enumerate(pix):
        lo, hi = max(p - half, 0), min(p + half + 1, block.shape[1])
        blo, bhi = max(p - bg, 0), min(p + bg + 1, block.shape[1])
        out[:, j] = block[:, lo:hi].sum(axis=1) - (hi - lo) * block[:, blo:bhi].min(axis=1)
    return out


def all_frame_intensities(spectra: np.ndarray, pix: list[int], chunk: int = 25000,
                          log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Line intensities, total emission and background level (10th percentile) for every row (one pass)."""
    n = spectra.shape[0]
    vals = np.empty((n, len(pix)), dtype=np.float32)
    total = np.empty(n, dtype=np.float32)
    background = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk):
        block = np.asarray(spectra[i:i + chunk], dtype=np.float32)
        vals[i:i + chunk] = integrate_lines(block, pix)
        total[i:i + chunk] = block.sum(axis=1)
        background[i:i + chunk] = np.percentile(block, 10, axis=1)
        if (i // chunk) % 8 == 0:
            log(f"[lines] intensities {min(i + chunk, n):,}/{n:,} frames")
    return vals, total, background


# --------------------------------------------------------------- main stage --
def run_line_analysis(ctx, force: bool = False) -> None:
    paths = ctx.paths
    out_lines = ctx.results / "emission_lines.csv"
    out_int = paths.processed / "line_intensities.npz"
    if not force and out_lines.exists() and out_int.exists() and (paths.processed / "mean_spectra.npz").exists():
        ctx.log("[lines] outputs exist, skipping")
        return
    rng = np.random.default_rng(ctx.seed)
    frames = load_frames(paths)
    spectra = open_spectra(paths)
    nist = load_lines()
    mixes = [m for m in ordered_mixes(frames["gas_mix"]) if m not in ("other", "none")]

    # 1) mean spectra of steady, plasma-on frames
    steady = frames[frames["plasma_on"] & (frames["pos"] >= 1)]
    mean_spectra, spread = {}, {}
    for mix in mixes:
        rows = steady.loc[steady["gas_mix"] == mix, "row"].to_numpy()
        if len(rows) > 10000:
            rows = rng.choice(rows, 10000, replace=False)
        block = read_rows(spectra, rows)
        mean_spectra[mix] = block.mean(axis=0).astype(np.float64)
        spread[mix] = np.percentile(block, [10, 90], axis=0).astype(np.float32)
        ctx.log(f"[lines] mean spectrum {mix}: {len(rows):,} frames")

    # 2-3) calibration check / refinement
    wl, cal = refine_calibration(mean_spectra, nist, ctx.log)

    # 4) peaks and NIST assignment per mix, on a per-mix offset-corrected axis
    tables, offsets = [], {}
    for mix in mixes:
        tbl, offsets[mix] = assign_with_offset(find_emission_peaks(mean_spectra[mix]), wl, nist, mix)
        tables.append(tbl)
    cal["offset_by_gas_mix_nm"] = {m: round(v, 3) for m, v in offsets.items()}
    cal["fwhm_nm_of_strongest_line"] = {m: line_fwhm(mean_spectra[m], wl) for m in mixes}
    ctx.log("[lines] resolution (FWHM of each mix's strongest line, nm): "
            + ", ".join(f"{m} {v['fwhm_nm']}" for m, v in cal["fwhm_nm_of_strongest_line"].items()))
    (ctx.results / "wavelength_calibration.json").write_text(json.dumps(cal, indent=2))
    ctx.log("[lines] wavelength offset per gas mix (nm): " + ", ".join(f"{m} {v:+.2f}" for m, v in offsets.items()))
    lines_tbl = pd.concat(tables, ignore_index=True)
    lines_tbl["rel_height"] = lines_tbl.groupby("gas_mix")["net_height"].transform(lambda h: h / h.max()).round(4)
    lines_tbl.to_csv(out_lines, index=False)
    kinds = lines_tbl["kind"].value_counts().to_dict()
    conf = lines_tbl["confidence"].replace("", "none").value_counts().to_dict()
    ctx.log(f"[lines] {len(lines_tbl)} peaks over {len(mixes)} gas mixes: {kinds}; confidence {conf}")

    # 5) key lines that are actually detected somewhere
    found = []
    for label, sp, lam in KEY_LINES:
        near = ((lines_tbl["nist_nm"] - lam).abs() < 0.8) | ((lines_tbl["peak_nm"] - lam).abs() < 0.8)
        hit = lines_tbl[(lines_tbl["species"] == sp) & near & (lines_tbl["kind"] == "atomic line")]
        if len(hit):
            found.append({"label": label, "species": sp, "nist_nm": lam,
                          "detected_in": ";".join(sorted(hit["gas_mix"].unique(), key=mixes.index)),
                          "best_mix": hit.sort_values("snr").iloc[-1]["gas_mix"],
                          "max_snr": float(hit["snr"].max())})
    key = pd.DataFrame(found)
    labels = key["label"].tolist() if len(key) else []
    pix = line_windows(wl, key["nist_nm"].tolist()) if len(key) else []
    vals, total, background = all_frame_intensities(spectra, pix, log=ctx.log)
    order = frames["row"].to_numpy()
    np.savez(out_int, labels=np.array(labels), values=vals[order], total=total[order],
             background=background[order], index=frames["index"].to_numpy())
    np.savez(paths.processed / "mean_spectra.npz", wavelength=wl, mixes=np.array(mixes),
             offsets=np.array([offsets[m] for m in mixes]),
             mean=np.stack([mean_spectra[m] for m in mixes]), p10=np.stack([spread[m][0] for m in mixes]),
             p90=np.stack([spread[m][1] for m in mixes]))
    key.to_csv(ctx.results / "key_lines.csv", index=False)

    # 6) rank correlation of line intensity with each setting, per mix (step medians),
    #    only for lines detected in that mix
    li = pd.DataFrame(vals[order], columns=labels)
    df = pd.concat([frames[["step", "gas_mix", "pos", "plasma_on"] + SETTINGS].reset_index(drop=True), li], axis=1)
    df = df[df["plasma_on"] & (df["pos"] >= 1)]
    med = df.groupby(["gas_mix", "step"]).median(numeric_only=True).reset_index()
    rows = []
    for mix in mixes:
        sub = med[med["gas_mix"] == mix]
        present = [r["label"] for _, r in key.iterrows() if mix in r["detected_in"].split(";")]
        for line in present:
            for s in SETTINGS:
                x, y = sub[s].to_numpy(), sub[line].to_numpy()
                if np.nanstd(x) < 1e-9 or np.nanstd(y) < 1e-12 or len(sub) < 20:
                    continue
                rho = spearmanr(x, y, nan_policy="omit").statistic
                rows.append({"gas_mix": mix, "line": line, "setting": s, "spearman_rho": round(float(rho), 3),
                             "n_steps": int(len(sub))})
    pd.DataFrame(rows).to_csv(ctx.results / "line_setting_correlations.csv", index=False)
    ctx.log("[lines] wrote emission_lines.csv, key_lines.csv, line_setting_correlations.csv")
