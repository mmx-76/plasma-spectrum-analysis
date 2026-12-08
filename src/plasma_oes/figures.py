"""Static figures for the README (PNG, light theme).

Colour roles follow one fixed palette: slot 1 blue / slot 2 orange / slot 3 aqua
for categorical series (never more than three in one chart), one blue ramp for
magnitude, blue <-> red with a grey midpoint for signed correlations, grey ink for
text and axes. Charts with six gas mixes use small multiples instead of six hues.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from .dataset import load_frames, load_steps, ordered_mixes  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d4d4d4"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3262a"])
DPI = 150

LABELS = {"icp_power": "ICP power (W)", "table_power": "Table power (W)", "pressure": "Pressure (mTorr)",
          "ar_flow": "Ar flow (sccm)", "o2_flow": "O2 flow (sccm)", "cf4_flow": "CF4 flow (sccm)",
          "sf6_flow": "SF6 flow (sccm)", "o2_fraction": "O2 fraction of flow", "dc_bias": "DC bias (normalised)"}
SHORT = {"icp_power": "ICP power", "table_power": "Table power", "pressure": "Pressure", "ar_flow": "Ar flow",
         "o2_flow": "O2 flow", "cf4_flow": "CF4 flow", "sf6_flow": "SF6 flow", "o2_fraction": "O2 fraction",
         "dc_bias": "DC bias"}
SCHEME_NAMES = {"authors": "authors' split (random recipe steps)", "step": "5-fold, grouped by recipe step",
                "block": "5-fold, grouped by {bf}-frame time block"}


def block_frames_of(ctx) -> int:
    """Frames per time block used by this run (5,000 on the real data)."""
    p = ctx.paths.processed / "dataset_summary.json"
    return int(json.loads(p.read_text()).get("block_frames", 5000)) if p.exists() else 5000


@contextmanager
def _style():
    rc = {
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 8, "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
        "savefig.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
    }
    with plt.rc_context(rc):
        yield


def _title(fig, text: str, sub: str | None = None) -> None:
    fig.suptitle(text, x=0.01, y=1.0, ha="left", va="bottom", fontsize=12, fontweight="semibold", color=INK)
    if sub:
        fig.text(0.01, 0.995, sub, ha="left", va="top", fontsize=9, color=INK2)


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _sessions(steps: pd.DataFrame, min_steps: int = 1000) -> list[tuple[int, int, str]]:
    """Contiguous stretches of one gas mix (in frame index), short interruptions ignored."""
    s = steps.sort_values("step")
    mix = s["gas_mix"].to_numpy()
    start = s["first_index"].to_numpy()
    change = np.flatnonzero(np.r_[True, mix[1:] != mix[:-1]])
    out: list[tuple[int, int, str]] = []
    for a, b in zip(change, np.r_[change[1:], len(mix)]):
        if b - a >= min_steps:
            seg = (int(start[a]), int(start[b - 1]) + 5, str(mix[a]))
            if out and out[-1][2] == seg[2]:
                seg = (out[-1][0], seg[1], seg[2])
                out.pop()
            out.append(seg)
    return out


# ------------------------------------------------------------- 1. timeline --
def fig_dataset_timeline(ctx, out: Path) -> Path:
    steps = load_steps(ctx.paths)
    s = steps.iloc[:: max(1, len(steps) // 16000)]
    rows = ["icp_power", "table_power", "pressure", "ar_flow", "o2_flow", "cf4_flow", "sf6_flow", "dc_bias"]
    sess = _sessions(steps)
    with _style():
        fig, axes = plt.subplots(len(rows), 1, figsize=(10, 9), sharex=True)
        x = s["first_index"].to_numpy() / 1000
        for ax, col in zip(axes, rows):
            ax.scatter(x, s[col], s=0.4, color=BLUE, alpha=0.5, linewidths=0, rasterized=True)
            ax.set_ylabel(LABELS[col].replace(" (", "\n("), rotation=0, ha="right", va="center", labelpad=8)
            ax.grid(axis="x", visible=False)
            for a, b, _ in sess[1:]:
                ax.axvline(a / 1000, color=AXIS, lw=0.8)
        span = steps["first_index"].max() + 5
        for a, b, name in sess:
            if (b - a) / span >= 0.03:
                axes[0].text((a + b) / 2000, 1.08, name, transform=axes[0].get_xaxis_transform(), ha="center",
                             va="bottom", fontsize=8.5, color=INK)
        axes[-1].set_xlabel("frame index (thousands, chronological)")
        _title(fig, "The data set at a glance: new settings every 5 frames, five gas chemistries",
               f"{len(steps):,} recipe steps x 5 frames; each dot is one step (every {max(1, len(steps) // 16000)}th shown). "
               "Powers are drawn at random, pressure climbs in stairs,\nflows sweep up and down. CF4 is left on "
               "for a short stretch near frame 515k. DC bias is the tool's logged response, not a setting.")
        fig.subplots_adjust(hspace=0.25, top=0.92)
        return _save(fig, out)


# --------------------------------------------------------- 2. mean spectra --
MULTIPLETS = {("O I", 777): "O I 777 triplet", ("O I", 844): "O I 844.6 triplet", ("O I", 926): "O I 926.6"}


def _line_label(r) -> str:
    if "band" in r["kind"]:
        return r["species"].split(" ")[0] + " band"
    key = (r["species"], int(r["nist_nm"]))
    return MULTIPLETS.get(key, f"{r['species']} {r['nist_nm']:.1f}")


def _pick_labels(tbl: pd.DataFrame, n: int = 6, min_sep: float = 42.0) -> pd.DataFrame:
    firm = tbl["confidence"] == "firm" if "confidence" in tbl else tbl["kind"] == "atomic line"
    cand = tbl[firm].sort_values("net_height", ascending=False)       # only firm identifications are labelled
    chosen = []
    for _, r in cand.iterrows():
        if all(abs(r["peak_nm"] - c["peak_nm"]) >= min_sep for c in chosen):
            chosen.append(r)
        if len(chosen) == n:
            break
    return pd.DataFrame(chosen)


def fig_mean_spectra(ctx, out: Path) -> Path | None:
    p = ctx.paths.processed / "mean_spectra.npz"
    if not p.exists():
        return None
    z = np.load(p)
    lines = pd.read_csv(ctx.results / "emission_lines.csv")
    mixes = list(z["mixes"])
    with _style():
        fig, axes = plt.subplots(len(mixes), 1, figsize=(10, 1.55 * len(mixes) + 0.8), sharex=True)
        axes = np.atleast_1d(axes)
        for i, (ax, mix) in enumerate(zip(axes, mixes)):
            wl = z["wavelength"] - z["offsets"][i]
            ax.fill_between(wl, np.clip(z["p10"][i], 0, None), z["p90"][i], color=BLUE, alpha=0.12, linewidth=0)
            ax.plot(wl, np.clip(z["mean"][i], 0, None), color=BLUE, lw=1.0)
            ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: v ** 2))
            ax.set_ylim(0, 1.15)
            ax.set_yticks([0, 0.1, 0.5, 1])
            ax.set_yticklabels(["0", "0.1", "0.5", "1"])
            ax.text(0.005, 0.92, mix, transform=ax.transAxes, fontsize=10, fontweight="semibold", va="top")
            sub = lines[lines["gas_mix"] == mix]
            for _, r in _pick_labels(sub).iterrows():
                yv = float(np.interp(r["peak_nm"], wl, z["mean"][i]))
                ax.annotate(_line_label(r), (r["peak_nm"], yv), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7.5, color=INK2,
                            bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85})
        axes[-1].set_xlabel("wavelength (nm, air)")
        axes[-1].set_xlim(200, 1085)
        fig.text(0.005, 0.5, "intensity relative to the brightest line (square-root scale)", rotation=90,
                 va="center", ha="left", color=INK2, fontsize=9)
        _title(fig, "Mean emission spectrum of each gas mix, with the strongest identified lines",
               "Line = mean of up to 10,000 steady frames; band = 10th-90th percentile. Labels: NIST ASD "
               "wavelengths of the assigned lines.")
        fig.subplots_adjust(hspace=0.12, left=0.06, top=0.94)
        return _save(fig, out)


# ------------------------------------------------------- 3. line trends ----
def _step_medians(ctx) -> pd.DataFrame | None:
    p = ctx.paths.processed / "line_intensities.npz"
    if not p.exists():
        return None
    z = np.load(p)
    frames = load_frames(ctx.paths)
    li = pd.DataFrame(z["values"], columns=list(z["labels"]))
    df = pd.concat([frames[["step", "gas_mix", "pos", "plasma_on"] + list(LABELS)].reset_index(drop=True), li], axis=1)
    df = df[df["plasma_on"] & (df["pos"] >= 1)]
    return df.groupby(["gas_mix", "step"]).median(numeric_only=True).reset_index()


TREND_PANELS = [
    ("Ar/O2", "O I 844.6", "Ar I 750.4", "o2_fraction", "Ar/O2: actinometry pair O 844.6 / Ar 750.4"),
    ("Ar", "Ar I 763.5", "Ar I 811.5", "icp_power", "Pure Ar: Ar 763.5 / Ar 811.5"),
    ("SF6/O2", "F I 703.7", "O I 844.6", "o2_fraction", "SF6/O2: F 703.7 / O 844.6"),
]


def fig_line_trends(ctx, out: Path, med: pd.DataFrame | None) -> Path | None:
    if med is None:
        return None
    panels = [p for p in TREND_PANELS if p[0] in set(med["gas_mix"]) and p[1] in med and p[2] in med]
    if not panels:
        return None
    with _style():
        fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.6))
        axes = np.atleast_1d(axes)
        for ax, (mix, num, den, setting, title) in zip(axes, panels):
            d = med[med["gas_mix"] == mix]
            ok = (d[den] > 1e-4) & (d[num] > 0)
            ratio = d.loc[ok, num] / d.loc[ok, den]
            x = d.loc[ok, setting]
            lo, hi = np.percentile(ratio, [0.2, 99.8])
            keep = (ratio >= lo) & (ratio <= hi)
            hb = ax.hexbin(x[keep], ratio[keep], gridsize=38, cmap=SEQ, mincnt=1, bins="log", linewidths=0,
                           yscale="log")
            rho = spearmanr(x, ratio).statistic
            ax.set_title(f"{title}\nSpearman rho {rho:+.2f} over {ok.sum():,} recipe steps", fontsize=9)
            ax.set_xlabel(LABELS[setting])
            ax.set_ylabel(f"{num} / {den}")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.subplots_adjust(wspace=0.42, top=0.78, right=0.9)
        cax = fig.add_axes([0.92, 0.15, 0.012, 0.6])
        cb = fig.colorbar(hb, cax=cax)
        cb.set_label("recipe steps per cell", color=INK2)
        cb.outline.set_visible(False)
        _title(fig, "Line ratios follow the process settings",
               "Each hexagon counts recipe steps (median of the 4 steady frames). A ratio of two lines cancels "
               "the per-spectrum normalisation. Ar 750.4 is blended with Ar 751.5 at this resolution.")
        return _save(fig, out)


# ------------------------------------------------ 4. correlation heatmaps --
def fig_line_correlations(ctx, out: Path) -> Path | None:
    p = ctx.results / "line_setting_correlations.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    if c.empty:
        return None
    mixes = ordered_mixes(c["gas_mix"])
    settings = [s for s in LABELS if s in set(c["setting"])]
    ncol = 3
    nrow = int(np.ceil(len(mixes) / ncol))
    with _style():
        fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow), squeeze=False)
        for ax in axes.ravel()[len(mixes):]:
            ax.axis("off")
        im = None
        for ax, mix in zip(axes.ravel(), mixes):
            m = c[c["gas_mix"] == mix].pivot_table(index="line", columns="setting", values="spearman_rho")
            m = m.reindex(columns=[s for s in settings if s in m.columns])
            im = ax.imshow(m.to_numpy(), cmap=DIV, vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(m.shape[1]), [SHORT[s] for s in m.columns], rotation=45, ha="right")
            ax.set_yticks(range(m.shape[0]), m.index)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            for (i, j), v in np.ndenumerate(m.to_numpy()):
                if np.isfinite(v) and abs(v) >= 0.6:
                    ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(v) > 0.8 else INK)
            ax.set_title(mix, fontsize=9.5)
        fig.subplots_adjust(hspace=0.75, wspace=0.6, top=0.88, right=0.88)
        cax = fig.add_axes([0.91, 0.3, 0.012, 0.45])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Spearman rho (recipe-step medians)", color=INK2)
        cb.outline.set_visible(False)
        _title(fig, "Which settings move which lines? Rank correlation inside each gas mix",
               "Only lines detected in that mix. Intensities are relative to the brightest line, so a line can "
               "fall as another rises. Numbers shown where |rho| >= 0.6.")
        return _save(fig, out)


# ------------------------------------------------------------- 5. PCA map --
def fig_pca_map(ctx, out: Path) -> Path | None:
    p = ctx.paths.processed / "pca.npz"
    if not p.exists():
        return None
    z = np.load(p)
    frames = load_frames(ctx.paths).set_index("index")
    mix_of = frames.loc[z["show_index"], "gas_mix"].to_numpy()
    sc, evr = z["global_scores"], z["global_evr"]
    mixes = list(z["mixes"])
    ncol = 3
    nrow = int(np.ceil(len(mixes) / ncol))
    with _style():
        fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.2 * nrow), sharex=True, sharey=True, squeeze=False)
        for ax in axes.ravel()[len(mixes):]:
            ax.axis("off")
        for ax, mix in zip(axes.ravel(), mixes):
            m = mix_of == mix
            ax.scatter(sc[~m, 0], sc[~m, 1], s=2, color=MUTED, linewidths=0, rasterized=True)
            ax.scatter(sc[m, 0], sc[m, 1], s=3, color=BLUE, alpha=0.7, linewidths=0, rasterized=True)
            ax.set_title(mix, fontsize=9.5)
        for ax in axes[-1]:
            ax.set_xlabel(f"PC1 ({100 * evr[0]:.0f} % of variance)")
        for ax in axes[:, 0]:
            ax.set_ylabel(f"PC2 ({100 * evr[1]:.0f} %)")
        _title(fig, "PCA map of the spectra: every gas mix occupies its own region",
               "One PCA fitted on an equal number of steady frames per mix (background level removed, linear "
               "scale); each panel highlights one mix, the others in grey.")
        fig.subplots_adjust(top=0.88, hspace=0.3)
        return _save(fig, out)


def fig_pca_within(ctx, out: Path) -> Path | None:
    p = ctx.paths.processed / "pca.npz"
    w = ctx.results / "pca_within_mix.csv"
    if not p.exists() or not w.exists():
        return None
    z = np.load(p)
    within = pd.read_csv(w)
    frames = load_frames(ctx.paths).set_index("index")
    mixes = list(z["mixes"])
    show = [m for m in ("Ar", "Ar/O2", "SF6/O2") if m in mixes] or mixes[:3]
    with _style():
        fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.4))
        axes = np.atleast_1d(axes)
        for ax, mix in zip(axes, show):
            i = mixes.index(mix)
            sc, evr = z[f"within{i}_scores"], z[f"within{i}_evr"]
            row = within[within["gas_mix"] == mix].iloc[0]
            setting = row["pc1_tracks"]
            col = frames.loc[z[f"within{i}_index"], setting].to_numpy()
            h = ax.scatter(sc[:, 0], sc[:, 1], c=col, cmap=SEQ, s=5, linewidths=0, rasterized=True)
            cb = fig.colorbar(h, ax=ax, pad=0.02, shrink=0.85)
            cb.set_label(LABELS[setting], color=INK2)
            cb.outline.set_visible(False)
            ax.set_title(f"{mix}: PC1 tracks {SHORT[setting]} (rho {row['pc1_rho']:+.2f})", fontsize=9)
            ax.set_xlabel(f"PC1 ({100 * evr[0]:.0f} %)")
            ax.set_ylabel(f"PC2 ({100 * evr[1]:.0f} %)")
        _title(fig, "Inside one gas mix, the main axes of spectral change are process knobs",
               "PCA fitted separately inside each mix (1,000 whole recipe steps), coloured by the setting that "
               "PC1 follows most closely.")
        fig.tight_layout()
        return _save(fig, out)


# -------------------------------------------------------- 6. predictions --
def fig_prediction_r2(ctx, out: Path) -> Path | None:
    p = ctx.results / "metrics_regression.csv"
    if not p.exists():
        return None
    reg = pd.read_csv(p)
    reg = reg[reg["model"] == "hgb"]
    schemes = [s for s in ("authors", "step", "block") if s in set(reg["scheme"])]
    targets = [t for t in LABELS if t in set(reg["target"])]
    colors = {"authors": BLUE, "step": ORANGE, "block": AQUA}
    with _style():
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(targets) + 1.4))
        h = 0.8 / len(schemes)
        y0 = np.arange(len(targets))
        for k, s in enumerate(schemes):
            r = reg[reg["scheme"] == s].set_index("target").reindex(targets)["r2"].clip(lower=0)
            ax.barh(y0 + (k - (len(schemes) - 1) / 2) * h, r, height=h * 0.85, color=colors[s],
                    label=SCHEME_NAMES[s].format(bf=f"{block_frames_of(ctx):,}"))
        ax.set_yticks(y0, [SHORT[t] for t in targets])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("R² on held-out recipe steps (1 = perfect, 0 = no better than the mean)")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(schemes), fontsize=8, handlelength=1)
        _title(fig, "How much of each logged setting can be read from the spectrum alone?",
               "Gradient boosting on 50 principal components of the square-root spectrum; flows are scored "
               "inside the mixes that use that gas.")
        fig.subplots_adjust(top=0.86)
        return _save(fig, out)


def fig_dc_bias_comparison(ctx, out: Path) -> Path | None:
    p = ctx.results / "dc_bias_full_scale.csv"
    c = ctx.results / "comparison_with_authors.json"
    if not p.exists() or not c.exists():
        return None
    full = pd.read_csv(p)
    full = full[full["model"] == "gradient boosting"]
    reported = json.loads(c.read_text())["authors_reported"]
    groups = ["settings only (RF1, RF2, pressure)", "spectrum (50 PCs)", "spectrum + settings"]
    authors_vals = [reported[0]["dc_bias_mae"], reported[1]["dc_bias_mae"], reported[2]["dc_bias_mae"]]
    series = [("Authors, published (their split; spectrum models also use the camera image)", authors_vals, BLUE)]
    for split, name, col in (("authors", "This project, authors' split", ORANGE),
                             ("block", "This project, time-blocked hold-out", AQUA)):
        f = full[full["split"] == split].set_index("inputs")
        if len(f):
            series.append((name, [float(f.loc[g, "mae"]) if g in f.index else np.nan for g in groups], col))
    with _style():
        fig, ax = plt.subplots(figsize=(8.5, 3.9))
        w = 0.8 / len(series)
        x = np.arange(len(groups))
        for k, (name, vals, col) in enumerate(series):
            xs = x + (k - (len(series) - 1) / 2) * w
            bars = ax.bar(xs, vals, width=w * 0.85, color=col, label=name)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
                            color=INK)
        ax.set_xticks(x, ["Settings only\n(RF1, RF2, pressure)", "Spectrum\n(authors: + camera image)",
                          "Spectrum + settings"])
        ax.set_ylabel("mean absolute error (normalised DC bias)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=7.5)
        _title(fig, "DC-bias prediction: comparison with the authors' published numbers",
               "Same filter as the authors (DC bias < 1.0); the orange bars also use their train / test frames. "
               "The authors' settings-only figure is a validation MAE.")
        fig.subplots_adjust(top=0.85)
        return _save(fig, out)


def fig_pred_vs_true(ctx, out: Path) -> Path | None:
    pp = ctx.paths.processed / "predictions.npz"
    if not pp.exists():
        return None
    z = np.load(pp)
    keys = list(z["keys"])
    panels = []
    dcp = ctx.paths.processed / "dc_full_predictions.npz"
    if dcp.exists():
        d = np.load(dcp)
        dk = list(d["keys"])
        if "block|spectrum (50 PCs)" in dk:
            panels.append(("DC bias (all frames, time-blocked hold-out)", d[f"a{dk.index('block|y')}"],
                           d[f"a{dk.index('block|spectrum (50 PCs)')}"], LABELS["dc_bias"]))
    for t in ("icp_power", "pressure", "o2_fraction"):
        k = f"block|hgb|{t}"
        if k in keys:
            p = z[f"p{keys.index(k)}"]
            y = z[f"y_{t}"]
            ok = np.isfinite(p)
            panels.append((f"{SHORT[t]} (time-blocked 5-fold CV)", y[ok], p[ok], LABELS[t]))
    if not panels:
        return None
    with _style():
        ncol = 2 if len(panels) > 1 else 1
        nrow = int(np.ceil(len(panels) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol + 1.0, 3.9 * nrow), squeeze=False)
        for ax in axes.ravel()[len(panels):]:
            ax.axis("off")
        axes = axes.ravel()[:len(panels)]
        for ax, (title, y, p, lab) in zip(axes, panels):
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
            hb = ax.hexbin(y, p, gridsize=45, cmap=SEQ, mincnt=1, norm=LogNorm(), linewidths=0,
                           extent=(lo, hi, lo, hi))
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
            mae = np.mean(np.abs(p - y))
            r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
            ax.text(0.04, 0.96, f"MAE {mae:.3g}\nR² {r2:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(f"logged {lab}")
            ax.set_ylabel("predicted from spectrum")
            ax.set_aspect("equal")
        fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.88, right=0.86)
        cax = fig.add_axes([0.89, 0.25, 0.015, 0.5])
        cb = fig.colorbar(hb, cax=cax)
        cb.set_label("frames per cell", color=INK2)
        cb.outline.set_visible(False)
        _title(fig, "Predicted vs logged, on stretches of time the model never saw",
               "Spectrum only (no settings as inputs). Diagonal = perfect prediction.")
        return _save(fig, out)


# ------------------------------------------------- 7. background offset ----
def fig_background_offset(ctx, out: Path) -> Path | None:
    p = ctx.paths.processed / "pca.npz"
    b = ctx.results / "background_offset.csv"
    if not p.exists() or not b.exists():
        return None
    z = np.load(p)
    mixes = list(z["mixes"])
    if "within0_naive_pc1" not in z.files:
        return None
    i = mixes.index("Ar") if "Ar" in mixes else 0
    bg = pd.read_csv(b)
    with _style():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
        x = 100 * z[f"within{i}_background"]
        y = z[f"within{i}_naive_pc1"]
        a1.scatter(x, y, s=4, color=BLUE, alpha=0.6, linewidths=0, rasterized=True)
        a1.set_xlabel("background level (% of the brightest line)")
        a1.set_ylabel("PC1 of square-root spectra")
        a1.set_title(f"{mixes[i]}: naive PC1 is just the background level", fontsize=9)
        a1.text(0.04, 0.96, f"Spearman rho = {spearmanr(x, y).statistic:+.3f}", transform=a1.transAxes,
                va="top", fontsize=8, color=INK2)
        bg = bg.set_index("gas_mix").reindex([m for m in mixes if m in set(bg["gas_mix"])])
        vals = bg["cv_r2_from_logged_settings"].astype(float).clip(lower=0)
        bars = a2.barh(range(len(bg)), vals, color=BLUE, height=0.55)
        for bar, v, raw in zip(bars, vals, bg["cv_r2_from_logged_settings"]):
            a2.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{float(raw):.2f}", va="center", fontsize=8,
                    color=INK)
        a2.set_yticks(range(len(bg)), bg.index)
        a2.invert_yaxis()
        a2.set_xlim(0, 1)
        a2.grid(axis="y", visible=False)
        a2.set_xlabel("cross-validated R² of the background level from all logged settings")
        a2.set_title("Can the logged settings explain it?", fontsize=9)
        _title(fig, "A data quirk: an unlogged background offset dominates naive PCA",
               "Spectra are scaled 0-1 per frame; the level between the lines changes from step to step.\n"
               "In pure Ar and O2 no logged setting explains it (likely instrumental); in CF4/O2 it carries real "
               "broadband emission.")
        fig.subplots_adjust(top=0.76, wspace=0.45)
        return _save(fig, out)


# --------------------------------------------------------------- driver ----
def make_all_figures(ctx, force: bool = False) -> list[Path]:
    out = ctx.figures
    med = _step_medians(ctx)
    jobs = [
        ("fig1_dataset_timeline.png", lambda p: fig_dataset_timeline(ctx, p)),
        ("fig2_mean_spectra.png", lambda p: fig_mean_spectra(ctx, p)),
        ("fig3_line_ratios.png", lambda p: fig_line_trends(ctx, p, med)),
        ("fig4_line_correlations.png", lambda p: fig_line_correlations(ctx, p)),
        ("fig5_pca_map.png", lambda p: fig_pca_map(ctx, p)),
        ("fig6_pca_within_mix.png", lambda p: fig_pca_within(ctx, p)),
        ("fig7_prediction_r2.png", lambda p: fig_prediction_r2(ctx, p)),
        ("fig8_dc_bias_vs_authors.png", lambda p: fig_dc_bias_comparison(ctx, p)),
        ("fig9_predicted_vs_logged.png", lambda p: fig_pred_vs_true(ctx, p)),
        ("fig10_background_offset.png", lambda p: fig_background_offset(ctx, p)),
    ]
    made = []
    for name, fn in jobs:
        r = fn(out / name)
        if r is not None:
            made.append(r)
            ctx.log(f"[figures] {name}")
        else:
            ctx.log(f"[figures] {name} skipped (inputs missing)")
    return made
