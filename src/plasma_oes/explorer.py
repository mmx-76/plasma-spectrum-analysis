"""Self-contained interactive explorer: docs/index.html (GitHub Pages ready, works offline).

plotly.js is inlined from the installed plotly package and every number the page
shows is embedded as JSON, so the file needs no network access at all.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import ZENODO_DOI, AUTHORS_REPO, PAPER_DOI
from .dataset import load_frames, ordered_mixes
from .figures import _step_medians

SETTINGS = ["icp_power", "table_power", "pressure", "ar_flow", "o2_flow", "cf4_flow", "sf6_flow", "o2_fraction",
            "dc_bias"]
LABELS = {"icp_power": "ICP power (W)", "table_power": "Table power (W)", "pressure": "Pressure (mTorr)",
          "ar_flow": "Ar flow (sccm)", "o2_flow": "O2 flow (sccm)", "cf4_flow": "CF4 flow (sccm)",
          "sf6_flow": "SF6 flow (sccm)", "o2_fraction": "O2 fraction of flow", "dc_bias": "DC bias (normalised)"}
TREND_STEPS = 800        # recipe steps per mix in the line-trend explorer
PCA_POINTS = 600         # points per mix in the PCA maps
PCA_RECON = 12           # principal components used to rebuild a clicked spectrum
PRED_POINTS = 1500       # points per target in predicted-vs-logged


def _r(values, digits: int = 4):
    """Round for JSON; NaN/inf -> None."""
    arr = np.asarray(values, dtype=float)
    out = np.round(arr, digits).tolist()
    if arr.ndim == 0:
        return None if not math.isfinite(arr) else out
    def clean(x):
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if (x is None or not math.isfinite(x)) else x
    return clean(out)


def _records(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    out = []
    for rec in df.to_dict("records"):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, (float, np.floating)):
                clean[k] = None if not math.isfinite(float(v)) else round(float(v), digits)
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.bool_, bool)):
                clean[k] = bool(v)
            else:
                clean[k] = v if not (isinstance(v, float) and math.isnan(v)) else None
        out.append(clean)
    return out


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def build_data(ctx) -> dict:
    res, proc = ctx.results, ctx.paths.processed
    rng = np.random.default_rng(ctx.seed + 7)
    D: dict = {"version": __version__, "mode": ctx.mode, "labels": LABELS,
               "links": {"zenodo": f"https://doi.org/{ZENODO_DOI}", "paper": f"https://doi.org/{PAPER_DOI}",
                         "authors_repo": AUTHORS_REPO, "nist": "https://physics.nist.gov/asd"}}
    D["dataset"] = _read_json(proc / "dataset_summary.json")
    D["calibration"] = _read_json(res / "wavelength_calibration.json")
    if D["calibration"]:
        D["calibration"].pop("anchors", None)
        D["calibration"].pop("refit_coefficients", None)

    # ---- spectra and lines
    ms = proc / "mean_spectra.npz"
    if ms.exists():
        z = np.load(ms)
        mixes = [str(m) for m in z["mixes"]]
        D["mixes"] = mixes
        D["spectra"] = {"wavelength": _r(z["wavelength"], 2),
                        "offset": {m: float(o) for m, o in zip(mixes, z["offsets"])},
                        "mean": {m: _r(np.clip(z["mean"][i], 0, None), 4) for i, m in enumerate(mixes)},
                        "p10": {m: _r(np.clip(z["p10"][i], 0, None), 3) for i, m in enumerate(mixes)},
                        "p90": {m: _r(np.clip(z["p90"][i], 0, None), 3) for i, m in enumerate(mixes)}}
    el = res / "emission_lines.csv"
    if el.exists():
        lines = pd.read_csv(el)
        keep = ["gas_mix", "peak_nm", "species", "nist_nm", "delta_nm", "rel_height", "snr", "kind", "confidence",
                "alternative", "upper_eV"]
        D["lines"] = _records(lines[[c for c in keep if c in lines.columns]].fillna({"alternative": "", "confidence": "",
                                                                                      "species": ""}))

    # ---- line trends: step medians of key lines and settings
    med = _step_medians(ctx)
    corr = res / "line_setting_correlations.csv"
    if med is not None and corr.exists():
        c = pd.read_csv(corr)
        key = pd.read_csv(res / "key_lines.csv")
        trends = {}
        for mix in D.get("mixes", []):
            sub = med[med["gas_mix"] == mix]
            if len(sub) == 0:
                continue
            if len(sub) > TREND_STEPS:
                sub = sub.iloc[np.sort(rng.choice(len(sub), TREND_STEPS, replace=False))]
            present = [r["label"] for _, r in key.iterrows() if mix in str(r["detected_in"]).split(";")]
            settings = [s for s in SETTINGS if sub[s].std() > 1e-9]
            trends[mix] = {"lines": present, "settings": settings,
                           "values": {k: _r(sub[k], 5) for k in present + settings},
                           "corr": _records(c[c["gas_mix"] == mix][["line", "setting", "spearman_rho"]], 3)}
        D["trends"] = trends

    # ---- PCA
    pz = proc / "pca.npz"
    if pz.exists():
        z = np.load(pz)
        frames = load_frames(ctx.paths).set_index("index")
        mixes = [str(m) for m in z["mixes"]]
        idx = z["show_index"]
        mix_of = frames.loc[idx, "gas_mix"].to_numpy()
        pick = np.concatenate([rng.permutation(np.flatnonzero(mix_of == m))[:PCA_POINTS] for m in mixes])
        meta = frames.loc[idx[pick]]
        comps = z["global_components"][:PCA_RECON]
        D["pca"] = {
            "evr": _r(z["global_evr"], 4),
            "global": {"pc1": _r(z["global_scores"][pick, 0], 3), "pc2": _r(z["global_scores"][pick, 1], 3),
                       "scores": _r(z["global_scores"][pick, :PCA_RECON], 3), "mix": mix_of[pick].tolist(),
                       "settings": {s: _r(meta[s], 3) for s in SETTINGS}},
            # reconstruction basis on every 2nd pixel (enough for a preview)
            "recon": {"wavelength": _r(D["spectra"]["wavelength"][::2], 2) if "spectra" in D else [],
                      "mean": _r(z["global_mean"][::2], 4), "components": _r(comps[:, ::2], 5)},
            "within": {},
        }
        within_tbl = pd.read_csv(res / "pca_within_mix.csv") if (res / "pca_within_mix.csv").exists() else None
        for i, m in enumerate(mixes):
            sc = z[f"within{i}_scores"]
            wi = z[f"within{i}_index"]
            k = rng.permutation(len(wi))[:PCA_POINTS]
            wm = frames.loc[wi[k]]
            info = within_tbl[within_tbl["gas_mix"] == m].iloc[0].to_dict() if within_tbl is not None else {}
            D["pca"]["within"][m] = {"pc1": _r(sc[k, 0], 3), "pc2": _r(sc[k, 1], 3), "evr": _r(z[f"within{i}_evr"], 3),
                                     "settings": {s: _r(wm[s], 3) for s in SETTINGS if wm[s].std() > 1e-9},
                                     "tracks": {f"pc{j}": [info.get(f"pc{j}_tracks"), info.get(f"pc{j}_rho")]
                                                for j in (1, 2, 3)}}
        D["pca_summary"] = _read_json(res / "pca_summary.json")
        bo = res / "background_offset.csv"
        if bo.exists():
            D["background_offset"] = _records(pd.read_csv(bo), 3)

    # ---- prediction
    mr = res / "metrics_regression.csv"
    if mr.exists():
        D["regression"] = _records(pd.read_csv(mr), 4)
    mc = res / "metrics_classification.csv"
    if mc.exists():
        D["classification"] = _records(pd.read_csv(mc), 4)
    fs = res / "dc_bias_full_scale.csv"
    if fs.exists():
        D["dc_full"] = _records(pd.read_csv(fs), 4)
    comp = _read_json(res / "comparison_with_authors.json")
    if comp:
        D["authors_reported"] = comp["authors_reported"]
    pp = proc / "predictions.npz"
    if pp.exists():
        z = np.load(pp)
        keys = [str(k) for k in z["keys"]]
        pv = {}
        for key in keys:
            scheme, model, target = key.split("|")
            if model != "hgb":
                continue
            p = z[f"p{keys.index(key)}"]
            y = z[f"y_{target}"]
            ok = np.flatnonzero(np.isfinite(p))
            sel = rng.permutation(ok)[:PRED_POINTS]
            pv.setdefault(target, {})[scheme] = {"y": _r(y[sel], 4), "p": _r(p[sel], 4),
                                                 "mix": z["gas_mix"][sel].tolist()}
        D["pred"] = pv
    return D


def build_explorer(ctx, force: bool = False) -> Path:
    from plotly.offline import get_plotlyjs

    data = build_data(ctx)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    block = f"{int((data.get('dataset') or {}).get('block_frames', 5000)):,}"
    html = (TEMPLATE.replace("__BLOCK__", block).replace("__PLOTLY_JS__", get_plotlyjs())
            .replace("__DATA_JSON__", payload))
    out = ctx.docs / "index.html"
    out.write_text(html, encoding="utf-8")
    (ctx.docs / ".nojekyll").write_text("")
    ctx.log(f"[explorer] wrote {out} ({out.stat().st_size / 1e6:.1f} MB, data {len(payload) / 1e6:.2f} MB)")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What does a plasma's light tell you? An OES explorer</title>
<style>
.viz-root, :root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --border: rgba(11,11,11,0.10); --s1: #257de0; --s2: #f47230; --s3: #00b894; --muted: #d4d4d4;
  --wash: rgba(37,125,224,0.13); --accent-ink: #1b64be;
  --seq0: #cce3fd; --seq1: #84b9f3; --seq2: #338ced; --seq3: #1b64be; --seq4: #0e3d7e;
  --div0: #1757ac; --div1: #6aabf1; --div2: #efefef; --div3: #f08a8b; --div4: #b3262a;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --axis: #474747;
    --border: rgba(255,255,255,0.10); --s1: #338ced; --s2: #e76624; --s3: #00a888; --muted: #3c3c3c;
    --wash: rgba(51,140,237,0.20); --accent-ink: #84b9f3;
    --seq0: #0f4a96; --seq1: #1b64be; --seq2: #338ced; --seq3: #84b9f3; --seq4: #cce3fd;
    --div0: #519ced; --div1: #1b64be; --div2: #383838; --div3: #b3262a; --div4: #eb6263;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --axis: #474747;
  --border: rgba(255,255,255,0.10); --s1: #338ced; --s2: #e76624; --s3: #00a888; --muted: #3c3c3c;
  --wash: rgba(51,140,237,0.20); --accent-ink: #84b9f3;
  --seq0: #0f4a96; --seq1: #1b64be; --seq2: #338ced; --seq3: #84b9f3; --seq4: #cce3fd;
  --div0: #519ced; --div1: #1b64be; --div2: #383838; --div3: #b3262a; --div4: #eb6263;
}
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--page); color: var(--ink); }
a { color: var(--accent-ink); }
header { padding: 28px 32px 8px; max-width: 1200px; margin: 0 auto; }
header h1 { margin: 0 0 4px; font-size: 26px; font-weight: 650; }
header p { margin: 0; color: var(--ink2); max-width: 880px; }
.toprow { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
nav { position: sticky; top: 0; z-index: 5; background: var(--page); border-bottom: 1px solid var(--border); }
nav .inner { max-width: 1200px; margin: 0 auto; padding: 0 24px; display: flex; gap: 4px; flex-wrap: wrap; }
nav button { border: 0; background: none; color: var(--ink2); font: inherit; padding: 12px 12px 10px; cursor: pointer;
  border-bottom: 2px solid transparent; }
nav button[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--s1); font-weight: 600; }
nav button:focus-visible, select:focus-visible, .btn:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
main { max-width: 1200px; margin: 0 auto; padding: 8px 32px 48px; }
section[hidden] { display: none; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin: 18px 0; }
.card h2 { font-size: 18px; margin: 0 0 4px; font-weight: 650; }
.card h3 { font-size: 15px; margin: 18px 0 6px; font-weight: 650; }
.sub { color: var(--ink2); margin: 0 0 12px; font-size: 14px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; margin: 6px 0 10px; }
.controls label { color: var(--ink2); font-size: 13px; display: flex; gap: 6px; align-items: center; }
select, .btn { font: inherit; font-size: 14px; color: var(--ink); background: var(--surface); border: 1px solid var(--axis);
  border-radius: 6px; padding: 4px 8px; }
.btn { cursor: pointer; }
.plot { width: 100%; height: 440px; }
.plot.short { height: 340px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
@media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } header, main { padding-left: 16px; padding-right: 16px; } }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--ink2); font-size: 13px; }
.tile .value { font-size: 28px; font-weight: 650; margin-top: 2px; }
.tile .note { color: var(--ink2); font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 5px 8px; border-bottom: 1px solid var(--grid); text-align: right; font-variant-numeric: tabular-nums; }
th { color: var(--ink2); font-weight: 600; }
th:first-child, td:first-child, td.l, th.l { text-align: left; }
.tablewrap { max-height: 360px; overflow: auto; }
ul.findings { margin: 8px 0 0; padding-left: 20px; }
ul.findings li { margin: 6px 0; }
.muted { color: var(--ink2); }
.keyline { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
footer { color: var(--ink2); font-size: 13px; max-width: 1200px; margin: 0 auto; padding: 0 32px 40px; }
</style>
</head>
<body>
<header>
  <div class="toprow">
    <div>
      <h1>What does a plasma's light tell you?</h1>
      <p>Optical emission spectra from an industrial ICP etcher (812,500 frames, five gas chemistries), matched to
      NIST atomic lines, mapped with PCA and used to predict the tool's settings, with every recipe step kept whole on
      one side of each train/test split.</p>
    </div>
    <button class="btn" id="themeBtn" type="button" aria-label="Switch light or dark theme">Theme</button>
  </div>
</header>
<nav><div class="inner" role="tablist">
  <button role="tab" data-tab="overview" aria-selected="true">Overview</button>
  <button role="tab" data-tab="spectra" aria-selected="false">Spectra &amp; lines</button>
  <button role="tab" data-tab="trends" aria-selected="false">Line trends</button>
  <button role="tab" data-tab="pca" aria-selected="false">PCA map</button>
  <button role="tab" data-tab="predict" aria-selected="false">Prediction</button>
  <button role="tab" data-tab="about" aria-selected="false">Data &amp; method</button>
</div></nav>
<main>
<section id="tab-overview">
  <div class="card"><h2>At a glance</h2><p class="sub" id="ovSub"></p><div class="tiles" id="tiles"></div></div>
  <div class="card"><h2>Findings</h2><ul class="findings" id="findings"></ul></div>
</section>

<section id="tab-spectra" hidden>
  <div class="card">
    <h2>Mean spectrum and identified lines</h2>
    <p class="sub">Mean of up to 10,000 steady frames per gas mix; the band spans the 10th to 90th percentile. Triangles
      mark peaks matched to the NIST Atomic Spectra Database (hover for details). Intensities are relative to the
      brightest line, because each spectrum in the archive is scaled to 0-1.</p>
    <div class="controls">
      <label>Gas mix <select id="spMix"></select></label>
      <label>Compare with <select id="spCmp"></select></label>
      <label>Intensity scale <select id="spScale"><option value="sqrt">square root</option><option value="lin">linear</option><option value="log">log</option></select></label>
    </div>
    <div id="spPlot" class="plot"></div>
    <h3>Identified peaks</h3>
    <div class="controls"><label>Show <select id="spKind"><option value="all">all peaks</option><option value="firm">firm identifications</option><option value="tentative">tentative identifications</option><option value="unassigned">unassigned</option></select></label></div>
    <div class="tablewrap"><table id="spTable"></table></div>
  </div>
</section>

<section id="tab-trends" hidden>
  <div class="card">
    <h2>How lines respond to the settings</h2>
    <p class="sub">Each point is one recipe step (median of its four steady frames). Divide by a second line to get a
      ratio, which cancels the per-spectrum scaling (actinometry uses O 844.6 / Ar 750.4). Click a heatmap cell to plot it.</p>
    <div class="controls">
      <label>Gas mix <select id="trMix"></select></label>
      <label>Line <select id="trLine"></select></label>
      <label>Divided by <select id="trDen"></select></label>
      <label>Against <select id="trSet"></select></label>
    </div>
    <div class="grid2">
      <div id="trPlot" class="plot"></div>
      <div id="trHeat" class="plot"></div>
    </div>
  </div>
</section>

<section id="tab-pca" hidden>
  <div class="card">
    <h2>PCA map of the spectra</h2>
    <p class="sub" id="pcaSub"></p>
    <div class="controls">
      <label>Map <select id="pcView"></select></label>
      <label id="pcHiWrap">Highlight <select id="pcHi"></select></label>
      <label id="pcColWrap">Colour by <select id="pcCol"></select></label>
    </div>
    <div class="grid2">
      <div id="pcPlot" class="plot"></div>
      <div id="pcSpec" class="plot"></div>
    </div>
    <h3>What the first components follow, inside each gas mix</h3>
    <div class="tablewrap"><table id="pcTable"></table></div>
  </div>
</section>

<section id="tab-predict" hidden>
  <div class="card">
    <h2>Reading the settings from the spectrum</h2>
    <p class="sub">Gradient boosting on 50 principal components of the square-root spectrum. Every split keeps each
      5-frame recipe step whole. The time-blocked split also holds out whole stretches of __BLOCK__ frames. Flows are scored
      only inside the gas mixes that use that gas.</p>
    <div class="controls"><label>Metric <select id="prMetric"><option value="r2">R² (1 = perfect)</option><option value="mae_pct_full_scale">MAE, % of full scale</option></select></label></div>
    <div id="prBars" class="plot"></div>
    <h3>All models</h3>
    <div class="controls"><label>Split <select id="prScheme"></select></label></div>
    <div class="tablewrap"><table id="prTable"></table></div>
  </div>
  <div class="card">
    <h2>Predicted vs logged</h2>
    <div class="controls">
      <label>Setting <select id="pvTarget"></select></label>
      <label>Split <select id="pvScheme"></select></label>
    </div>
    <div id="pvPlot" class="plot"></div>
  </div>
  <div class="card">
    <h2>DC bias: comparison with the authors</h2>
    <p class="sub">The authors predicted the normalised DC bias with a dense network on a 64-number autoencoder code
      of the spectrum <em>and the camera image</em>, with and without three settings. Here, gradient boosting on 50 PCA
      components of the spectrum alone, using all frames with DC bias &lt; 1.0, their exact train/test frames, and a
      time-blocked hold-out of similar size.</p>
    <div id="dcBars" class="plot short"></div>
    <div class="tablewrap"><table id="dcTable"></table></div>
  </div>
  <div class="card">
    <h2>Gas-mix classification</h2>
    <div class="tablewrap"><table id="clTable"></table></div>
  </div>
</section>

<section id="tab-about" hidden>
  <div class="card" id="aboutCard"></div>
</section>
</main>
<footer id="footer"></footer>

<script type="application/json" id="data">__DATA_JSON__</script>
<script>__PLOTLY_JS__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const L = D.labels;
const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d === undefined ? 3 : d);
const fmtInt = (v) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "–" : Number(v).toLocaleString("en-US");
const esc = (s) => String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const SCHEME = {authors: "authors' split", step: "grouped by recipe step", block: "time-blocked (__BLOCK__-frame blocks)"};
const SHORT = {icp_power: "ICP power", table_power: "Table power", pressure: "Pressure", ar_flow: "Ar flow",
  o2_flow: "O2 flow", cf4_flow: "CF4 flow", sf6_flow: "SF6 flow", o2_fraction: "O2 fraction", dc_bias: "DC bias"};
const MODEL = {hgb: "gradient boosting (spectrum)", ridge: "ridge, linear (spectrum)", mlp: "small neural net (spectrum)",
  hgb_settings3: "gradient boosting (RF1, RF2, pressure only)", hgb_settings7: "gradient boosting (all 7 settings, no spectrum)",
  "hgb_spectra+settings3": "gradient boosting (spectrum + RF1, RF2, pressure)"};

function T() {
  return {page: css("--page"), surface: css("--surface"), ink: css("--ink"), ink2: css("--ink2"), grid: css("--grid"),
    axis: css("--axis"), s1: css("--s1"), s2: css("--s2"), s3: css("--s3"), muted: css("--muted"), wash: css("--wash"),
    seq: [[0, css("--seq0")], [0.25, css("--seq1")], [0.5, css("--seq2")], [0.75, css("--seq3")], [1, css("--seq4")]],
    div: [[0, css("--div0")], [0.25, css("--div1")], [0.5, css("--div2")], [0.75, css("--div3")], [1, css("--div4")]]};
}
function axis(t, o) { return Object.assign({gridcolor: t.grid, linecolor: t.axis, zeroline: false, ticks: "", automargin: true,
  title: {font: {size: 12, color: t.ink2}}, tickfont: {size: 11, color: t.ink2}}, o || {}); }
function layout(t, o) {
  return Object.assign({paper_bgcolor: t.surface, plot_bgcolor: t.surface, margin: {l: 64, r: 16, t: 36, b: 52},
    font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: t.ink2},
    hoverlabel: {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}},
    legend: {orientation: "h", x: 0, y: 1.12, font: {size: 12, color: t.ink}}, showlegend: true}, o || {});
}
const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"]};
function fill(sel, opts, value) {
  sel.innerHTML = opts.map((o) => `<option value="${esc(o[0])}">${esc(o[1])}</option>`).join("");
  if (value !== undefined && opts.some((o) => o[0] === value)) sel.value = value;
}
function table(el, cols, rows) {
  el.innerHTML = "<thead><tr>" + cols.map((c, i) => `<th class="${i === 0 || c.l ? "l" : ""}">${esc(c.h)}</th>`).join("") +
    "</tr></thead><tbody>" + rows.map((r) => "<tr>" + cols.map((c, i) => `<td class="${i === 0 || c.l ? "l" : ""}">${c.f ? c.f(r) : esc(r[c.k])}</td>`).join("") + "</tr>").join("") + "</tbody>";
}
function ranks(a) {
  const idx = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]);
  const r = new Array(a.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2;
    i = j + 1;
  }
  return r;
}
function spearman(x, y) {
  const ok = x.map((v, i) => v !== null && y[i] !== null && Number.isFinite(v) && Number.isFinite(y[i]));
  const xs = x.filter((_, i) => ok[i]), ys = y.filter((_, i) => ok[i]);
  if (xs.length < 3) return NaN;
  const rx = ranks(xs), ry = ranks(ys), n = rx.length;
  const mx = rx.reduce((a, b) => a + b, 0) / n, my = ry.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { const a = rx[i] - mx, b = ry[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
  return sxy / Math.sqrt(sxx * syy);
}

/* ---------------- overview ---------------- */
function overview() {
  const ds = D.dataset || {};
  const lines = D.lines || [];
  const firm = lines.filter((r) => r.confidence === "firm").length;
  const tentative = lines.filter((r) => r.confidence === "tentative").length;
  const reg = D.regression || [];
  const best = (t, s) => { const r = reg.find((x) => x.model === "hgb" && x.target === t && x.scheme === s); return r ? r.r2 : null; };
  const dcf = (D.dc_full || []).filter((r) => r.model === "gradient boosting");
  const dcSpec = dcf.find((r) => r.split === "authors" && r.inputs === "spectrum (50 PCs)");
  const tiles = [
    ["Frames analysed", fmtInt(ds.frames_extracted || 0), "spectrum + tool log each"],
    ["Recipe steps", fmtInt(ds.recipe_steps || 0), "5 frames each, never split"],
    ["Firm line IDs", `${firm} / ${lines.length}`, "peaks, all six mixes"],
    ["ICP power from spectrum", best("icp_power", "block") === null ? "–" : `R² ${fmt(best("icp_power", "block"), 2)}`, "time-blocked hold-out"],
    ["Pressure from spectrum", best("pressure", "block") === null ? "–" : `R² ${fmt(best("pressure", "block"), 2)}`, "time-blocked hold-out"],
    ["DC bias from spectrum", dcSpec ? `MAE ${fmt(dcSpec.mae, 3)}` : "–", "authors' split (theirs, with images: 0.034)"],
  ];
  $("tiles").innerHTML = tiles.map((t) => `<div class="tile"><div class="label">${esc(t[0])}</div><div class="value">${esc(t[1])}</div><div class="note">${esc(t[2])}</div></div>`).join("");
  $("ovSub").textContent = D.mode === "full" ? "Real data: Zenodo record 10.5281/zenodo.7704879 (CC BY 4.0)." :
    "Built on the synthetic stand-in data set (software test only — numbers say nothing about real plasmas).";
  const cal = D.calibration || {};
  const f = [];
  if (lines.length) f.push(`${firm} of ${lines.length} peaks in the six mean spectra are firm matches to NIST lines of the feed-gas elements; ${tentative} more are tentative (impurities, band heads, close calls, 2nd order) and ${lines.length - firm - tentative} are unassigned.`);
  if (cal.rms_residual_authors_nm) f.push(`The authors' wavelength calibration agrees with ${cal.anchors_used} isolated NIST lines to ${cal.rms_residual_authors_nm} nm RMS. Each later gas session is shifted by up to ${Math.max(...Object.values(cal.offset_by_gas_mix_nm || {0: 0}).map(Math.abs)).toFixed(2)} nm, which is corrected per session before lines are assigned.`);
  const w = (D.pca_summary || {}).within_mix || [];
  const pcs = w.filter((r) => Math.abs(r.pc1_rho) >= 0.6).map((r) => `${r.gas_mix}: ${SHORT[r.pc1_tracks]} (ρ ${fmt(r.pc1_rho, 2)})`);
  if (pcs.length) f.push(`Inside one gas mix, the first principal component follows a process knob: ${pcs.join("; ")}.`);
  const bo = (D.background_offset || []).filter((r) => r.gas_mix === "Ar" || r.gas_mix === "O2");
  if (bo.length) f.push(`A data quirk: each spectrum carries a near-flat background of about 0.5 % of its brightest line that changes from step to step. In pure Ar and O2, no logged setting explains it (cross-validated R² ${bo.map((r) => fmt(r.cv_r2_from_logged_settings, 2)).join(" and ")}), and it dominates naive PCA. The maps here remove it.`);
  if (reg.length) {
    const rs = ["icp_power", "pressure", "o2_fraction", "table_power", "dc_bias"].map((t) => `${SHORT[t]} ${fmt(best(t, "block"), 2)}`);
    f.push(`Spectrum-only R² on time-blocked hold-outs: ${rs.join(", ")}. The gas mix itself is recognised almost perfectly.`);
  }
  if (dcf.length) {
    const g = (s, i) => { const r = dcf.find((x) => x.split === s && x.inputs === i); return r ? fmt(r.mae, 3) : "–"; };
    f.push(`DC bias, on the authors' own train/test frames: spectrum alone MAE ${g("authors", "spectrum (50 PCs)")} (theirs, spectrum + image: 0.034); spectrum + three settings ${g("authors", "spectrum + settings")} (theirs: 0.0107). On whole held-out stretches of time, the errors grow to ${g("block", "spectrum (50 PCs)")} and ${g("block", "spectrum + settings")}.`);
  }
  $("findings").innerHTML = f.map((s) => `<li>${esc(s)}</li>`).join("");
}

/* ---------------- spectra ---------------- */
function tr(v, scale) { return scale === "sqrt" ? Math.sqrt(Math.max(v, 0)) : scale === "log" ? Math.max(v, 1e-4) : v; }
function spectra() {
  if (!D.spectra) return;
  const t = T(), mix = $("spMix").value, cmp = $("spCmp").value, scale = $("spScale").value;
  const wl0 = D.spectra.wavelength;
  const shift = (m) => wl0.map((w) => w - (D.spectra.offset[m] || 0));
  const traces = [];
  const wl = shift(mix);
  traces.push({x: wl.concat(wl.slice().reverse()), y: D.spectra.p90[mix].map((v) => tr(v, scale)).concat(D.spectra.p10[mix].map((v) => tr(v, scale)).reverse()),
    fill: "toself", fillcolor: t.wash, line: {width: 0}, hoverinfo: "skip", name: "10th–90th percentile", showlegend: true});
  traces.push({x: wl, y: D.spectra.mean[mix].map((v) => tr(v, scale)), customdata: D.spectra.mean[mix], mode: "lines",
    line: {color: t.s1, width: 1.6}, name: mix, hovertemplate: "%{x:.1f} nm<br>%{customdata:.4f} of brightest line<extra>" + esc(mix) + "</extra>"});
  if (cmp !== "none" && cmp !== mix) {
    traces.push({x: shift(cmp), y: D.spectra.mean[cmp].map((v) => tr(v, scale)), customdata: D.spectra.mean[cmp], mode: "lines",
      line: {color: t.s2, width: 1.6}, name: cmp, hovertemplate: "%{x:.1f} nm<br>%{customdata:.4f}<extra>" + esc(cmp) + "</extra>"});
  }
  const pk = (D.lines || []).filter((r) => r.gas_mix === mix && r.kind !== "unassigned");
  const interp = (x) => { let i = 0; while (i < wl.length - 1 && wl[i + 1] < x) i++; return D.spectra.mean[mix][i]; };
  traces.push({x: pk.map((r) => r.peak_nm), y: pk.map((r) => tr(interp(r.peak_nm), scale) * (scale === "log" ? 1.35 : 1) + (scale === "log" ? 0 : (scale === "sqrt" ? 0.035 : 0.025))),
    mode: "markers", marker: {symbol: "triangle-down", size: 8, color: t.ink2}, name: "identified line",
    text: pk.map((r) => `<b>${esc(r.species)}</b> ${r.nist_nm === null ? "" : fmt(r.nist_nm, 2) + " nm"}<br>observed ${fmt(r.peak_nm, 2)} nm` +
      `<br>${esc(r.kind)}${r.confidence ? " (" + esc(r.confidence) + ")" : ""}<br>height ${fmt(r.rel_height, 3)} of brightest` + (r.upper_eV ? `<br>upper level ${fmt(r.upper_eV, 2)} eV` : "") +
      (r.alternative ? `<br>alternative: ${esc(r.alternative)}` : "")), hovertemplate: "%{text}<extra></extra>"});
  const ticks = scale === "sqrt" ? {tickvals: [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1].map(Math.sqrt), ticktext: ["0", "0.01", "0.05", "0.1", "0.25", "0.5", "1"]} : {};
  Plotly.react("spPlot", traces, layout(t, {xaxis: axis(t, {title: {text: "wavelength (nm, air)"}, range: [200, 1085]}),
    yaxis: axis(t, Object.assign({title: {text: "relative intensity"}, type: scale === "log" ? "log" : "linear"}, ticks))}), CFG);
  const kind = $("spKind").value;
  const rows = (D.lines || []).filter((r) => r.gas_mix === mix && (kind === "all" || (kind === "unassigned" ? r.kind === kind : r.confidence === kind))).sort((a, b) => b.rel_height - a.rel_height);
  table($("spTable"), [{h: "species / feature", f: (r) => `<b>${esc(r.species || "–")}</b>`}, {h: "NIST / head (nm)", f: (r) => fmt(r.nist_nm, 2)},
    {h: "observed (nm)", f: (r) => fmt(r.peak_nm, 2)}, {h: "Δ (nm)", f: (r) => fmt(r.delta_nm, 2)}, {h: "height", f: (r) => fmt(r.rel_height, 3)},
    {h: "S/N", f: (r) => fmt(r.snr, 0)}, {h: "kind", k: "kind", l: true}, {h: "confidence", k: "confidence", l: true}, {h: "alternative", k: "alternative", l: true}], rows);
}

/* ---------------- line trends ---------------- */
function trendControls(keepLine) {
  const T0 = D.trends && D.trends[$("trMix").value];
  if (!T0) return;
  fill($("trLine"), T0.lines.map((l) => [l, l]), keepLine ? $("trLine").value : T0.lines[0]);
  fill($("trDen"), [["none", "nothing"]].concat(T0.lines.map((l) => [l, l])), keepLine ? $("trDen").value : "none");
  fill($("trSet"), T0.settings.map((s) => [s, L[s]]), keepLine ? $("trSet").value : T0.settings[0]);
}
function trends() {
  const t = T(), mix = $("trMix").value, T0 = D.trends && D.trends[mix];
  if (!T0) return;
  const line = $("trLine").value, den = $("trDen").value, set = $("trSet").value;
  const num = T0.values[line] || [], dv = den === "none" ? null : T0.values[den];
  const y = num.map((v, i) => dv ? (dv[i] > 1e-4 && v > 0 ? v / dv[i] : null) : v);
  const x = T0.values[set] || [];
  const rho = spearman(x, y);
  const ylab = dv ? `${line} / ${den}` : `${line} (relative to brightest line)`;
  Plotly.react("trPlot", [{x: x, y: y, mode: "markers", type: "scattergl", marker: {size: 6, color: t.s1, opacity: 0.55, line: {width: 0}},
    hovertemplate: `${esc(L[set])}: %{x:.3g}<br>${esc(ylab)}: %{y:.3g}<extra></extra>`, showlegend: false}],
    layout(t, {title: {text: `Spearman ρ = ${fmt(rho, 2)} (${x.length} recipe steps shown)`, font: {size: 13, color: t.ink}, x: 0.01},
      xaxis: axis(t, {title: {text: L[set]}}), yaxis: axis(t, {title: {text: ylab}, type: dv ? "log" : "linear"}), showlegend: false}), CFG);
  const lines = T0.lines, sets = T0.settings;
  const z = lines.map((l) => sets.map((s) => { const r = T0.corr.find((c) => c.line === l && c.setting === s); return r ? r.spearman_rho : null; }));
  Plotly.react("trHeat", [{z: z, x: sets.map((s) => SHORT[s]), y: lines, type: "heatmap", zmin: -1, zmax: 1, colorscale: t.div, xgap: 2, ygap: 2,
    colorbar: {title: {text: "ρ", font: {color: t.ink2}}, tickfont: {color: t.ink2}, outlinewidth: 0, thickness: 12},
    customdata: lines.map(() => sets), hovertemplate: "%{y} vs %{x}<br>ρ = %{z:.2f}<extra></extra>"}],
    layout(t, {title: {text: `Rank correlation with each setting, ${esc(mix)}`, font: {size: 13, color: t.ink}, x: 0.01},
      xaxis: axis(t, {showgrid: false, tickangle: -35}), yaxis: axis(t, {showgrid: false, autorange: "reversed"}), showlegend: false, margin: {l: 90, r: 10, t: 36, b: 80}}), CFG);
  const heat = $("trHeat");
  heat.removeAllListeners && heat.removeAllListeners("plotly_click");
  heat.on("plotly_click", (ev) => { const p = ev.points[0]; $("trLine").value = p.y; $("trSet").value = sets[p.pointIndex[1]]; $("trDen").value = "none"; trends(); });
}

/* ---------------- PCA ---------------- */
function pca() {
  if (!D.pca) return;
  const t = T(), view = $("pcView").value, P = D.pca;
  const isGlobal = view === "global";
  $("pcHiWrap").style.display = isGlobal ? "" : "none";
  $("pcColWrap").style.display = isGlobal ? "none" : "";
  let traces, title;
  if (isGlobal) {
    const hi = $("pcHi").value, g = P.global;
    const idxIn = [], idxOut = [];
    g.mix.forEach((m, i) => (m === hi ? idxIn : idxOut).push(i));
    const hov = (i) => `${esc(g.mix[i])}<br>ICP ${fmt(g.settings.icp_power[i], 0)} W, table ${fmt(g.settings.table_power[i], 0)} W<br>pressure ${fmt(g.settings.pressure[i], 1)} mTorr, O2 fraction ${fmt(g.settings.o2_fraction[i], 2)}<br><i>click to rebuild its spectrum</i>`;
    traces = [
      {x: idxOut.map((i) => g.pc1[i]), y: idxOut.map((i) => g.pc2[i]), customdata: idxOut, text: idxOut.map(hov), mode: "markers", type: "scattergl",
        marker: {size: 5, color: t.muted}, name: "other mixes", hovertemplate: "%{text}<extra></extra>"},
      {x: idxIn.map((i) => g.pc1[i]), y: idxIn.map((i) => g.pc2[i]), customdata: idxIn, text: idxIn.map(hov), mode: "markers", type: "scattergl",
        marker: {size: 6, color: t.s1, line: {width: 1, color: t.surface}}, name: hi, hovertemplate: "%{text}<extra></extra>"}];
    title = "All gas mixes, one PCA";
    Plotly.react("pcPlot", traces, layout(t, {title: {text: title, font: {size: 13, color: t.ink}, x: 0.01, y: 0.985, yanchor: "top"},
      margin: {l: 64, r: 16, t: 70, b: 52}, legend: {orientation: "h", x: 0, y: 1.0, yanchor: "bottom", font: {size: 12, color: t.ink}},
      xaxis: axis(t, {title: {text: `PC1 (${fmt(100 * P.evr[0], 0)} % of variance)`}}), yaxis: axis(t, {title: {text: `PC2 (${fmt(100 * P.evr[1], 0)} %)`}})}), CFG);
    const el = $("pcPlot");
    el.removeAllListeners && el.removeAllListeners("plotly_click");
    el.on("plotly_click", (ev) => rebuild(ev.points[0].customdata));
  } else {
    const W = P.within[view], col = $("pcCol").value;
    const c = W.settings[col] || [];
    traces = [{x: W.pc1, y: W.pc2, mode: "markers", type: "scattergl", text: c.map((v) => `${esc(L[col])}: ${fmt(v, 3)}`),
      marker: {size: 6, color: c, colorscale: t.seq, showscale: true, colorbar: {title: {text: SHORT[col], font: {color: t.ink2}}, tickfont: {color: t.ink2}, outlinewidth: 0, thickness: 12}},
      hovertemplate: "%{text}<extra></extra>", showlegend: false}];
    const tk = W.tracks.pc1;
    Plotly.react("pcPlot", traces, layout(t, {title: {text: `${esc(view)} only — PC1 follows ${SHORT[tk[0]] || "?"} (ρ ${fmt(tk[1], 2)})`, font: {size: 13, color: t.ink}, x: 0.01},
      xaxis: axis(t, {title: {text: `PC1 (${fmt(100 * W.evr[0], 0)} %)`}}), yaxis: axis(t, {title: {text: `PC2 (${fmt(100 * W.evr[1], 0)} %)`}}), showlegend: false}), CFG);
  }
}
function rebuild(i) {
  const t = T(), P = D.pca, R = P.recon, s = P.global.scores[i];
  const y = R.mean.map((m, j) => { let v = m; for (let k = 0; k < s.length; k++) v += s[k] * R.components[k][j]; return Math.max(v, 0); });
  const g = P.global;
  Plotly.react("pcSpec", [{x: R.wavelength, y: y, mode: "lines", line: {color: t.s1, width: 1.5}, hovertemplate: "%{x:.1f} nm: %{y:.3f}<extra></extra>", showlegend: false}],
    layout(t, {title: {text: `${esc(g.mix[i])}: ICP ${fmt(g.settings.icp_power[i], 0)} W, ${fmt(g.settings.pressure[i], 1)} mTorr, O2 fraction ${fmt(g.settings.o2_fraction[i], 2)}`, font: {size: 13, color: t.ink}, x: 0.01},
      xaxis: axis(t, {title: {text: "wavelength (nm)"}}), yaxis: axis(t, {title: {text: `rebuilt from ${s.length} components`}}), showlegend: false}), CFG);
}
function pcaEmpty() {
  const t = T();
  Plotly.react("pcSpec", [], layout(t, {xaxis: axis(t, {visible: false}), yaxis: axis(t, {visible: false}), showlegend: false,
    annotations: [{text: "Click a point on the global map<br>to rebuild its spectrum", showarrow: false, font: {size: 14, color: t.ink2}, x: 0.5, y: 0.5, xref: "paper", yref: "paper"}]}), CFG);
}

/* ---------------- prediction ---------------- */
function predict() {
  const t = T(), reg = D.regression || [];
  if (!reg.length) return;
  const metric = $("prMetric").value;
  const targets = Object.keys(SHORT).filter((k) => reg.some((r) => r.target === k));
  const schemes = ["authors", "step", "block"].filter((s) => reg.some((r) => r.scheme === s));
  const colors = {authors: t.s1, step: t.s2, block: t.s3};
  const traces = schemes.map((s) => ({type: "bar", orientation: "h", name: SCHEME[s], marker: {color: colors[s]},
    y: targets.map((k) => SHORT[k]), x: targets.map((k) => { const r = reg.find((x) => x.model === "hgb" && x.target === k && x.scheme === s); return r ? r[metric] : null; }),
    hovertemplate: `%{y}: %{x:.3f}<extra>${SCHEME[s]}</extra>`}));
  Plotly.react("prBars", traces, layout(t, {barmode: "group", bargap: 0.25, bargroupgap: 0.08,
    xaxis: axis(t, {title: {text: metric === "r2" ? "R² on held-out recipe steps" : "mean absolute error, % of full scale"}, range: metric === "r2" ? [0, 1] : null}),
    yaxis: axis(t, {autorange: "reversed", showgrid: false}), margin: {l: 100, r: 16, t: 40, b: 52}}), CFG);
  const sc = $("prScheme").value;
  const rows = reg.filter((r) => r.scheme === sc).sort((a, b) => targets.indexOf(a.target) - targets.indexOf(b.target) || b.r2 - a.r2);
  table($("prTable"), [{h: "setting", f: (r) => SHORT[r.target]}, {h: "model", f: (r) => esc(MODEL[r.model] || r.model), l: true},
    {h: "frames", f: (r) => fmtInt(r.n)}, {h: "MAE", f: (r) => fmt(r.mae, 3) + " " + esc(r.unit || "")}, {h: "± across folds", f: (r) => fmt(r.mae_fold_std, 3)},
    {h: "MAE % FS", f: (r) => fmt(r.mae_pct_full_scale, 1)}, {h: "R²", f: (r) => fmt(r.r2, 3)}], rows);
}
function predVsLogged() {
  const t = T(), P = D.pred || {}, tg = $("pvTarget").value, sc = $("pvScheme").value;
  const d = P[tg] && P[tg][sc];
  if (!d) { Plotly.purge("pvPlot"); return; }
  const lo = Math.min(...d.y), hi = Math.max(...d.y);
  Plotly.react("pvPlot", [
    {x: [lo, hi], y: [lo, hi], mode: "lines", line: {color: t.ink2, width: 1}, hoverinfo: "skip", name: "perfect prediction"},
    {x: d.y, y: d.p, text: d.mix, mode: "markers", type: "scattergl", marker: {size: 5, color: t.s1, opacity: 0.5}, name: "held-out frame",
      hovertemplate: "logged %{x:.3g}<br>predicted %{y:.3g}<br>%{text}<extra></extra>"}],
    layout(t, {xaxis: axis(t, {title: {text: "logged " + L[tg]}}), yaxis: axis(t, {title: {text: "predicted from the spectrum"}, scaleanchor: "x"})}), CFG);
}
function dcCompare() {
  const t = T(), full = (D.dc_full || []).filter((r) => r.model === "gradient boosting"), rep = D.authors_reported || [];
  if (!full.length) return;
  const groups = ["settings only (RF1, RF2, pressure)", "spectrum (50 PCs)", "spectrum + settings"];
  const names = ["Settings only", "Spectrum (authors: + image)", "Spectrum + settings"];
  const ours = (s) => groups.map((g) => { const r = full.find((x) => x.split === s && x.inputs === g); return r ? r.mae : null; });
  const traces = [
    {type: "bar", name: "Authors, published", x: names, y: rep.map((r) => r.dc_bias_mae), marker: {color: t.s1}, text: rep.map((r) => fmt(r.dc_bias_mae, 3)), textposition: "outside", cliponaxis: false},
    {type: "bar", name: "This project, authors' split", x: names, y: ours("authors"), marker: {color: t.s2}, text: ours("authors").map((v) => fmt(v, 3)), textposition: "outside", cliponaxis: false},
    {type: "bar", name: "This project, time-blocked", x: names, y: ours("block"), marker: {color: t.s3}, text: ours("block").map((v) => fmt(v, 3)), textposition: "outside", cliponaxis: false}];
  Plotly.react("dcBars", traces, layout(t, {barmode: "group", bargap: 0.3, textfont: {color: t.ink},
    xaxis: axis(t, {showgrid: false}), yaxis: axis(t, {title: {text: "MAE, normalised DC bias"}}), uniformtext: {mode: "hide", minsize: 9}}), CFG);
  table($("dcTable"), [{h: "split", f: (r) => esc(SCHEME[r.split] || r.split)}, {h: "inputs", k: "inputs", l: true}, {h: "model", k: "model", l: true},
    {h: "train frames", f: (r) => fmtInt(r.n_train)}, {h: "test frames", f: (r) => fmtInt(r.n_test)}, {h: "MAE", f: (r) => fmt(r.mae, 4)},
    {h: "RMSE", f: (r) => fmt(r.rmse, 4)}, {h: "R²", f: (r) => fmt(r.r2, 3)}, {h: "median gap to nearest training frame", f: (r) => fmtInt(r.median_gap_to_train_frames) + " frames"}],
    (D.dc_full || []).concat(rep.map((r) => ({split: "authors", inputs: r.inputs + " — published", model: r.model, mae: r.dc_bias_mae, n_train: 637801, n_test: NaN, rmse: null, r2: null, median_gap_to_train_frames: NaN}))));
}
function classification() {
  const rows = D.classification || [];
  table($("clTable"), [{h: "split", f: (r) => esc(SCHEME[r.scheme] || r.scheme)}, {h: "frames", f: (r) => fmtInt(r.n)}, {h: "accuracy", f: (r) => fmt(r.accuracy, 4)},
    {h: "balanced accuracy", f: (r) => fmt(r.balanced_accuracy, 4)}, {h: "macro F1", f: (r) => fmt(r.macro_f1, 4)}, {h: "steps on both sides", f: (r) => fmtInt(r.steps_on_both_sides)}], rows);
}

/* ---------------- about ---------------- */
function about() {
  const ds = D.dataset || {}, cal = D.calibration || {};
  const fw = cal.fwhm_nm_of_strongest_line || {};
  const fwv = Object.values(fw).map((v) => v.fwhm_nm).filter((v) => v);
  $("aboutCard").innerHTML = `<h2>Data</h2>
  <p>Daly, G., Fieldsend, J., Hassall, G. &amp; Tabor, G. (2023). <i>Data-driven plasma modelling: Fluorocarbon ICP data set</i> (v1.0) [Data set]. Zenodo.
  <a href="${D.links.zenodo}">${D.links.zenodo}</a>, licensed CC BY 4.0. Oxford Instruments PlasmaPro 100 ICP etcher, Si wafer, Ar, O2, Ar/O2, CF4/O2 and SF6/O2 plasmas.
  The archive also holds camera images, which this project leaves aside.</p>
  <p>Frames: ${fmtInt(ds.frames_extracted || 0)} spectra (3,072 pixels, ${D.spectra ? fmt(D.spectra.wavelength[0], 0) + "–" + fmt(D.spectra.wavelength[D.spectra.wavelength.length - 1], 0) + " nm" : ""})
  with a tool log each: ICP and table power, Ar/O2/CF4/SF6 flows, chamber pressure and the measured DC bias. The settings change every 5 frames
  (one <i>recipe step</i>; ${fmtInt(ds.recipe_steps || 0)} in total). Each spectrum was scaled to 0–1 by the data set's authors.</p>
  <h2>Method</h2>
  <ul class="findings">
  <li><b>Lines.</b> Peaks of the mean spectrum of each mix, matched to the <a href="${D.links.nist}">NIST Atomic Spectra Database</a> lines of elements that can be in the chamber (feed gases, Si from the wafer, H and N impurities), ranked by NIST intensity and wavelength distance, with a per-session wavelength offset removed first. Resolution ≈ ${fwv.length ? fmt(Math.min(...fwv), 1) + "–" + fmt(Math.max(...fwv), 1) : "?"} nm FWHM, so close lines blend.</li>
  <li><b>PCA.</b> Background-subtracted spectra on a linear scale, one PCA across all mixes (equal frames per mix) and one inside each mix.</li>
  <li><b>Prediction.</b> Square-root spectra → 50 principal components (fitted on training data only) → gradient boosting, ridge or a small neural net (scikit-learn, laptop CPU). Gas mix by logistic regression.</li>
  <li><b>Splits.</b> A <i>run</i> is one 5-frame recipe step; no split ever puts frames of one step on both sides. The authors' own split already does this; the time-blocked split also holds out __BLOCK__-frame blocks, so neighbouring steps (pressure and flows sweep slowly) cannot help.</li>
  </ul>
  <h2>Limitations</h2>
  <ul class="findings">
  <li>Only relative intensities exist (per-spectrum 0–1 scaling), so absolute brightness, which tracks power, is lost.</li>
  <li>DC bias has no published scale and stays in normalised units; about 2 % of frames sit at the 1.0 ceiling and are excluded.</li>
  <li>Molecular band labels are tentative (band-head positions only), and the ~1-1.5 nm resolution blends close lines (Ar 750.4 with 751.5, the O 777 triplet).</li>
  <li>One tool, one wafer type, one campaign: nothing here shows transfer to another chamber.</li>
  </ul>
  <h2>Credits</h2>
  <p>Data set and original deep-learning study: Daly et al., <a href="${D.links.paper}">Machine Learning: Science and Technology (2023)</a>,
  code at <a href="${D.links.authors_repo}">${esc(D.links.authors_repo)}</a>. Atomic data: Kramida, A., Ralchenko, Yu., Reader, J. and NIST ASD Team, NIST Atomic Spectra Database (version 5.x).
  Charts: plotly.js (MIT licence), embedded so this page works offline.</p>`;
  $("footer").innerHTML = `plasma-oes-analysis v${esc(D.version)} · built ${D.mode === "full" ? "from the full data set" : "in " + esc(D.mode) + " mode"} · <a href="${D.links.zenodo}">data: CC BY 4.0</a>`;
}

/* ---------------- wiring ---------------- */
const drawn = {};
const draw = {overview: overview, spectra: spectra, trends: trends, pca: () => { pca(); if (!drawn.pcaSpec) { pcaEmpty(); drawn.pcaSpec = true; } },
  predict: () => { predict(); predVsLogged(); dcCompare(); classification(); }, about: about};
let current = "overview";
function show(tab) {
  current = tab;
  document.querySelectorAll("nav button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab ? "true" : "false"));
  document.querySelectorAll("main section").forEach((s) => { s.hidden = s.id !== "tab-" + tab; });
  draw[tab]();
  window.dispatchEvent(new Event("resize"));
}
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
const mixes = D.mixes || [];
fill($("spMix"), mixes.map((m) => [m, m]));
fill($("spCmp"), [["none", "nothing"]].concat(mixes.map((m) => [m, m])));
["spMix", "spCmp", "spScale", "spKind"].forEach((id) => $(id).addEventListener("change", spectra));
const trMixes = mixes.filter((m) => D.trends && D.trends[m]);
fill($("trMix"), trMixes.map((m) => [m, m]), trMixes.includes("Ar/O2") ? "Ar/O2" : trMixes[0]);
trendControls(false);
if (D.trends && D.trends["Ar/O2"] && $("trMix").value === "Ar/O2") {
  const T0 = D.trends["Ar/O2"];
  if (T0.lines.includes("O I 844.6")) $("trLine").value = "O I 844.6";
  if (T0.lines.includes("Ar I 750.4")) $("trDen").value = "Ar I 750.4";
  if (T0.settings.includes("o2_fraction")) $("trSet").value = "o2_fraction";
}
$("trMix").addEventListener("change", () => { trendControls(false); trends(); });
["trLine", "trDen", "trSet"].forEach((id) => $(id).addEventListener("change", trends));
if (D.pca) {
  fill($("pcView"), [["global", "all mixes (one PCA)"]].concat(Object.keys(D.pca.within).map((m) => [m, m + " only"])));
  fill($("pcHi"), mixes.map((m) => [m, m]));
  const setPcCol = () => { const W = D.pca.within[$("pcView").value]; if (W) { const keys = Object.keys(W.settings); fill($("pcCol"), keys.map((s) => [s, L[s]]), W.tracks.pc1[0] && keys.includes(W.tracks.pc1[0]) ? W.tracks.pc1[0] : keys[0]); } };
  $("pcView").addEventListener("change", () => { setPcCol(); pca(); });
  ["pcHi", "pcCol"].forEach((id) => $(id).addEventListener("change", pca));
  const ps = D.pca_summary || {};
  $("pcaSub").textContent = `Each spectrum minus its own background level, linear scale. Global map: PC1–3 explain ${(D.pca.evr || []).slice(0, 3).map((v) => fmt(100 * v, 0) + " %").join(", ")} of the variance; ${ps.components_for_95pct || "?"} components reach 95 %. Click a point to rebuild its spectrum from ${D.pca.recon.components.length} components.`;
  const w = ps.within_mix || [];
  table($("pcTable"), [{h: "gas mix", k: "gas_mix"}, {h: "PC1 variance", f: (r) => fmt(100 * r.pc1_variance, 0) + " %"}, {h: "PC1 follows", f: (r) => `${SHORT[r.pc1_tracks]} (ρ ${fmt(r.pc1_rho, 2)})`, l: true},
    {h: "PC2 follows", f: (r) => `${SHORT[r.pc2_tracks]} (ρ ${fmt(r.pc2_rho, 2)})`, l: true}, {h: "PC3 follows", f: (r) => `${SHORT[r.pc3_tracks]} (ρ ${fmt(r.pc3_rho, 2)})`, l: true},
    {h: "naive PC1 (no background removal) vs background level", f: (r) => "ρ " + fmt(r.naive_pc1_rho_with_background, 2)}], w);
}
if (D.regression) {
  const sch = ["block", "step", "authors"].filter((s) => D.regression.some((r) => r.scheme === s));
  fill($("prScheme"), sch.map((s) => [s, SCHEME[s]]));
  $("prScheme").addEventListener("change", predict);
  $("prMetric").addEventListener("change", predict);
  const tg = Object.keys(D.pred || {});
  fill($("pvTarget"), Object.keys(SHORT).filter((k) => tg.includes(k)).map((k) => [k, L[k]]), "icp_power");
  const setPvScheme = () => { const s = Object.keys((D.pred || {})[$("pvTarget").value] || {}); fill($("pvScheme"), ["block", "step", "authors"].filter((x) => s.includes(x)).map((x) => [x, SCHEME[x]])); };
  setPvScheme();
  $("pvTarget").addEventListener("change", () => { setPvScheme(); predVsLogged(); });
  $("pvScheme").addEventListener("change", predVsLogged);
}
const root = document.documentElement;
$("themeBtn").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  Object.keys(drawn).forEach((k) => delete drawn[k]);
  show(current);
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!root.dataset.theme) show(current); });
show("overview");
})();
</script>
</body>
</html>
"""
