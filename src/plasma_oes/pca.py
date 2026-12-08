"""PCA maps of the spectra (one across all gas mixes, one inside each mix), and a
diagnostic of the background offset that dominates naive PCA.

Every spectrum in the archive is scaled to [0, 1] (darkest pixel 0, brightest 1).
What is left between the lines is a near-flat background at about 0.3-0.9 % of the
brightest line. Its level changes from one recipe step to the next, but none of the
logged settings predicts it. On a square-root scale the ~2,500 background pixels add
up, and this offset becomes the first principal component inside a single gas.
For the maps, each spectrum therefore has its own background level (10th percentile)
subtracted and stays on a linear scale, so the variance that PCA ranks is emission-line
variance. The prediction models use the square-root spectra and are free to use or
ignore the offset (it made little difference in a check).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from .dataset import load_frames, open_spectra, ordered_mixes, preprocess, read_rows
from .lines import SETTINGS

N_COMPONENTS = 20
FIT_PER_MIX = 4000
SHOW_PER_MIX = 1500
STEPS_PER_MIX = 1000
TOOL = ["RF1_NET", "RF2_NET", "APC_PRESSURE", "Ar_FLOW", "O2_FLOW", "CF4_FLOW", "SF6_FLOW"]


def background_subtract(spectra: np.ndarray) -> np.ndarray:
    """Subtract each spectrum's background level (its 10th percentile), in place; clip at 0."""
    spectra -= np.percentile(spectra, 10, axis=1, keepdims=True)
    return np.clip(spectra, 0, None, out=spectra)


def _rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(spearmanr(x, y).statistic)


def _best_setting(meta: pd.DataFrame, score: np.ndarray) -> tuple[str, float]:
    c = {s: _rho(meta[s], score) for s in SETTINGS}
    c = {k: v for k, v in c.items() if np.isfinite(v)}
    best = max(c, key=lambda s: abs(c[s]))
    return best, c[best]


def background_offset_table(frames: pd.DataFrame, background: np.ndarray, mixes: list[str], seed: int) -> pd.DataFrame:
    """Is the per-step background level a function of the logged settings? (step level, all steps)"""
    f = frames.assign(background=background)
    f = f[f["plasma_on"] & (f["pos"] >= 1)]
    rows = []
    for mix in mixes:
        s = f[f["gas_mix"] == mix]
        if s["step"].nunique() < 50:
            continue
        between = s.groupby("step")["background"].transform("mean")
        share = float(between.var() / s["background"].var())
        st = s.groupby("step").median(numeric_only=True)
        y = np.log(np.clip(st["background"].to_numpy(), 1e-6, None))
        X = st[TOOL].to_numpy()
        groups = st["block"].to_numpy()
        n_groups = len(np.unique(groups))
        r2 = np.nan
        if n_groups >= 3:
            pred = cross_val_predict(HistGradientBoostingRegressor(max_iter=300, random_state=seed), X, y,
                                     groups=groups, cv=GroupKFold(min(5, n_groups)))
            r2 = float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
        rows.append({"gas_mix": mix, "steps": int(len(st)),
                     "background_median_pct_of_peak": round(100 * float(np.median(st["background"])), 3),
                     "background_p5_p95_pct": [round(100 * float(v), 3) for v in np.percentile(st["background"], [5, 95])],
                     "share_of_variance_between_steps": round(share, 3),
                     "lag1_autocorr_of_step_level": round(float(pd.Series(y).autocorr(1)), 3),
                     "cv_r2_from_logged_settings": round(r2, 3) if np.isfinite(r2) else None})
    return pd.DataFrame(rows)


def run_pca(ctx, force: bool = False) -> None:
    out = ctx.paths.processed / "pca.npz"
    if not force and out.exists() and (ctx.results / "pca_summary.json").exists():
        ctx.log("[pca] outputs exist, skipping")
        return
    rng = np.random.default_rng(ctx.seed + 1)
    frames = load_frames(ctx.paths)
    spectra = open_spectra(ctx.paths)
    steady = frames[frames["plasma_on"] & (frames["pos"] >= 1) & ~frames["gas_mix"].isin(["other", "none"])]
    mixes = ordered_mixes(steady["gas_mix"])

    # ---- global map: equal number of steady frames per mix
    fit_idx, show_idx = [], []
    for mix in mixes:
        pick = rng.permutation(steady.index[steady["gas_mix"] == mix].to_numpy())
        fit_idx.append(pick[:FIT_PER_MIX])
        show_idx.append(pick[:SHOW_PER_MIX])
    fit_idx, show_idx = np.concatenate(fit_idx), np.concatenate(show_idx)
    X = background_subtract(read_rows(spectra, frames.loc[fit_idx, "row"].to_numpy()))
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=ctx.seed).fit(X)
    del X
    Xs = background_subtract(read_rows(spectra, frames.loc[show_idx, "row"].to_numpy()))
    scores = pca.transform(Xs).astype(np.float32)
    del Xs
    meta = frames.loc[show_idx].reset_index(drop=True)
    evr = pca.explained_variance_ratio_

    corr_rows = []
    for mix in mixes:
        m = (meta["gas_mix"] == mix).to_numpy()
        for k in range(5):
            for s in SETTINGS:
                r = _rho(meta.loc[m, s], scores[m, k])
                if np.isfinite(r):
                    corr_rows.append({"scope": "global", "gas_mix": mix, "pc": k + 1, "setting": s,
                                      "spearman_rho": round(r, 3)})

    # ---- inside each mix: whole recipe steps, so step-level effects can be measured too
    within, diag = {}, []
    for mix in mixes:
        sm = steady[steady["gas_mix"] == mix]
        steps = rng.permutation(sm["step"].unique())[:STEPS_PER_MIX]
        mm = sm[sm["step"].isin(steps)].reset_index(drop=True)
        raw = read_rows(spectra, mm["row"].to_numpy())
        bg_level = np.percentile(raw, 10, axis=1)
        # naive version first: square-root spectra, no background removal
        naive_pca = PCA(n_components=3, svd_solver="randomized", random_state=ctx.seed)
        naive = naive_pca.fit_transform(preprocess(raw.copy()))
        naive_pc1_best = _best_setting(mm, naive[:, 0])
        Xm = background_subtract(raw)
        pm = PCA(n_components=5, svd_solver="randomized", random_state=ctx.seed).fit(Xm)
        sc = pm.transform(Xm).astype(np.float32)
        keep = rng.permutation(len(mm))[:SHOW_PER_MIX]
        within[mix] = {"evr": pm.explained_variance_ratio_, "scores": sc[keep], "index": mm["index"].to_numpy()[keep],
                       "components": pm.components_[:3], "mean": pm.mean_,
                       "naive_pc1": naive[keep, 0].astype(np.float32), "background": bg_level[keep].astype(np.float32)}
        for k in range(3):
            for s in SETTINGS:
                r = _rho(mm[s], sc[:, k])
                if np.isfinite(r):
                    corr_rows.append({"scope": "within", "gas_mix": mix, "pc": k + 1, "setting": s,
                                      "spearman_rho": round(r, 3)})
        best = [_best_setting(mm, sc[:, k]) for k in range(3)]
        diag.append({"gas_mix": mix, "frames": int(len(mm)),
                     "naive_pc1_variance": round(float(naive_pca.explained_variance_ratio_[0]), 3),
                     "naive_pc1_rho_with_background": round(_rho(bg_level, naive[:, 0]), 3),
                     "naive_pc1_best_setting": naive_pc1_best[0], "naive_pc1_best_rho": round(naive_pc1_best[1], 3),
                     **{f"pc{k + 1}_variance": round(float(pm.explained_variance_ratio_[k]), 3) for k in range(3)},
                     **{f"pc{k + 1}_tracks": best[k][0] for k in range(3)},
                     **{f"pc{k + 1}_rho": round(best[k][1], 3) for k in range(3)}})
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(ctx.results / "pca_setting_correlations.csv", index=False)
    within_tbl = pd.DataFrame(diag)
    within_tbl.to_csv(ctx.results / "pca_within_mix.csv", index=False)

    # ---- the background offset, on every frame (level computed in the lines stage)
    bg_tbl = pd.DataFrame()
    li_path = ctx.paths.processed / "line_intensities.npz"
    if li_path.exists():
        with np.load(li_path) as z:
            if "background" in z.files:
                bg_tbl = background_offset_table(frames, z["background"], mixes, ctx.seed)
                bg_tbl.to_csv(ctx.results / "background_offset.csv", index=False)

    save = {"global_scores": scores, "global_components": pca.components_.astype(np.float32),
            "global_mean": pca.mean_.astype(np.float32), "global_evr": evr,
            "show_index": meta["index"].to_numpy(), "mixes": np.array(mixes)}
    for i, mix in enumerate(mixes):
        save[f"within{i}_scores"] = within[mix]["scores"]
        save[f"within{i}_index"] = within[mix]["index"]
        save[f"within{i}_evr"] = within[mix]["evr"]
        save[f"within{i}_components"] = within[mix]["components"].astype(np.float32)
        save[f"within{i}_mean"] = within[mix]["mean"].astype(np.float32)
        save[f"within{i}_naive_pc1"] = within[mix]["naive_pc1"]
        save[f"within{i}_background"] = within[mix]["background"]
    np.savez(out, **save)

    cum = np.cumsum(evr)
    summary = {
        "preprocessing": "per-spectrum background level (10th percentile) subtracted, linear scale",
        "frames_fitted": int(len(fit_idx)), "per_mix": FIT_PER_MIX,
        "explained_variance_ratio": [round(float(v), 4) for v in evr],
        "cumulative": [round(float(v), 4) for v in cum],
        "components_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
        "components_for_99pct": int(np.searchsorted(cum, 0.99) + 1) if cum[-1] >= 0.99 else f">{N_COMPONENTS}",
        "within_mix": within_tbl.to_dict("records"),
        "background_offset": bg_tbl.to_dict("records"),
    }
    (ctx.results / "pca_summary.json").write_text(json.dumps(summary, indent=2))
    ctx.log(f"[pca] global PC1-3 explain {', '.join(f'{100 * v:.1f} %' for v in evr[:3])}; "
            f"{summary['components_for_95pct']} PCs reach 95 %")
    ctx.log("[pca] inside each mix:\n" + within_tbl.to_string(index=False))
    if len(bg_tbl):
        ctx.log("[pca] background offset:\n" + bg_tbl.to_string(index=False))
