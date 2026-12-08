"""Predict gas mix and logged settings from spectra, keeping every run on one side of the split.

Two parts.

1. Cross-validated survey (a random subset of recipe steps, all targets).
   Split schemes, each keeping every 5-frame recipe step whole:
       authors  the train / test labels shipped in the archive (random over recipe steps)
       step     5-fold GroupKFold on recipe steps
       block    5-fold GroupKFold on contiguous 5,000-frame blocks: whole stretches of
                time are held out, so the model cannot lean on neighbouring runs
   Features: square-root spectra -> PCA (fitted on the training fold only).
   Models: ridge (linear), hgb (histogram gradient boosting), logistic regression
   for the gas-mix class, and for DC bias also a small MLP, a settings-only model
   and a spectra + settings model (the inputs of the authors' hybrid model).

2. Full-scale DC-bias comparison with the authors: every frame with DC_BIAS < 1.0
   (their filter), their exact train / test split, plus a time-blocked hold-out of
   the same size, so the two can be compared directly.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .dataset import load_frames, open_spectra, ordered_mixes, preprocess, read_rows, sample_steps

N_PC = 50
N_FOLDS = 5
PCA_FIT_ROWS = 15000
SCHEMES = ("authors", "step", "block")

# target -> (which frames, unit, full scale used for "% of range")
TARGETS = {
    "icp_power": ("all", "W", 3000.0),
    "table_power": ("all", "W", 600.0),
    "pressure": ("all", "mTorr", 100.0),
    "dc_bias": ("dc_ok", "norm.", 1.0),
    "ar_flow": ("Ar", "sccm", 70.0),
    "o2_flow": ("O2", "sccm", 50.0),
    "cf4_flow": ("CF4", "sccm", 84.0),
    "sf6_flow": ("SF6", "sccm", 52.0),
    "o2_fraction": ("O2+", "", 1.0),
}
AUTHORS_TOOL = ["RF1_NET", "RF2_NET", "APC_PRESSURE"]           # the inputs of their hybrid model
ALL_SETTINGS = ["RF1_NET", "RF2_NET", "APC_PRESSURE", "Ar_FLOW", "O2_FLOW", "CF4_FLOW", "SF6_FLOW"]

# Published comparison points (normalised DC bias, the authors' test split), read from the
# outputs saved in the authors' notebook Flourocarbon_latent_dc_bias_prediction.ipynb.
AUTHORS_REPORTED = [
    {"inputs": "settings only (RF1, RF2, pressure)", "model": "dense NN", "dc_bias_mae": 0.0825,
     "note": "validation MAE at the end of training (cells 30 and 49); no test score saved"},
    {"inputs": "spectrum + camera image (64-d autoencoder latent)", "model": "dense NN", "dc_bias_mae": 0.0340,
     "note": "test MAE (cell 18)"},
    {"inputs": "spectrum + camera image latent + settings", "model": "dense NN", "dc_bias_mae": 0.0107,
     "note": "test MAE (cell 27)"},
]


# ------------------------------------------------------------------ splits --
def target_mask(df: pd.DataFrame, rule: str) -> np.ndarray:
    gases = df["gas_mix"].str.split("/")
    if rule == "all":
        return np.ones(len(df), bool)
    if rule == "dc_ok":
        return df["dc_ok"].to_numpy(bool)
    if rule == "O2+":
        return gases.map(lambda g: "O2" in g and len(g) > 1).to_numpy(bool)
    return gases.map(lambda g: rule in g).to_numpy(bool)


def group_folds(groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds over whole groups, groups assigned to folds at random (balanced in count)."""
    uniq = np.unique(groups)
    n_splits = min(n_splits, len(uniq))
    if n_splits < 2:
        return []
    rng = np.random.default_rng(seed)
    fold_of_group = pd.Series(np.arange(len(uniq)) % n_splits, index=rng.permutation(uniq))
    f = fold_of_group.reindex(groups).to_numpy()
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n_splits)]


def make_folds(df: pd.DataFrame, scheme: str, seed: int, n_splits: int = N_FOLDS):
    if scheme == "step":
        return group_folds(df["step"].to_numpy(), n_splits, seed)
    if scheme == "block":
        return group_folds(df["block"].to_numpy(), n_splits, seed)
    if scheme == "authors":
        split = df["split"].to_numpy()
        return [(np.flatnonzero(split == "train"), np.flatnonzero(split == "test"))]
    raise ValueError(f"unknown split scheme {scheme!r}")


def steps_shared(df: pd.DataFrame, folds) -> int:
    """Number of recipe steps that appear on both sides of any fold (must be 0)."""
    steps = df["step"].to_numpy()
    return int(sum(len(set(steps[tr]) & set(steps[te])) for tr, te in folds))


def nearest_train_gap(train_index: np.ndarray, test_index: np.ndarray) -> np.ndarray:
    """For each test frame, how many frames away (in time) the nearest training frame is."""
    t = np.sort(train_index)
    pos = np.searchsorted(t, test_index)
    left = t[np.clip(pos - 1, 0, len(t) - 1)]
    right = t[np.clip(pos, 0, len(t) - 1)]
    return np.minimum(np.abs(test_index - left), np.abs(right - test_index))


# ------------------------------------------------------------------ models --
def _hgb(seed: int, big: bool = False) -> HistGradientBoostingRegressor:
    if big:
        return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, max_leaf_nodes=63,
                                             min_samples_leaf=100, l2_regularization=1.0, random_state=seed)
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


def fit_pca(X: np.ndarray, rows: np.ndarray, seed: int, n_fit: int = PCA_FIT_ROWS) -> PCA:
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(rows, min(n_fit, len(rows)), replace=False))
    return PCA(n_components=N_PC, svd_solver="randomized", random_state=seed).fit(
        np.asarray(X[sub], dtype=np.float32))


def project(pca: PCA, X: np.ndarray, chunk: int = 20000) -> np.ndarray:
    out = np.empty((len(X), pca.n_components_), np.float32)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = pca.transform(np.asarray(X[i:i + chunk], dtype=np.float32))
    return out


def regression_metrics(y: np.ndarray, p: np.ndarray, full_scale: float, fold: np.ndarray | None = None) -> dict:
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    mae = mean_absolute_error(y, p)
    out = {"n": int(len(y)), "mae": float(mae), "rmse": float(np.sqrt(mean_squared_error(y, p))),
           "r2": float(r2_score(y, p)), "mae_pct_full_scale": float(100 * mae / full_scale)}
    if fold is not None:
        per_fold = pd.Series(np.abs(y - p)).groupby(fold[ok]).mean()
        out["mae_fold_std"] = float(per_fold.std()) if len(per_fold) > 1 else np.nan
    return out


# ------------------------------------------------- part 1: CV on a subset --
def run_scheme(X: np.ndarray, df: pd.DataFrame, scheme: str, seed: int, log) -> tuple[dict, dict] | None:
    folds = make_folds(df, scheme, seed)
    if not folds or any(len(te) == 0 or len(tr) == 0 for tr, te in folds):
        log(f"[predict] {scheme}: not enough groups for this split, skipped")
        return None
    assert steps_shared(df, folds) == 0, "a recipe step landed on both sides of a split"
    n = len(df)
    preds: dict[tuple[str, str], np.ndarray] = {}
    fold_id = np.full(n, -1)

    def slot(model, target):
        return preds.setdefault((model, target), np.full(n, np.nan))

    mixes = ordered_mixes(df["gas_mix"])
    y_cls = df["gas_mix"].to_numpy()
    cls_pred = np.full(n, "", dtype=object)
    tool_auth = df[AUTHORS_TOOL].to_numpy(float)
    tool_all = df[ALL_SETTINGS].to_numpy(float)
    t0 = time.time()
    for k, (tr, te) in enumerate(folds):
        fold_id[te] = k
        pca = fit_pca(X, tr, seed + k)
        Z = project(pca, X)
        Ztr, Zte = Z[tr], Z[te]
        sc = StandardScaler().fit(Ztr)
        Str, Ste = sc.transform(Ztr), sc.transform(Zte)

        if len(np.unique(y_cls[tr])) >= 2:
            clf = LogisticRegression(max_iter=3000, C=1.0).fit(Str, y_cls[tr])
            cls_pred[te] = clf.predict(Ste)
        else:
            log(f"[predict] {scheme}: fold {k + 1} trains on a single gas mix; gas-mix classifier skipped")

        for target, (rule, _, _) in TARGETS.items():
            m = target_mask(df, rule)
            mtr, mte = m[tr], m[te]
            if mtr.sum() < 50 or mte.sum() == 0:
                continue
            y = df[target].to_numpy(float)
            ytr = y[tr][mtr]
            idx_te = te[mte]
            ridge = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Str[mtr], ytr)
            slot("ridge", target)[idx_te] = ridge.predict(Ste[mte])
            slot("hgb", target)[idx_te] = _hgb(seed).fit(Ztr[mtr], ytr).predict(Zte[mte])
            if target == "dc_bias":
                ys = StandardScaler().fit(ytr.reshape(-1, 1))
                mlp = MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-4, learning_rate_init=1e-3,
                                   early_stopping=True, n_iter_no_change=15, max_iter=300, random_state=seed)
                mlp.fit(Str[mtr], ys.transform(ytr.reshape(-1, 1)).ravel())
                slot("mlp", target)[idx_te] = ys.inverse_transform(mlp.predict(Ste[mte]).reshape(-1, 1)).ravel()
                slot("hgb_settings3", target)[idx_te] = (
                    _hgb(seed).fit(tool_auth[tr][mtr], ytr).predict(tool_auth[te][mte]))
                slot("hgb_settings7", target)[idx_te] = (
                    _hgb(seed).fit(tool_all[tr][mtr], ytr).predict(tool_all[te][mte]))
                hy_tr = np.hstack([Ztr[mtr], tool_auth[tr][mtr]])
                hy_te = np.hstack([Zte[mte], tool_auth[te][mte]])
                slot("hgb_spectra+settings3", target)[idx_te] = _hgb(seed).fit(hy_tr, ytr).predict(hy_te)
        log(f"[predict] {scheme}: fold {k + 1}/{len(folds)} done ({time.time() - t0:,.0f} s)")

    rows = []
    for (model, target), p in preds.items():
        _, unit, fs = TARGETS[target]
        m = np.isfinite(p)
        rows.append({"scheme": scheme, "model": model, "target": target, "unit": unit,
                     **regression_metrics(df[target].to_numpy(float)[m], p[m], fs, fold_id[m])})
    tested = cls_pred != ""
    yt, pt = y_cls[tested], cls_pred[tested].astype(str)
    ok = bool(tested.any())
    cls = {"scheme": scheme, "model": "logistic", "n": int(tested.sum()), "folds": len(folds),
           "accuracy": float(accuracy_score(yt, pt)) if ok else np.nan,
           "balanced_accuracy": float(balanced_accuracy_score(yt, pt)) if ok else np.nan,
           "macro_f1": float(f1_score(yt, pt, average="macro")) if ok else np.nan,
           "steps_on_both_sides": steps_shared(df, folds)}
    cm = confusion_matrix(yt, pt, labels=mixes) if ok else np.zeros((len(mixes), len(mixes)), int)
    return {"regression": rows, "classification": cls, "confusion": (mixes, cm)}, preds


def cross_validated_survey(ctx, frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = sample_steps(frames, ctx.max_steps, ctx.seed)
    ctx.log(f"[predict] survey: {len(df):,} frames from {df['step'].nunique():,} recipe steps "
            f"({df['block'].nunique()} blocks); reading spectra")
    X = preprocess(read_rows(open_spectra(ctx.paths), df["row"].to_numpy())).astype(np.float16)

    reg_rows, cls_rows, saved = [], [], {}
    for scheme in SCHEMES:
        if scheme == "authors" and not {"train", "test"} <= set(df["split"]):
            continue
        res = run_scheme(X, df, scheme, ctx.seed, ctx.log)
        if res is None:
            continue
        res, preds = res
        reg_rows += res["regression"]
        cls_rows.append(res["classification"])
        mixes, cm = res["confusion"]
        pd.DataFrame(cm, index=mixes, columns=mixes).to_csv(ctx.results / f"confusion_{scheme}.csv")
        for (model, target), p in preds.items():
            if model in ("hgb", "hgb_spectra+settings3", "hgb_settings3"):
                saved[f"{scheme}|{model}|{target}"] = p.astype(np.float32)

    reg = pd.DataFrame(reg_rows)
    cls = pd.DataFrame(cls_rows)
    reg.to_csv(ctx.results / "metrics_regression.csv", index=False, float_format="%.5g")
    cls.to_csv(ctx.results / "metrics_classification.csv", index=False, float_format="%.5g")
    np.savez(ctx.paths.processed / "predictions.npz", index=df["index"].to_numpy(), step=df["step"].to_numpy(),
             pos=df["pos"].to_numpy(), gas_mix=df["gas_mix"].to_numpy().astype(str),
             split=df["split"].to_numpy().astype(str), keys=np.array(list(saved)),
             **{f"p{i}": v for i, v in enumerate(saved.values())},
             **{f"y_{t}": df[t].to_numpy(np.float32) for t in TARGETS})

    # where does the error come from? transition frame vs steady frames, and per gas mix
    rows = []
    for scheme in ("step", "block"):
        for target in TARGETS:
            key = f"{scheme}|hgb|{target}"
            if key not in saved:
                continue
            p = saved[key].astype(float)
            y = df[target].to_numpy(float)
            ok = np.isfinite(p)
            subsets = [("transition frame (pos 0)", df["pos"].to_numpy() == 0),
                       ("steady frames (pos 1-4)", df["pos"].to_numpy() > 0)]
            subsets += [(mix, df["gas_mix"].to_numpy() == mix) for mix in ordered_mixes(df["gas_mix"])]
            for name, sel in subsets:
                m = ok & sel
                if m.sum():
                    rows.append({"scheme": scheme, "target": target, "subset": name, "n": int(m.sum()),
                                 "mae": float(np.mean(np.abs(p[m] - y[m])))})
    pd.DataFrame(rows).to_csv(ctx.results / "error_breakdown.csv", index=False, float_format="%.5g")
    return reg, cls


# ------------------------------------------ part 2: full-scale DC bias ----
def full_scale_dc_bias(ctx, frames: pd.DataFrame) -> pd.DataFrame:
    """Every frame with DC_BIAS < 1.0; authors' split and a time-blocked hold-out."""
    seed = ctx.seed
    df = frames[frames["DC_BIAS"].to_numpy() < 1.0].reset_index(drop=True)
    split = df["split"].to_numpy()
    blocks_test = group_folds(df["block"].to_numpy(), N_FOLDS, seed)
    splits = {}
    if {"train", "test"} <= set(split):
        splits["authors"] = (np.flatnonzero(split == "train"), np.flatnonzero(split == "test"))
    if blocks_test:
        splits["block"] = blocks_test[0]
    if not splits:
        return pd.DataFrame()

    spectra = open_spectra(ctx.paths)
    rows_all = df["row"].to_numpy()
    pcas = {}
    for name, (tr, _) in splits.items():
        rng = np.random.default_rng(seed)
        sub = rng.choice(tr, min(20000, len(tr)), replace=False)
        Xfit = preprocess(read_rows(spectra, rows_all[sub]))
        pcas[name] = PCA(n_components=N_PC, svd_solver="randomized", random_state=seed).fit(Xfit)
        del Xfit
    # one pass over the spectra file in row order, projecting onto every fitted PCA
    ctx.log(f"[predict] full scale: projecting {len(df):,} spectra onto {len(pcas)} PCA bases")
    Z_all = {name: np.empty((len(df), N_PC), np.float32) for name in pcas}
    order = np.argsort(rows_all)
    chunk = 25000
    for i in range(0, len(order), chunk):
        sel = order[i:i + chunk]
        block = preprocess(np.asarray(spectra[rows_all[sel]], dtype=np.float32))
        for name, pca in pcas.items():
            Z_all[name][sel] = pca.transform(block)
    y = df["DC_BIAS"].to_numpy(float)
    tool = df[AUTHORS_TOOL].to_numpy(float)
    out_rows, saved = [], {}
    for name, (tr, te) in splits.items():
        Z = Z_all[name]
        gap = nearest_train_gap(df["index"].to_numpy()[tr], df["index"].to_numpy()[te])
        feats = {"settings only (RF1, RF2, pressure)": tool,
                 "spectrum (50 PCs)": Z,
                 "spectrum + settings": np.hstack([Z, tool])}
        for label, F in feats.items():
            t0 = time.time()
            model = _hgb(seed, big=True).fit(F[tr], y[tr])
            p = model.predict(F[te])
            out_rows.append({"split": name, "inputs": label, "model": "gradient boosting",
                             "n_train": int(len(tr)), "n_test": int(len(te)),
                             **regression_metrics(y[te], p, 1.0),
                             "median_gap_to_train_frames": float(np.median(gap)),
                             "fit_seconds": round(time.time() - t0, 1)})
            saved[f"{name}|{label}"] = p.astype(np.float32)
            ctx.log(f"[predict] full scale {name:>7} | {label:<36} MAE {out_rows[-1]['mae']:.4f} "
                    f"(n_train {len(tr):,}, {time.time() - t0:,.0f} s)")
        # a linear model on the spectrum alone, for reference
        sc = StandardScaler().fit(Z[tr])
        p = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(sc.transform(Z[tr]), y[tr]).predict(sc.transform(Z[te]))
        out_rows.append({"split": name, "inputs": "spectrum (50 PCs)", "model": "ridge (linear)",
                         "n_train": int(len(tr)), "n_test": int(len(te)), **regression_metrics(y[te], p, 1.0),
                         "median_gap_to_train_frames": float(np.median(gap)), "fit_seconds": np.nan})
        saved[f"{name}|test_index"] = df["index"].to_numpy()[te]
        saved[f"{name}|y"] = y[te].astype(np.float32)
        saved[f"{name}|gas_mix"] = df["gas_mix"].to_numpy()[te].astype(str)
    res = pd.DataFrame(out_rows)
    res.to_csv(ctx.results / "dc_bias_full_scale.csv", index=False, float_format="%.5g")
    np.savez(ctx.paths.processed / "dc_full_predictions.npz", keys=np.array(list(saved)),
             **{f"a{i}": v for i, v in enumerate(saved.values())})
    return res


# -------------------------------------------------------------------- stage --
def run_prediction(ctx, force: bool = False) -> None:
    out = ctx.results / "metrics_regression.csv"
    if not force and out.exists() and (ctx.results / "dc_bias_full_scale.csv").exists() \
            and (ctx.paths.processed / "predictions.npz").exists():
        ctx.log("[predict] outputs exist, skipping")
        return
    frames = load_frames(ctx.paths)
    reg, cls = cross_validated_survey(ctx, frames)
    full = full_scale_dc_bias(ctx, frames)

    dc = reg[reg["target"] == "dc_bias"].pivot_table(index="model", columns="scheme", values="mae")
    comp = {
        "authors_reported": AUTHORS_REPORTED,
        "full_scale": json.loads(full.to_json(orient="records")),          # NaN -> null (valid JSON)
        "survey_dc_bias_mae": {m: {s: round(float(v), 4) for s, v in r.items() if np.isfinite(v)}
                               for m, r in dc.iterrows()},
        "survey_frames": int(reg["n"].max()) if len(reg) else 0,
        "authors_filter_training_frames": int(full.loc[full["split"] == "authors", "n_train"].iloc[0])
        if len(full) and (full["split"] == "authors").any() else None,
    }
    (ctx.results / "comparison_with_authors.json").write_text(json.dumps(comp, indent=2))
    ctx.log("[predict] survey DC-bias MAE by model and split:\n" + dc.round(4).to_string())
    ctx.log("[predict] gas-mix classification:\n" + cls.round(4).to_string(index=False))
