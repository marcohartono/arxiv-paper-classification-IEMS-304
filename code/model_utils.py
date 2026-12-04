"""
model_utils.py -- shared CV tools for Problems 3-4 (IEMS 304 Final Project).

  fold_features()         the five fold-specific TF-IDF matrices (vocabulary + IDF refit on each
                          fold's training part), built once and cached in data/features/
  fold_lsa(k)             LSA (TruncatedSVD, 100 dims) + standardization, learned inside fold k
  scores(y, pred)         accuracy, macro-F1 (zero denominators -> 0), per-category P/R/F1
  tune(...)               resumable CV loop over a grid, with automatic grid-edge extension
  selected / save_selected  the chosen settings, written BEFORE any test result is computed
"""
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from cleaning_utils import ROOT, TARGET, SEED, Report
from tfidf_utils import load_split, fit_tfidf, apply_tfidf

FEAT_DIR = ROOT / "data" / "features"
TUNE_DIR = ROOT / "output" / "tuning"
FIG_DIR = ROOT / "output" / "figures"
LSA_DIM = 100
LABEL_CODE = {c: i for i, c in enumerate(TARGET)}      # cs.CL=0, cs.CV=1, cs.RO=2, cs.CR=3


# ---------------------------------------------------------------- metrics
def scores(y_true, y_pred):
    """Accuracy and macro-F1 over the four categories; a measure with a zero denominator is 0."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=TARGET, average="macro", zero_division=0)}


def per_category(y_true, y_pred):
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=TARGET, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "n_true": n}, index=TARGET)


def confusion(y_true, y_pred):
    """Rows: true category; columns: predicted category."""
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=TARGET),
                        index=pd.Index(TARGET, name="true"), columns=pd.Index(TARGET, name="predicted"))


# ---------------------------------------------------------------- fold features
def fold_features():
    """List of 5 dicts: X_fit, X_held (TF-IDF learned on the fold's fit part only), y_fit,
    y_held, terms. Cached, and rebuilt if split.csv is newer than the cache."""
    cache = FEAT_DIR / "cv_tfidf.joblib"
    split_file = ROOT / "data" / "split" / "split.csv"
    if cache.exists() and cache.stat().st_mtime > split_file.stat().st_mtime:
        return joblib.load(cache)
    train, _, folds = load_split()
    y = train["label"].to_numpy()
    out = []
    for fit, held in folds:
        X_fit, vec = fit_tfidf(train["doc"].iloc[fit])
        out.append({"X_fit": X_fit, "X_held": apply_tfidf(vec, train["doc"].iloc[held]),
                    "y_fit": y[fit], "y_held": y[held], "terms": vec.get_feature_names_out()})
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, cache)
    return out


def lsa_fit(X_fit, dim=LSA_DIM):
    """Learn LSA (truncated SVD of the TF-IDF matrix) and standardization on training rows only."""
    svd = TruncatedSVD(n_components=dim, algorithm="randomized", n_iter=7, random_state=SEED)
    Z = svd.fit_transform(X_fit)
    sc = StandardScaler().fit(Z)
    return svd, sc, sc.transform(Z)


def fold_lsa():
    """For each fold: LSA + scaler learned on the fold's fit part, applied to its held-out part."""
    cache = FEAT_DIR / f"cv_lsa{LSA_DIM}.joblib"
    tf_cache = FEAT_DIR / "cv_tfidf.joblib"
    if cache.exists() and tf_cache.exists() and cache.stat().st_mtime > tf_cache.stat().st_mtime:
        return joblib.load(cache)
    out = []
    for f in fold_features():
        svd, sc, Z_fit = lsa_fit(f["X_fit"])
        out.append({"X_fit": Z_fit, "X_held": sc.transform(svd.transform(f["X_held"])),
                    "y_fit": f["y_fit"], "y_held": f["y_held"],
                    "explained": svd.explained_variance_ratio_.sum()})
    joblib.dump(out, cache)
    return out


# ---------------------------------------------------------------- tuning loop
def _key(params):
    return json.dumps(params, sort_keys=True)


class Tuner:
    """Runs fit_eval(params, fold_index) for every (setting, fold), appending one row per result
    to output/tuning/<name>_cv.csv as it goes, so an interrupted run resumes where it stopped.

    fit_eval returns a list of dicts. Each dict has 'macro_f1', 'accuracy', 'fit_sec' and may add
    extra parameter columns (e.g. boosting rounds scored from one fit)."""

    def __init__(self, name, fit_eval, extra_params=()):
        self.name, self.fit_eval, self.extra = name, fit_eval, list(extra_params)
        TUNE_DIR.mkdir(parents=True, exist_ok=True)
        self.file = TUNE_DIR / f"{name}_cv.csv"
        self.rows = pd.read_csv(self.file).to_dict("records") if self.file.exists() else []
        self.done = {(r["setting"], int(r["fold"])) for r in self.rows}

    def run(self, settings, n_folds=5):
        for params in settings:
            key = _key(params)
            for k in range(n_folds):
                if (key, k + 1) in self.done:
                    continue
                t0 = time.perf_counter()
                res = self.fit_eval(params, k)
                wall = time.perf_counter() - t0
                new = [{"setting": key, "fold": k + 1, **params, **row, "wall_sec": wall / len(res)}
                       for row in res]
                pd.DataFrame(new).to_csv(self.file, mode="a", index=False,
                                         header=not self.file.exists())
                self.rows += new
                self.done.add((key, k + 1))
                best = max(row["macro_f1"] for row in res)
                print(f"  {self.name} {params} fold {k + 1}: macro-F1 {best:.4f} ({wall:.1f}s)",
                      flush=True)

    def summary(self, params):
        """Mean and SD across folds of each setting (only complete settings: all 5 folds)."""
        df = pd.DataFrame(self.rows)
        cols = list(params) + self.extra
        g = df.groupby(cols, dropna=False)
        s = g.agg(cv_macro_f1=("macro_f1", "mean"), cv_sd=("macro_f1", "std"),
                  cv_accuracy=("accuracy", "mean"), n_folds=("fold", "nunique"),
                  fit_sec=("fit_sec", "mean")).reset_index()
        s = s[s["n_folds"] == 5]
        return s.sort_values("cv_macro_f1", ascending=False, kind="stable").reset_index(drop=True)

    def total_seconds(self):
        return float(pd.DataFrame(self.rows)["wall_sec"].sum())


def tune(tuner, grid, limits, step=None, max_ext=3, report=print):
    """CV over the full grid, then extend any parameter whose best value is at a grid edge.

    grid  : {param: ordered list of values}
    limits: {param: (low, high)} natural limits; an edge equal to its limit is not extended.
            A param absent from limits is never extended (e.g. a categorical choice).
    step  : {param: function(edge_value, neighbor_value) -> new value}; default is a geometric
            step (edge^2 / neighbor), suited to log-spaced grids.
    Extensions vary one parameter at a time, with the others fixed at their best values.
    Returns (summary table, best row, notes about edges)."""
    grid = {p: list(v) for p, v in grid.items()}
    tuner.run([dict(zip(grid, combo)) for combo in itertools.product(*grid.values())])
    notes = []
    for _ in range(max_ext):
        summ = tuner.summary(grid)
        best = summ.iloc[0]
        new_settings, round_notes = [], []
        for p, vals in grid.items():
            if p not in limits or len(vals) < 2:
                continue
            v = best[p]
            lo, hi = limits[p]
            for edge, nb, bound, side in [(vals[0], vals[1], lo, "low"), (vals[-1], vals[-2], hi, "high")]:
                if not np.isclose(v, edge):
                    continue
                if bound is not None and np.isclose(edge, bound):
                    round_notes.append(f"{p} = {edge} is at the {side} edge, which is a natural limit")
                    continue
                nv = (step or {}).get(p, lambda e, n: e * e / n)(edge, nb)
                if bound is not None:
                    nv = max(nv, bound) if side == "low" else min(nv, bound)
                nv = type(edge)(nv) if isinstance(edge, (int, np.integer)) else float(nv)
                if any(np.isclose(nv, x) for x in vals):
                    continue
                round_notes.append(f"{p} = {edge} was best at the {side} edge: extended to {nv}")
                vals.insert(0, nv) if side == "low" else vals.append(nv)
                base = {q: (best[q].item() if hasattr(best[q], "item") else best[q]) for q in grid}
                new_settings.append({**base, p: nv})
        for n in round_notes:
            if n not in notes:
                notes.append(n)
                report("  " + n)
        if not new_settings:
            break
        tuner.run(new_settings)
    summ = tuner.summary(grid)
    return summ, summ.iloc[0], notes, grid


# ---------------------------------------------------------------- selected settings
def save_selected(name, params, cv_row, tuning_sec, grid, notes):
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    out = {"model": name, "params": clean, "cv_macro_f1": float(cv_row["cv_macro_f1"]),
           "cv_sd": float(cv_row["cv_sd"]), "cv_accuracy": float(cv_row["cv_accuracy"]),
           "tuning_sec": tuning_sec, "grid": {k: list(map(float, v)) for k, v in grid.items()},
           "edge_notes": notes}
    (TUNE_DIR / f"{name}_selected.json").write_text(json.dumps(out, indent=2))


def selected(name):
    f = TUNE_DIR / f"{name}_selected.json"
    if not f.exists():
        raise SystemExit(f"{f.relative_to(ROOT)} not found: run the tuning script for {name}.")
    return json.loads(f.read_text())


def plot_cv(summ, x, by, name, xlog=True, title=None):
    """Mean CV macro-F1 (+/- 1 SD across folds) against one parameter, one line per `by` value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    groups = [(None, summ)] if by is None else summ.groupby(by)
    for g, d in groups:
        d = d.sort_values(x)
        ax.errorbar(d[x], d["cv_macro_f1"], yerr=d["cv_sd"], marker="o", ms=3, capsize=2,
                    label=None if by is None else f"{by} = {g}")
    if xlog:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel("mean CV macro-F1")
    if title:
        ax.set_title(title, fontsize=10)
    if by is not None:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"cv_{name}.pdf")
    fig.savefig(FIG_DIR / f"cv_{name}.png", dpi=150)
    plt.close(fig)
