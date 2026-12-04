"""
03a_tune_tree.py -- Problem 3(a): tune a classification tree by 5-fold CV.

Parameter: ccp_alpha, the cost-complexity pruning penalty. A split survives pruning only if it
lowers the tree's weighted impurity by more than ccp_alpha per extra leaf, so larger values
give smaller trees; ccp_alpha = 0 is the fully grown tree (a natural limit).

Output: output/tuning/tree_cv.csv, tree_selected.json, tree_summary.md, figures/cv_tree.pdf
Run   : python code/03a_tune_tree.py   (from the "final project" folder)
"""
import time

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from cleaning_utils import SEED, Report
from model_utils import TUNE_DIR, Tuner, fold_features, plot_cv, save_selected, scores, tune

NAME = "tree"
GRID = {"ccp_alpha": [0.0, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]}
LIMITS = {"ccp_alpha": (0.0, None)}


def make_model(ccp_alpha):
    return DecisionTreeClassifier(ccp_alpha=ccp_alpha, random_state=SEED)


F = fold_features()


def fit_eval(params, k):
    f = F[k]
    m = make_model(**params)
    t0 = time.perf_counter()
    m.fit(f["X_fit"], f["y_fit"])
    fit_sec = time.perf_counter() - t0
    return [{**scores(f["y_held"], m.predict(f["X_held"])), "fit_sec": fit_sec,
             "leaves": m.get_n_leaves(), "depth": m.get_depth()}]


if __name__ == "__main__":
    r = Report(TUNE_DIR / f"{NAME}_summary.md")
    r("=== Problem 3(a): classification tree (Gini), 5-fold CV ===\n")
    r(f"Grid: {GRID}")
    tuner = Tuner(NAME, fit_eval)
    summ, best, notes, grid = tune(tuner, GRID, LIMITS, report=r)
    extra = (pd.DataFrame(tuner.rows).groupby("ccp_alpha")
             .agg(leaves=("leaves", "mean"), depth=("depth", "mean")).reset_index())
    summ = summ.merge(extra, on="ccp_alpha")
    r("\nMean CV results per setting (best first):")
    r(summ.drop(columns="n_folds").round(5).to_string(index=False))
    params = {"ccp_alpha": float(best["ccp_alpha"])}
    r(f"\nSelected: ccp_alpha = {params['ccp_alpha']} (CV macro-F1 {best['cv_macro_f1']:.4f}, "
      f"SD {best['cv_sd']:.4f}; about {summ.iloc[0]['leaves']:.0f} leaves)")
    r("Edge checks: " + ("; ".join(notes) if notes else "the best ccp_alpha is inside the grid"))
    r(f"Tuning time (all CV fits): {tuner.total_seconds():.0f} s")
    save_selected(NAME, params, best, tuner.total_seconds(), grid, notes)
    plot_cv(summ[summ["ccp_alpha"] > 0], "ccp_alpha", None, NAME,
            title="Classification tree (ccp_alpha = 0 not shown on log scale)")
    r.save()
