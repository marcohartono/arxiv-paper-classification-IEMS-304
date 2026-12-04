"""
04b_tune_nn.py -- Problem 4(b): tune a one-hidden-layer neural network by 5-fold CV.

Inputs: the 5,000 TF-IDF columns are reduced to 100 LSA dimensions (truncated SVD) and then
standardized; both are learned inside each training fold only (model_utils.fold_lsa). This keeps
the network small (100 x h + h x 4 weights) so lbfgs fits in seconds.
Network: h logistic hidden units, softmax output over the four categories (MLPClassifier).
Parameters: h = hidden units (flexibility) and alpha = L2 weight decay (larger -> smaller weights,
smoother fit). Each fit uses random_state = 304 for its starting weights.

Output: output/tuning/nn_cv.csv, nn_selected.json, nn_summary.md, figures/cv_nn.pdf
Run   : python code/04b_tune_nn.py   (from the "final project" folder)
"""
import time
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from cleaning_utils import SEED, Report
from model_utils import (LSA_DIM, TUNE_DIR, Tuner, fold_lsa, plot_cv, save_selected, scores,
                         tune)

NAME = "nn"
MAX_ITER = 1000
GRID = {"hidden": [5, 10, 20, 40],
        "alpha": [0.01, 0.1, 1.0, 10.0]}
LIMITS = {"hidden": (1, None), "alpha": (None, None)}


def make_model(hidden, alpha):
    return MLPClassifier(hidden_layer_sizes=(int(hidden),), activation="logistic", alpha=alpha,
                         solver="lbfgs", max_iter=MAX_ITER, random_state=SEED)


L = fold_lsa()


def fit_eval(params, k):
    f = L[k]
    m = make_model(**params)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(f["X_fit"], f["y_fit"])
    fit_sec = time.perf_counter() - t0
    return [{**scores(f["y_held"], m.predict(f["X_held"])), "fit_sec": fit_sec,
             "converged": bool(m.n_iter_ < MAX_ITER)}]


if __name__ == "__main__":
    r = Report(TUNE_DIR / f"{NAME}_summary.md")
    r(f"=== Problem 4(b): neural network on LSA-{LSA_DIM} inputs, 5-fold CV ===\n")
    r("LSA share of TF-IDF variance kept, per fold: "
      + ", ".join(f"{f['explained']:.3f}" for f in L))
    r(f"Grid: {GRID}; logistic hidden units, lbfgs, max_iter = {MAX_ITER}")
    tuner = Tuner(NAME, fit_eval)
    summ, best, notes, grid = tune(tuner, GRID, LIMITS, report=r)
    conv = (pd.DataFrame(tuner.rows).groupby(["hidden", "alpha"])
            .agg(all_converged=("converged", "all")).reset_index())
    summ = summ.merge(conv, on=["hidden", "alpha"])
    r("\nMean CV results per setting (best first):")
    r(summ.drop(columns="n_folds").round(4).to_string(index=False))
    params = {"hidden": int(best["hidden"]), "alpha": float(best["alpha"])}
    r(f"\nSelected: {params['hidden']} hidden units, alpha = {params['alpha']} "
      f"(CV macro-F1 {best['cv_macro_f1']:.4f}, SD {best['cv_sd']:.4f})")
    r("Edge checks: " + ("; ".join(notes) if notes else "the best values are inside the grid"))
    r(f"Tuning time (all CV fits, excluding the LSA step): {tuner.total_seconds():.0f} s")
    save_selected(NAME, params, best, tuner.total_seconds(), grid, notes)
    plot_cv(summ, "alpha", "hidden", NAME, title=f"Neural network (LSA-{LSA_DIM} inputs)")
    r.save()
