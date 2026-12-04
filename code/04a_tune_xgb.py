"""
04a_tune_xgb.py -- Problem 4(a): tune boosted classification trees (XGBoost) by 5-fold CV.

Parameters: max_depth (how many terms one tree can combine), learning_rate (how much each
tree's contribution is shrunk) and the number of boosting rounds (each round adds one tree per
category, so 4 trees). One fit with MAX_ROUNDS rounds is scored at every ROUND_STEP rounds via
predict_proba(iteration_range=(0, m)), so the round count is tuned without refitting.
If the best round count is the largest one fitted, the best (depth, rate) is refit with more rounds.

Output: output/tuning/xgb_cv.csv, xgb_selected.json, xgb_summary.md, figures/cv_xgb.pdf
Run   : python code/04a_tune_xgb.py   (from the "final project" folder; needs libomp on macOS)
"""
import time

import numpy as np
from xgboost import XGBClassifier

from cleaning_utils import SEED, TARGET, Report
from model_utils import (LABEL_CODE, TUNE_DIR, Tuner, fold_features, plot_cv, save_selected,
                         scores, tune)

NAME = "xgb"
MAX_ROUNDS, ROUND_STEP, ROUND_EXTEND, MAX_ROUND_EXT = 600, 50, 300, 2
GRID = {"max_depth": [2, 4, 6],
        "learning_rate": [0.05, 0.1, 0.3],
        "max_rounds": [MAX_ROUNDS]}
LIMITS = {"max_depth": (1, None), "learning_rate": (None, 1.0)}
STEP = {"max_depth": lambda e, n: e + (e - n)}            # depth: arithmetic steps of 2


def make_model(max_depth, learning_rate, n_rounds):
    return XGBClassifier(objective="multi:softprob", n_estimators=int(n_rounds),
                         max_depth=int(max_depth), learning_rate=learning_rate,
                         tree_method="hist", n_jobs=-1, random_state=SEED, eval_metric="mlogloss")


F = fold_features()


def fit_eval(params, k):
    f = F[k]
    m = make_model(params["max_depth"], params["learning_rate"], params["max_rounds"])
    y_fit = np.array([LABEL_CODE[c] for c in f["y_fit"]])
    t0 = time.perf_counter()
    m.fit(f["X_fit"], y_fit)
    fit_sec = time.perf_counter() - t0
    out = []
    for n in range(ROUND_STEP, int(params["max_rounds"]) + 1, ROUND_STEP):
        pred = np.array(TARGET)[m.predict_proba(f["X_held"], iteration_range=(0, n)).argmax(axis=1)]
        out.append({**scores(f["y_held"], pred), "fit_sec": fit_sec, "n_rounds": n})
    return out


if __name__ == "__main__":
    r = Report(TUNE_DIR / f"{NAME}_summary.md")
    r("=== Problem 4(a): boosted trees (XGBoost, multi:softprob), 5-fold CV ===\n")
    r(f"Grid: {GRID}; rounds scored every {ROUND_STEP} up to max_rounds")
    tuner = Tuner(NAME, fit_eval, extra_params=["n_rounds"])
    summ, best, notes, grid = tune(tuner, GRID, LIMITS, step=STEP, report=r)
    # Round-count edge: refit the best (depth, rate) with more rounds if the best is the maximum
    for _ in range(MAX_ROUND_EXT):
        if best["n_rounds"] < best["max_rounds"]:
            break
        new_max = int(best["max_rounds"]) + ROUND_EXTEND
        n = (f"n_rounds = {int(best['n_rounds'])} was best at the edge: refit depth "
             f"{int(best['max_depth'])}, rate {best['learning_rate']} with {new_max} rounds")
        r("  " + n)
        notes.append(n)
        grid["max_rounds"].append(new_max)
        tuner.run([{"max_depth": int(best["max_depth"]), "learning_rate": float(best["learning_rate"]),
                    "max_rounds": new_max}])
        summ = tuner.summary(grid)
        best = summ.iloc[0]
    if best["n_rounds"] >= best["max_rounds"]:
        notes.append("the round count is still at the largest value tried (computing limit)")
    # The same (depth, rate, n_rounds) can appear under several max_rounds: keep one row each
    summ = summ.drop_duplicates(["max_depth", "learning_rate", "n_rounds"]).reset_index(drop=True)
    best = summ.iloc[0]
    r("\nBest round count for each (depth, rate):")
    per = summ.drop_duplicates(["max_depth", "learning_rate"])
    r(per.drop(columns=["n_folds", "max_rounds"]).round(4).to_string(index=False))
    params = {"max_depth": int(best["max_depth"]), "learning_rate": float(best["learning_rate"]),
              "n_rounds": int(best["n_rounds"])}
    r(f"\nSelected: depth {params['max_depth']}, learning rate {params['learning_rate']}, "
      f"{params['n_rounds']} rounds (CV macro-F1 {best['cv_macro_f1']:.4f}, SD {best['cv_sd']:.4f})")
    r("Edge checks: " + ("; ".join(notes) if notes else "the best values are inside the grid"))
    r(f"Tuning time (all CV fits): {tuner.total_seconds():.0f} s")
    save_selected(NAME, params, best, tuner.total_seconds(), grid, notes)
    d = summ[(summ["max_depth"] == best["max_depth"])]
    plot_cv(d, "n_rounds", "learning_rate", NAME, xlog=False,
            title=f"XGBoost, depth {params['max_depth']}: CV macro-F1 by rounds")
    r.save()
