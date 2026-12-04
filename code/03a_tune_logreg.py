"""
03a_tune_logreg.py -- Problem 3(a): tune multinomial logistic regression by 5-fold CV.

Parameters: penalty type (l1_ratio = 0 ridge, 1 lasso) and C = 1 / penalty strength
(larger C = weaker penalty = larger coefficients). Selected by mean CV macro-F1.

Input : data/split/split.csv (+ data/clean/api_clean.csv); fold TF-IDF built by model_utils
Output: output/tuning/logreg_cv.csv (one row per setting x fold; rerun resumes),
        output/tuning/logreg_selected.json, output/tuning/logreg_summary.md,
        output/figures/cv_logreg.pdf
Run   : python code/03a_tune_logreg.py   (from the "final project" folder)
"""
import time
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from cleaning_utils import SEED, Report
from model_utils import TUNE_DIR, Tuner, fold_features, plot_cv, save_selected, scores, tune

NAME = "logreg"
MAX_ITER = 5000
GRID = {"l1_ratio": [0, 1],                                   # ridge, lasso
        "C": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]}         # log-spaced, factor ~3
LIMITS = {"C": (None, None)}                                  # C can be extended both ways


def make_model(l1_ratio, C):
    return LogisticRegression(C=C, l1_ratio=l1_ratio, max_iter=MAX_ITER, random_state=SEED,
                              solver="lbfgs" if l1_ratio == 0 else "saga")


F = fold_features()


def fit_eval(params, k):
    f = F[k]
    m = make_model(**params)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(f["X_fit"], f["y_fit"])
    fit_sec = time.perf_counter() - t0
    s = scores(f["y_held"], m.predict(f["X_held"]))
    nonzero = int((abs(m.coef_) > 0).any(axis=0).sum())          # terms used by any category
    return [{**s, "fit_sec": fit_sec, "converged": bool(m.n_iter_.max() < MAX_ITER),
             "terms_used": nonzero}]


if __name__ == "__main__":
    r = Report(TUNE_DIR / f"{NAME}_summary.md")
    r(f"=== Problem 3(a): multinomial logistic regression, 5-fold CV ===\n")
    r(f"Grid: {GRID}. Ridge uses lbfgs, lasso uses saga; max_iter = {MAX_ITER}.")
    tuner = Tuner(NAME, fit_eval)
    summ, best, notes, grid = tune(tuner, GRID, LIMITS, report=r)
    import pandas as pd
    rows = pd.DataFrame(tuner.rows)
    extra = rows.groupby(["l1_ratio", "C"]).agg(terms_used=("terms_used", "mean"),
                                                all_converged=("converged", "all")).reset_index()
    summ = summ.merge(extra, on=["l1_ratio", "C"])
    r("\nMean CV results per setting (best first):")
    r(summ.drop(columns="n_folds").round(4).to_string(index=False))
    params = {"l1_ratio": int(best["l1_ratio"]), "C": float(best["C"])}
    r(f"\nSelected: {'ridge' if params['l1_ratio'] == 0 else 'lasso'}, C = {params['C']}  "
      f"(CV macro-F1 {best['cv_macro_f1']:.4f}, SD {best['cv_sd']:.4f})")
    r("Edge checks: " + ("; ".join(notes) if notes else "the best C is inside the grid"))
    r(f"Tuning time (all CV fits): {tuner.total_seconds():.0f} s")
    save_selected(NAME, params, best, tuner.total_seconds(), grid, notes)
    summ["penalty"] = summ["l1_ratio"].map({0: "ridge", 1: "lasso"})
    plot_cv(summ, "C", "penalty", NAME, title="Multinomial logistic regression")
    r.save()
