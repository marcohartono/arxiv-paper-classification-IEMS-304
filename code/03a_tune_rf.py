"""
03a_tune_rf.py -- Problem 3(a): tune a random forest by 5-fold CV.

Parameters (500 trees, fixed): max_features = number of candidate terms drawn at each split
(smaller -> less correlated trees), and min_samples_leaf = smallest allowed leaf (larger ->
shallower, smoother trees). With p = 5,000 terms, sqrt(p) is about 71.

Output: output/tuning/rf_cv.csv, rf_selected.json, rf_summary.md, figures/cv_rf.pdf
Run   : python code/03a_tune_rf.py   (from the "final project" folder)
"""
import time

from sklearn.ensemble import RandomForestClassifier

from cleaning_utils import SEED, Report
from model_utils import TUNE_DIR, Tuner, fold_features, plot_cv, save_selected, scores, tune

NAME = "rf"
N_TREES = 500
GRID = {"max_features": [18, 35, 71, 141, 283],          # ~ sqrt(p) x {1/4, 1/2, 1, 2, 4}
        "min_samples_leaf": [1, 2, 5]}
LIMITS = {"max_features": (1, 5000), "min_samples_leaf": (1, None)}


def make_model(max_features, min_samples_leaf):
    return RandomForestClassifier(n_estimators=N_TREES, max_features=int(max_features),
                                  min_samples_leaf=int(min_samples_leaf), n_jobs=-1,
                                  random_state=SEED)


F = fold_features()


def fit_eval(params, k):
    f = F[k]
    m = make_model(**params)
    t0 = time.perf_counter()
    m.fit(f["X_fit"], f["y_fit"])
    fit_sec = time.perf_counter() - t0
    return [{**scores(f["y_held"], m.predict(f["X_held"])), "fit_sec": fit_sec}]


if __name__ == "__main__":
    r = Report(TUNE_DIR / f"{NAME}_summary.md")
    r(f"=== Problem 3(a): random forest ({N_TREES} trees), 5-fold CV ===\n")
    r(f"Grid: {GRID}")
    tuner = Tuner(NAME, fit_eval)
    summ, best, notes, grid = tune(tuner, GRID, LIMITS, report=r)
    r("\nMean CV results per setting (best first):")
    r(summ.drop(columns="n_folds").round(4).to_string(index=False))
    params = {"max_features": int(best["max_features"]),
              "min_samples_leaf": int(best["min_samples_leaf"])}
    r(f"\nSelected: max_features = {params['max_features']}, min_samples_leaf = "
      f"{params['min_samples_leaf']} (CV macro-F1 {best['cv_macro_f1']:.4f}, SD {best['cv_sd']:.4f})")
    r("Edge checks: " + ("; ".join(notes) if notes else "the best values are inside the grid"))
    r(f"Tuning time (all CV fits): {tuner.total_seconds():.0f} s")
    save_selected(NAME, params, best, tuner.total_seconds(), grid, notes)
    plot_cv(summ, "max_features", "min_samples_leaf", NAME, title=f"Random forest ({N_TREES} trees)")
    r.save()
