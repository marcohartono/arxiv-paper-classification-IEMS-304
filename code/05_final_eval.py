"""
05_final_eval.py -- Problems 3(b), 4(c), 4(d): refit the five selected models on the full
training set and evaluate them on the test set and the external papers.

It refuses to run until all five tuning scripts have saved their selected settings, so no test
result can influence model selection. Nothing is retuned here.

Input : output/tuning/{logreg,tree,rf,xgb,nn}_selected.json, data/split/split.csv,
        data/clean/api_clean.csv, data/clean/external_clean.csv
Output: output/final/main_table.csv            3(b)/4(c) main comparison table
        output/final/test_per_category.csv     test precision / recall / F1 per category
        output/final/confusion_test.md (+ .csv per model, figures/confusion_test.pdf)
        output/final/external_table.csv        4(d) accuracy, macro-F1, recall per category
        output/final/confusion_external.md
        output/final/predictions.csv           every prediction with its probabilities
        output/final/final_summary.md
        data/models/final_models.joblib        fitted models + TF-IDF + LSA (for 06_interpret)
Run   : python code/05_final_eval.py   (from the "final project" folder)
"""
import importlib
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from cleaning_utils import ROOT, TARGET, Report
from model_utils import (FIG_DIR, LABEL_CODE, confusion, lsa_fit, per_category, scores, selected)
from tfidf_utils import apply_tfidf, fit_tfidf, load_split, make_doc

MODELS = {"logreg": ("Multinomial logistic regression", "03a_tune_logreg"),
          "tree": ("Classification tree", "03a_tune_tree"),
          "rf": ("Random forest", "03a_tune_rf"),
          "xgb": ("Boosted trees (XGBoost)", "04a_tune_xgb"),
          "nn": ("Neural network (LSA-100)", "04b_tune_nn")}
OUT = ROOT / "output" / "final"
MODEL_FILE = ROOT / "data" / "models" / "final_models.joblib"
EXTERNAL = ROOT / "data" / "clean" / "external_clean.csv"

# ---------------------------------------------------------------- 1. selection must be finished
sel = {m: selected(m) for m in MODELS}           # SystemExit if any tuning script has not run

OUT.mkdir(parents=True, exist_ok=True)
r = Report(OUT / "final_summary.md")
r("=== Problems 3(b), 4(c), 4(d): final models ===\n")
r("Selected settings (from 5-fold CV on the training set, fixed before any test result):")
for m, (label, _) in MODELS.items():
    r(f"  {label:<34s} {sel[m]['params']}  CV macro-F1 {sel[m]['cv_macro_f1']:.4f}")

# ---------------------------------------------------------------- 2. features from full training set
train, test, _ = load_split()
ext = pd.read_csv(EXTERNAL, dtype=str, keep_default_na=False)
ext["doc"] = make_doc(ext)
sets = {"train": train, "test": test, "external": ext}
y = {s: d["label"].to_numpy() for s, d in sets.items()}

t0 = time.perf_counter()
X_train, vec = fit_tfidf(train["doc"])
tfidf_sec = time.perf_counter() - t0
X = {"train": X_train, "test": apply_tfidf(vec, test["doc"]), "external": apply_tfidf(vec, ext["doc"])}
t0 = time.perf_counter()
svd, scaler, Z_train = lsa_fit(X_train)
lsa_sec = time.perf_counter() - t0
Z = {"train": Z_train, **{s: scaler.transform(svd.transform(X[s])) for s in ["test", "external"]}}
r(f"\nTF-IDF fit on the full training set: {X_train.shape[0]:,} x {X_train.shape[1]:,} "
  f"({tfidf_sec:.1f} s); LSA-100 + scaling for the network ({lsa_sec:.1f} s, "
  f"{svd.explained_variance_ratio_.sum():.1%} of TF-IDF variance)")
r(f"Papers: train {len(train):,}, test {len(test):,}, external {len(ext):,}")

# ---------------------------------------------------------------- 3. refit + predict
fitted, preds, rows, cats, confs = {}, [], [], [], {}
for m, (label, module) in MODELS.items():
    make_model = importlib.import_module(module).make_model
    p = dict(sel[m]["params"])
    model = make_model(**p)
    inputs = Z if m == "nn" else X
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if m == "xgb":
            model.fit(inputs["train"], np.array([LABEL_CODE[c] for c in y["train"]]))
        else:
            model.fit(inputs["train"], y["train"])
    fit_sec = time.perf_counter() - t0
    fitted[m] = model
    classes = np.array(TARGET) if m == "xgb" else model.classes_
    res = {"model": label, "settings": str(p)}
    for s in sets:
        prob = model.predict_proba(inputs[s])
        pred = classes[prob.argmax(axis=1)]
        sc = scores(y[s], pred)
        res[f"{s}_accuracy"], res[f"{s}_macro_f1"] = sc["accuracy"], sc["macro_f1"]
        pr = pd.DataFrame(prob, columns=[f"p_{c}" for c in classes])[[f"p_{c}" for c in TARGET]]
        preds.append(pd.concat([pd.DataFrame({"model": m, "set": s, "arxiv_id": sets[s]["arxiv_id"].to_numpy(),
                                              "true": y[s], "pred": pred}), pr], axis=1))
        pc = per_category(y[s], pred)
        cats.append(pc.assign(model=label, set=s).reset_index(names="category"))
        confs[(m, s)] = confusion(y[s], pred)
    res.update(cv_macro_f1=sel[m]["cv_macro_f1"], cv_sd=sel[m]["cv_sd"],
               tuning_sec=sel[m]["tuning_sec"], final_fit_sec=fit_sec)
    rows.append(res)
    print(f"  {label}: fit {fit_sec:.1f}s, test macro-F1 {res['test_macro_f1']:.4f}", flush=True)

res = pd.DataFrame(rows)
cats = pd.concat(cats, ignore_index=True)
pd.concat(preds, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"models": fitted, "vec": vec, "svd": svd, "scaler": scaler, "names": MODELS}, MODEL_FILE)

# ---------------------------------------------------------------- 4. tables
main = res[["model", "settings", "train_accuracy", "cv_macro_f1", "cv_sd", "test_accuracy",
            "test_macro_f1", "tuning_sec", "final_fit_sec"]]
main.to_csv(OUT / "main_table.csv", index=False)
r("\n--- Main table (3(b), 4(c)) ---")
r(main.drop(columns="settings").round(4).to_string(index=False))
r(f"(final_fit_sec excludes the shared TF-IDF fit, {tfidf_sec:.1f} s; the network's also excludes "
  f"LSA, {lsa_sec:.1f} s)")
rk = pd.DataFrame({"model": res["model"],
                   "rank_test_accuracy": res["test_accuracy"].rank(ascending=False, method="min"),
                   "rank_test_macro_f1": res["test_macro_f1"].rank(ascending=False, method="min"),
                   "rank_cv_macro_f1": res["cv_macro_f1"].rank(ascending=False, method="min"),
                   "train_minus_test_acc": res["train_accuracy"] - res["test_accuracy"]})
for c in ["rank_test_accuracy", "rank_test_macro_f1", "rank_cv_macro_f1"]:
    rk[c] = rk[c].astype(int)
r("\nRankings (1 = best) and train-test accuracy gap:")
r(rk.round(4).to_string(index=False))

tc = cats[cats["set"] == "test"].drop(columns="set")
tc.to_csv(OUT / "test_per_category.csv", index=False)
r("\n--- Test precision / recall per category ---")
r(tc.pivot(index="model", columns="category", values=["precision", "recall"])
  .reindex(res["model"]).round(3).to_string())

for s in ["test", "external"]:
    lines = [f"# Confusion matrices, {s} set", "", "Rows: true category; columns: predicted.", ""]
    for m, (label, _) in MODELS.items():
        cm = confs[(m, s)]
        if s == "test":
            cm.to_csv(OUT / f"confusion_test_{m}.csv")
        lines += [f"## {label}", "", "```", cm.to_string(), "```", ""]
    (OUT / f"confusion_{s}.md").write_text("\n".join(lines))
off = sum(confs[(m, "test")].to_numpy() for m in MODELS)
np.fill_diagonal(off, 0)
pairs = sorted(((off[i, j] + off[j, i], TARGET[i], TARGET[j]) for i in range(4) for j in range(i + 1, 4)),
               reverse=True)
r("\nMost confused category pairs on the test set (both directions, summed over the 5 models):")
for n, a, b in pairs[:3]:
    r(f"  {a} <-> {b}: {n}")

# ---------------------------------------------------------------- 5. external set (4(d))
ec = cats[cats["set"] == "external"].pivot(index="model", columns="category", values="recall")
ext_tab = res[["model", "external_accuracy", "external_macro_f1", "test_accuracy", "test_macro_f1"]].copy()
ext_tab = ext_tab.merge(ec.add_prefix("recall_").reset_index(), on="model")
ext_tab["rank_test"] = ext_tab["test_macro_f1"].rank(ascending=False, method="min").astype(int)
ext_tab["rank_external"] = ext_tab["external_macro_f1"].rank(ascending=False, method="min").astype(int)
ext_tab.to_csv(OUT / "external_table.csv", index=False)
r(f"\n--- External papers (4(d), Sep-Oct 2026; {len(ext)} papers: "
  + ", ".join(f"{c} {n}" for c, n in pd.Series(y['external']).value_counts().reindex(TARGET).items()) + ") ---")
r(ext_tab.round(4).to_string(index=False))
r("Mean kept vocabulary terms per paper: " + ", ".join(
    f"{s} {X[s].getnnz(axis=1).mean():.1f}" for s in sets))

# ---------------------------------------------------------------- 6. confusion-matrix figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG_DIR.mkdir(parents=True, exist_ok=True)
# drawn at the report's text width (6.5 in) so the counts stay readable in print
fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.8))
axes = axes.ravel()
for ax, (m, (label, _)) in zip(axes, MODELS.items()):
    cm = confs[(m, "test")].to_numpy()
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), TARGET, fontsize=7)
    ax.set_yticks(range(4), TARGET, fontsize=7)
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("predicted", fontsize=8)
for k in (0, 3):
    axes[k].set_ylabel("true", fontsize=8)
axes[5].axis("off")                  # five models, six panels
fig.tight_layout()
fig.savefig(FIG_DIR / "confusion_test.pdf")
fig.savefig(FIG_DIR / "confusion_test.png", dpi=150)
r(f"\nSaved tables to {OUT.relative_to(ROOT)}/, models to {MODEL_FILE.relative_to(ROOT)}")
r.save()
