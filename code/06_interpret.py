"""
06_interpret.py -- Problems 3(c), 3(d), 4(e): interpret the final models and collect errors to read.

3(d): top-10 logistic-regression coefficients per category, the 15 most important random-forest
      terms (and XGBoost's, for comparison), the top levels of the selected tree, and overlaps.
3(c): misclassified test papers for the most confused category pairs (to read before answering).
4(e): ten misclassified papers of the recommended model (test + external), with the words that
      pushed each one toward the wrong category (logistic regression), and blank columns
      for YOUR judgment (clear mistake / belongs to two categories / questionable label).

Input : data/models/final_models.joblib and output/final/predictions.csv (from 05_final_eval.py)
Output: output/interpret/*.csv, interpret_summary.md, output/figures/tree_top.pdf
Run   : python code/06_interpret.py [--model logreg|tree|rf|xgb|nn]
        --model is the model you recommend in 4(c); default: the highest mean CV macro-F1.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from cleaning_utils import ROOT, SEED, TARGET, Report
from model_utils import FIG_DIR, selected
from tfidf_utils import load_split

OUT = ROOT / "output" / "interpret"
MODEL_FILE = ROOT / "data" / "models" / "final_models.joblib"
PRED_FILE = ROOT / "output" / "final" / "predictions.csv"
N_ERRORS = 10

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["logreg", "tree", "rf", "xgb", "nn"])
args = ap.parse_args()
if not MODEL_FILE.exists():
    raise SystemExit("Run code/05_final_eval.py first.")
b = joblib.load(MODEL_FILE)
models, vec, names = b["models"], b["vec"], b["names"]
terms = vec.get_feature_names_out()
OUT.mkdir(parents=True, exist_ok=True)
r = Report(OUT / "interpret_summary.md")
r("=== Problems 3(c), 3(d), 4(e): interpretation and errors ===\n")

# ---------------------------------------------------------------- 3(d) logistic regression
lr = models["logreg"]
coef = pd.DataFrame(lr.coef_, index=lr.classes_, columns=terms).reindex(TARGET)
top_lr = pd.DataFrame({c: coef.loc[c].nlargest(10).index for c in TARGET}, index=range(1, 11))
top_lr_w = pd.DataFrame({c: coef.loc[c].nlargest(10).to_numpy() for c in TARGET}, index=range(1, 11))
top_lr.rename_axis("rank").to_csv(OUT / "logreg_top10_terms.csv")
top_lr_w.rename_axis("rank").round(3).to_csv(OUT / "logreg_top10_coefs.csv")
r(f"--- 3(d) Logistic regression {selected('logreg')['params']}: 10 largest coefficients per category ---")
r(pd.DataFrame({c: [f"{t} ({w:.2f})" for t, w in zip(top_lr[c], top_lr_w[c])] for c in TARGET},
               index=range(1, 11)).to_string())
r(f"Terms with a nonzero coefficient for some category: {int((coef.abs() > 0).any().sum()):,} of {len(terms):,}\n")

# ---------------------------------------------------------------- 3(d) random forest (+ XGBoost)
def top_importance(model, k=15):
    imp = pd.Series(model.feature_importances_, index=terms)
    return imp.nlargest(k)


rf_top = top_importance(models["rf"])
xgb_top = top_importance(models["xgb"])            # XGBoost default: gain-based importance
pd.DataFrame({"rank": range(1, 16), "rf_term": rf_top.index, "rf_importance": rf_top.round(5).to_numpy(),
              "xgb_term": xgb_top.index, "xgb_importance": xgb_top.round(5).to_numpy()}
             ).to_csv(OUT / "importance_top15.csv", index=False)
r("--- 3(d) 15 most important terms: random forest (mean impurity decrease) | XGBoost (gain) ---")
for i, ((t1, v1), (t2, v2)) in enumerate(zip(rf_top.items(), xgb_top.items()), start=1):
    r(f"  {i:>2}. {t1:<16s} {v1:.4f}   | {t2:<16s} {v2:.4f}")

# ---------------------------------------------------------------- 3(d) tree
tree = models["tree"]
t = tree.tree_
r(f"\n--- 3(d) Selected tree {selected('tree')['params']}: {tree.get_n_leaves()} leaves, "
  f"depth {tree.get_depth()} ---")


def walk(node, depth, max_depth, out):
    if t.children_left[node] == -1 or depth > max_depth:
        return
    out.append((depth, terms[t.feature[node]], t.threshold[node], int(t.n_node_samples[node])))
    walk(t.children_left[node], depth + 1, max_depth, out)
    walk(t.children_right[node], depth + 1, max_depth, out)


splits = []
walk(0, 0, 2, splits)
for d, term, thr, n in splits:
    r(f"  {'  ' * d}level {d}: '{term}' weight <= {thr:.3f}?  ({n:,} papers)")
used = pd.Series([terms[f] for f in t.feature if f >= 0]).value_counts()
r(f"  distinct terms used in any split: {len(used)}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
FIG_DIR.mkdir(parents=True, exist_ok=True)
# Top three levels (root + 2), drawn large enough to stay readable at text width in the report
fig, ax = plt.subplots(figsize=(10, 4.6))
plot_tree(tree, max_depth=2, feature_names=terms, class_names=list(tree.classes_), filled=True,
          impurity=False, proportion=False, fontsize=9, ax=ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "tree_top.pdf")
fig.savefig(FIG_DIR / "tree_top.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3(d) overlap
lr_set = set(top_lr.to_numpy().ravel())
rf_set, xgb_set = set(rf_top.index), set(xgb_top.index)
tree_set = {s[1] for s in splits}
r("\n--- 3(d) Do the models rely on similar words? ---")
r(f"  logistic top-10 lists (40 slots, {len(lr_set)} distinct) vs RF top 15: "
  f"{len(lr_set & rf_set)} shared: {', '.join(sorted(lr_set & rf_set))}")
r(f"  RF top 15 vs XGBoost top 15: {len(rf_set & xgb_set)} shared")
r(f"  tree's top-3-level split terms ({len(tree_set)}): {', '.join(sorted(tree_set))}; "
  f"in logistic top 10: {len(tree_set & lr_set)}, in RF top 15: {len(tree_set & rf_set)}")

# ---------------------------------------------------------------- 3(c) misclassified test papers
pred = pd.read_csv(PRED_FILE, dtype={"arxiv_id": str})
train, test, _ = load_split()
ext = pd.read_csv(ROOT / "data" / "clean" / "external_clean.csv", dtype=str, keep_default_na=False)
info = pd.concat([test[["arxiv_id", "title", "abstract", "categories"]].assign(set="test"),
                  ext[["arxiv_id", "title", "abstract"]].assign(set="external", categories="")])
tp = pred[pred["set"] == "test"]
wide = tp.pivot(index="arxiv_id", columns="model", values="pred")
true = tp.drop_duplicates("arxiv_id").set_index("arxiv_id")["true"]
wrong = wide.ne(true, axis=0)
mis = pd.DataFrame({"true": true, "n_models_wrong": wrong.sum(axis=1)}).join(wide.add_prefix("pred_"))
mis = mis[mis["n_models_wrong"] > 0].join(info[info["set"] == "test"].set_index("arxiv_id")
                                          [["categories", "title", "abstract"]])
mis = mis.sort_values(["n_models_wrong", "true"], ascending=[False, True])
mis.to_csv(OUT / "misclassified_test_all_models.csv")
r(f"\n--- 3(c) Misclassified test papers: {len(mis)} papers wrong for at least one model, "
  f"{int((mis['n_models_wrong'] == 5).sum())} wrong for all five ---")
both = mis[mis["n_models_wrong"] == 5]
cross = both["categories"].str.split(";").apply(lambda cs: len(set(cs) & set(TARGET)) > 1).mean() if len(both) else 0
r(f"  of the papers all five models get wrong, {cross:.0%} are also cross-listed in another of the four")
r("  examples (wrong for all five):")
for pid, row in both.head(6).iterrows():
    r(f"    {pid} true {row['true']}, predicted {row['pred_logreg']}; listed in {row['categories']}: {row['title'][:90]}")

# ---------------------------------------------------------------- 4(e) recommended model's errors
rec = args.model or max(["logreg", "tree", "rf", "xgb", "nn"], key=lambda m: selected(m)["cv_macro_f1"])
pm = pred[(pred["model"] == rec) & (pred["true"] != pred["pred"]) & (pred["set"] != "train")].copy()
pm["p_pred"] = [row[f"p_{row['pred']}"] for _, row in pm.iterrows()]
pm["p_true"] = [row[f"p_{row['true']}"] for _, row in pm.iterrows()]
rng = np.random.default_rng(SEED)
pick = pm.iloc[rng.choice(len(pm), size=min(N_ERRORS, len(pm)), replace=False)]
pick = pick.merge(info, on=["arxiv_id", "set"], how="left")
pick = pick[["set", "arxiv_id", "true", "pred", "p_pred", "p_true", "categories", "title", "abstract"]]
if rec == "logreg":
    # Which words drove each error: for paper d and term t, X_dt * (beta_pred,t - beta_true,t)
    # is that word's contribution to the gap between the predicted and the true category's
    # linear scores (positive = pushed toward the wrong prediction).
    from tfidf_utils import make_doc
    Xp = vec.transform(make_doc(pick))
    cls = list(lr.classes_)
    toward_pred, toward_true = [], []
    for i, (_, row) in enumerate(pick.iterrows()):
        diff = lr.coef_[cls.index(row["pred"])] - lr.coef_[cls.index(row["true"])]
        x = Xp[i]
        contrib = x.data * diff[x.indices]
        order = np.argsort(-contrib)
        toward_pred.append(", ".join(f"{terms[x.indices[k]]} ({contrib[k]:.2f})" for k in order[:6]))
        toward_true.append(", ".join(f"{terms[x.indices[k]]} ({contrib[k]:.2f})" for k in order[::-1][:3]))
    pick["words_toward_pred"], pick["words_toward_true"] = toward_pred, toward_true
pick["judgment"] = ""       # clear mistake / belongs to two categories / questionable label
pick["explanation"] = ""
err_file = OUT / f"errors_for_review_{rec}.csv"
if err_file.exists():       # keep judgments already written in an earlier run
    old = pd.read_csv(err_file, dtype=str, keep_default_na=False).set_index("arxiv_id")
    for col in ["judgment", "explanation"]:
        if col in old:
            pick[col] = pick["arxiv_id"].map(old[col]).fillna("")
pick.round(3).to_csv(err_file, index=False)
r(f"\n--- 4(e) {names[rec][0]}: {len(pm)} misclassified test/external papers; "
  f"{len(pick)} drawn at random (seed {SEED}) for you to read ---")
r(f"  saved to output/interpret/errors_for_review_{rec}.csv (fill in 'judgment' and 'explanation')")
r.save()
