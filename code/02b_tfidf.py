"""
02b_tfidf.py -- IEMS 304 Final Project, Problem 2(a)-(d): TF-IDF predictors.

Fits TF-IDF on the training papers only (fit_tfidf, tfidf_utils.py), applies it to the test
papers (apply_tfidf), and writes every number the report needs for Problem 2.

Input : data/split/split.csv, data/clean/api_clean.csv   (run 02a_split.py first)
Output: output/p2_summary.md         all counts and examples for the report
        output/p2_top_terms.csv       2(d): top-10 terms per category (rank x category)
        output/p2_top_weights.csv     2(d): their mean TF-IDF weights
        output/p2_pruning.csv         2(b): terms remaining after each pruning rule
Run   : python code/02b_tfidf.py   (from the "final project" folder)
"""
import math

import numpy as np
import pandas as pd

from cleaning_utils import ROOT, TARGET, Report
from tfidf_utils import (MIN_DF, MAX_DF, MAX_FEATURES, TOKEN_PATTERN, load_split, fit_tfidf,
                         apply_tfidf, count_vectorizer_unpruned, top_terms)

OUT = ROOT / "output"
EXAMPLE_TERM, COMMON_TERM = "robot", "model"     # 2(a): a subject word and a common word
r = Report(OUT / "p2_summary.md")

train, test, folds = load_split()
y_train = train["label"].to_numpy()
N = len(train)

r("=== Problem 2: TF-IDF predictors ===\n")
r(f"Documents: title + ' ' + abstract. Training papers N = {N:,}, test papers {len(test):,}.")
r(f"Cleaning: lowercase; tokens = 2+ letters only (regex {TOKEN_PATTERN}), which removes numbers,")
r("punctuation and letter-digit mixes; sklearn English stop-word list. LaTeX, URLs and HTML")
r("were removed in Problem 1.")
r(f"Pruning: df >= {MIN_DF} documents, df <= {MAX_DF:.0%} of documents, at most "
  f"{MAX_FEATURES:,} terms (most frequent).")
r("Weighting: TF = 1 + ln(count); IDF = ln((1 + N) / (1 + df)) + 1; rows scaled to L2 length 1.\n")

# ---------------------------------------------------------------- 2(b) before pruning
cv = count_vectorizer_unpruned()
C = cv.fit_transform(train["doc"])                      # training counts, no pruning
all_terms = cv.get_feature_names_out()
df_all = np.asarray((C > 0).sum(axis=0)).ravel()        # document frequency of each term
tf_all = np.asarray(C.sum(axis=0)).ravel()              # total count of each term
n_distinct = len(all_terms)
n_once = int((df_all == 1).sum())
too_rare = df_all < MIN_DF
too_common = df_all > MAX_DF * N
n_kept_df = int((~too_rare & ~too_common).sum())

# ---------------------------------------------------------------- 2(b) the TF-IDF matrix
X_train, vec = fit_tfidf(train["doc"])
terms = vec.get_feature_names_out()
nnz_share = X_train.nnz / (X_train.shape[0] * X_train.shape[1])

r("--- 2(b) Vocabulary and training matrix ---")
r(f"Distinct terms in the training documents before pruning: {n_distinct:,}")
r(f"  appearing in only one training document: {n_once:,} ({n_once / n_distinct:.1%})")
r(f"  appearing in fewer than {MIN_DF} documents (removed): {int(too_rare.sum()):,}")
r(f"  appearing in more than {MAX_DF:.0%} of documents (removed): {int(too_common.sum())}"
  + (": " + ", ".join(all_terms[too_common]) if too_common.any() else ""))
r(f"  remaining after the document-frequency rules: {n_kept_df:,}; "
  f"kept by the {MAX_FEATURES:,}-term cap: {len(terms):,}")
pd.DataFrame({"step": ["distinct terms (after stop words)", f"df >= {MIN_DF}",
                       f"df <= {MAX_DF:.0%} of documents", f"cap at {MAX_FEATURES} most frequent"],
              "terms": [n_distinct, int((~too_rare).sum()), n_kept_df, len(terms)]}
             ).to_csv(OUT / "p2_pruning.csv", index=False)
kept_df = df_all[np.isin(all_terms, terms)]
r(f"  the kept terms appear in {kept_df.min()} to {kept_df.max():,} training documents")
r(f"Training TF-IDF matrix: {X_train.shape[0]:,} documents x {X_train.shape[1]:,} terms")
r(f"  nonzero entries: {X_train.nnz:,} of {X_train.shape[0] * X_train.shape[1]:,} "
  f"({nnz_share:.2%}); mean {X_train.getnnz(axis=1).mean():.1f} distinct kept terms per paper")
r(f"  training papers with no kept term (all-zero row): {int((X_train.getnnz(axis=1) == 0).sum())}\n")

# ---------------------------------------------------------------- 2(a) worked example
r("--- 2(a) Worked example ---")
col = dict(zip(all_terms, range(n_distinct)))
for t in [EXAMPLE_TERM, COMMON_TERM]:
    if t not in col:
        r(f"  '{t}' does not occur in the training documents")
        continue
    d = int(df_all[col[t]])
    status = "in the vocabulary" if t in vec.vocabulary_ else "removed by pruning"
    sk = f", sklearn IDF = {vec.idf_[vec.vocabulary_[t]]:.3f}" if t in vec.vocabulary_ else ""
    r(f"  '{t}': in {d:,} of {N:,} training papers ({d / N:.1%}); "
      f"basic IDF = ln({N}/{d}) = {math.log(N / d):.3f}{sk}; {status}")
if EXAMPLE_TERM in vec.vocabulary_:
    j, jc = vec.vocabulary_[EXAMPLE_TERM], col[EXAMPLE_TERM]
    counts = np.asarray(C[:, jc].todense()).ravel()
    # A paper using the term a few times, so the TF part is visible
    cand = np.where(counts == 3)[0] if (counts == 3).any() else np.where(counts > 0)[0]
    i = int(cand[0])
    c = int(counts[i])
    tf, idf = 1 + math.log(c), vec.idf_[j]
    row = X_train[i]
    r(f"  Paper {train.loc[i, 'arxiv_id']} ({train.loc[i, 'label']}): "
      f"\"{train.loc[i, 'title'][:80]}\"")
    r(f"    '{EXAMPLE_TERM}' occurs {c} times. Basic: TF x IDF = {c} x {math.log(N / int(df_all[jc])):.3f}"
      f" = {c * math.log(N / int(df_all[jc])):.3f}")
    r(f"    sklearn: TF = 1 + ln({c}) = {tf:.3f}; TF x IDF = {tf:.3f} x {idf:.3f} = {tf * idf:.3f};"
      f" after scaling the row to length 1: {X_train[i, j]:.3f}")
    rank = int((row.toarray().ravel() > X_train[i, j]).sum()) + 1
    r(f"    It is the #{rank} largest of the paper's {row.nnz} nonzero weights.")
r("")

# ---------------------------------------------------------------- 2(c) apply to new documents
r("--- 2(c) Applying the training vocabulary and IDF to the test papers ---")
X_test = apply_tfidf(vec, test["doc"])
assert X_test.shape[1] == X_train.shape[1]
r(f"Test TF-IDF matrix: {X_test.shape[0]:,} x {X_test.shape[1]:,} (same columns as training); "
  f"nonzero {X_test.nnz / (X_test.shape[0] * X_test.shape[1]):.2%}")
cv_test = count_vectorizer_unpruned()
C_test = cv_test.fit_transform(test["doc"])
test_terms = cv_test.get_feature_names_out()
test_tot = np.asarray(C_test.sum(axis=0)).ravel()
unseen = ~np.isin(test_terms, all_terms)
in_vocab = np.isin(test_terms, terms)
r(f"Distinct terms in the test papers: {len(test_terms):,}; never seen in training: "
  f"{int(unseen.sum()):,} ({unseen.mean():.1%})")
r(f"  share of test word occurrences (after stop words) dropped as not in the vocabulary: "
  f"{1 - test_tot[in_vocab].sum() / test_tot.sum():.1%}; of which never seen in training: "
  f"{test_tot[unseen].sum() / test_tot.sum():.1%}")
ex = test_terms[unseen][np.argsort(-test_tot[unseen], kind="stable")][:10]
r(f"  most frequent test-only words: {', '.join(ex)}")
demo = f"a {ex[0]} {EXAMPLE_TERM}"
v = apply_tfidf(vec, [demo])
r(f"  apply_tfidf on \"{demo}\": nonzero columns = "
  f"{[terms[k] for k in v.indices]} (the test-only word '{ex[0]}' gets no column)")
r(f"  test papers with no kept term (all-zero row): {int((X_test.getnnz(axis=1) == 0).sum())}\n")

r("Within each CV fold the vocabulary is refit on that fold's training part:")
for k, (fit, held) in enumerate(folds, start=1):
    _, vk = fit_tfidf(train["doc"].iloc[fit])
    tk = vk.get_feature_names_out()
    r(f"  fold {k}: fit on {len(fit):,}, held out {len(held):,}; {len(tk):,} terms, "
      f"{np.isin(tk, terms).mean():.1%} shared with the full-training vocabulary")
r("")

# ---------------------------------------------------------------- 2(d) top terms
words, weights = top_terms(X_train, y_train, terms, k=10)
words.to_csv(OUT / "p2_top_terms.csv")
weights.round(4).to_csv(OUT / "p2_top_weights.csv")
r("--- 2(d) Ten terms with the highest mean TF-IDF weight per category (training papers) ---")
show = pd.DataFrame({c: [f"{w} ({x:.3f})" for w, x in zip(words[c], weights[c])] for c in TARGET},
                    index=words.index)
r(show.to_string())
shared = pd.Series(words.to_numpy().ravel()).value_counts()
shared = shared[shared > 1]
r("Terms in the top 10 of more than one category: "
  + (", ".join(f"{t} ({n})" for t, n in shared.items()) if len(shared) else "none"))
r("")
r(f"Saved {', '.join(f'output/{f}' for f in ['p2_top_terms.csv', 'p2_top_weights.csv', 'p2_pruning.csv'])}")
r.save()
