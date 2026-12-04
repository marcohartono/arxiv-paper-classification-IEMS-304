"""
02a_split.py -- IEMS 304 Final Project, Problem 2: train/test split and CV folds.

Makes ONE stratified 80/20 train/test split and ONE set of 5 stratified CV folds within the
training set (seed 304). Every model in Problems 3 and 4 reads this file, so all of them use
the same split and the same folds.

Input : data/clean/api_clean.csv   (from 01b_clean_api.py; 2,000 papers per category)
Output: data/split/split.csv        columns arxiv_id, label, split (train/test),
                                    fold (1-5 for training papers, 0 for test papers)
        output/p2a_split_summary.md
Run   : python code/02a_split.py   (from the "final project" folder)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from cleaning_utils import ROOT, TARGET, SEED, Report
from tfidf_utils import CLEAN_FILE, SPLIT_FILE, N_FOLDS

TEST_SIZE = 0.2
r = Report(ROOT / "output" / "p2a_split_summary.md")

if not CLEAN_FILE.exists():
    raise SystemExit(f"{CLEAN_FILE.relative_to(ROOT)} not found: run code/01b_clean_api.py first.")
data = pd.read_csv(CLEAN_FILE, dtype=str, keep_default_na=False)
if data["arxiv_id"].duplicated().any():
    raise SystemExit("api_clean.csv has duplicate IDs.")
y = data["label"].to_numpy()

# The spec's snippet (Appendix B): positions, stratified by category, seed 304
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                       stratify=y, random_state=SEED)
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

split = data[["arxiv_id", "label"]].copy()
split["split"], split["fold"] = "", 0
split.loc[idx_test, "split"] = "test"
split.loc[idx_train, "split"] = "train"
for k, (_, held) in enumerate(skf.split(idx_train, y[idx_train]), start=1):
    split.loc[idx_train[held], "fold"] = k
# Training rows first, then test rows, each in the order the split returned them
split = pd.concat([split.loc[idx_train], split.loc[idx_test]], ignore_index=True)

# ---------------------------------------------------------------- checks
train_ids = set(split.loc[split["split"] == "train", "arxiv_id"])
test_ids = set(split.loc[split["split"] == "test", "arxiv_id"])
assert not train_ids & test_ids, "an ID is in both train and test"
assert len(train_ids) + len(test_ids) == len(data)
tr = split[split["split"] == "train"]
assert tr["fold"].between(1, N_FOLDS).all(), "a training paper has no fold"
assert (split.loc[split["split"] == "test", "fold"] == 0).all()

SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
split.to_csv(SPLIT_FILE, index=False)

# ---------------------------------------------------------------- report
r("=== Problem 2: train/test split and CV folds ===\n")
r(f"Papers: {len(data):,}. Stratified {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%} split, "
  f"then {N_FOLDS} stratified folds within the training set (seed {SEED}).")
r(f"IDs in both train and test: {len(train_ids & test_ids)}\n")
r("Papers per category and split:")
tab = pd.crosstab(split["label"], split["split"]).reindex(TARGET)[["train", "test"]]
tab.loc["total"] = tab.sum()
r(tab.to_string(), "\n")
r("Training papers per category and CV fold (each fold is held out once):")
ft = pd.crosstab(tr["label"], tr["fold"]).reindex(TARGET)
ft.loc["total"] = ft.sum()
r(ft.to_string())
r(f"\nSaved {SPLIT_FILE.relative_to(ROOT)}")
r.save()
