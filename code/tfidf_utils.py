"""
tfidf_utils.py -- shared TF-IDF tools for Problems 2-4 (IEMS 304 Final Project).

Every model in Problems 3 and 4 uses these same functions and settings, so the predictors
are built identically everywhere (and refit inside each CV fold).

  make_doc(df)              title + " " + abstract
  load_split()              the train/test split and CV folds saved by 02a_split.py
  fit_tfidf(train_text)     learn vocabulary + IDF from training text only -> (X_train, vec)
  apply_tfidf(vec, text)    map new text onto the same columns with the training IDF
  top_terms(X, y, terms)    the k terms with the highest mean TF-IDF weight per category
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from cleaning_utils import ROOT, TARGET, SEED

CLEAN_FILE = ROOT / "data" / "clean" / "api_clean.csv"
SPLIT_FILE = ROOT / "data" / "split" / "split.csv"
N_FOLDS = 5

# ---------------------------------------------------------------- settings (one place)
# Cleaning: LaTeX, URLs, HTML and mojibake were already removed in Problem 1 (clean_text).
# Here: lowercase, then keep tokens made only of 2+ letters. This drops numbers, punctuation
# and tokens mixing letters and digits ("6g", "gpt4"); hyphenated words split
# ("multi-modal" -> "multi", "modal"). Then remove sklearn's English stop words.
TOKEN_PATTERN = r"(?u)\b[a-z]{2,}\b"
STOP_WORDS = sorted(ENGLISH_STOP_WORDS)
# Vocabulary pruning: a term must appear in >= 5 training documents and in <= 50% of them;
# keep at most the 5,000 most frequent remaining terms.
MIN_DF, MAX_DF, MAX_FEATURES = 5, 0.5, 5000
# Weighting (sklearn): TF = 1 + ln(count) (sublinear_tf), IDF = ln((1 + N) / (1 + df)) + 1
# (smooth_idf), then each document vector is scaled to Euclidean length 1 (norm="l2").
TFIDF_ARGS = dict(lowercase=True, token_pattern=TOKEN_PATTERN, stop_words=STOP_WORDS,
                  min_df=MIN_DF, max_df=MAX_DF, max_features=MAX_FEATURES,
                  sublinear_tf=True, smooth_idf=True, norm="l2", dtype=np.float64)


def make_doc(df):
    """One document per paper: title + ' ' + abstract."""
    return (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.strip()


def load_split():
    """Return (train, test, folds). train/test are DataFrames with a 'doc' column, in the
    row order of the split file. folds is a list of 5 (fit_positions, heldout_positions)
    pairs of row positions in `train`, so train.iloc[fit] / train.iloc[heldout]."""
    if not SPLIT_FILE.exists():
        raise SystemExit(f"{SPLIT_FILE.relative_to(ROOT)} not found: run code/02a_split.py first.")
    split = pd.read_csv(SPLIT_FILE, dtype={"arxiv_id": str})
    data = pd.read_csv(CLEAN_FILE, dtype=str, keep_default_na=False)
    df = split.merge(data.drop(columns="label"), on="arxiv_id", how="left", validate="1:1")
    if df["title"].isna().any():
        raise SystemExit("split.csv has IDs that are not in api_clean.csv: rerun 02a_split.py.")
    df["doc"] = make_doc(df)
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    pos = np.arange(len(train))
    folds = [(pos[train["fold"] != k], pos[train["fold"] == k]) for k in range(1, N_FOLDS + 1)]
    return train, test, folds


# ---------------------------------------------------------------- fit / apply
def fit_tfidf(train_text):
    """Learn the vocabulary and IDF weights from the training documents ONLY.
    Returns (X_train, vec): the sparse training TF-IDF matrix and the fitted vectorizer,
    which holds what was learned (vec.vocabulary_, vec.idf_, vec.get_feature_names_out())."""
    vec = TfidfVectorizer(**TFIDF_ARGS)
    X_train = vec.fit_transform(list(train_text))
    return X_train, vec


def apply_tfidf(vec, new_text):
    """Map new documents onto the training columns using the training IDF weights.
    Nothing is re-learned: words that are not in the training vocabulary are ignored."""
    return vec.transform(list(new_text))


def count_vectorizer_unpruned():
    """Same cleaning and tokenization as fit_tfidf, but no vocabulary pruning (Problem 2(b))."""
    return CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN, stop_words=STOP_WORDS)


def top_terms(X, y, terms, k=10, categories=TARGET):
    """Table with one column per category: its k terms with the highest mean TF-IDF weight
    over that category's documents, and a matching table of the mean weights."""
    y = np.asarray(y)
    words, weights = {}, {}
    for c in categories:
        mean = np.asarray(X[y == c].mean(axis=0)).ravel()
        order = np.argsort(-mean, kind="stable")[:k]
        words[c], weights[c] = terms[order], mean[order]
    idx = pd.RangeIndex(1, k + 1, name="rank")
    return pd.DataFrame(words, index=idx), pd.DataFrame(weights, index=idx)
