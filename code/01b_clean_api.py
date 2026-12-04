"""
01b_clean_api.py -- IEMS 304 Final Project, Problem 1(b): clean the arXiv API records.

Input : data/raw/arxiv_raw.csv          (from 01a_crawl.py, raw and uncleaned)
Output: data/clean/api_clean_all.csv    (every usable paper, before the 2,000 cap)
        data/clean/api_clean.csv        (modeling data: <= 2,000 per category, seed 304)
        output/p1b_summary.md          (all counts and examples for the report)
        output/p1b_steps.csv            (records remaining after each step)
Run   : python code/01b_clean_api.py   (from the "final project" folder)
"""
import pandas as pd

from cleaning_utils import (ROOT, TARGET, MIN_WORDS, MAX_PER_CATEGORY, SEED, Report,
                            standardize_id, id_version, clean_text, word_count, norm_title,
                            looks_non_english, english_stopword_share, WITHDRAWN_RE,
                            LATEX_RE, URL_RE)

RAW = ROOT / "data" / "raw" / "arxiv_raw.csv"
CLEAN_DIR = ROOT / "data" / "clean"
OUT_DIR = ROOT / "output"
r = Report(OUT_DIR / "p1b_summary.md")
steps = []


def step(name, d):
    steps.append({"step": name, "records": len(d)})
    r(f"  {name:<55s} {len(d):>7,}")


if not RAW.exists():
    raise SystemExit(f"{RAW.relative_to(ROOT)} not found: run code/01a_crawl.py first.")
raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)

r("=== Problem 1(b): cleaning the API data ===\n")
r("Raw records returned by each category query:")
r(raw["query_category"].value_counts().reindex(TARGET, fill_value=0).to_string(), "\n")
r("Records remaining after each step:")
step("raw records (all four queries combined)", raw)
df = raw.copy()

# 1. Standardize IDs and remove duplicate papers -------------------------------------
df["arxiv_id"] = df["id"].map(standardize_id)
df["version"] = df["id"].map(id_version)
bad = df["arxiv_id"] == ""
df = df[~bad]
if bad.sum():
    step(f"drop unparseable IDs ({bad.sum()})", df)
per_id = df.groupby("arxiv_id").agg(n=("arxiv_id", "size"),
                                    n_queries=("query_category", "nunique"),
                                    n_versions=("version", "nunique"))
dups = per_id[per_id["n"] > 1]
df = (df.sort_values(["arxiv_id", "version"], ascending=[True, False])
        .drop_duplicates("arxiv_id", keep="first"))
step("one row per paper (IDs without version, duplicates removed)", df)

# 2. Primary category is the response ---------------------------------------------------
other_primary = df.loc[~df["primary"].isin(TARGET), "primary"].value_counts()
df = df[df["primary"].isin(TARGET)].copy()
step("primary category is one of the four", df)

# 3. Missing / empty text, withdrawn papers ---------------------------------------------
empty = (df["title"].str.strip() == "") | (df["abstract"].str.strip() == "")
df = df[~empty]
step("non-empty title and abstract", df)
withdrawn = df["abstract"].str.contains(WITHDRAWN_RE) | df["comment"].str.contains(WITHDRAWN_RE)
withdrawn_examples = df.loc[withdrawn, ["arxiv_id", "comment"]].head(3)
df = df[~withdrawn].copy()
step("not withdrawn", df)

# 4. Text normalization: whitespace, LaTeX, URLs -----------------------------------------
has_latex = df["abstract"].str.contains(LATEX_RE) | df["title"].str.contains(LATEX_RE)
has_url = df["abstract"].str.contains(URL_RE)
has_ws = df["abstract"].str.contains(r"\n|  ") | df["title"].str.contains(r"\n|  ")
latex_ex = df.loc[has_latex, "abstract"].head(1)
url_ex = df.loc[has_url, "abstract"].head(1)
df["title_raw"], df["abstract_raw"] = df["title"], df["abstract"]
df["title"] = df["title"].map(clean_text)
df["abstract"] = df["abstract"].map(clean_text)
df["n_words"] = df["abstract"].map(word_count)

# 5. Too-short abstracts -------------------------------------------------------------------
short = df["n_words"] < MIN_WORDS
df = df[~short].copy()
step(f"abstract has >= {MIN_WORDS} words after cleaning", df)

# 6. Repeated titles under different IDs ------------------------------------------------
df["title_key"] = df["title"].map(norm_title)
df = df.sort_values("published")
rep = df[df.duplicated("title_key", keep=False)].sort_values(["title_key", "published"])
df = df.drop_duplicates("title_key", keep="first")
step("drop later copies of repeated titles", df)

# 7. Non-English abstracts --------------------------------------------------------------
non_en = df["abstract"].map(looks_non_english)
non_en_ex = df.loc[non_en, ["arxiv_id", "abstract"]]
df = df[~non_en].copy()
step("English abstracts", df)

# Summaries ---------------------------------------------------------------------------------
r("\nWhy the same paper appears more than once:")
r(f"  {len(dups):,} papers appeared in more than one row; "
  f"{(dups['n_queries'] > 1).sum():,} were returned by more than one category query "
  f"(cross-listed), {(dups['n_versions'] > 1).sum():,} appeared with different version numbers.")
r(f"  Raw records per distinct paper: {len(raw) / len(per_id):.3f}")

r("\nPrimary categories outside the four (removed), top 10:")
r(other_primary.head(10).to_string())
r(f"  total removed: {other_primary.sum():,} "
  f"({other_primary.sum() / len(per_id):.1%} of distinct papers)")

r(f"\nEmpty title/abstract: {empty.sum()}   Withdrawn: {withdrawn.sum()}   "
  f"Short (< {MIN_WORDS} words): {short.sum()}")
for _, row in withdrawn_examples.iterrows():
    r(f"  withdrawn example {row.arxiv_id} (comment): {' '.join(row.comment.split())[:120]}")

r(f"\nText formatting (among papers reaching step 4): LaTeX in {has_latex.sum():,} "
  f"({has_latex.mean():.1%}), URLs in {has_url.sum():,} ({has_url.mean():.1%}), "
  f"line breaks/extra spaces in {has_ws.sum():,} ({has_ws.mean():.1%}).")


def show_example(label, text, pattern):
    """Print a window of raw text around the first match, and the same window cleaned."""
    flat = " ".join(text.split())
    m = pattern.search(flat)
    lo, hi = max(m.start() - 80, 0), min(m.end() + 80, len(flat))
    r(f"  {label} example (raw):     ...{flat[lo:hi]}...")
    r(f"  {label} example (cleaned): ...{clean_text(flat[lo:hi])}...")


if len(latex_ex):
    show_example("LaTeX", latex_ex.iloc[0], LATEX_RE)
if len(url_ex):
    show_example("URL", url_ex.iloc[0], URL_RE)

r(f"\nRepeated titles under different IDs: {rep['title_key'].nunique()} titles "
  f"({len(rep)} records); kept the earliest submission of each.")
for _, row in rep.head(6).iterrows():
    r(f"  {row.arxiv_id}  {row.published[:10]}  {row.primary}  {row.title[:70]}")
r(f"\nNon-English check (English function-word share < 12% or > 20% non-ASCII letters): "
  f"{len(non_en_ex)} flagged and removed.")
for _, row in non_en_ex.head(5).iterrows():
    r(f"  {row.arxiv_id}: {row.abstract[:120]}")
r(f"  Median English function-word share among kept abstracts: "
  f"{df['abstract'].map(english_stopword_share).median():.2f}")

r(f"\nPublished-date range of kept papers: {df['published'].min()[:10]} to {df['published'].max()[:10]}")

r("\n=== Final counts ===")
r(f"Records before cleaning: {len(raw):,}   Distinct usable papers after cleaning: {len(df):,}")
counts = df["primary"].value_counts().reindex(TARGET, fill_value=0)
r("Papers per category after cleaning:\n" + counts.to_string())
wc = df.groupby("primary")["n_words"].describe(percentiles=[.25, .5, .75]).reindex(TARGET)
wc["IQR"] = wc["75%"] - wc["25%"]
r("\nAbstract word counts (after cleaning):")
r(wc[["count", "25%", "50%", "75%", "IQR", "min", "max"]].round(1).to_string())
q = df["n_words"].quantile([.25, .5, .75])
r(f"  all papers: median {q[.5]:.0f}, IQR {q[.25]:.0f}-{q[.75]:.0f} ({q[.75] - q[.25]:.0f})")

# Cap each category at 2,000 papers (simple random sample, fixed seed) -----------------------
final = pd.concat([g.sample(n=min(len(g), MAX_PER_CATEGORY), random_state=SEED)
                   for _, g in df.groupby("primary")])
r(f"\nSampling (at most {MAX_PER_CATEGORY:,} per category, seed {SEED}):")
r(pd.DataFrame({"before": counts,
                "after": final["primary"].value_counts().reindex(TARGET, fill_value=0)}).to_string())
too_small = counts[counts < 1000]
if len(too_small):
    r(f"\nWARNING: fewer than 1,000 papers in {list(too_small.index)} -- widen the date window.")

# comment / journal_ref -----------------------------------------------------------------------
r("\nComment and journal_ref fields (NOT used as predictors):")
r(f"  comment present for {(df['comment'].str.strip() != '').mean():.1%} of papers, "
  f"journal_ref for {(df['journal_ref'].str.strip() != '').mean():.1%}")
venue = df["comment"].str.contains(r"(?i)accepted|ICRA|IROS|CVPR|ICCV|ECCV|ACL|EMNLP|NAACL|USENIX|CCS|S&P|NDSS|RSS|CoRL")
r(f"  comments naming a venue/acceptance: {venue.sum():,}. Examples:")
for _, row in df[venue].sample(min(6, venue.sum()), random_state=SEED).iterrows():
    r(f"    [{row.primary}] {' '.join(row.comment.split())[:110]}")
for _, row in df[df["journal_ref"].str.strip() != ""].head(3).iterrows():
    r(f"    journal_ref [{row.primary}] {' '.join(row.journal_ref.split())[:110]}")

# Save -------------------------------------------------------------------------------------------
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
cols = ["arxiv_id", "primary", "title", "abstract", "n_words", "categories", "published",
        "title_raw", "abstract_raw", "comment", "journal_ref"]
df[cols].rename(columns={"primary": "label"}).to_csv(CLEAN_DIR / "api_clean_all.csv", index=False)
final = final.sort_values("arxiv_id")
final[cols].rename(columns={"primary": "label"}).to_csv(CLEAN_DIR / "api_clean.csv", index=False)
pd.DataFrame(steps).to_csv(OUT_DIR / "p1b_steps.csv", index=False)
r(f"\nSaved {len(df):,} papers to data/clean/api_clean_all.csv and "
  f"{len(final):,} to data/clean/api_clean.csv")
r.save()
