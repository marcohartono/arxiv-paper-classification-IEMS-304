"""
01c_clean_external.py -- IEMS 304 Final Project, Problem 1(c): clean arxiv_external_messy.csv.

Input : arxiv_external_messy.csv          (from Canvas, in the "final project" folder)
        data/clean/api_clean_all.csv      (from 01b; used only to check for overlap)
Output: data/clean/external_clean.csv     (external TEST set for Problem 4(d) only --
                                           never used for training or tuning)
        output/p1c_issue_log.csv          (issue | detection rule | records affected | action)
        output/p1c_summary.md
Run   : python code/01c_clean_external.py   (after 01b)
"""
import re
from datetime import datetime

import pandas as pd

from cleaning_utils import (ROOT, TARGET, MIN_WORDS, Report, standardize_id, id_version,
                            fix_mojibake, strip_html, normalize_ws, strip_latex, strip_urls,
                            clean_text, word_count, norm_title, looks_non_english,
                            WITHDRAWN_RE, MOJIBAKE_RE, HTML_ENT_RE, HTML_TAG_RE, LATEX_RE, URL_RE)

SRC = ROOT / "arxiv_external_messy.csv"
API = ROOT / "data" / "clean" / "api_clean_all.csv"
OUT = ROOT / "output"
r = Report(OUT / "p1c_summary.md")
issues = []


def log(issue, detection, n, action):
    issues.append({"issue": issue, "detection": detection, "records_affected": int(n),
                   "action": action})


def drop(d, mask, issue, detection, action="excluded"):
    log(issue, detection, mask.sum(), action)
    return d[~mask].copy()


# 0. Export notes above the header --------------------------------------------------------
with open(SRC, encoding="utf-8", newline="") as f:
    head = [next(f) for _ in range(5)]
hdr = next(i for i, line in enumerate(head) if line.lstrip().startswith('"record_id"'))
log("Export note above the header row", "readLines: first line starts with '#'", hdr,
    f"skipped {hdr} line(s) when reading")
df = pd.read_csv(SRC, skiprows=hdr, dtype=str, keep_default_na=False)
n_raw = len(df)
r(f"=== Problem 1(c): external file ===\nRows read: {n_raw:,}  Columns: {list(df.columns)}\n")

# 1. Missing-value codes ------------------------------------------------------------------
CODES = {"", "na", "n/a", "null", "none", "nan", "?", "-", "[abstract not available]"}
coded = {c: df[c].str.strip().str.lower().isin(CODES - {""}).sum()
         for c in ["title", "abstract", "category"]}
log("Inconsistent missing-value codes (NA, N/A, null, ?, [abstract not available])",
    "value_counts of stripped, lowercased fields", sum(coded.values()),
    "recoded to empty; " + ", ".join(f"{k}: {v}" for k, v in coded.items()))
for c in ["title", "abstract", "category"]:
    df.loc[df[c].str.strip().str.lower().isin(CODES), c] = ""
untitled = df["title"].str.strip().str.lower().isin({"untitled", "no title", "title"})
log("Placeholder titles ('Untitled')", "value_counts of titles", untitled.sum(),
    "recoded to empty (treated as missing title)")
df.loc[untitled, "title"] = ""

# 2. Whitespace and line breaks ------------------------------------------------------------
ws = (df["title"].str.contains(r"[\r\n]|  |^\s|\s$") |
      df["abstract"].str.contains(r"[\r\n]|  |^\s|\s$"))
log("Embedded line breaks (CRLF/LF), repeated or leading/trailing spaces",
    r"regex [\r\n]|'  '|^\s|\s$ in title/abstract", ws.sum(), "collapsed to single spaces")

# 3. Encoding damage (mojibake) and HTML ----------------------------------------------------
moj = df["title"].str.contains(MOJIBAKE_RE) | df["abstract"].str.contains(MOJIBAKE_RE)
log("Mojibake: UTF-8 decoded as Windows-1252 (e.g. 'modelâ€™s')",
    "regex for 'â€', 'Ã', 'Â' sequences", moj.sum(), "mapped back to the intended characters")
ent = df["abstract"].str.contains(HTML_ENT_RE) | df["title"].str.contains(HTML_ENT_RE)
log("HTML entities (&#39;, &gt;, &amp;)", "regex &name; / &#nn;", ent.sum(), "decoded")
tag = df["abstract"].str.contains(HTML_TAG_RE) | df["title"].str.contains(HTML_TAG_RE)
log("HTML tags (<p>...</p>) around text", "regex for <p>, <br>, <i>, ...", tag.sum(), "removed")
for c in ["title", "abstract"]:
    df[c] = df[c].map(lambda s: normalize_ws(strip_html(fix_mojibake(s))))

# 4. Title and abstract swapped -------------------------------------------------------------
tw, aw = df["title"].map(word_count), df["abstract"].map(word_count)
swap = (tw >= 40) & (aw < 40) & (aw > 0)
log("Title and abstract swapped", "title >= 40 words while abstract < 40 words",
    swap.sum(), "swapped back")
df.loc[swap, ["title", "abstract"]] = df.loc[swap, ["abstract", "title"]].to_numpy()

# 5. Category label leaked into the title ----------------------------------------------------
LEAK_RE = re.compile(r"^\s*\[[a-z\-]+\.[A-Za-z]{2}\]\s*")
leak = df["title"].str.contains(LEAK_RE) | df["abstract"].str.contains(LEAK_RE)
log("Category tag such as '[cs.CV] ' prepended to the title (label leakage)",
    r"regex ^\[archive.XX\]", leak.sum(), "tag removed (it would reveal the answer)")
for c in ["title", "abstract"]:
    df[c] = df[c].str.replace(LEAK_RE, "", regex=True)

# 6. Paper IDs --------------------------------------------------------------------------------
odd_id = ~df["paper_id"].str.fullmatch(r"\d{4}\.\d{4,5}")
log("Inconsistent paper_id formats ('arXiv:' prefix, abs/ URL, version suffix, leading space)",
    r"paper_id not matching ^\d{4}\.\d{4,5}$", odd_id.sum(),
    "standardized to YYMM.NNNNN; version kept separately")
df["arxiv_id"] = df["paper_id"].map(standardize_id)
df["version"] = df["paper_id"].map(id_version)
df = drop(df, df["arxiv_id"] == "", "Unparseable paper_id", "no YYMM.NNNNN pattern")

# 7. Categories ------------------------------------------------------------------------------


def primary_of(x):
    """'Computer Vision and Pattern Recognition (cs.CV)' / 'CS.cv; cs.AI' -> 'cs.CV'."""
    x = x.strip()
    m = re.search(r"\(([^)]+)\)", x)
    x = (m.group(1) if m else x).split(";")[0].strip()
    if "." in x:
        arch, sub = x.split(".", 1)
        return f"{arch.lower()}.{sub.upper()}"
    return x.lower()


cat = df["category"]
fmt = (cat != "") & ~cat.str.split(";").str[0].str.strip().str.fullmatch(r"[a-z\-]+\.[A-Z]{2}")
log("Category spelled inconsistently (case: CS.CV / cs.cv; full names)",
    "first listed category not of form archive.XX", fmt.sum(), "normalized to e.g. cs.CV")
multi = cat.str.contains(";")
log("Several categories in one field", "';' in category", multi.sum(),
    "first listed taken as primary (per the file description)")
df["label"] = cat.map(primary_of)
df = drop(df, df["category"] == "", "Missing category (empty, NA, ?)",
          "category empty after recoding")
outside = ~df["label"].isin(TARGET)
outside_counts = df.loc[outside, "label"].value_counts()
df = drop(df, outside, "Primary category outside the four (cs.LG, cs.AI, quant-ph, hep-ph, ...)",
          "label not in {cs.CL, cs.CV, cs.RO, cs.CR}")

# 8. Dates -------------------------------------------------------------------------------------
FORMATS = {"%Y-%m-%d": r"\d{4}-\d{2}-\d{2}", "%Y-%m-%dT%H:%M:%SZ": r"\d{4}-\d{2}-\d{2}T.*Z",
           "%m/%d/%Y": r"\d{1,2}/\d{1,2}/\d{4}", "%d %b %Y": r"\d{1,2} [A-Za-z]{3} \d{4}"}


def parse_date(s):
    s = s.strip()
    for fmt_, pat in FORMATS.items():
        if re.fullmatch(pat, s):
            try:
                return datetime.strptime(s, fmt_).date()
            except ValueError:
                return None
    return None


fmt_counts = {f: df["submitted"].str.strip().str.fullmatch(p).sum() for f, p in FORMATS.items()}
slash = df["submitted"].str.extract(r"^(\d{1,2})/(\d{1,2})/").dropna().astype(int)
log("Mixed date formats (" + ", ".join(f"{k}: {v}" for k, v in fmt_counts.items()) + ")",
    "pattern counts on 'submitted'; in a/b/YYYY dates b reaches "
    f"{slash[1].max() if len(slash) else '-'} and a never exceeds 12, so a = month",
    sum(v for k, v in fmt_counts.items() if k != "%Y-%m-%d"), "parsed to ISO dates")
df["date"] = df["submitted"].map(parse_date)
df = drop(df, df["date"].isna(), "Unparseable date", "no known format")
in_window = df["date"].map(lambda d: datetime(2026, 9, 1).date() <= d <= datetime(2026, 10, 31).date())
df = drop(df, ~in_window, "Submission date outside Sep-Oct 2026 (Jan/Mar 2026)",
          "date < 2026-09-01 or > 2026-10-31")

# ID prefix YYMM should match the submission month; a paper submitted in the last days of a
# month can receive the next month's prefix (arXiv numbers by announcement cycle).
yymm = df["arxiv_id"].str[:4]
date_yymm = df["date"].map(lambda d: d.strftime("%y%m"))
nxt = df["date"].map(lambda d: f"{d.year % 100 + (d.month == 12):02d}{d.month % 12 + 1:02d}")
late = df["date"].map(lambda d: d.day >= 28)
mismatch = ~((yymm == date_yymm) | ((yymm == nxt) & late))
mm_ex = df.loc[mismatch, ["paper_id", "submitted"]].head(4).to_dict("records")
df = drop(df, mismatch, "ID prefix (YYMM) inconsistent with the submission date",
          "e.g. 2611.xxxxx dated 3 Oct; allowed next-month prefix only for days >= 28",
          "excluded (cannot tell which field is wrong)")

# 9. Empty text, placeholders, withdrawn, short ------------------------------------------------
df = drop(df, df["title"] == "", "Missing title", "empty after recoding")
df = drop(df, df["abstract"] == "", "Missing abstract", "empty after recoding")
wd = df["abstract"].str.contains(WITHDRAWN_RE) | df["comments"].str.contains(WITHDRAWN_RE)
df = drop(df, wd, "Withdrawn papers", "withdrawal notice in abstract/comments")
trunc = df["abstract"].str.contains(r"(?:\.\.\.|…)$")
log("Truncated abstracts ending in '...'", "abstract ends with '...'", trunc.sum(),
    "kept: the remaining text is still informative (word cutoff applied below)")
has_latex = df["abstract"].str.contains(LATEX_RE) | df["title"].str.contains(LATEX_RE)
has_url = df["abstract"].str.contains(URL_RE)
log("LaTeX markup and URLs in text", "regex $...$, \\command; http(s)://",
    (has_latex | has_url).sum(),
    f"same rule as API data (LaTeX {has_latex.sum()}, URLs {has_url.sum()})")
df["title"] = df["title"].map(clean_text)
df["abstract"] = df["abstract"].map(clean_text)
df["n_words"] = df["abstract"].map(word_count)
df = drop(df, df["n_words"] < MIN_WORDS, f"Abstract shorter than {MIN_WORDS} words",
          f"word count < {MIN_WORDS} after cleaning")

# 10. Duplicates ---------------------------------------------------------------------------------
exact = df.drop(columns=["record_id"]).duplicated(keep=False)
df = df.sort_values(["arxiv_id", "version", "record_id"], ascending=[True, False, True])
dup_id = df.duplicated("arxiv_id")
log("Duplicate records of the same paper (exact copies, other versions, other ID formats)",
    f"same standardized ID ({exact.sum()} rows were exact copies apart from record_id)",
    dup_id.sum(), "kept one row per paper (highest version)")
df = df[~dup_id].copy()
df["title_key"] = df["title"].map(norm_title)
rep = df.duplicated("title_key")
rep_ex = df[df.duplicated("title_key", keep=False)][["arxiv_id", "title"]].head(4).to_dict("records")
df = drop(df, rep, "Same title under different IDs", "normalized title duplicated",
          "kept the first ID")

# 11. Language ------------------------------------------------------------------------------------
non_en = df["abstract"].map(looks_non_english)
df = drop(df, non_en, "Non-English abstracts",
          "English function-word share < 12% or > 20% non-ASCII letters")

# 12. Overlap with the API data (leakage between training and this test set) ----------------------
if API.exists():
    api = pd.read_csv(API, dtype=str, keep_default_na=False)
    overlap = df["arxiv_id"].isin(api["arxiv_id"]) | df["title_key"].isin(api["title"].map(norm_title))
    df = drop(df, overlap, "Paper also present in the API (training/test) data",
              "same ID or normalized title as data/clean/api_clean_all.csv")
else:
    r("NOTE: data/clean/api_clean_all.csv not found -- overlap check skipped. Run 01b first.\n")

# Report ------------------------------------------------------------------------------------------
log_df = pd.DataFrame(issues)
OUT.mkdir(parents=True, exist_ok=True)
log_df.to_csv(OUT / "p1c_issue_log.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 70)
r("Issue log:")
r(log_df.to_string(index=False))
r(f"\nPrimary categories outside the four:\n{outside_counts.to_string()}")
r(f"\nID/date mismatch examples: {mm_ex}")
r(f"Repeated-title examples: {rep_ex}")
r(f"\nRows read: {n_raw:,}   Usable papers: {len(df):,}")
r("Usable papers per category:\n" + df["label"].value_counts().reindex(TARGET, fill_value=0).to_string())

keep = ["arxiv_id", "label", "title", "abstract", "n_words", "date", "record_id"]
(ROOT / "data" / "clean").mkdir(parents=True, exist_ok=True)
df.sort_values("arxiv_id")[keep].to_csv(ROOT / "data" / "clean" / "external_clean.csv", index=False)
r("\nSaved data/clean/external_clean.csv (external test set for Problem 4(d) only)")
r.save()
