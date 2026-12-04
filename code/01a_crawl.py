"""
01a_crawl.py -- IEMS 304 Final Project, Problem 1(a): collect arXiv records.

Usage (run from the "final project" folder, with .venv activated):
    python code/01a_crawl.py --probe     # quick size check: totalResults per category per month
    python code/01a_crawl.py             # full crawl for the window set below

What it does
  * Queries cat:<category> for cs.CL, cs.CV, cs.RO, cs.CR over the SAME date window.
  * The window is requested in monthly sub-queries (keeps start offsets small, which is
    more reliable on the arXiv API); each sub-query is paged PAGE_SIZE records at a time,
    sorted by submittedDate ascending.
  * One request at a time, at least MIN_WAIT seconds between ANY two requests (incl. retries).
  * Retries a request that errors, times out, or returns an unexpectedly empty page,
    with growing pauses, at most MAX_RETRIES times; then stops with a clear message.
  * Saves every page of raw records (no cleaning) to data/raw/pages/ as soon as it arrives,
    so a crashed or interrupted run resumes where it stopped when you rerun it.
  * Logs one row per request attempt to data/raw/request_log.csv.
  * At the end, combines all pages into data/raw/arxiv_raw.csv and prints a summary.

Note: cat:cs.RO returns every paper LISTED in cs.RO, including cross-lists whose primary
category is something else. Filtering on primary_category happens in 01b_clean_api.py.
"""

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# ----------------------------------------------------------------------------------
# Settings -- set the window after running --probe. Must end no later than 2026-08-31.
# ----------------------------------------------------------------------------------
CATEGORIES = ["cs.CL", "cs.CV", "cs.RO", "cs.CR"]
WINDOW_START = date(2026, 6, 1)     # inclusive
WINDOW_END = date(2026, 8, 31)      # inclusive
PROBE_MONTHS = [(2026, m) for m in range(3, 9)]   # Mar..Aug 2026 for --probe

PAGE_SIZE = 250          # records per request (<= 1000 required); smaller pages time out less
MIN_WAIT = 5             # seconds between any two requests (arXiv requires >= 3)
TIMEOUT = 120            # seconds per request
MAX_RETRIES = 6          # retries after the first attempt
RETRY_PAUSES = [30, 60, 120, 300, 600, 900]   # seconds before retry 1, 2, ...
MAX_RETRY_AFTER = 900    # cap on a server-requested Retry-After wait (seconds)

API_URL = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "IEMS304-final-project-crawler (student coursework)"}

ROOT = Path(__file__).resolve().parent.parent     # the "final project" folder
RAW_DIR = ROOT / "data" / "raw"
PAGE_DIR = RAW_DIR / "pages"
LOG_FILE = RAW_DIR / "request_log.csv"
RAW_FILE = RAW_DIR / "arxiv_raw.csv"

NS = {"atom": "http://www.w3.org/2005/Atom",
      "arxiv": "http://arxiv.org/schemas/atom",
      "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
FIELDS = ["id", "title", "abstract", "primary", "categories", "published",
          "updated", "comment", "journal_ref"]

_last_request = 0.0


class CrawlError(Exception):
    pass


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def month_chunks(start, end):
    """Split [start, end] into calendar-month pieces: (label, from_str, to_str)."""
    chunks = []
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        first = max(date(y, m, 1), start)
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        last = min(date.fromordinal(nxt.toordinal() - 1), end)
        chunks.append((f"{y}{m:02d}", first.strftime("%Y%m%d") + "0000",
                       last.strftime("%Y%m%d") + "2359"))
        y, m = nxt.year, nxt.month
    return chunks


def build_query(cat, frm, to):
    return f"cat:{cat} AND submittedDate:[{frm} TO {to}]"


def log_attempt(row):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", index=False,
                               header=not LOG_FILE.exists())


def parse_entry(e):
    primary = e.find("arxiv:primary_category", NS)
    return {
        "id": e.findtext("atom:id", default="", namespaces=NS),
        "title": e.findtext("atom:title", default="", namespaces=NS),
        "abstract": e.findtext("atom:summary", default="", namespaces=NS),
        "primary": primary.get("term", "") if primary is not None else "",
        "categories": ";".join(c.get("term", "") for c in e.findall("atom:category", NS)),
        "published": e.findtext("atom:published", default="", namespaces=NS),
        "updated": e.findtext("atom:updated", default="", namespaces=NS),
        "comment": e.findtext("arxiv:comment", default="", namespaces=NS),
        "journal_ref": e.findtext("arxiv:journal_ref", default="", namespaces=NS),
    }


def request_once(query, start, max_results):
    """One HTTP request (after respecting the wait). Returns (status, total, records)."""
    global _last_request
    wait = MIN_WAIT - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    resp = requests.get(API_URL, headers=HEADERS, timeout=TIMEOUT,
                        params={"search_query": query, "start": start,
                                "max_results": max_results,
                                "sortBy": "submittedDate", "sortOrder": "ascending"})
    status = resp.status_code
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    total_txt = root.findtext("opensearch:totalResults", default="", namespaces=NS)
    entries = root.findall("atom:entry", NS)
    # The API reports a malformed query as a single entry whose id points to api/errors
    if len(entries) == 1 and "api/errors" in entries[0].findtext("atom:id", "", NS):
        raise CrawlError("API error: " + entries[0].findtext("atom:summary", "", NS).strip())
    if not total_txt.strip().isdigit():
        raise CrawlError("response has no totalResults")
    return status, int(total_txt), [parse_entry(e) for e in entries]


def fetch_page(query, start, max_results, cat, chunk, kind, expected_total=None):
    """Request one page with bounded retries. Returns (total, records)."""
    retry_after = None
    for attempt in range(MAX_RETRIES + 1):
        if attempt > 0:
            pause = RETRY_PAUSES[min(attempt - 1, len(RETRY_PAUSES) - 1)]
            if retry_after:                      # server asked us to wait (429/503)
                pause = max(pause, min(retry_after, MAX_RETRY_AFTER))
            print(f"      retry {attempt}/{MAX_RETRIES} in {pause}s ...", flush=True)
            time.sleep(pause)
        row = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "kind": kind, "category": cat, "chunk": chunk, "query": query,
               "start": start, "max_results": max_results, "attempt": attempt + 1,
               "http_status": "", "total_results": "", "n_returned": 0,
               "outcome": "", "message": ""}
        try:
            status, total, records = request_once(query, start, max_results)
            row.update(http_status=status, total_results=total, n_returned=len(records))
            ref_total = expected_total if expected_total is not None else total
            # Unexpectedly empty: no records although more are expected,
            # or a total of 0 for a full-category month (not plausible for these categories)
            if kind == "page" and len(records) == 0 and (start < ref_total or total == 0):
                raise CrawlError(f"empty page (start={start}, totalResults={ref_total})")
            row["outcome"] = "success"
            log_attempt(row)
            return total, records
        except (requests.exceptions.RequestException, ET.ParseError, CrawlError) as err:
            retry_after = None
            if isinstance(err, requests.exceptions.HTTPError) and err.response is not None:
                row["http_status"] = err.response.status_code
                ra = (getattr(err.response, "headers", None) or {}).get("Retry-After", "")
                retry_after = int(ra) if str(ra).isdigit() else None
            row.update(outcome="failure", message=str(err)[:300])
            log_attempt(row)
            print(f"      request failed: {err}", flush=True)
    raise SystemExit(
        f"\nSTOPPED: {MAX_RETRIES + 1} attempts failed for\n  query: {query}\n  start: {start}\n"
        f"See {LOG_FILE.relative_to(ROOT)}. Pages saved so far are kept; rerun this script "
        f"later to resume from this point.")


# ----------------------------------------------------------------------------------
# Probe: how big is each category per month?
# ----------------------------------------------------------------------------------
def probe():
    print("totalResults per category query (includes cross-listed papers):\n")
    rows = []
    for y, m in PROBE_MONTHS:
        last_day = date.fromordinal(date(y + (m == 12), m % 12 + 1, 1).toordinal() - 1)
        label, frm, to = month_chunks(date(y, m, 1), last_day)[0]
        row = {"month": f"{y}-{m:02d}"}
        for cat in CATEGORIES:
            total, _ = fetch_page(build_query(cat, frm, to), 0, 1, cat, label, "probe")
            row[cat] = total
        rows.append(row)
        print("  ", row, flush=True)
    print("\n", pd.DataFrame(rows).to_string(index=False))
    print("\nPrimary-category counts are lower than these. Choose a window where the smallest"
          "\ncategory comfortably exceeds 1,000 primary papers after cleaning, then set"
          "\nWINDOW_START / WINDOW_END at the top of this script.")


# ----------------------------------------------------------------------------------
# Full crawl
# ----------------------------------------------------------------------------------
def crawl_chunk(cat, label, frm, to):
    query = build_query(cat, frm, to)
    tag = f"{cat.replace('.', '')}_{label}"
    meta_file = PAGE_DIR / f"{tag}_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    if meta.get("complete"):
        print(f"  {cat} {label}: already complete ({meta['n_saved']} records), skipping")
        return

    start, total = 0, meta.get("total")
    while total is None or start < total:
        page_file = PAGE_DIR / f"{tag}_{start:06d}.csv"
        if page_file.exists():                       # resume: page already saved
            n = len(pd.read_csv(page_file, dtype=str, keep_default_na=False))
            start += n
            continue
        new_total, records = fetch_page(query, start, PAGE_SIZE, cat, label, "page", total)
        if total is None:
            total = new_total
            meta_file.write_text(json.dumps({"query": query, "total": total}))
        elif new_total != total:
            print(f"      note: totalResults changed {total} -> {new_total}")
        df = pd.DataFrame(records, columns=FIELDS)
        df.insert(0, "query_category", cat)
        df.insert(1, "chunk", label)
        df.to_csv(page_file, index=False)
        start += len(records)
        print(f"  {cat} {label}: {min(start, total):>6}/{total}", flush=True)

    meta.update(query=query, total=total, n_saved=start, complete=True)
    meta_file.write_text(json.dumps(meta))


def crawl():
    if WINDOW_END > date(2026, 8, 31):
        raise SystemExit("WINDOW_END must be no later than 2026-08-31.")
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    chunks = month_chunks(WINDOW_START, WINDOW_END)
    print(f"Window {WINDOW_START} to {WINDOW_END} in {len(chunks)} monthly sub-queries, "
          f"{PAGE_SIZE} records per page\n")
    t0 = time.time()
    for cat in CATEGORIES:
        for label, frm, to in chunks:
            crawl_chunk(cat, label, frm, to)

    # Combine every saved page (raw, uncleaned)
    labels = {c[0] for c in chunks}
    files = sorted(f for f in PAGE_DIR.glob("*_[0-9]*.csv")
                   if f.stem.split("_")[1] in labels)
    raw = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                    ignore_index=True)
    raw.to_csv(RAW_FILE, index=False)

    print(f"\nSaved {len(raw)} raw records to {RAW_FILE.relative_to(ROOT)} "
          f"({(time.time() - t0) / 60:.1f} min)\n")
    print("Raw records returned by each category query:")
    print(raw["query_category"].value_counts().reindex(CATEGORIES).to_string())
    print("\nOf those, records whose primary category equals the queried one:")
    print(raw[raw["primary"] == raw["query_category"]]["query_category"]
          .value_counts().reindex(CATEGORIES).to_string())
    log = pd.read_csv(LOG_FILE, dtype=str, keep_default_na=False)
    log = log[log["kind"] == "page"]
    print(f"\nRequest log: {len(log)} page attempts, "
          f"{(log['outcome'] == 'failure').sum()} failures (retried).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="only print category sizes")
    args = ap.parse_args()
    try:
        probe() if args.probe else crawl()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. Saved pages are kept; rerun to resume.")
