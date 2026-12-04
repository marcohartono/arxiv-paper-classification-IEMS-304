IEMS 304 Final Project: classifying arXiv papers (cs.CL / cs.CV / cs.RO / cs.CR)
from title + abstract with TF-IDF predictors and five classifiers.
===================================================================================

1. SOFTWARE
-----------
Python 3.12.8 on macOS 15.6 (Apple M4 Pro, 14 cores, 24 GB RAM).

Packages (exact versions used):
    requests      2.32.5     (Problem 1(a) crawler only)
    pandas        3.0.6
    numpy         2.5.3
    scipy         1.18.1
    scikit-learn  1.9.1
    xgboost       3.4.1
    joblib        1.6.0
    matplotlib    3.11.2

Install:   pip install -r requirements.txt
           (or: bash setup_env.sh, which creates .venv and installs everything)
macOS only: xgboost needs the OpenMP runtime, which Apple's compiler does not ship:
           brew install libomp          (used: libomp 23.1.6, via Homebrew)
           Without it, "import xgboost" fails with "libomp.dylib could not be loaded".


2. FOLDER LAYOUT AND INPUT FILES
--------------------------------
Unzip so that README.txt and code/ sit in one project folder, and run every script FROM THAT
FOLDER:  python code/<script>.py . All paths are relative to the project folder (the parent of
code/), so the scripts work wherever the folder is placed. No API keys or passwords are used.

Inputs that must be present (not included in the ZIP, per the instructions):
    arxiv_external_messy.csv        the external file from Canvas, in the project folder
    data/raw/arxiv_raw.csv          saved raw API records (written by 01a_crawl.py)
    data/raw/pages/, data/raw/request_log.csv   the crawler's per-page files and request log

How to obtain the raw API data: run  python code/01a_crawl.py  (about 17 minutes of API time,
longer if arXiv rate-limits). It queries the arXiv API (export.arxiv.org/api/query) for
    cat:cs.CL, cat:cs.CV, cat:cs.RO, cat:cs.CR
    submittedDate window: 2026-06-01 00:00 to 2026-08-31 23:59 (GMT), the same for all four,
requested as monthly sub-queries, 250 records per page, sorted by submittedDate ascending, at
least 5 seconds between requests, with bounded retries. Saved pages let an interrupted crawl
resume. Our crawl returned 23,336 raw records. arXiv changes over time (new versions,
withdrawals), so a later crawl can differ slightly; the reported analysis reproduces from the
saved data/raw/arxiv_raw.csv.

Folders created by the scripts:
    data/clean/      cleaned API data and cleaned external file
    data/split/      split.csv: the train/test split and CV fold of every paper
    data/features/   cached fold-specific TF-IDF / LSA matrices (safe to delete)
    data/models/     fitted final models (05_final_eval.py)
    output/          summaries (.md), tables (.csv), LaTeX tables (output/latex/), figures (output/figures/, .pdf/.png)


3. RUN ORDER
------------
Shared modules (imported, not run):
    code/cleaning_utils.py   constants (TARGET categories, SEED = 304) and text-cleaning rules
    code/tfidf_utils.py      fit_tfidf(), apply_tfidf(), load_split(): Problems 2-4
    code/model_utils.py      CV folds' features, metrics, tuning loop with grid-edge extension

Scripts, in order (the number is the problem; letters give the order within it):
    01a_crawl.py            1(a)  crawl the arXiv API          -> data/raw/   (skip if present)
    01b_clean_api.py        1(b)  clean the API records        -> data/clean/api_clean.csv
    01c_clean_external.py   1(c)  clean the external file      -> data/clean/external_clean.csv
    02a_split.py            2     80/20 split + 5 CV folds     -> data/split/split.csv
    02b_tfidf.py            2(a)-(d) TF-IDF summaries          -> output/p2_*
    03a_tune_logreg.py      3(a)  tune logistic regression     -> output/tuning/logreg_*
    03a_tune_tree.py        3(a)  tune classification tree     -> output/tuning/tree_*
    03a_tune_rf.py          3(a)  tune random forest           -> output/tuning/rf_*
    04a_tune_xgb.py         4(a)  tune boosted trees           -> output/tuning/xgb_*
    04b_tune_nn.py          4(b)  tune neural network          -> output/tuning/nn_*
    05_final_eval.py        3(b), 4(c), 4(d)  refit on full training set; test + external results
    06_interpret.py         3(c), 3(d), 4(e)  coefficients, importances, tree plot, errors
    07_report_tables.py     report tables + appendix (LaTeX) from saved results -> output/latex/

The five tuning scripts are independent of one another. 05_final_eval.py refuses to run until
all five have saved their selected settings (output/tuning/*_selected.json), so no test-set
result is computed before model selection is complete.

Resuming: each tuning script appends one row per (setting, fold) to output/tuning/<model>_cv.csv
and skips rows already there. To rerun tuning from scratch, delete output/tuning/ (and
data/features/ to rebuild the cached fold matrices).


4. RANDOM SEEDS
---------------
SEED = 304 (code/cleaning_utils.py) is used for: the 2,000-per-category sample (01b), the
stratified train/test split and the 5 stratified CV folds (02a), every model's random_state
(tree, random forest, XGBoost, neural network starting weights, logistic regression), the
truncated SVD for the network's LSA inputs, and the random draw of errors to read in 4(e).


5. APPROXIMATE RUN TIME (Apple M4 Pro, 14 cores)
------------------------------------------------
    01a_crawl.py              ~17 min (API-bound; longer with rate limiting)
    01b, 01c                  < 1 min together
    02a, 02b                  < 10 s together
    03a_tune_logreg.py        ~13 min (ridge fits < 1 s; lasso fits at large C up to ~80 s)
    03a_tune_tree.py          ~20 s
    03a_tune_rf.py            ~1 min
    04a_tune_xgb.py           ~17 min (50 XGBoost fits of 8-37 s each, all 14 cores)
    04b_tune_nn.py            ~15 s
    05_final_eval.py          ~30 s
    06_interpret.py           ~2 s
    07_report_tables.py       ~2 s
    Total without the crawl:  ~33 min (rerunning a tuning script whose results are already
                              saved in output/tuning/ only re-summarizes them: seconds)
