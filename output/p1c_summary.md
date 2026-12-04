```
=== Problem 1(c): external file ===
Rows read: 1,092  Columns: ['record_id', 'paper_id', 'title', 'abstract', 'category', 'submitted', 'comments']
```

Issue log:

```
                                                                                    issue                                                                                          detection  records_affected                                                                    action
                                                         Export note above the header row                                                              readLines: first line starts with '#'                 1                                            skipped 1 line(s) when reading
            Inconsistent missing-value codes (NA, N/A, null, ?, [abstract not available])                                                        value_counts of stripped, lowercased fields                29                    recoded to empty; title: 0, abstract: 14, category: 15
                                                          Placeholder titles ('Untitled')                                                                             value_counts of titles                 3                               recoded to empty (treated as missing title)
                      Embedded line breaks (CRLF/LF), repeated or leading/trailing spaces                                                        regex [\r\n]|'  '|^\s|\s$ in title/abstract               105                                                collapsed to single spaces
                               Mojibake: UTF-8 decoded as Windows-1252 (e.g. 'modelâ€™s')                                                                 regex for 'â€', 'Ã', 'Â' sequences                48                                    mapped back to the intended characters
                                                       HTML entities (&#39;, &gt;, &amp;)                                                                               regex &name; / &#nn;                14                                                                   decoded
                                                       HTML tags (<p>...</p>) around text                                                                      regex for <p>, <br>, <i>, ...                31                                                                   removed
                                                               Title and abstract swapped                                                        title >= 40 words while abstract < 40 words                17                                                              swapped back
                   Category tag such as '[cs.CV] ' prepended to the title (label leakage)                                                                              regex ^\[archive.XX\]                43                                  tag removed (it would reveal the answer)
 Inconsistent paper_id formats ('arXiv:' prefix, abs/ URL, version suffix, leading space)                                                             paper_id not matching ^\d{4}\.\d{4,5}$               685                       standardized to YYMM.NNNNN; version kept separately
                                                                     Unparseable paper_id                                                                              no YYMM.NNNNN pattern                 0                                                                  excluded
                        Category spelled inconsistently (case: CS.CV / cs.cv; full names)                                                       first listed category not of form archive.XX               345                                                  normalized to e.g. cs.CV
                                                          Several categories in one field                                                                                    ';' in category                53                  first listed taken as primary (per the file description)
                                                          Missing category (empty, NA, ?)                                                                      category empty after recoding                22                                                                  excluded
                  Primary category outside the four (cs.LG, cs.AI, quant-ph, hep-ph, ...)                                                          label not in {cs.CL, cs.CV, cs.RO, cs.CR}                70                                                                  excluded
Mixed date formats (%Y-%m-%d: 499, %Y-%m-%dT%H:%M:%SZ: 156, %m/%d/%Y: 214, %d %b %Y: 131) pattern counts on 'submitted'; in a/b/YYYY dates b reaches 31 and a never exceeds 12, so a = month               501                                                       parsed to ISO dates
                                                                         Unparseable date                                                                                    no known format                 0                                                                  excluded
                                      Submission date outside Sep-Oct 2026 (Jan/Mar 2026)                                                                  date < 2026-09-01 or > 2026-10-31                12                                                                  excluded
                                   ID prefix (YYMM) inconsistent with the submission date                         e.g. 2611.xxxxx dated 3 Oct; allowed next-month prefix only for days >= 28                 4                               excluded (cannot tell which field is wrong)
                                                                            Missing title                                                                               empty after recoding                 8                                                                  excluded
                                                                         Missing abstract                                                                               empty after recoding                24                                                                  excluded
                                                                         Withdrawn papers                                                             withdrawal notice in abstract/comments                10                                                                  excluded
                                                      Truncated abstracts ending in '...'                                                                           abstract ends with '...'                21 kept: the remaining text is still informative (word cutoff applied below)
                                                            LaTeX markup and URLs in text                                                                  regex $...$, \command; http(s)://               243                               same rule as API data (LaTeX 129, URLs 132)
                                                           Abstract shorter than 30 words                                                                     word count < 30 after cleaning                 0                                                                  excluded
     Duplicate records of the same paper (exact copies, other versions, other ID formats)                              same standardized ID (60 rows were exact copies apart from record_id)                60                                  kept one row per paper (highest version)
                                                           Same title under different IDs                                                                        normalized title duplicated                 0                                                         kept the first ID
                                                                    Non-English abstracts                                       English function-word share < 12% or > 20% non-ASCII letters                 0                                                                  excluded
                                       Paper also present in the API (training/test) data                                        same ID or normalized title as data/clean/api_clean_all.csv                 0                                                                  excluded
```

```
Primary categories outside the four:
label
cs.LG       24
cs.AI       19
quant-ph     5
cs.IR        4
hep-ph       2
cs.GR        2
eess.AS      2
eess.SY      2
cs.DB        1
cs.HC        1
cs.CY        1
cs.SE        1
cs.SD        1
cs.DL        1
cs.NI        1
stat.ML      1
cs.SI        1
eess.SP      1
```

ID/date mismatch examples: [{'paper_id': '2610.23884', 'submitted': '26 Sep 2026'}, {'paper_id': '2610.00096', 'submitted': '09/08/2026'}, {'paper_id': 'https://arxiv.org/abs/2611.00025v1', 'submitted': '3 Oct 2026'}, {'paper_id': '2611.00034', 'submitted': '2026-10-06'}]

Repeated-title examples: []

Rows read: 1,092   Usable papers: 882

```
Usable papers per category:
label
cs.CL    218
cs.CV    350
cs.RO    210
cs.CR    104
```

Saved data/clean/external_clean.csv (external test set for Problem 4(d) only)
