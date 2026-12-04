# Problem 1(b): cleaning the API data

Raw records returned by each category query:

```
query_category
cs.CL    6998
cs.CV    9664
cs.RO    3883
cs.CR    2791
```

Records remaining after each step:

- raw records (all four queries combined)                  23,336
- one row per paper (IDs without version, duplicates removed)  21,817
- primary category is one of the four                      17,875
- non-empty title and abstract                             17,875
- not withdrawn                                            17,852
- abstract has >= 30 words after cleaning                  17,851
- drop later copies of repeated titles                     17,850
- English abstracts                                        17,850

Why the same paper appears more than once:

- 1,500 papers appeared in more than one row; 1,500 were returned by more than one category query (cross-listed), 0 appeared with different version numbers.
- Raw records per distinct paper: 1.070

Primary categories outside the four (removed), top 10:

```
primary
cs.LG      1137
cs.AI      1065
eess.IV     273
cs.SE       173
cs.IR       160
cs.SD       111
cs.HC       106
cs.GR        85
cs.CY        84
eess.SY      76
```

- total removed: 3,942 (18.1% of distinct papers)

Empty title/abstract: 0   Withdrawn: 23   Short (< 30 words): 1

- withdrawn example 2606.11678 (comment): This paper has been withdrawn by the authors because the current version requires substantial revision and further valid
- withdrawn example 2606.19544 (comment): arXiv admin note: This submission has been withdrawn because it does not meet arXiv's research content quality standards
- withdrawn example 2606.22886 (comment): This preprint is withdrawn. We are restructuring the whole manuscript and revising the framework substantially to streng

Text formatting (among papers reaching step 4): LaTeX in 2,457 (13.8%), URLs in 3,048 (17.1%), line breaks/extra spaces in 824 (4.6%).

- LaTeX example (raw):     ...cient planning, and lack of robust decision-making frameworks. We introduce the \textbf{Hierarchical Semantic-Augmented Navigation (HSAN)} framework, a groundbreaking ...
- LaTeX example (cleaned): ...cient planning, and lack of robust decision-making frameworks. We introduce the Hierarchical Semantic-Augmented Navigation (HSAN) framework, a groundbreaking...
- URL example (raw):     ...f-the-art benchmark for robust and efficient 4D asset generation. Project Page: https://research.davytao.me/skelmo/....
- URL example (cleaned): ...f-the-art benchmark for robust and efficient 4D asset generation. Project Page:...

Repeated titles under different IDs: 1 titles (2 records); kept the earliest submission of each.

- 2606.15971  2026-06-14  cs.CL  SAG: SQL-Retrieval Augmented Generation with Query-Time Dynamic Hypere
- 2608.12129  2026-08-12  cs.CL  SAG: SQL-Retrieval Augmented Generation with Query-Time Dynamic Hypere

Non-English check (English function-word share < 12% or > 20% non-ASCII letters): 0 flagged and removed.

- Median English function-word share among kept abstracts: 0.24

Published-date range of kept papers: 2026-06-01 to 2026-08-31

# Final counts

Records before cleaning: 23,336   Distinct usable papers after cleaning: 17,850

```
Papers per category after cleaning:
primary
cs.CL    4632
cs.CV    7952
cs.RO    3189
cs.CR    2077
```

Abstract word counts (after cleaning):

```
          count    25%    50%    75%   IQR   min    max
primary                                                
cs.CL    4632.0  153.0  181.0  211.0  58.0  43.0  359.0
cs.CV    7952.0  164.0  188.0  214.0  50.0  64.0  309.0
cs.RO    3189.0  161.0  186.0  211.0  50.0  42.0  317.0
cs.CR    2077.0  171.0  202.0  235.0  64.0  42.0  316.0
```

- all papers: median 188, IQR 161-216 (55)

Sampling (at most 2,000 per category, seed 304):

```
         before  after
primary               
cs.CL      4632   2000
cs.CV      7952   2000
cs.RO      3189   2000
cs.CR      2077   2000
```

Comment and journal_ref fields (NOT used as predictors):

- comment present for 55.4% of papers, journal_ref for 4.4%
- comments naming a venue/acceptance: 4,048. Examples:
  - [cs.RO] Accepted at 2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2026)
  - [cs.RO] Accepted to CoRL 2026. Project page: https://lunarlab-gatech.github.io/PhysCoRe-website/
  - [cs.CV] Accepted to MICCAI 2026
  - [cs.CV] CVPR 2026; Project Page: https://haojunqiu.github.io/efficient-SID/
  - [cs.RO] Accepted at IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2026)
  - [cs.CL] To be presented at ACL 2026
  - journal_ref [cs.CV] IEEE Transactions on Image Processing, vol. 31, pp. 7222-7236, 2022
  - journal_ref [cs.CV] IEEE International Conference on Multimedia and Expo (ICME), 2020, pp. 1-6
  - journal_ref [cs.CL] Findings of the Association for Computational Linguistics: ACL 2026

Saved 17,850 papers to data/clean/api_clean_all.csv and 8,000 to data/clean/api_clean.csv
