# Problem 2: TF-IDF predictors

Documents: title + ' ' + abstract. Training papers N = 6,400, test papers 1,600.

Cleaning: lowercase; tokens = 2+ letters only (regex (?u)\b[a-z]{2,}\b), which removes numbers,

punctuation and letter-digit mixes; sklearn English stop-word list. LaTeX, URLs and HTML

were removed in Problem 1.

Pruning: df >= 5 documents, df <= 50% of documents, at most 5,000 terms (most frequent).

Weighting: TF = 1 + ln(count); IDF = ln((1 + N) / (1 + df)) + 1; rows scaled to L2 length 1.

## 2(b) Vocabulary and training matrix

Distinct terms in the training documents before pruning: 29,120

- appearing in only one training document: 13,836 (47.5%)
- appearing in fewer than 5 documents (removed): 19,952
- appearing in more than 50% of documents (removed): 0
- remaining after the document-frequency rules: 9,168; kept by the 5,000-term cap: 5,000
- the kept terms appear in 5 to 3,163 training documents

Training TF-IDF matrix: 6,400 documents x 5,000 terms

- nonzero entries: 588,835 of 32,000,000 (1.84%); mean 92.0 distinct kept terms per paper
- training papers with no kept term (all-zero row): 0

## 2(a) Worked example

- 'robot': in 856 of 6,400 training papers (13.4%); basic IDF = ln(6400/856) = 2.012, sklearn IDF = 3.011; in the vocabulary
- 'model': in 3,163 of 6,400 training papers (49.4%); basic IDF = ln(6400/3163) = 0.705, sklearn IDF = 1.705; in the vocabulary
- Paper 2606.11109 (cs.RO): "EM-Fall: Embodied mmWave Sensing for Day-and-Night Fall Detection on Humanoid Ro"
  - 'robot' occurs 3 times. Basic: TF x IDF = 3 x 2.012 = 6.035
  - sklearn: TF = 1 + ln(3) = 2.099; TF x IDF = 2.099 x 3.011 = 6.318; after scaling the row to length 1: 0.117
  - It is the #16 largest of the paper's 96 nonzero weights.

## 2(c) Applying the training vocabulary and IDF to the test papers

Test TF-IDF matrix: 1,600 x 5,000 (same columns as training); nonzero 1.83%

Distinct terms in the test papers: 15,462; never seen in training: 3,406 (22.0%)

- share of test word occurrences (after stop words) dropped as not in the vocabulary: 11.1%; of which never seen in training: 2.8%
- most frequent test-only words: neonatal, makeup, apn, flare, iks, zeta, ccz, cris, robotnav, tsa
- apply_tfidf on "a neonatal robot": nonzero columns = ['robot'] (the test-only word 'neonatal' gets no column)
- test papers with no kept term (all-zero row): 0

Within each CV fold the vocabulary is refit on that fold's training part:

- fold 1: fit on 5,120, held out 1,280; 5,000 terms, 96.9% shared with the full-training vocabulary
- fold 2: fit on 5,120, held out 1,280; 5,000 terms, 96.9% shared with the full-training vocabulary
- fold 3: fit on 5,120, held out 1,280; 5,000 terms, 96.7% shared with the full-training vocabulary
- fold 4: fit on 5,120, held out 1,280; 5,000 terms, 96.6% shared with the full-training vocabulary
- fold 5: fit on 5,120, held out 1,280; 5,000 terms, 96.8% shared with the full-training vocabulary

## 2(d) Ten terms with the highest mean TF-IDF weight per category (training papers)

```
                   cs.CL              cs.CV                 cs.RO              cs.CR
rank                                                                                
1       language (0.039)      image (0.038)         robot (0.051)   security (0.038)
2         models (0.038)     visual (0.030)        action (0.036)     attack (0.035)
3           llms (0.030)      video (0.027)  manipulation (0.036)    attacks (0.032)
4          model (0.029)     models (0.026)          real (0.033)  detection (0.023)
5            llm (0.027)      model (0.024)         world (0.030)      based (0.023)
6          large (0.026)    methods (0.024)        policy (0.029)        llm (0.022)
7      reasoning (0.024)   training (0.022)      learning (0.028)      model (0.022)
8           text (0.021)     images (0.022)       control (0.028)    privacy (0.021)
9     evaluation (0.020)  framework (0.022)       robotic (0.026)    systems (0.019)
10      training (0.019)      based (0.021)          task (0.025)      agent (0.019)
```

Terms in the top 10 of more than one category: model (3), models (2), llm (2), based (2), training (2)

Saved output/p2_top_terms.csv, output/p2_top_weights.csv, output/p2_pruning.csv
