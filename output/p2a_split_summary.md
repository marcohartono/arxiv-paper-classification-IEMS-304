# Problem 2: train/test split and CV folds

Papers: 8,000. Stratified 80%/20% split, then 5 stratified folds within the training set (seed 304).

IDs in both train and test: 0

Papers per category and split:

```
split  train  test
label             
cs.CL   1600   400
cs.CV   1600   400
cs.RO   1600   400
cs.CR   1600   400
total   6400  1600
```

Training papers per category and CV fold (each fold is held out once):

```
fold      1     2     3     4     5
label                              
cs.CL   320   320   320   320   320
cs.CV   320   320   320   320   320
cs.RO   320   320   320   320   320
cs.CR   320   320   320   320   320
total  1280  1280  1280  1280  1280
```

Saved data/split/split.csv
