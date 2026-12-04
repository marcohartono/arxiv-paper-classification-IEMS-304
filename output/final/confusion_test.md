# Confusion matrices, test set

Rows: true category; columns: predicted.

## Multinomial logistic regression

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        368     16      5     11
cs.CV         13    370     13      4
cs.RO          1     21    374      4
cs.CR         20      7      0    373
```

## Classification tree

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        327     41      7     25
cs.CV         36    311     31     22
cs.RO         15     36    340      9
cs.CR         34     27      7    332
```

## Random forest

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        357     22      8     13
cs.CV         16    357     20      7
cs.RO          3     19    375      3
cs.CR         21     11      0    368
```

## Boosted trees (XGBoost)

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        361     24      4     11
cs.CV         17    349     22     12
cs.RO          2     22    373      3
cs.CR         24     12      1    363
```

## Neural network (LSA-100)

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        365     21      5      9
cs.CV          7    370     18      5
cs.RO          2     20    375      3
cs.CR         18      9      1    372
```
