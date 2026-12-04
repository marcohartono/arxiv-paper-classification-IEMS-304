# Confusion matrices, external set

Rows: true category; columns: predicted.

## Multinomial logistic regression

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        204      9      2      3
cs.CV         18    315     15      2
cs.RO          0      8    198      4
cs.CR          4      1      2     97
```

## Classification tree

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        175     19      4     20
cs.CV         21    275     40     14
cs.RO          6     10    190      4
cs.CR         12      3      1     88
```

## Random forest

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        197     10      2      9
cs.CV         23    298     26      3
cs.RO          0      6    203      1
cs.CR          5      0      1     98
```

## Boosted trees (XGBoost)

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        199     12      1      6
cs.CV         12    318     15      5
cs.RO          2      4    202      2
cs.CR          7      0      1     96
```

## Neural network (LSA-100)

```
predicted  cs.CL  cs.CV  cs.RO  cs.CR
true                                 
cs.CL        203     10      3      2
cs.CV         13    319     17      1
cs.RO          2      8    195      5
cs.CR          5      1      1     97
```
