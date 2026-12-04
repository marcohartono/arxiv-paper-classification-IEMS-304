# Problem 3(a): multinomial logistic regression, 5-fold CV

Grid: {'l1_ratio': [0, 1], 'C': [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]}. Ridge uses lbfgs, lasso uses saga; max_iter = 5000.

Mean CV results per setting (best first):

```
 l1_ratio     C  cv_macro_f1  cv_sd  cv_accuracy  fit_sec  terms_used  all_converged
        0   1.0       0.9221 0.0060       0.9222   0.1280      5000.0           True
        0   3.0       0.9215 0.0057       0.9216   0.1575      5000.0           True
        0  10.0       0.9170 0.0078       0.9170   0.1685      5000.0           True
        0 100.0       0.9158 0.0070       0.9158   0.1596      5000.0           True
        0   0.3       0.9156 0.0039       0.9156   0.1004      5000.0           True
        0  30.0       0.9155 0.0094       0.9155   0.1755      5000.0           True
        1   3.0       0.9128 0.0110       0.9127   5.5147       739.4           True
        1 100.0       0.9120 0.0048       0.9119  78.4558      1865.6           True
        0   0.1       0.9102 0.0036       0.9103   0.0662      5000.0           True
        1  10.0       0.9092 0.0061       0.9091  18.6584      1201.6           True
        1  30.0       0.9092 0.0076       0.9091  45.9985      1442.6           True
        1   1.0       0.9052 0.0126       0.9050   0.7736       280.6           True
        1   0.3       0.8632 0.0119       0.8625   0.2434        83.8           True
        1   0.1       0.7836 0.0092       0.7780   0.0987        23.8           True
```

Selected: ridge, C = 1.0  (CV macro-F1 0.9221, SD 0.0060)

Edge checks: the best C is inside the grid

Tuning time (all CV fits): 754 s
