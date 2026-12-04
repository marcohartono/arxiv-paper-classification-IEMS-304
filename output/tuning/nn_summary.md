# Problem 4(b): neural network on LSA-100 inputs, 5-fold CV

LSA share of TF-IDF variance kept, per fold: 0.171, 0.171, 0.171, 0.171, 0.171

Grid: {'hidden': [5, 10, 20, 40], 'alpha': [0.01, 0.1, 1.0, 10.0]}; logistic hidden units, lbfgs, max_iter = 1000

- alpha = 10.0 was best at the high edge: extended to 100.0

Mean CV results per setting (best first):

```
 hidden  alpha  cv_macro_f1  cv_sd  cv_accuracy  fit_sec  all_converged
   20.0  10.00       0.9204 0.0085       0.9203   0.1638           True
   10.0  10.00       0.9193 0.0079       0.9192   0.1117           True
   20.0 100.00       0.9191 0.0071       0.9191   0.1274           True
   40.0  10.00       0.9191 0.0089       0.9191   0.3564           True
    5.0  10.00       0.9185 0.0072       0.9184   0.0756           True
   40.0   1.00       0.9145 0.0071       0.9144   0.2733           True
   40.0   0.10       0.9138 0.0074       0.9138   0.1498           True
   20.0   1.00       0.9109 0.0096       0.9108   0.1731           True
    5.0   1.00       0.9075 0.0111       0.9075   0.0824           True
   40.0   0.01       0.9062 0.0092       0.9062   0.0970           True
   20.0   0.10       0.9023 0.0089       0.9022   0.1109           True
   10.0   1.00       0.9004 0.0056       0.9003   0.1509           True
   20.0   0.01       0.8958 0.0104       0.8958   0.0854           True
    5.0   0.10       0.8927 0.0159       0.8927   0.1209           True
    5.0   0.01       0.8919 0.0163       0.8919   0.1202           True
   10.0   0.10       0.8913 0.0119       0.8912   0.1859           True
   10.0   0.01       0.8856 0.0127       0.8856   0.1340           True
```

Selected: 20 hidden units, alpha = 10.0 (CV macro-F1 0.9204, SD 0.0085)

Edge checks: alpha = 10.0 was best at the high edge: extended to 100.0

Tuning time (all CV fits, excluding the LSA step): 13 s
