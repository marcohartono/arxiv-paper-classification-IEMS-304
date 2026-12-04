# Problem 4(a): boosted trees (XGBoost, multi:softprob), 5-fold CV

Grid: {'max_depth': [2, 4, 6], 'learning_rate': [0.05, 0.1, 0.3], 'max_rounds': [600]}; rounds scored every 50 up to max_rounds

- max_depth = 6 was best at the high edge: extended to 8

Best round count for each (depth, rate):

```
 max_depth  learning_rate  n_rounds  cv_macro_f1  cv_sd  cv_accuracy  fit_sec
         6           0.10       350       0.9115 0.0104       0.9114  27.8552
         4           0.30       200       0.9101 0.0104       0.9100  14.0045
         2           0.10       550       0.9101 0.0099       0.9098   8.8832
         6           0.05       450       0.9099 0.0113       0.9098  36.5956
         2           0.30       450       0.9098 0.0088       0.9097   8.1108
         4           0.10       550       0.9095 0.0127       0.9094  19.0277
         6           0.30       150       0.9089 0.0097       0.9088  18.4597
         8           0.10       350       0.9082 0.0104       0.9081  33.1722
         4           0.05       600       0.9078 0.0113       0.9077  21.6438
         2           0.05       600       0.9028 0.0102       0.9025   9.2224
```

Selected: depth 6, learning rate 0.1, 350 rounds (CV macro-F1 0.9115, SD 0.0104)

Edge checks: max_depth = 6 was best at the high edge: extended to 8

Tuning time (all CV fits): 988 s
