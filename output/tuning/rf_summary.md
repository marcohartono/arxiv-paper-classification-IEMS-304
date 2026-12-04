# Problem 3(a): random forest (500 trees), 5-fold CV

Grid: {'max_features': [18, 35, 71, 141, 283], 'min_samples_leaf': [1, 2, 5]}

- max_features = 18 was best at the low edge: extended to 9

Mean CV results per setting (best first):

```
 max_features  min_samples_leaf  cv_macro_f1  cv_sd  cv_accuracy  fit_sec
           18               2.0       0.9107 0.0076       0.9109   0.4082
           35               1.0       0.9098 0.0065       0.9098   0.4835
            9               2.0       0.9094 0.0046       0.9097   0.3485
           18               5.0       0.9085 0.0099       0.9088   0.3901
           35               2.0       0.9082 0.0060       0.9083   0.4800
           71               1.0       0.9072 0.0071       0.9072   0.6292
           35               5.0       0.9070 0.0041       0.9072   0.4151
           18               1.0       0.9068 0.0052       0.9070   0.4476
           71               2.0       0.9047 0.0082       0.9047   0.5827
          141               1.0       0.9008 0.0050       0.9008   0.8454
           71               5.0       0.8998 0.0093       0.8998   0.4892
          141               2.0       0.8989 0.0058       0.8988   0.7607
          141               5.0       0.8942 0.0100       0.8941   0.6383
          283               1.0       0.8892 0.0073       0.8891   1.3770
          283               2.0       0.8877 0.0079       0.8875   1.2355
          283               5.0       0.8831 0.0078       0.8828   0.9878
```

Selected: max_features = 18, min_samples_leaf = 2 (CV macro-F1 0.9107, SD 0.0076)

Edge checks: max_features = 18 was best at the low edge: extended to 9

Tuning time (all CV fits): 56 s
