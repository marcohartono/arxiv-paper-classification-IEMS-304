# Problem 3(a): classification tree (Gini), 5-fold CV

Grid: {'ccp_alpha': [0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]}

Mean CV results per setting (best first):

```
 ccp_alpha  cv_macro_f1   cv_sd  cv_accuracy  fit_sec  leaves  depth
    0.0010      0.82075 0.01065      0.82031  0.52498    98.6   30.0
    0.0020      0.80648 0.00447      0.80594  0.52656    36.0   20.0
    0.0005      0.79936 0.00295      0.79922  0.52319   267.6   39.2
    0.0000      0.79044 0.00423      0.79016  0.52024   453.8   45.2
    0.0001      0.79044 0.00423      0.79016  0.52112   453.8   45.2
    0.0002      0.78999 0.00477      0.78969  0.52220   424.4   45.2
    0.0050      0.76701 0.00826      0.76281  0.52924    17.6   12.8
    0.0100      0.71889 0.01082      0.71078  0.53114    11.0    8.4
```

Selected: ccp_alpha = 0.001 (CV macro-F1 0.8208, SD 0.0106; about 99 leaves)

Edge checks: the best ccp_alpha is inside the grid

Tuning time (all CV fits): 21 s
