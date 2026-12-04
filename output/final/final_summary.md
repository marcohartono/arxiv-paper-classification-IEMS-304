# Problems 3(b), 4(c), 4(d): final models

Selected settings (from 5-fold CV on the training set, fixed before any test result):

- Multinomial logistic regression    {'l1_ratio': 0, 'C': 1.0}  CV macro-F1 0.9221
- Classification tree                {'ccp_alpha': 0.001}  CV macro-F1 0.8208
- Random forest                      {'max_features': 18, 'min_samples_leaf': 2}  CV macro-F1 0.9107
- Boosted trees (XGBoost)            {'max_depth': 6, 'learning_rate': 0.1, 'n_rounds': 350}  CV macro-F1 0.9115
- Neural network (LSA-100)           {'hidden': 20, 'alpha': 10.0}  CV macro-F1 0.9204

TF-IDF fit on the full training set: 6,400 x 5,000 (0.3 s); LSA-100 + scaling for the network (0.3 s, 16.6% of TF-IDF variance)

Papers: train 6,400, test 1,600, external 882

## Main table (3(b), 4(c))

```
                          model  train_accuracy  cv_macro_f1  cv_sd  test_accuracy  test_macro_f1  tuning_sec  final_fit_sec
Multinomial logistic regression          0.9694       0.9221 0.0060         0.9281         0.9283    753.6901         0.1305
            Classification tree          0.8781       0.8208 0.0106         0.8188         0.8194     21.0875         0.7929
                  Random forest          0.9962       0.9107 0.0076         0.9106         0.9107     56.2057         0.4422
        Boosted trees (XGBoost)          1.0000       0.9115 0.0104         0.9038         0.9039    987.7049        25.2294
       Neural network (LSA-100)          0.9564       0.9204 0.0085         0.9262         0.9264     12.7794         0.2065
```

(final_fit_sec excludes the shared TF-IDF fit, 0.3 s; the network's also excludes LSA, 0.3 s)

Rankings (1 = best) and train-test accuracy gap:

```
                          model  rank_test_accuracy  rank_test_macro_f1  rank_cv_macro_f1  train_minus_test_acc
Multinomial logistic regression                   1                   1                 1                0.0413
            Classification tree                   5                   5                 5                0.0594
                  Random forest                   3                   3                 4                0.0856
        Boosted trees (XGBoost)                   4                   4                 3                0.0962
       Neural network (LSA-100)                   2                   2                 2                0.0302
```

## Test precision / recall per category

```
                                precision                      recall                     
category                            cs.CL  cs.CR  cs.CV  cs.RO  cs.CL  cs.CR  cs.CV  cs.RO
model                                                                                     
Multinomial logistic regression     0.915  0.952  0.894  0.954  0.920  0.932  0.925  0.935
Classification tree                 0.794  0.856  0.749  0.883  0.818  0.830  0.778  0.850
Random forest                       0.899  0.941  0.873  0.931  0.892  0.920  0.892  0.938
Boosted trees (XGBoost)             0.894  0.933  0.857  0.932  0.902  0.908  0.872  0.932
Neural network (LSA-100)            0.931  0.956  0.881  0.940  0.912  0.930  0.925  0.938
```

Most confused category pairs on the test set (both directions, summed over the 5 models):

- cs.CV <-> cs.RO: 222
- cs.CL <-> cs.CV: 213
- cs.CL <-> cs.CR: 186

## External papers (4(d), Sep-Oct 2026; 882 papers: cs.CL 218, cs.CV 350, cs.RO 210, cs.CR 104)

```
                          model  external_accuracy  external_macro_f1  test_accuracy  test_macro_f1  recall_cs.CL  recall_cs.CR  recall_cs.CV  recall_cs.RO  rank_test  rank_external
Multinomial logistic regression             0.9229             0.9231         0.9281         0.9283        0.9358        0.9327        0.9000        0.9429          1              1
            Classification tree             0.8254             0.8166         0.8188         0.8194        0.8028        0.8462        0.7857        0.9048          5              5
                  Random forest             0.9025             0.9043         0.9106         0.9107        0.9037        0.9423        0.8514        0.9667          3              4
        Boosted trees (XGBoost)             0.9240             0.9204         0.9038         0.9039        0.9128        0.9231        0.9086        0.9619          4              3
       Neural network (LSA-100)             0.9229             0.9229         0.9262         0.9264        0.9312        0.9327        0.9114        0.9286          2              2
```

Mean kept vocabulary terms per paper: train 92.0, test 91.3, external 89.7

Saved tables to output/final/, models to data/models/final_models.joblib
