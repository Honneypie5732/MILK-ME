# Predictions

One CSV per reported table, so that every number in the paper can be recomputed
without the videos, the features or a GPU.

## Format

```
subject,product,true_label,pred_label,prob_1,prob_2,prob_3,prob_4,prob_5
sub001,A,4,4,0.02,0.05,0.11,0.74,0.08
sub001,B,5,4,0.01,0.03,0.20,0.51,0.25
```

* `subject` - pseudonymous participant identifier, identical to the annotation table
* `product` - milk product `A`..`G`
* `true_label` - 5-point hedonic class (1..5)
* `pred_label` - arg-max of the predicted class
* `prob_*` - class probabilities (sum to 1; omitted for the LOPO file if not stored)

## Files

One file per reported table, named after the table it supports. The CSVs are produced
by the training runs described in the main README (the trainer writes fold-level
summaries; the per-clip file is the same predictions aggregated differently) and are
included in the public release of this repository.

| File | Reported in | Content |
|---|---|---|
| `table8_me.csv` | Table 8 (with ME) | 1030 clips, seed 42 |
| `table8_zero.csv` | Table 8 (without ME) | equal-capacity control |
| `table8_mae.csv` | Table 8 (with MaE) | macro-expression control |
| `table8_random.csv` | Table 8 (random encoder) | capacity control |
| `table9_coarse_to_fine.csv` | Table 9 | two- and three-class schemes |
| `table13_lopo.csv` | Table 13 | seven product folds |
| `tableS1_per_subject.csv` | Table S1 | per-subject accuracy, F1, UAR, MAE |
| `tableS5_lambda.csv` | Table S5 | lambda = 0.10 / 0.15 / 0.20 |

## How each table is recomputed

```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, cohen_kappa_score

df = pd.read_csv("predictions/table8_me.csv")
print("accuracy ", accuracy_score(df.true_label, df.pred_label))
print("macro-F1 ", f1_score(df.true_label, df.pred_label, average="macro"))
print("UAR      ", recall_score(df.true_label, df.pred_label, average="macro"))
print("QWK      ", cohen_kappa_score(df.true_label, df.pred_label, weights="quadratic"))
```

Pooled QWK with a participant-cluster bootstrap is in `tools/bootstrap_qwk.py`.
