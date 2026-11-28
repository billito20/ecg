# Baseline (logistic regression) - validation

Selected C=0.1 by validation macro F1.

macro F1 (present classes N,S,V,F) = 0.3499; balanced accuracy = 0.3514; accuracy = 0.7314; 5-class zero-filled macro F1 = 0.2799

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 9710 | 7654 | 0.964 | 0.760 | 0.850 |  |
| S | 198 | 727 | 0.018 | 0.066 | 0.028 |  |
| V | 814 | 997 | 0.473 | 0.580 | 0.521 |  |
| F | 31 | 1346 | 0.000 | 0.000 | 0.000 | insufficient support (<50): estimate unreliable |
| Q | 0 | 29 | 0.000 | undefined | undefined | no reference beats: recall and F1 undefined |
