# Baseline (logistic regression) - validation

Selected C=0.01 by validation macro F1.

macro F1 (present classes N,S,V,F) = 0.3661; balanced accuracy = 0.3917; accuracy = 0.7354; 5-class zero-filled macro F1 = 0.2929

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 9710 | 7563 | 0.976 | 0.760 | 0.855 |  |
| S | 198 | 655 | 0.026 | 0.086 | 0.040 |  |
| V | 814 | 981 | 0.518 | 0.624 | 0.566 |  |
| F | 31 | 1488 | 0.002 | 0.097 | 0.004 | insufficient support (<50): estimate unreliable |
| Q | 0 | 66 | 0.000 | undefined | undefined | no reference beats: recall and F1 undefined |
