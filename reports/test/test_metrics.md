# Held-out test - cnn

Beats segmented at REFERENCE annotation locations; this does not measure an end-to-end system with R-peak detection. Scores are uncalibrated.

macro F1 (present classes N,S,V,F,Q) = 0.4077; balanced accuracy = 0.4659; accuracy = 0.8133; 5-class zero-filled macro F1 = 0.4077; supplementary, supported classes only (N,S,V,F): macro F1 = 0.5046, balanced accuracy = 0.5466

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 42159 | 36314 | 0.962 | 0.829 | 0.891 |  |
| S | 1781 | 2744 | 0.230 | 0.354 | 0.278 |  |
| V | 3200 | 4080 | 0.751 | 0.957 | 0.841 |  |
| F | 387 | 4305 | 0.004 | 0.047 | 0.008 |  |
| Q | 7 | 91 | 0.011 | 0.143 | 0.020 | insufficient support (<50): estimate unreliable |
