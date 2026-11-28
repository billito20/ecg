# Compact 1D CNN (waveform+rr) - validation

Best epoch 13 of 21; 46933 parameters; device cpu.

macro F1 (present classes N,S,V,F) = 0.4161; balanced accuracy = 0.5558; accuracy = 0.7749; 5-class zero-filled macro F1 = 0.3329; supplementary, supported classes only (N,S,V): macro F1 = 0.5489, balanced accuracy = 0.6335

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 9710 | 7597 | 0.993 | 0.777 | 0.872 |  |
| S | 198 | 205 | 0.210 | 0.217 | 0.213 |  |
| V | 814 | 1813 | 0.407 | 0.907 | 0.562 |  |
| F | 31 | 1096 | 0.009 | 0.323 | 0.018 | insufficient support (<50): estimate unreliable |
| Q | 0 | 42 | 0.000 | undefined | undefined | no reference beats: recall and F1 undefined |
