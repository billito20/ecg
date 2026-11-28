# Compact 1D CNN (waveform+rr) - validation

Best epoch 2 of 2; 46933 parameters; device cpu.

macro F1 (present classes N,S,V,F) = 0.3114; balanced accuracy = 0.4339; accuracy = 0.7610; 5-class zero-filled macro F1 = 0.2491; supplementary, supported classes only (N,V): macro F1 = 0.6228, balanced accuracy = 0.8678

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 1807 | 1399 | 0.985 | 0.763 | 0.860 |  |
| S | 42 | 2 | 0.000 | 0.000 | 0.000 | insufficient support (<50): estimate unreliable |
| V | 148 | 598 | 0.241 | 0.973 | 0.386 |  |
| F | 3 | 1 | 0.000 | 0.000 | 0.000 | insufficient support (<50): estimate unreliable |
| Q | 0 | 0 | undefined | undefined | undefined | no reference beats: recall and F1 undefined; never predicted: precision undefined |
