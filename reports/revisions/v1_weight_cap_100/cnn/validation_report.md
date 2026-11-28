# Compact 1D CNN - validation

Best epoch 2 of 10; 46933 parameters; device cpu.

macro F1 (present classes N,S,V,F) = 0.4267; balanced accuracy = 0.4729; accuracy = 0.7872; 5-class zero-filled macro F1 = 0.3414

| Class | Support | Predicted | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| N | 9710 | 7833 | 0.985 | 0.794 | 0.879 |  |
| S | 198 | 253 | 0.083 | 0.106 | 0.093 |  |
| V | 814 | 1439 | 0.506 | 0.894 | 0.646 |  |
| F | 31 | 37 | 0.081 | 0.097 | 0.088 | insufficient support (<50): estimate unreliable |
| Q | 0 | 1191 | 0.000 | undefined | undefined | no reference beats: recall and F1 undefined |
