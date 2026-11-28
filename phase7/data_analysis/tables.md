
### All Phase-7 results vs P6-T2 on matching seeds (seed means; Δ with paired patient-bootstrap 95 % CI)

| Experiment | Seeds | Supported macro F1 | Macro F1 N,S,V | S recall | V recall | N→S | N→V | N→F | Δ supported macro F1 [95 % CI] | Δ macro F1 N,S,V [95 % CI] | G3 fold-mean Δ (folds) | Exact p | Failed gates | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P6-T2 (reference) | selection | 0.4959 ± 0.003 | 0.6483 | 0.565 | 0.874 | 0.0396 | 0.0381 | 0.0258 | — | — | — | — | — | reference |
| P6-T2 (reference) | confirmation | 0.4899 ± 0.007 | 0.6406 | 0.528 | 0.852 | 0.0318 | 0.0438 | 0.0193 | — | — | — | — | — | reference |
| P7-H0 | selection | 0.4190 ± 0.007 | 0.5541 | 0.453 | 0.876 | 0.0494 | 0.0991 | 0.0313 | -0.0769 [-0.1628, +0.0125] | -0.0941 [-0.2138, +0.0273] | -0.0772 (1/5) | 0.139 | G3 G4 G5 G6 G7 G8 | reject as a stand-alone model |
| P7-H0 | confirmation | 0.4296 ± 0.014 | 0.5691 | 0.423 | 0.875 | 0.0425 | 0.0830 | 0.0396 | -0.0603 [-0.1430, +0.0283] | -0.0715 [-0.1856, +0.0471] | -0.0618 (1/5) | 0.216 | G3 G4 G5 G6 G7 G8 | reject as a stand-alone model |
| P7-SW | selection | 0.5058 ± 0.007 | 0.6586 | 0.572 | 0.869 | 0.0433 | 0.0301 | 0.0194 | +0.0099 [-0.0066, +0.0255] | +0.0103 [-0.0110, +0.0319] | +0.0073 (3/5) | 0.180 | G3 | gates fail on selection (G3) |
| P7-SW | confirmation | 0.5040 ± 0.002 | 0.6572 | 0.527 | 0.874 | 0.0354 | 0.0342 | 0.0151 | +0.0141 [-0.0027, +0.0286] | +0.0165 [-0.0054, +0.0370] | +0.0152 (4/5) | 0.056 | none | gates pass on confirmation |
| P7-D1 | selection | 0.5018 ± 0.001 | 0.6550 | 0.593 | 0.881 | 0.0391 | 0.0382 | 0.0279 | +0.0059 [-0.0041, +0.0199] | +0.0068 [-0.0057, +0.0250] | +0.0106 (3/5) | 0.376 | G3 | reject (G3: 3/5 folds); confirmation not run |
| P7-C2 | selection | 0.4330 ± 0.002 | 0.5747 | 0.460 | 0.716 | 0.0426 | 0.0446 | 0.0482 | -0.0629 [-0.1086, -0.0319] | -0.0736 [-0.1385, -0.0314] | -0.0815 (0/5) | < 0.001 | G3 G4 G5 G6 G7 G8 | characterisation; worse than MLII |
| P7-L1 | selection | 0.4266 ± 0.002 | 0.5587 | 0.487 | 0.818 | 0.0387 | 0.0996 | 0.0053 | -0.0693 [-0.1118, -0.0347] | -0.0896 [-0.1522, -0.0403] | -0.0820 (0/5) | — | G3 G4 G5 G6 G7 G8 | robustness test (no training) |
| P7-L1 | confirmation | 0.4129 ± 0.012 | 0.5424 | 0.452 | 0.741 | 0.0260 | 0.1137 | 0.0035 | -0.0770 [-0.1203, -0.0368] | -0.0982 [-0.1632, -0.0447] | -0.0913 (0/5) | — | G3 G4 G5 G6 G7 G8 | robustness test (no training) |
| P7-L2 inv | selection | 0.5201 ± 0.001 | 0.6119 | 0.655 | 0.861 | 0.0557 | 0.0636 | 0.0056 | +0.0241 [-0.0496, +0.0603] | -0.0364 [-0.0681, -0.0076] | -0.0219 (1/5) | — | G3 G5 G6 G7 G8 | robustness test (no training) |
| P7-L2 inv | confirmation | 0.5118 ± 0.025 | 0.6077 | 0.614 | 0.841 | 0.0445 | 0.0706 | 0.0036 | +0.0219 [-0.0420, +0.0481] | -0.0329 [-0.0624, -0.0053] | -0.0229 (1/5) | — | G3 G5 G6 G7 G8 | robustness test (no training) |
| P7-L2 x0.5 | selection | 0.4979 ± 0.001 | 0.6408 | 0.586 | 0.829 | 0.0406 | 0.0383 | 0.0093 | +0.0020 [-0.0203, +0.0175] | -0.0074 [-0.0303, +0.0108] | -0.0098 (2/5) | — | G3 G6 | robustness test (no training) |
| P7-L2 x0.5 | confirmation | 0.4956 ± 0.011 | 0.6314 | 0.549 | 0.789 | 0.0312 | 0.0431 | 0.0050 | +0.0057 [-0.0291, +0.0242] | -0.0092 [-0.0480, +0.0151] | -0.0152 (2/5) | — | G3 G6 G8 | robustness test (no training) |
| P7-L2 x2 | selection | 0.4716 ± 0.004 | 0.6254 | 0.515 | 0.859 | 0.0338 | 0.0402 | 0.1384 | -0.0243 [-0.0465, -0.0037] | -0.0228 [-0.0496, -0.0008] | -0.0206 (2/5) | — | G3 G4 G5 G6 G7 G8 | robustness test (no training) |
| P7-L2 x2 | confirmation | 0.4678 ± 0.008 | 0.6210 | 0.482 | 0.862 | 0.0295 | 0.0465 | 0.1233 | -0.0221 [-0.0452, +0.0027] | -0.0197 [-0.0466, +0.0084] | -0.0142 (2/5) | — | G3 G4 G5 G7 G8 | robustness test (no training) |

### Per-class precision / recall and runtime (seed means; runtime = training s per fold on the GPU, inference ms per beat on the desktop CPU, batched)

| Experiment | Seeds | N P | N R | S P | S R | V P | V R | F P | F R | Train s/fold | Infer ms/beat | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P6-T2 (reference) | selection | 0.992 | 0.896 | 0.205 | 0.565 | 0.587 | 0.874 | 0.025 | 0.085 | 39.5 | 0.115 | 48085 |
| P6-T2 (reference) | confirmation | 0.991 | 0.904 | 0.218 | 0.528 | 0.551 | 0.852 | 0.026 | 0.066 | 38.2 | 0.114 | 48085 |
| P7-H0 | selection | 0.981 | 0.819 | 0.153 | 0.453 | 0.392 | 0.876 | 0.009 | 0.033 | 41.3 | 0.094 | 47317 |
| P7-H0 | confirmation | 0.984 | 0.834 | 0.158 | 0.423 | 0.429 | 0.875 | 0.007 | 0.030 | 40.2 | 0.075 | 47317 |
| P7-SW | selection | 0.988 | 0.907 | 0.196 | 0.572 | 0.642 | 0.869 | 0.033 | 0.085 | — | — | — |
| P7-SW | confirmation | 0.988 | 0.914 | 0.211 | 0.527 | 0.614 | 0.874 | 0.034 | 0.066 | — | — | — |
| P7-D1 | selection | 0.991 | 0.894 | 0.216 | 0.593 | 0.592 | 0.881 | 0.027 | 0.096 | 45.2 | 0.204 | 48213 |
| P7-C2 | selection | 0.989 | 0.865 | 0.139 | 0.460 | 0.499 | 0.716 | 0.005 | 0.027 | 35.2 | 0.076 | 48085 |
| P7-L1 | selection | 0.990 | 0.856 | 0.174 | 0.487 | 0.361 | 0.818 | 0.038 | 0.026 | — | — | — |
| P7-L1 | confirmation | 0.990 | 0.856 | 0.191 | 0.452 | 0.314 | 0.741 | 0.030 | 0.021 | — | — | — |
| P7-L2 inv | selection | 0.990 | 0.875 | 0.180 | 0.655 | 0.490 | 0.861 | 0.249 | 0.251 | — | — | — |
| P7-L2 inv | confirmation | 0.989 | 0.881 | 0.197 | 0.614 | 0.459 | 0.841 | 0.262 | 0.203 | — | — | — |
| P7-L2 x0.5 | selection | 0.990 | 0.911 | 0.195 | 0.586 | 0.579 | 0.829 | 0.064 | 0.077 | — | — | — |
| P7-L2 x0.5 | confirmation | 0.989 | 0.919 | 0.207 | 0.549 | 0.540 | 0.789 | 0.109 | 0.077 | — | — | — |
| P7-L2 x2 | selection | 0.992 | 0.787 | 0.226 | 0.515 | 0.569 | 0.859 | 0.005 | 0.093 | — | — | — |
| P7-L2 x2 | confirmation | 0.991 | 0.800 | 0.235 | 0.482 | 0.539 | 0.862 | 0.004 | 0.065 | — | — | — |

### Where the switch acts (P7-SW = P7-H0 on these beats, = P6-T2 elsewhere)

| Seeds | Beats | Model | Macro F1 N,S,V | S recall | V recall | V precision | N→S | N→V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| selection | invalid-template beats (6,541) | P6-T2 | 0.468 | 0.070 | 0.908 | 0.513 | 0.006 | 0.288 |
| selection | invalid-template beats (6,541) | P7-H0 = P7-SW here | 0.520 | 0.147 | 0.897 | 0.606 | 0.046 | 0.202 |
| selection | record-start beats before the first valid template (438) | P6-T2 | — | — | 0.687 | 0.291 | 0.012 | 0.286 |
| selection | record-start beats before the first valid template (438) | P7-H0 = P7-SW here | — | — | 0.848 | 0.436 | 0.049 | 0.186 |
| confirmation | invalid-template beats (6,541) | P6-T2 | 0.468 | 0.158 | 0.846 | 0.482 | 0.005 | 0.309 |
| confirmation | invalid-template beats (6,541) | P7-H0 = P7-SW here | 0.521 | 0.140 | 0.894 | 0.598 | 0.044 | 0.206 |
| confirmation | record-start beats before the first valid template (438) | P6-T2 | — | — | 0.475 | 0.210 | 0.010 | 0.311 |
| confirmation | record-start beats before the first valid template (438) | P7-H0 = P7-SW here | — | — | 0.773 | 0.433 | 0.035 | 0.170 |

### Lead, polarity and gain sensitivity of the trained P6-T2 fold models (no retraining; Δ vs P6-T2 on MLII)

| Input | Seeds | Δ supported macro F1 | Δ macro F1 N,S,V [95 % CI] | Δ F1 N / S / V | N→V | N→F | F precision | Worst patient change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| second channel (V1; V5 in 114; V4 in 124) | selection | -0.0693 | -0.0896 [-0.1522, -0.0403] | -0.023 / -0.044 / -0.201 | 0.100 | 0.005 | 0.038 | 116 V -0.94 |
| second channel (V1; V5 in 114; V4 in 124) | confirmation | -0.0770 | -0.0982 [-0.1632, -0.0447] | -0.027 / -0.040 / -0.228 | 0.114 | 0.004 | 0.030 | 116 V -0.95 |
| MLII x -1 (polarity inverted) | selection | +0.0241 | -0.0364 [-0.0681, -0.0076] | -0.013 / -0.018 / -0.078 | 0.064 | 0.006 | 0.249 | 205 V -0.43 |
| MLII x -1 (polarity inverted) | confirmation | +0.0219 | -0.0329 [-0.0624, -0.0053] | -0.013 / -0.010 / -0.075 | 0.071 | 0.004 | 0.262 | 205 V -0.41 |
| MLII x 0.5 (gain error) | selection | +0.0020 | -0.0074 [-0.0303, +0.0108] | +0.007 / -0.009 / -0.021 | 0.038 | 0.009 | 0.064 | 106 V -0.22 |
| MLII x 0.5 (gain error) | confirmation | +0.0057 | -0.0092 [-0.0480, +0.0151] | +0.008 / -0.008 / -0.028 | 0.043 | 0.005 | 0.109 | 106 V -0.39 |
| MLII x 2 (gain error) | selection | -0.0243 | -0.0228 [-0.0496, -0.0008] | -0.064 / +0.013 / -0.018 | 0.040 | 0.138 | 0.005 | 215 V -0.35 |
| MLII x 2 (gain error) | confirmation | -0.0221 | -0.0197 [-0.0466, +0.0084] | -0.060 / +0.007 / -0.006 | 0.046 | 0.123 | 0.004 | 215 V -0.35 |

### D: where P6-T2 misses S and V beats (confirmation seeds; share = share of all missed beats of the class)

| Class | Context | Beats | Recall | Share of misses |
|---|---:|---:|---:|---:|
| S | rhythm (N | 546 | 0.673 | 38 % |
| S | rhythm (SVTA | 398 | 0.395 | 51 % |
| S | rhythm (NOD | 31 | 0.000 | 7 % |
| S | rhythm (AFIB | 21 | 0.079 | 4 % |
| S | rhythm (B | 1 | 0.000 | 0 % |
| S | rhythm (T | 1 | 1.000 | 0 % |
| S | prematurity: late (>1.15) | 4 | 0.000 | 1 % |
| S | prematurity: on time (0.85-1.15) | 327 | 0.254 | 52 % |
| S | prematurity: premature (<0.85 x baseline) | 667 | 0.666 | 47 % |
| S | run: couplet | 122 | 0.511 | 13 % |
| S | run: isolated | 443 | 0.685 | 30 % |
| S | run: run of >=3 | 433 | 0.373 | 58 % |
| S | template: invalid | 95 | 0.158 | 17 % |
| S | template: valid | 903 | 0.567 | 83 % |
| S | patient 209 | 383 | 0.453 | 44 % |
| S | patient 201_202 | 183 | 0.302 | 27 % |
| S | patient 207 | 106 | 0.321 | 15 % |
| S | patient 124 | 31 | 0.065 | 6 % |
| S | patient 220 | 94 | 0.894 | 2 % |
| V | rhythm (N | 1861 | 0.909 | 30 % |
| V | rhythm (B | 685 | 0.792 | 25 % |
| V | rhythm (T | 436 | 0.949 | 4 % |
| V | rhythm (VT | 323 | 0.596 | 23 % |
| V | rhythm (AFIB | 302 | 0.987 | 1 % |
| V | rhythm (IVR | 134 | 0.286 | 17 % |
| V | rhythm (AFL | 63 | 1.000 | 0 % |
| V | rhythm (NOD | 2 | 1.000 | 0 % |
| V | rhythm (SVTA | 1 | 1.000 | 0 % |
| V | prematurity: late (>1.15) | 51 | 0.170 | 8 % |
| V | prematurity: on time (0.85-1.15) | 1085 | 0.791 | 40 % |
| V | prematurity: premature (<0.85 x baseline) | 2671 | 0.889 | 52 % |
| V | run: couplet | 786 | 0.877 | 17 % |
| V | run: isolated | 2564 | 0.905 | 43 % |
| V | run: run of >=3 | 457 | 0.505 | 40 % |
| V | template: invalid | 1804 | 0.846 | 49 % |
| V | template: valid | 2003 | 0.857 | 51 % |
| V | patient 207 | 210 | 0.114 | 33 % |
| V | patient 223 | 473 | 0.645 | 30 % |
| V | patient 106 | 520 | 0.753 | 23 % |
| V | patient 215 | 164 | 0.807 | 6 % |
| V | patient 203 | 444 | 0.978 | 2 % |

### D: where P6-T2 raises false S and V alarms (confirmation seeds)

| Error | Context | Normal beats | Rate | Share of false alarms |
|---|---:|---:|---:|---:|
| N→S | rhythm (N | 41136 | 0.021 | 58 % |
| N→S | rhythm (AFIB | 3877 | 0.151 | 38 % |
| N→S | rhythm (PREX | 915 | 0.009 | 0 % |
| N→S | rhythm (T | 739 | 0.008 | 0 % |
| N→S | rhythm (B | 626 | 0.002 | 0 % |
| N→S | rhythm (AFL | 577 | 0.065 | 2 % |
| N→S | patient 201_202 |  |  | 36 % |
| N→S | patient 215 |  |  | 14 % |
| N→S | patient 230 |  |  | 14 % |
| N→S | patient 108 |  |  | 10 % |
| N→S | patient 208 |  |  | 7 % |
| N→V | rhythm (N | 41136 | 0.018 | 36 % |
| N→V | rhythm (AFIB | 3877 | 0.173 | 32 % |
| N→V | rhythm (PREX | 915 | 0.471 | 20 % |
| N→V | rhythm (T | 739 | 0.051 | 2 % |
| N→V | rhythm (B | 626 | 0.004 | 0 % |
| N→V | rhythm (AFL | 577 | 0.338 | 9 % |
| N→V | patient 203 |  |  | 36 % |
| N→V | patient 230 |  |  | 30 % |
| N→V | patient 108 |  |  | 13 % |
| N→V | patient 201_202 |  |  | 7 % |
| N→V | patient 208 |  |  | 7 % |

### P7-D1 targeted check (selection seeds): share of beats called S

| Beats | Count | P6-T2 | P7-D1 |
|---|---:|---:|---:|
| S beats at run position >= 10 | 270 | 0.291 | 0.380 |
| S beats at run position 1-9 | 197 | 0.599 | 0.626 |
| isolated / first S beats | 531 | 0.691 | 0.689 |
| S beats in (SVTA | 398 | 0.457 | 0.530 |
| N beats in (AFIB | 3877 | 0.147 | 0.165 |
| N beats in (AFL | 577 | 0.056 | 0.127 |
| N beats in (N | 41136 | 0.030 | 0.028 |

### E: model size and cost

| Quantity | Value |
|---|---:|
| Parameters (one member) | 48,085 |
| Weights float32 / int8 (one member) | 188 KiB / ≈ 47 KiB |
| Multiply-accumulates per beat (one member) | 0.89 M |
| Final P6-T2 = mean of 3 seed members | 563 KiB float32, 2.67 M MAC per beat |
| Largest activation (one member) | 3,456 values = 13.5 KiB float32 |
| Template history (20 beats × 216 samples) | 4,320 values = 16.9 KiB float32 |
| Inputs per beat | 216-sample window at 360 Hz (−250 … +350 ms) + 28 side features |
| Desktop CPU, 1 thread, batch 1 (i7-12700H) | 0.86 ms per beat per member (NOT an ESP32 figure) |
| Template v3 update, this Python code (desktop) | 0.29 ms per beat (NOT an ESP32 figure) |
