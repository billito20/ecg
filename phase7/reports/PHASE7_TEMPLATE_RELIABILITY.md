# Phase 7 (round 2) — template reliability and fallback behaviour

**Scope.**
- MIT-BIH development patients only: 22 patients, 53,111 beats, 5 patient-grouped folds. Protocol:
  `phase7/PREREGISTRATION.md`, Amendment 2.
- Template validity is computed from earlier beats only. The fallback rules read nothing after the beat being
  classified (test: `tests/test_phase7.py::test_template_validity_at_beat_k_ignores_beat_k_and_later`).
- Unless stated, figures are P6-T2 on the confirmation seeds 3/4/5. Generated tables: `phase7/results/round2_tables.md`
  and CSVs in `phase7/results/`. Figures: `phase7/figures/round2_template_reliability.png` and
  `round2_fallback_tradeoff.png`.

## 1. How often is the template unusable, and for how long?

| Template | Valid beats | Invalid stretches | Stretch length (beats): median / mean / p90 / max | Stretch length (s): median / p90 | First valid template after record start (median; max) |
|---|---:|---:|---:|---:|---:|
| v2 (E602) | 92.3 % | 72 | 25.5 / 52 / 129 / 349 | 19.5 / 111 | 9 beats, 8.1 s; max 92 s |
| quarantine (P6-T2) | 87.7 % | 85 | 26 / 72 / 184 / 471 | 19.9 / 143 | 10 beats, 9.0 s; max 97 s |

- **Recovery.** A stretch ends when the template becomes valid again. Typical recovery takes about 20 s, but 10 % of
  quarantine stretches last more than about 2.4 minutes (143 s).
- **On a device**, every power-up, electrode movement or long ectopic run starts such a stretch.
- **The cost is concentrated.** Quarantine leaves the template valid only 29.7 % of the time in record 203, 50.5 % in
  208 and 56.1 % in 106; 223, 207 and 201/202 are at 82–87 %. The other 16 patients are at or above 89 %.

## 2. Invalid stretches are not random — they sit in ectopic segments

| Window (P6-T2, confirmation seeds) | Beats | V share | N→V | N→S | V recall | S recall | Macro F1 N,S,V |
|---|---:|---:|---:|---:|---:|---:|---:|
| Record start (before the first valid template) | 438 | 15.1 % | **0.311** | 0.010 | 0.475 | — | — |
| 10 valid beats **before** a stretch | 850 | 23.2 % | **0.130** | **0.153** | 0.778 | 0.158 | 0.513 |
| **During** the stretch | 6,103 | 28.5 % | **0.309** | 0.005 | 0.860 | 0.158 | 0.476 |
| First 10 beats **after** recovery | 830 | 11.7 % | 0.021 | 0.080 | 0.866 | 0.302 | 0.621 |
| All other valid beats | 44,890 | 3.8 % | 0.015 | 0.032 | 0.865 | 0.593 | 0.683 |

E602 shows the same pattern: N→V is 0.247 at record start, 0.209 before, 0.273 during, 0.079 after and 0.020 in
steady state.

- **Invalidity marks context.**
  - Stretches contain 7.5 times the V share of steady segments.
  - 47 % of all V beats occur while the quarantine template is invalid: 74 % of V beats in 203, 78 % in 106, 59 % in
    208.
- **The ten valid beats before a stretch are already unsafe:** N→V 0.13 and N→S 0.15. The template is still "valid"
  but is about to fail. A validity flag alone cannot announce this.
- **The model recovers almost at once:** N→V 0.021 in the 10 beats after recovery.
- **Template dependence is a context effect as well as a missing-input effect.** With the template removed, the model
  reads "invalid template" as a hint of V and calls 31 % of normal beats V.

## 3. Fallback strategies (all causal; abstained beats kept in every denominator)

| Strategy | Δ supported macro F1 vs P6-T2: confirmation [95 % CI]; Holm p | Δ: selection [95 % CI] | N→V overall (conf.) | N→V during stretches (conf.) | V recall (conf.) | Answered | Decision (pre-registered rule) |
|---|---:|---:|---:|---:|---:|---:|---|
| P6-T2 (no fallback) | — | — | 0.0438 | 0.309 | 0.852 | 100 % | reference |
| **FB-RR**: invalid → causal RR-only model | **+0.0179 [+0.0063, +0.0358]; 0.028** | +0.0130 [+0.0053, +0.0229]; fails G6 | **0.0308** | **0.175** | 0.859 | 100 % | **retain as experimental** (passes every gate on confirmation; fails G6 on selection: V recall −0.029) |
| FB-CONF: confidence-weighted blend with RR + waveform | +0.0140 [−0.0094, +0.0396]; 0.562 | +0.0081 [−0.0116, +0.0311]; fails G3 | 0.0372 | 0.209 | 0.882 | 100 % | retain as experimental (positive on both groups, interval includes 0) |
| FB-RRWF (= P7-SW, round 1): invalid → RR + waveform | +0.0141 [−0.0027, +0.0286] | +0.0099 [−0.0066, +0.0255]; fails G3 | 0.0342 | 0.209 | 0.874 | 100 % | retain as experimental (unchanged from round 1) |
| FB-WF: invalid → waveform-only CNN | +0.0059 [−0.0181, +0.0283]; 0.655 | −0.0015; fails G3, G4, G5 | 0.0414 | 0.286 | 0.887 | 100 % | **reject** (no gain; N→S +0.009) |
| ABST-1: invalid → abstain | −0.0323 [−0.0627, +0.0073] | −0.0386 | 0.0151 | — | **0.451** | 87.7 % | **reject as a default**: 47 % of all V beats go unanswered |
| ABST-2: invalid → RR + waveform unless max p < 0.5, then abstain | +0.0177 [+0.0032, +0.0308] | +0.0131 [−0.0025, +0.0275] | 0.0318 | — | 0.869 | 99.2 % | retain as experimental (descriptive only; behaves like FB-RRWF with 0.8 % abstention) |
| FB-E602 (secondary): E602 + RR + waveform fallback | vs E602: +0.0137 [+0.0036, +0.0246] | +0.0096 [+0.0000, +0.0205]; fails G3 | 0.0301 | — | 0.833 | 100 % | secondary: the fallback idea also helps E602 |

**Reading the table.**
- **No strategy is promoted.** FB-RR comes closest: on the confirmation seeds its interval excludes zero, the
  Holm-adjusted p is 0.028 and it passes all six gates. On the selection seeds it fails the V-protection gate (V
  recall −0.029), and the pre-registered rule needs both seed groups.
- **Why the RR-only fallback beats the morphology fallbacks.**
  - Inside invalid stretches the waveform is often unusual. A waveform-only fallback therefore calls many normal
    beats V (N→V 0.29) and S (N→S 0.09).
  - RR-only cannot over-react to unusual morphology. It halves the false V at record start (0.311 → 0.101) and cuts
    them during stretches (0.309 → 0.175).
  - The price is fewer ventricular beats detected on the selection seeds.
- **The confidence blend's soft weighting has a side effect.** Right after recovery the template's confidence is still
  low, so the blend keeps leaning on the template-free model and false V rise in the "after" window (0.021 → 0.098).
- **Abstention trades V detection for quiet.** Abstaining on every invalid beat removes two thirds of false V, but
  only because it stops answering for almost half (47 %) of all V beats. A device that abstains must say so explicitly ("signal
  context not assessable"), and must never report "normal".

**Patient heterogeneity.** No fallback is best everywhere (P6-T2 → strategy, N→V on invalid beats):

| Patient | P6-T2 | FB-RR | FB-RRWF | FB-WF |
|---|---:|---:|---:|---:|
| 208 | 0.185 | 0.052 | 0.000 | 0.005 |
| 108 | 0.785 | **0.005** | 0.208 | 0.438 |
| 230 | 0.612 | **0.000** | 0.006 | 0.037 |
| 201/202 | 0.340 | 0.241 | **0.006** | 0.002 |
| 203 | 0.400 | **0.326** | 0.469 | 0.619 |
| 207 | 0.253 | **0.072** | 0.278 | 0.389 |

## 4. What this means for behaviour when patient-relative information is unavailable

1. **Patient-relative information becomes unsafe in three situations:** at record start (about the first 10 beats,
   ≈ 9 s), during invalid stretches, and in the ten beats *before* a stretch.
   - Because of the last one, validity alone is too late a signal. A causal early-warning cue is needed, for example
     a rising rejection count or a premature-run counter. **Not tested yet.**
2. **When the template is invalid, the safest tested behaviour is to classify with causal RR information only.**
   - FB-RR is the best on false V and the best overall, but it is not yet demonstrated: it fails V protection on one
     seed group.
   - Morphology-based fallbacks repeat the morphology model's mistakes.
3. **Abstention should not be the default.** If it is used, it must be reported as unassessable beats, with
   abstained beats kept in every denominator.
4. **The template recovers in about 20 s (median) but sometimes takes minutes.** Real-time use must expect long
   fallback periods.

## 5. Limitations

- **The same 22 development patients**, already used for selection since Phase 2.
- **Previously seen results.** P6-T2, E602 and the RR + waveform model were already examined in round 1. Only RR-only,
  waveform-only and the new rules are new.
- **Expert beat positions.** A real-time detector would add its own invalid periods.
- **Not a measured AD8232 behaviour.** Recovery times are MIT-BIH Holter numbers, not measurements on the device.
