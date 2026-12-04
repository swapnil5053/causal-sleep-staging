# Entry 12: a trained 300 s buffer

Sleep-EDF-78 TCN, both arms, seeds 42/43/44, five folds, the same subjects and folds as the
120 s runs. Kappa is pooled over the held-out seconds of each fold, from the saved per-second
predictions. Nadeau-Bengio corrected t (factor 1/15 + 1/4, 95% intervals) and exact sign test.
Per-fold values are in per_fold_kappa.json.

| Buffer | Causal tiled | Control tiled | Causal streaming | Control streaming |
|---|---:|---:|---:|---:|
| 120 s | 0.6649 | 0.6898 | 0.6998 | 0.6934 |
| 300 s | 0.6804 | 0.6764 | 0.6975 | 0.6750 |

| Buffer | Tiled delta | Streaming delta [95%] | Tiling excess [95%] | Excess > 0 |
|---|---:|---|---|---:|
| 120 s | -0.0249 | +0.0065 [-0.0123, +0.0252], p 0.47 | +0.0314 [+0.0260, +0.0367] | 15/15 |
| 300 s | +0.0040 | +0.0225 [-0.0097, +0.0547], p 0.16 | +0.0185 [+0.0123, +0.0247] | 15/15 |

excess300 minus excess120: -0.0129 [-0.0207, -0.0050], t p 0.0033, sign p 0.00098 (14 of 15
folds smaller at 300 s).

Equivalence of the 300 s streaming arms at plus or minus 0.03: 98% interval [-0.0169, +0.0619],
not reached.
