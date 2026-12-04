# Entry 11: buffer length, warm-up and carried state

Kappa means over paired seed-folds. delta = causal minus control.

## TCN, Sleep-EDF-78

15 paired folds.

| Protocol | Causal | Control | delta |
|---|---:|---:|---:|
| hist110 | 0.7003 | 0.6862 | +0.0141 |
| hist90 | 0.6994 | 0.6929 | +0.0065 |
| hist60 | 0.6967 | 0.6946 | +0.0021 |
| hist30 | 0.6900 | 0.6937 | -0.0036 |
| newest60 | 0.6768 | 0.6797 | -0.0029 |
| newest90 | 0.6939 | 0.6904 | +0.0035 |
| tiled60 | 0.6322 | 0.6756 | -0.0434 |
| tiled90 | 0.6532 | 0.6860 | -0.0328 |
| tiled120 | 0.6645 | 0.6894 | -0.0249 |

## GRU, Sleep-EDF-78

15 paired folds.

| Protocol | Causal | Control | delta |
|---|---:|---:|---:|
| hist110 | 0.6998 | 0.6991 | +0.0008 |
| hist90 | 0.6987 | 0.7072 | -0.0085 |
| hist60 | 0.6957 | 0.7080 | -0.0123 |
| hist30 | 0.6892 | 0.7052 | -0.0160 |
| newest60 | 0.6758 | 0.6888 | -0.0130 |
| newest90 | 0.6926 | 0.7019 | -0.0093 |
| tiled60 | 0.6308 | 0.6829 | -0.0521 |
| tiled90 | 0.6518 | 0.6947 | -0.0430 |
| tiled120 | 0.6634 | 0.7018 | -0.0384 |
| carried | 0.6861 |  |  |
| wholenight |  | 0.6781 |  |

### C1

- C1: **failed**. carried minus hist90 (causal) -0.0126, excess against carried +0.0173 (entry 8: +0.0299)

## TCN, DOD-H

15 paired folds.

| Protocol | Causal | Control | delta |
|---|---:|---:|---:|
| hist110 | 0.6660 | 0.6610 | +0.0050 |
| hist90 | 0.6669 | 0.6705 | -0.0036 |
| hist60 | 0.6658 | 0.6728 | -0.0070 |
| hist30 | 0.6631 | 0.6718 | -0.0087 |
| newest60 | 0.6527 | 0.6630 | -0.0103 |
| newest90 | 0.6661 | 0.6720 | -0.0059 |
| tiled60 | 0.5978 | 0.6534 | -0.0556 |
| tiled90 | 0.6230 | 0.6638 | -0.0408 |
| tiled120 | 0.6323 | 0.6652 | -0.0329 |

## TinySleepNet, Sleep-EDF-78

15 paired folds.

| Protocol | Causal | Control | delta |
|---|---:|---:|---:|
| hist110 | 0.6996 | 0.6926 | +0.0070 |
| hist90 | 0.6982 | 0.6997 | -0.0015 |
| hist60 | 0.6951 | 0.7007 | -0.0055 |
| hist30 | 0.6883 | 0.6997 | -0.0114 |
| newest60 | 0.6748 | 0.6782 | -0.0035 |
| newest90 | 0.6919 | 0.6930 | -0.0011 |
| tiled60 | 0.6310 | 0.6713 | -0.0404 |
| tiled90 | 0.6516 | 0.6864 | -0.0349 |
| tiled120 | 0.6630 | 0.6942 | -0.0313 |

## TinySleepNet, DOD-H

15 paired folds.

| Protocol | Causal | Control | delta |
|---|---:|---:|---:|
| hist110 | 0.7146 | 0.6909 | +0.0237 |
| hist90 | 0.7135 | 0.7022 | +0.0114 |
| hist60 | 0.7098 | 0.7020 | +0.0077 |
| hist30 | 0.7049 | 0.7015 | +0.0035 |
| newest60 | 0.6893 | 0.6832 | +0.0061 |
| newest90 | 0.7068 | 0.6978 | +0.0090 |
| tiled60 | 0.6303 | 0.6714 | -0.0410 |
| tiled90 | 0.6591 | 0.6864 | -0.0273 |
| tiled120 | 0.6703 | 0.6931 | -0.0228 |

## Predictions

- B1: **held**. TCN, Sleep-EDF-78: largest rise -0.0009; GRU, Sleep-EDF-78: largest rise -0.0011; TCN, DOD-H: largest rise +0.0009; TinySleepNet, Sleep-EDF-78: largest rise -0.0014; TinySleepNet, DOD-H: largest rise -0.0011
- B2: **held**. TCN, Sleep-EDF-78: hist60 -0.0026, hist30 -0.0093, gap closed 73%; GRU, Sleep-EDF-78: hist60 -0.0030, hist30 -0.0095, gap closed 73%; TCN, DOD-H: hist60 -0.0011, hist30 -0.0038, gap closed 89%; TinySleepNet, Sleep-EDF-78: hist60 -0.0031, hist30 -0.0099, gap closed 72%; TinySleepNet, DOD-H: hist60 -0.0038, hist30 -0.0086, gap closed 80%
- B3: **failed**. TCN, Sleep-EDF-78: excess 60/90/120 = +0.0405 / +0.0363 / +0.0314, excess60 p(t) 1.97e-10, p(sign) 6.1e-05; GRU, Sleep-EDF-78: excess 60/90/120 = +0.0391 / +0.0337 / +0.0299, excess60 p(t) 4.94e-09, p(sign) 6.1e-05; TCN, DOD-H: excess 60/90/120 = +0.0453 / +0.0349 / +0.0293, excess60 p(t) 1.62e-05, p(sign) 6.1e-05; TinySleepNet, Sleep-EDF-78: excess 60/90/120 = +0.0369 / +0.0338 / +0.0297, excess60 p(t) 1.38e-07, p(sign) 6.1e-05; TinySleepNet, DOD-H: excess 60/90/120 = +0.0472 / +0.0363 / +0.0342, excess60 p(t) 1.69e-10, p(sign) 6.1e-05
- B4: **held**. TCN, Sleep-EDF-78: delta moves -0.0094 (60 s), -0.0030 (90 s); GRU, Sleep-EDF-78: delta moves -0.0045 (60 s), -0.0008 (90 s); TCN, DOD-H: delta moves -0.0067 (60 s), -0.0022 (90 s); TinySleepNet, Sleep-EDF-78: delta moves -0.0020 (60 s), +0.0004 (90 s); TinySleepNet, DOD-H: delta moves -0.0052 (60 s), -0.0024 (90 s)
