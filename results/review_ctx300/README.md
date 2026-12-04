# A trained 300 s buffer

This run exists because of the ICASSP 2027 reviews. Reviewer A5E0 asked whether the protocol
excess is a property of the 120 s buffer. We registered the prediction in the decision log of the
companion evaluation repository (entry 12) before training: if the excess comes from the cold
positions at the start of each tile, it should shrink when they fall from a quarter of the buffer
to a tenth.

Both arms of the convolutional model were retrained at 300 s on Sleep-EDF-78, seeds 42, 43 and 44,
on the same five folds as the 120 s runs. `report.md` holds the tables and `per_fold_kappa.json`
the per-fold values behind them.

What came out:

- The excess falls from +0.0314 at 120 s to +0.0185 at 300 s (95% CI +0.0123 to +0.0247). The
  drop is -0.0129 (95% CI -0.0207 to -0.0050, corrected t p 0.0033, sign p 0.00098).
- It stays positive in all 15 folds, so tiling still overstates the cost at 300 s.
- The streaming difference is +0.0225 (95% CI -0.0097 to +0.0547) and is unresolved. The two
  arms are not shown equivalent within 0.03 at this buffer.
