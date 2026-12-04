# Buffer length, warm-up and carried state

This analysis exists because of the ICASSP 2027 reviews. Reviewer A5E0 asked whether the protocol
excess depends on the 120 s buffer and on how much history a position has seen, and reviewer A31B
asked about warm-up. We registered the predictions in the decision log of the companion evaluation
repository (entry 11) before running anything, then scored the existing checkpoints. No model was
retrained.

`report.md` holds the tables. Each `.csv` holds the per-fold kappas for one model and dataset:
`s78-tcn`, `s78-gru` and `s78-tsn` are the convolutional, recurrent and TinySleepNet pairs on
Sleep-EDF-78, `dodh-tcn` and `dodh-tsn` the convolutional and TinySleepNet pairs on DOD-H.

What came out:

- Requiring 30 s of history before a position is scored recovers 72 to 89% of the causal arm's
  tiling loss. With 90 s the two arms are level.
- Shorter buffers make tiling overstate the cost more. The excess is +0.037 to +0.047 at 60 s and
  +0.034 to +0.036 at 90 s, against +0.029 to +0.034 at 120 s, and it is resolved in all five
  settings. The streaming difference moves by at most 0.009.
- One registered prediction missed on its range. We expected the 60 s excess to be at least
  +0.04 everywhere, and two settings came in at +0.0369 and +0.0391. The ordering held.
- Running the recurrent causal model over the whole night with carried state scored 0.6861,
  0.0126 below the rolling 90 s buffer. This was the opposite of what we predicted. Tiling still
  overstates the cost against carried state, by +0.0173 rather than +0.0299.
