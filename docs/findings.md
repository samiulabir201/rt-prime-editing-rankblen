# Analysis Findings

## Dataset facts

- 57 experimentally tested RTs.
- 21 active, 36 inactive.
- 7 evolutionary families.
- Retroviral RTs carry most active examples, so naive models can learn family rather than function.
- Phase 1 public `test.csv` overlaps the training RTs by name/sequence, so direct identity-matching approaches can produce artificially perfect leaderboard scores.

## Main investigation conclusions

### 1. FoldSeek is the strongest validated signal

FoldSeek structural-similarity features dominated LOFO validation. The cleanest conservative model was a regularized logistic regression over FoldSeek features, especially with `foldseek_best_fident` removed.

### 2. Raw ESM embeddings are risky

ESM embeddings cluster strongly by evolutionary family. Low-dimensional PCA can improve public Phase 1 rank behavior, but raw/high-dimensional ESM is not trusted for Phase 2 generalization.

### 3. Broad raw PDB descriptors did not improve generalization

Raw PDB compactness/contact descriptors were diagnostically useful but generally degraded LOFO performance when added broadly to FoldSeek features. Local YXDD geometry was biologically interesting but not stable enough to include by default.

### 4. Retron is the main failure mode

Models often struggled on active Retron RTs. Tree models helped Retron in some folds but tended to reduce global stability. We therefore do not special-case `rt_family` or train a Retron-specific model.

### 5. Efficiency ranking matters for public score

Pure activity probabilities underperformed on Phase 1 public leaderboard. Blending an activity classifier with an efficiency/ranking regressor improved non-direct-leakage public performance.

## Final selected approach

The final code uses a leakage-safe activity + efficiency rank blend:

```text
score = 0.55 * rank(P(active)) + 0.45 * rank(predicted_efficiency)
```

with strict LOFO diagnostics and fold-local ESM PCA in validation.

## Leakage policy

The final code does not use:

- `rt_name` as a model feature.
- `sequence` as a model feature.
- `rt_family` as a model feature.
- `active` or `pe_efficiency_pct` as model inputs.
- train/test identity matching.
- train label copy to test rows.

`rt_family` is used only for LOFO fold assignment.
