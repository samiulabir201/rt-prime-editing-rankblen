# Model Card: RT Prime Editing Rank-Blend Model

## Intended use

Rank reverse transcriptase candidates by predicted prime-editing activity/efficiency, especially for Phase 1 experimentation without direct leakage.

## Inputs

- `train.csv`
- `test.csv`
- `sample_submission.csv`
- Optional `esm2_embeddings.npz`

## Outputs

- `submission.csv` with columns:
  - `rt_name`
  - `predicted_score`

## Model family

An ensemble of small-data models selected by LOFO diagnostics:

- balanced logistic regression
- linear SVM
- shallow ExtraTrees / RandomForest
- optional XGBoost / LightGBM / CatBoost if installed
- Ridge / ElasticNet / PLS / shallow tree regressors for efficiency ranking

## Validation

Leave-One-Family-Out cross-validation using `rt_family` as group labels. `rt_family` is not used as a feature.

## Known limitations

- Only 57 examples are available.
- Active examples are imbalanced and family-confounded.
- Public Phase 1 leaderboard contains train/test overlap, so public score may reward non-generalizing behavior.
- The rank-blend model is less Phase-2-conservative than FoldSeek-only logistic regression.

## Recommended use

Use this repository for reproducible Phase 1 non-direct-leakage modeling and analysis. For wet-lab Phase 2 generalization, compare this pipeline against the conservative FoldSeek-only logistic baseline.
