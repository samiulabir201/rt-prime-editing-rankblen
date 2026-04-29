# RT Prime Editing Rank-Blend Pipeline

Leakage-safe machine-learning pipeline for the [Retroviral Wall Challenge](https://kaggle.com/competitions/retroviral-challenge-predict) (Mandrake Bio / Kaggle): predicting reverse transcriptase (RT) prime-editing activity and ranking RTs by expected efficiency.

## Background

Prime editing is the most precise genome editing technology ever built. At its heart is a reverse transcriptase (RT) enzyme that determines whether an edit succeeds, how efficiently it works, and in which cell types. Today's prime editors use large MMLV-derived RTs (~700 amino acids) that are difficult to deliver therapeutically. Nature has evolved thousands of RTs across retroviruses, bacteria, and mobile genetic elements — only some will work for prime editing, and experimental screening takes months per round.

This repository addresses the **Retroviral Wall Challenge**, which asks: given an RT protein sequence and its computed biophysical properties, can you predict whether it will be active for prime editing and rank candidates by expected efficiency?

### Why this is hard

- **57 samples, 66 features, 7 evolutionary families.** Small-data regime by design — it mirrors real experimental biology.
- **Family confounding.** Retroviral RTs are mostly active (12/18); other families are mostly inactive. A model that learns "Retroviral → active" scores ~75% accuracy but has learned nothing generalizable.
- **Class imbalance.** 21 active vs 36 inactive. Predicting all-inactive gives 63% accuracy for free.

### Evaluation metric: CLS (Cross-Lineage Score)

CLS is the harmonic mean of PR-AUC and Weighted Spearman:

```
CLS = 2 × PR-AUC × WSpearman / (PR-AUC + WSpearman)
```

- **PR-AUC** — how well predicted scores separate active RTs from inactive ones (chosen over ROC-AUC because the dataset is imbalanced; random baseline ~0.37).
- **Weighted Spearman** — among the top-scoring RTs, are the best performers ranked highest? Each RT is weighted by its known efficiency (MMLV-RT at 41% has ~41× the weight of an inactive RT; random baseline ~0.000).
- Both components must be solved simultaneously. If either collapses to zero, CLS = 0.

### Competition links

- Kaggle: https://kaggle.com/competitions/retroviral-challenge-predict
- Challenge website: https://mandrakebio.com/retroviral-wall-challenge
- Reference paper: Doman et al. (2023)
- Code submission (required for Phase 2): https://mandrakebio.com/retroviral-wall-challenge

## Key principles

This pipeline is strictly leakage-safe for Phase 2 wet-lab generalization:

- No `rt_name` label lookup.
- No sequence label lookup.
- No train/test identity matching.
- No direct copying of `pe_efficiency_pct` from train to test.
- No `active`, `pe_efficiency_pct`, or `rt_family` as model input features.
- LOFO validation uses `rt_family` only as the fold/group assignment.
- ESM PCA is fit fold-locally during LOFO validation.

## Project layout

```text
rt-prime-editing-rankblend/
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   ├── esm2_embeddings.npz
│   ├── feature_dictionary.csv
│   ├── family_splits.csv
│   └── structures/
├── scripts/
│   ├── final_phase1_rankblend.py   ← main pipeline
│   └── investigate_data.py         ← EDA and diagnostics
├── docs/
│   ├── findings.md                 ← analysis conclusions
│   └── model_card.md               ← model documentation
├── notebooks/
│   └── phase1_nonleakage_rank_blend_pipeline.ipynb   ← Kaggle submission
├── outputs/                        ← gitignored; generated at runtime
├── DATA_NOTICE.md
├── LICENSE
├── requirements.txt
└── README.md
```

## Setup

Python 3.8 or higher is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`xgboost`, `lightgbm`, and `catboost` are optional. The pipeline runs without them and skips those model families gracefully if they are unavailable.

## Run analysis

```bash
python scripts/investigate_data.py --data-dir data --out-dir outputs/analysis
```

Writes dataset audits, family summaries, feature associations, missingness reports, and ESM nearest-neighbor diagnostics to `outputs/analysis/`.

## Run final pipeline

```bash
python scripts/final_phase1_rankblend.py --data-dir data --out-dir outputs/final
```

Primary output:

```text
outputs/final/submission.csv
```

Diagnostics:

```text
outputs/final/phase1_nonleakage_rankblend_diagnostics/
```

## Run notebook (Kaggle submission)

```bash
jupyter notebook notebooks/phase1_nonleakage_rank_blend_pipeline.ipynb
```

The notebook is the self-contained Kaggle submission artifact. It implements the same LOFO pipeline as the script and outputs a zipped `submission.csv` for upload.

## Useful runtime options

```bash
python scripts/final_phase1_rankblend.py \
  --data-dir data \
  --out-dir outputs/final \
  --phase1-mode cv_selected \
  --use-esm-pca true \
  --esm-n-components 5 \
  --final-test-strategy blend \
  --top-n-models 5
```

| Option | Values | Default | Description |
|---|---|---|---|
| `--phase1-mode` | `cv_selected`, `public_aggressive` | `cv_selected` | Ensemble selection scoring strategy |
| `--use-esm-pca` | `true`, `false` | `true` | Include ESM-2 PCA features |
| `--esm-n-components` | integer | `5` | Number of ESM PCA dimensions per fold |
| `--final-test-strategy` | `full_train`, `lofo_bagging`, `blend` | `blend` | How to combine full-train and LOFO-bagged test predictions |
| `--w-cls` | float | `0.55` | Weight on classification rank in blend score |
| `--w-reg` | float | `0.45` | Weight on efficiency rank in blend score |
| `--top-n-models` | integer | `5` | Number of top models to include in ensemble |

## Model summary

The final pipeline evaluates combinations of:

- **Feature sets:** FoldSeek-only, FoldSeek minus identity-like `foldseek_best_fident`, selected public-safe structural features, mechanistic/electrostatic/biophysical sets.
- **Classifiers:** logistic regression, linear SVM, shallow ExtraTrees/RandomForest, optional XGBoost/LightGBM/CatBoost.
- **Regressors:** Ridge, ElasticNet, shallow ExtraTrees/RandomForest, optional boosting regressors, PLS.
- **Score:** `0.55 × rank(P(active)) + 0.45 × rank(predicted_efficiency)` — chosen because pure activity probabilities underperform on Phase 1 CLS; efficiency ranking closes the Weighted Spearman gap.

The final test score is a rank-average of full-train and LOFO-bagged predictions (default `blend` strategy).

## Data notice

See [DATA_NOTICE.md](DATA_NOTICE.md) for information about the competition dataset included in `data/`.
