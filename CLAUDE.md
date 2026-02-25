# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains model configuration scripts for the [Numerai](https://numer.ai/) tournament — a hedge fund that crowdsources stock market predictions from data scientists using anonymized financial data. Each Python file in the root directory defines a distinct model variant that is submitted to the tournament weekly.

The models are built on the **shrubbery** library (`~/workspace/shrubbery`), which provides the ML pipeline infrastructure: data ingestion, training, ensemble combination, neutralization, and tournament submission. See shrubbery's own `CLAUDE.md` for its internals.

## Running Models

Models execute inside Docker via shrubbery's `run.py`:

```bash
# Run a single model
~/workspace/shrubbery/run.py -- run python again.py

# Run with retraining (instead of loading cached model from W&B)
~/workspace/shrubbery/run.py -- run python again.py --retrain

# Run headless (no TTY, e.g. from cron)
~/workspace/shrubbery/run.py --headless -- run python again.py
```

All models run automatically via cron (see `tournament.cron`) Tuesday-Saturday at 15:30 UTC. The cron job runs every `*.py` file in the repo.

There is no test suite or linting configured in this repository. Linting lives in shrubbery.

## Architecture

### Two-Stage Pipeline

Every model script follows the same pattern — a `NumeraiRunner` wrapping a scikit-learn `Pipeline` with two stages:

1. **Embedding stage** (`GenericEmbedder`): Augments features by concatenating outputs from one or more embedding techniques (GAN, Autoencoder, SOM, UMAP, TruncatedSVD)
2. **Ensemble stage** (`Ensembler`): Trains 12 base learners independently, then combines them via `SUM_AND_RANK` (sum predictions, then percentile-rank)

### Base Learners (inside every model)

| Name | Model | Notes |
|------|-------|-------|
| `lgb` | LightGBM | GPU, 30k estimators |
| `xgb` | XGBoost | CUDA, 30k estimators |
| `2xgb` | Pairwise XGBoost | Pairwise shuffling wrapper |
| `rf` | Random Forest (cuML) | Grid search over n_estimators, min_samples_leaf |
| `2rf` | Pairwise Random Forest | cuML with pairwise wrapper |
| `sv` | SVR (cuML) | Downsampled 10x due to memory |
| `tp` | TPOT | Genetic AutoML, 20 generations |
| `rn` | ResNet | PyTorch, residual blocks |
| `nn` | FNN | PyTorch feedforward |
| `2nn` | Pairwise FNN | Pairwise + FNN |
| `wd` | Wide & Deep | PyTorch |
| `fm` | Factorization Machines | MyFM, grid search over rank/priors |

Each learner is wrapped in `NumeraiBestGridSearchEstimator` (era-aware CV with embargo) or `NumeraiMetaEstimator` (direct neutralization wrapper).

### Model Variants — What Differs Between Files

The 8 model files share the same base learner ensemble but vary in three dimensions:

| File | Embedder(s) | Neutralization | Adversarial Downsampling |
|------|------------|----------------|--------------------------|
| `again.py` | GAN (Keras) | Inside ensemble | None |
| `against.py` | GAN + TruncatedSVD | Inside ensemble | None |
| `ails.py` | GAN + Autoencoder | Inside ensemble | None |
| `bail.py` | GAN (Keras) | **Outside** pipeline (`NumeraiNeutralization`) | None |
| `faint.py` | GAN (PyTorch: `GenerativeAdversarialNetworkEmbedder`) | Inside ensemble | None |
| `pain.py` | GAN + SOM | Inside ensemble | None |
| `rail.py` | GAN + 3x UMAP (5D, cosine) | Inside ensemble | None |
| `trail.py` | GAN (Keras) | **Outside** pipeline | **0.4 ratio** |

- **Inside ensemble**: Each base learner applies neutralization individually via `NumeraiMetaEstimator`
- **Outside pipeline**: `NumeraiNeutralization` wraps the entire Pipeline, neutralizing final ensemble output
- **Adversarial downsampling**: Trains XGBoost to distinguish train/validation eras, keeps only training samples most similar to validation

### Key Shared Configuration

- **Feature set**: `'small'` (alternatives like `'fncv3_features'` are commented out)
- **Targets**: Multi-target CV search across `['target', 'target_ralph_60', 'target_cyrusd_60']`
- **CV**: 3-fold `NumeraiTimeSeriesSplitter` with 12-era embargo
- **Scoring**: `PerEraSharpe` (per-era correlation Sharpe ratio)
- **Ensemble metric**: `PerEraSharpe` with `SUM_AND_RANK` combination
- **CV downsampling**: 10x for cross-validation, 1x for full training

### Data Flow

```
Numerai API → download parquet → decode int8 features (÷4.0 → float16)
→ [optional adversarial downsampling] → embedding augmentation
→ per-learner: CV target search → train with best target → predict
→ ensemble combination (sum + rank) → [optional neutralization]
→ submit predictions to Numerai API + diagnostics to W&B
```

### Workspace

The `workspace/` directory (gitignored) contains:
- `data/` — cached Numerai parquet files (SHA512-verified)
- `models/` — serialized trained models
- `predictions/` — generated prediction files
- `run_config.py` / `run_config.yaml` — serialized config snapshots

### Environment

Requires `.env` in shrubbery with: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`, `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`

## How to Add a New Model Variant

1. Copy an existing model file (e.g. `again.py`)
2. Change `numerai_model_id` to a unique name
3. Modify the embedder list, neutralization strategy, or adversarial downsampling ratio
4. The base learner ensemble can typically stay the same
5. The new file will be picked up automatically by the cron job

## Maintaining This File

This project is experimental and evolves frequently — model variants get added/removed, embedder strategies change, shared configuration drifts. When making changes that affect the architecture, model variant table, or shared defaults described above, update this CLAUDE.md to match. If the user's priorities shift (e.g. new scoring metrics, different feature sets, changed base learners), reflect those changes here so future sessions start with accurate context.

## README.md Is a Research Notebook

The `README.md` is not standard project documentation — it is a living collection of ideas, experiments to try, and research links covering: model architectures, AutoML tools, metrics priorities (Sharpe > Drawdown > MMC), feature selection strategies, ensembling approaches, hyperparameter ranges, and neutralization techniques.
