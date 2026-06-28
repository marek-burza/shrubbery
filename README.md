# Numerai Models

This file provides guidance to user and coding agent when working with code in this repository.

## Project Overview

This repository contains model configuration scripts for the [Numerai](https://numer.ai/) tournament - a hedge fund that crowdsources stock market predictions from data scientists using anonymized financial data (the user can then stake on the predictions similarly to how it is done for [CrunchDAO](https://crunchdao.com/)). Each Python file in the root directory defines a distinct model variant that is submitted to the tournament weekly.

The models are built on the [`shrubbery`](https://github.com/altermarkive/shrubbery), which provides the ML pipeline infrastructure: data ingestion, training, ensemble combination, neutralization, and tournament submission. See `shrubbery`'s own README.md for its internals.

## Running Models

Models are executed by the user in a Docker container via shrubbery's `run.py`:

```bash
# Run model inference
run.py -- again.py

# Run model training
run.py -- again.py --retrain
```

Models are executed by the coding agent already inside the Docker container directly via `uv`:

```bash
# Run model inference
uv run python again.py

# Run model training
uv run python again.py --retrain
```

All models also run automatically via cron (see `tournament.cron`) Tuesday-Saturday at 15:30 UTC. The cron job runs every `*.py` file in the repo.

There is no test suite or linting configured in this repository. Linting lives only in `shrubbery`.

## Architecture

### Two-Stage Pipeline

Every model script follows the same pattern - a `NumeraiRunner` wrapping a `scikit-learn` `Pipeline` model with two stages:

1. **Embedding stage** (`GenericEmbedder`): Augments features by concatenating outputs from one or more embedding techniques (GAN, Autoencoder, UMAP, etc.)
2. **Ensemble stage** (`CombinatorialEnsembler`): Trains base learners independently, then combines them via `SUM_AND_RANK` (sum predictions, then percentile-rank) or `PRODUCT_AND_ROOT`.

The `Pipeline` model is wrapped in `NumeraiNeutralization` (direct feature exposure neutralization wrapper).

### Example Base Learners (inside the ensemble)

| Name | Model |
|------|-------|
| `lb` | LightGBM |
| `xb` | XGBoost |
| `rf` | Random Forest (cuML) |
| `sv` | SVR (cuML) |
| `tp` | TPOT - Genetic AutoML |
| `rn` | ResNet - PyTorch, residual blocks |
| `nn` | FNN - PyTorch feedforward |
| `wd` | Wide & Deep - PyTorch |
| `fm` | Factorization Machines |

### Model Variants - What Differs Between Files

The model files (`again.py`, `against.py`, etc.) share the same base training harness but vary in three dimensions:

- **Inside embedding**: The set of embedding models or their parameters may differ
- **Inside ensemble**: Each base learner may apply different parameters (or parameter grid/distributions) and the set of base learners and ensemble meta model may differ as well
- **Outside pipeline**: `NumeraiNeutralization` wraps the entire Pipeline, neutralizing final ensemble output, but its parameters may differ

### Key Shared Configuration

- **Feature set**: `'small'` (larger alternatives like `'fncv3_features'` are commented out for now)
- **Targets**: CV search across available targets `['target', 'target_...', ...]` alongside base learner model parameters
- **CV**: 3-fold `NumeraiTimeSeriesSplitter` with 12-era embargo
- **Scoring**: `PerEraSharpe` (per-era correlation Sharpe ratio)
- **Ensemble metric**: `PerEraSharpe`

### Training Harness Data Flow

1. Numerai API → download parquet → decode `int8` features (÷4.0 → float)
2. Embedding augmentation
3. Per-learner: CV parameter search → train with best parameters → predict
4. Ensemble combination → neutralization
5. Submit predictions to Numerai API + upload diagnostics to W&B

### Workspace

The `workspace/` directory (git-ignored) contains:
- `data/` - cached Numerai parquet files
- `models/` - serialized trained models
- `predictions/` - generated prediction files

### Docker Environment

Uses `.env` with: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`, `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`

## Maintaining This File

This project is experimental and evolves frequently - model variants get added/removed, embedder strategies change, shared configuration drifts. When making changes that affect the architecture, model variant table, or shared defaults described above, update this file to match. If the user's priorities shift (e.g. new scoring metrics, different feature sets, changed base learners), reflect those changes here so future sessions start with accurate context.

## A/B Experiments Planned for Manual Run by the User

This section is not standard project documentation - it is a living collection of user's ideas, experiments to try by the user (not the coding agent), and research links covering: model architectures, AutoML tools, metrics priorities, feature selection strategies, ensembling approaches, hyperparameter ranges, and neutralization techniques.

Basics:

- Sharpe > Drawdown > MMC, revisit
- Try neutralization from `numerai-tools`
- Should the embedders be coupled with a scaler on the output to avoid scale imbalance? `QuantileTransformer(n_quantiles=min(1000, len(X_train)), output_distribution="uniform", random_state=0)`

Hyperparameter tuning:

- [Kaggle post: Numerai LightGBM Hyperparameter Search with Optuna](https://www.kaggle.com/code/svendaj/numerai-lightgbm-hyperparameter-search-with-optuna/#Best-results)
- Try these with LightGBM (unless there is newer numerai massive hyperparam search):
  - num_leaves: [30, 40, 50, 2**10]
  - max_depth: [4, 5, 6, 10]
  - learning_rate: [0.05, 0.01, 0.001, 0.005]
  - bagging_freq: [7]
  - bagging_fraction: [0.6, 0.7, 0.8]
  - feature_fraction: [0.85, 0.75, 0.65]
  - n_estimators: 30_000
  - colsample_bytree: 0.1
  - min_data_in_leaf: 10000
- [GitHub: rodrigo-arenas/sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt)
- [Optuna](https://github.com/optuna/optuna)
- For MMC, use `RandomizedSearchCV` instead of `GridSearchCV`. About 50–80 trials is usually enough.

Ensemble:

- [sklearn.ensemble.StackingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html) with LassoCV(drop weak models)/RidgeCV(blend)/BayesianRidge(?!) and era-aware splitter
```
meta_model = RidgeCV(alphas=np.logspace(-3, 3, 13))
meta_model = RidgeCV(alphas=np.logspace(-4, 4, 20))
meta = xgb.XGBRegressor(
    max_depth=3,
    learning_rate=0.05,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0
)
meta = xgb.XGBRegressor(
    max_depth=3,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.7,
    colsample_bytree=0.7
)
# and era aware CV passed to StackingRegressor
# and passthrough=True for meta to have access to features too
```

Feature Selection:

- [successor to "BorutaShap"?](https://github.com/ThomasBury/arfs)
- [Towards Data Science: Tune Your Scikit-learn Model Using Evolutionary Algorithms (applying sklearn-genetic-opt)](https://towardsdatascience.com/tune-your-scikit-learn-model-using-evolutionary-algorithms-30538248ac16)
- May be relevant for the models which do not have feature selection built in (i.e. neural networks)
- Applied only on the additional features (rather than all) from medium or fncv3_features
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model

Later:

- Concatenated training and validation sets before CV?
- If era-aware cross-validation splitter & scorer cause issues then dropping eras can be an alternative (era embargo larger than 4 weeks / 20 days makes sense only if you use target which operates on 12 weeks / 60 days)
- MCP?
- Better NN architectures: TabM, TabNet, FT-Transformer (see `pytorch-tabular` for the latter two); Findings in [Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn 2022)](https://arxiv.org/pdf/2207.08815) would suggest: 1. using FT-Transformer, 2. embeddings are more important to NN-based models, 3. putting feature selection in front of NNs could help (it is also what TabM does - it encourages selective feature use and ensembles subnetworks); Of these FT-Transformer is most suitable for distillation & transfer/continuous learning (though for the latter application TabNet might be more robust to regime shifts)

## Claude Code with both repos

Note for the **user only** on how to use Claude Code with both repos:

```bash
claude --add-dir ~/workspace/shrubbery --dangerously-skip-permissions
```

## Experiments Table

| Commit | Metric | Status | Description |
| ------ | ------ | ------ | ----------- |
