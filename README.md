# Numerai Models

This file provides guidance to user and coding agent when working with code in this repository.

## Project Overview

This repository contains model configuration scripts for the [Numerai](https://numer.ai/) tournament - a hedge fund that crowdsources stock market predictions from data scientists using anonymized financial data (the user can then stake on the predictions similarly to how it is done for [CrunchDAO](https://crunchdao.com/)). Each Python file in the root directory defines a distinct model variant that is submitted to the tournament weekly.

The models are built on the [`shrubbery`](https://github.com/marek-burza/shrubbery), which provides the ML pipeline infrastructure: data ingestion, training, ensemble combination, neutralization, and tournament submission. See `shrubbery`'s own README.md for its internals.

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
2. **Ensemble stage** (`CombinatorialEnsembler`): Trains base learners independently, then combines them via `SUM_AND_RANK` (sum predictions, then percentile-rank) or `PRODUCT_AND_ROOT`. After selection, members not in `estimator_names_best_` are dropped from `estimators`, so the pickled model holds only the selected members.

The `Pipeline` model is wrapped in `NumeraiToolsNeutralization` (direct feature exposure neutralization wrapper).

### Example Base Learners (inside the ensemble)

| Name | Model |
|------|-------|
| `lb` | LightGBM |
| `xb` | XGBoost |
| `rf` | Random Forest (cuML) |
| `rn` | ResNet - PyTorch, residual blocks |
| `nn` | FNN - PyTorch feedforward |
| `wd` | Wide & Deep - PyTorch |

### Model Variants - What Differs Between Files

The model files (`again.py`, `against.py`, etc.) share the same base training harness but vary in three dimensions:

- **Inside embedding**: The set of embedding models or their parameters may differ
- **Inside ensemble**: Each base learner may apply different parameters (or parameter grid/distributions) and the set of base learners and ensemble meta model may differ as well
- **Outside pipeline**: `NumeraiToolsNeutralization` wraps the entire Pipeline, neutralizing final ensemble output, but its parameters may differ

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

### Docker Environment

Uses `.env` with: `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`, `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`

## Maintaining This File

This project is experimental and evolves frequently - model variants get added/removed, embedder strategies change, shared configuration drifts. When making changes that affect the architecture, model variant table, or shared defaults described above, update this file to match. If the user's priorities shift (e.g. new scoring metrics, different feature sets, changed base learners), reflect those changes here so future sessions start with accurate context.

## A/B Experiments Planned for Manual Run by the User

This section is not standard project documentation - it is a living collection of user's ideas, experiments to try by the user (not the coding agent), and research links covering: model architectures, AutoML tools, metrics priorities, feature selection strategies, ensembling approaches, hyperparameter ranges, and neutralization techniques.

Random ideas:

- FractalNet?
- Enrich ensemble but with `jasper_60` / `teager2b_60`
- Bring back `RidgeCV(alphas=np.logspace(-4, 4, 20))` but without downsampling
- [Numerai MCP](https://docs.numer.ai/numerai-tournament/api#numerai-mcp)
- [GitHub: rnop/numerai-mcp-autoresearch](https://github.com/rnop/numerai-mcp-autoresearch)

Feature Selection:

- [successor to "BorutaShap"?](https://github.com/ThomasBury/arfs)
- [Towards Data Science: Tune Your Scikit-learn Model Using Evolutionary Algorithms (applying sklearn-genetic-opt)](https://towardsdatascience.com/tune-your-scikit-learn-model-using-evolutionary-algorithms-30538248ac16)
- May be relevant for the models which do not have feature selection built in (i.e. neural networks)
- Applied only on the additional features (rather than all) from medium or fncv3_features
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model

Later:

- Replace the ensemble members' `.clip(0.0, 1.0)` with a per-era rank and make `mix_by_sum_and_rank` rank per era in all four numerai model scripts (both clip sites together, since fit drives member selection and predict drives inference), because clipping flattened 58.6% of a wide-scaled member onto the endpoints and skewed the mix (0.878/0.942 versus 0.948/0.948 when ranked first); keep mix_by_sum_and_rank's rank, since rank is non-linear and neutralize is linear in the predictions, and keep the neutralizer's final per-era rank, now the only thing guaranteeing [0, 1].
- Concatenated training and validation sets before CV?
- If era-aware cross-validation splitter & scorer cause issues then dropping eras can be an alternative (era embargo larger than 4 weeks / 20 days makes sense only if you use target which operates on 12 weeks / 60 days)
- MCP?
- Better NN architectures: TabM, TabNet, FT-Transformer (see `pytorch-tabular` for the latter two); Findings in [Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn 2022)](https://arxiv.org/pdf/2207.08815) would suggest: 1. using FT-Transformer, 2. embeddings are more important to NN-based models, 3. putting feature selection in front of NNs could help (it is also what TabM does - it encourages selective feature use and ensembles subnetworks); Of these FT-Transformer is most suitable for distillation & transfer/continuous learning (though for the latter application TabNet might be more robust to regime shifts)

## Log commands (only for the user, not coding agent)

```shell
less $(find workspace/logs/ -name '*log' | sort | fzf --tac --preview 'head -n 3 {}; echo ...; tail -n 15 {}')
```

## Claude Code with both repos

Note for the **user only** on how to use Claude Code with both repos:

```bash
claude --add-dir ~/workspace/shrubbery --dangerously-skip-permissions --remote-control
```

Caution: Run this only heavily sandboxed!

## Experiments Table

Filled in by the `numerai-autoresearch` skill (and by the user for production retrains); read by the `numerai-evaluation` skill. `Date` is when the row's model finished training, as an ISO 8601 date-time in UTC (`YYYY-MM-DDTHH:MM:SSZ`) - for a production retrain, when the change went live. `Metric = 3 * Corr + 15 * BMC` (mirrors the payout `3 * CORR60 + 15 * MMC60`, BMC standing in for MMC), where `Corr` is
`validationCorrMean` and `BMC` is `validationBmcMean` from the Numerai diagnostics. A change is kept
only when `delta = Metric - current best > 2 * sigma`, with `sigma` measured from repeated baseline
runs at the start of each session and stated here:

sigma = (not yet measured), keep threshold: delta > (not yet measured)

| Date | Commit | Corr | BMC | Metric | Status | Description | Ideas |
| ---- | ------ | ---- | --- | ------ | ------ | ----------- | ----- |
