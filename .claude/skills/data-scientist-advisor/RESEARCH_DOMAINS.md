# Research Domains

When searching for improvements, investigate each of these domains. Use web search to find recent advancements (last 12 months). For each domain, also search for Numerai-specific discussions on the [Numerai forum](https://forum.numer.ai) and in community notebooks.

**Constraint — pickle serialization**: The pipeline serializes trained models via pickle (shrubbery's `store_model()`). Any new model or embedder must be picklable. Avoid libraries that use custom compiled CUDA kernels (e.g. Mamba's selective scan), dynamic class construction, or non-picklable internal indices (e.g. FAISS). Standard PyTorch `nn.Module` subclasses and scikit-learn estimators are safe. When in doubt, verify with `pickle.dumps(fitted_model)` before proposing.

## 1. Base Learners & Architectures

Current: LightGBM, XGBoost, cuML RF, cuML SVR, ResNet, FNN, Wide&Deep, TPOT, Factorization Machines.

Research:
- **TabNet**: Modern tabular deep learning (pytorch-tabnet has scikit-learn interface, pickles fine). Check recent benchmarks vs. GBDT on financial data
- **FT-Transformer**: Feature tokenizer + transformer for tabular data. Verify pickle safety of the specific implementation (rtdl versions vary)
- **CatBoost**: Already on the wish list. Check Numerai forum for CatBoost configurations. Pickles cleanly
- **Temporal Fusion Transformers**: If era-ordering matters beyond embargo, temporal models may capture regime changes. Standard nn.Module, should pickle fine
- **Scikit-learn MLPRegressor**: Already on wish list. Quick win — no new dependency
- **Graph Neural Networks on feature similarity**: Already on wish list. Check if anonymized features allow meaningful graph construction
- Search: `site:forum.numer.ai best models 2025`, `tabular deep learning benchmark 2025`, `numerai winning models`

## 2. Embeddings & Feature Engineering

Current: GAN, Autoencoder, SOM, UMAP, TruncatedSVD via GenericEmbedder.

Research:
- **Variational Autoencoders (VAE)**: Regularized latent space may produce more stable embeddings
- **Contrastive learning embeddings**: SimCLR/BYOL-style self-supervised features on tabular data
- **Feature tokenization**: As used in FT-Transformer — learned per-feature embeddings rather than raw values
- **Target-aware embeddings**: Embeddings conditioned on target signal (supervised dimensionality reduction)
- **Random Fourier Features**: Kernel approximation for non-linear feature interactions
- **Feature interaction networks**: Explicit polynomial or cross-feature interactions (like DeepFM)
- Search: `tabular feature engineering 2025`, `self-supervised tabular embeddings`, `numerai feature engineering`

## 3. Feature Selection & Sets

Current: `'small'` feature set; `fncv3_features` and `medium` commented as future alternatives.

Research:
- **BorutaShap**: Already on wish list. Check recent implementations and Numerai results
- **Permutation importance with era-aware CV**: Feature importance that respects temporal structure
- **Feature stability analysis**: Discard features whose importance varies wildly across eras
- **Hybrid approach**: Top correlated features + dimensionality reduction on the rest (already noted in README)
- **Feature clustering**: Group correlated features and select representatives
- **Rain feature sets**: Check if Numerai has released new feature sets or recommendations
- Search: `site:forum.numer.ai feature set 2025`, `numerai v5 feature selection`, `feature set medium vs small numerai`

## 4. Targets & Multi-Target

Current: CV search across `['target', 'target_ralph_60', 'target_cyrusd_60']`.

Research:
- **Target ensemble**: Numerai's official tutorial. Check if there are new targets worth adding
- **Auxiliary targets for regularization**: Train on multiple targets simultaneously, predict primary
- **Target blending**: Weighted combination of multiple target predictions
- **Era-conditioned target weighting**: Weight recent eras more heavily
- Search: `site:forum.numer.ai best targets 2025`, `numerai target ensemble strategy`, `numerai new targets`

## 5. Ensemble Methods

Current: `SUM_AND_RANK` combinatorial selection via `Ensembler`, greedy mix of best models.

Research:
- **StackingRegressor with learned meta-learner**: Already on wish list with detailed config. High priority
- **Bayesian Model Averaging / Combination**: Uncertainty-weighted ensemble
- **Era-aware stacking**: Meta-learner trained on out-of-fold predictions with era embargo
- **Dynamic ensembling**: Weight models differently per era or regime
- **Ensemble pruning**: Statistical tests to eliminate ensemble members that don't contribute
- **Mixture of Experts**: Gating network selects which models to weight per sample
- Search: `ensemble methods financial prediction 2025`, `site:forum.numer.ai ensemble strategy`

## 6. Cross-Validation & Evaluation

Current: 3-fold `NumeraiTimeSeriesSplitter` with 12-era embargo; `PerEraSharpe` scoring.

Research:
- **Purged group time series split**: More sophisticated embargo handling
- **Combinatorial purged CV (CPCV)**: From Marcos Lopez de Prado — generates more test paths
- **Walk-forward optimization**: Sliding window retraining
- **Multi-metric CV**: Optimize for composite of Sharpe + MMC + low drawdown
- **Embargo sensitivity**: Test different embargo lengths (current: 12 eras)
- Search: `combinatorial purged cross validation`, `time series CV financial ml`, `numerai cross validation`

## 7. Neutralization & Risk

Current: Pseudo-inverse neutralization on top-50 riskiest features; proportion 1.0.

Research:
- **Selective neutralization**: Only neutralize when feature exposure exceeds threshold
- **Era-adaptive neutralization**: Vary proportion or feature set by era regime
- **No neutralization + strong regularization**: README notes this may be equivalent
- **Partial neutralization**: Proportion < 1.0 may preserve more signal
- **NumerBlox neutralization**: Already on wish list. Compare with current implementation
- **Residual neutralization**: Neutralize in stages rather than all at once
- Search: `site:forum.numer.ai neutralization 2025`, `feature neutralization vs regularization`

## 8. Training & Optimization

Current: Static hyperparameters, grid search with era-aware CV.

Research:
- **Optuna / Bayesian hyperparameter optimization**: Replace grid search. Already on wish list
- **Learning rate schedules**: Cosine annealing, warm restarts for neural models
- **Continuous learning**: Fine-tune on recent eras instead of full retraining
- **Adversarial training**: Beyond downsampling — adversarial regularization during training
- **Data augmentation for tabular**: Mixup, SMOTE, or generative augmentation (GANs already present)
- **Early stopping with era-aware validation**: Could save training time
- Search: `bayesian hyperparameter optimization tabular 2025`, `numerai optuna`, `continuous learning numerai`

## 9. Pipeline Architecture

Current: Two-stage pipeline (embed then ensemble) with fixed learner set across all model variants.

Research:
- **Per-model embedder selection**: Different learners may benefit from different embeddings
- **Cascaded ensembles**: First-stage ensemble feeds into second-stage ensemble
- **Model-specific feature sets**: LightGBM may prefer different features than neural nets
- **Prediction post-processing**: Beyond neutralization — clipping, Gaussianization, era-aware ranking
- **Multi-resolution models**: Models operating at different era granularities
- Search: `ml pipeline architecture financial 2025`, `multi-stage ensemble`

## 10. Infrastructure & Efficiency

Current: GPU-first (CUDA), Docker execution, W&B tracking, weekly cron.

Research:
- **Model distillation**: Train a fast student model from the full ensemble
- **Incremental training**: Update models without full retraining each week
- **Experiment tracking improvements**: W&B sweeps for automated hyperparameter search
- **Model performance monitoring**: Automated alerts when model performance degrades
- Search: `numerai automation`, `ml pipeline efficiency`
