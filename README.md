# A/B Numerai

- Switch to `bfloat16`
- Scan through feature proportion and neutralization factor

## Models / Automated

- Catboost
- [sklearn.neural_network](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)

## Metrics

- Sharpe > Drawdown > MMC, revisit, stake on number of eras accepted
- Try scoring.contributive_correlation as a proxy for MMC?
- Try FNC - [Feature Neutral Correlation](https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation)

## Neutralization

- Try neutralization from `numerai-tools`

## Ensembling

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

## Features

- Feature Selection (analyse which features influence model performance most):
  - [successor to "BorutaShap"?](https://github.com/ThomasBury/arfs)
  - [GitHub: manuel-calzolari/sklearn-genetic](https://github.com/manuel-calzolari/sklearn-genetic) or better yet the more up-to-date and broad sklearn-genetic-opt
  - http://scikit-optimize.github.io/
  - May be relevant for the models which do not have it built in (i.e. boosted models have a parameter which governs percentage of features visible to individual tree)
  - Applied only on the additional features (rather than all) from medium, fncv3_features or large
  - take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model

## Hyperparameters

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
- Hyper-parameter tuning on all models
- Genetic / evolutionary hyperparameter tuning:
  - [Towards Data Science: Tune Your Scikit-learn Model Using Evolutionary Algorithms (applying sklearn-genetic-opt)](https://towardsdatascience.com/tune-your-scikit-learn-model-using-evolutionary-algorithms-30538248ac16)
  - [GitHub: rodrigo-arenas/sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt)
- [Optuna](https://github.com/optuna/optuna)
- For MMC, use `RandomizedSearchCV` instead of `GridSearchCV`. About 50–80 trials is usually enough.
- If era-aware cross-validation splitter & scorer cause issues then dropping eras can be an alternative (era embargo larger than 4 weeks / 20 days makes sense only if you use target which operates on 12 weeks / 60 days)

## Other

- Should the embedders be coupled with a `StandardScaler` on the output to avoid scale imbalance?
- Learning rate scheduler
- Early stopping
- Concatenated training and validation sets before CV?
- Better NN architectures: TabM, TabNet, FT-Transformer (see `pytorch-tabular` for the latter two); Findings in [Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn 2022)](https://arxiv.org/pdf/2207.08815) would suggest: 1. using FT-Transformer, 2. embeddings are more important to NN-based models, 3. putting feature selection in front of NNs could help (it is also what TabM does - it encourages selective feature use and ensembles subnetworks); Of these FT-Transformer is most suitable for distillation & transfer/continuous learning (though for the latter application TabNet might be more robust to regime shifts)

## Research Skill

To use it:

```bash
claude --add-dir ~/workspace/shrubbery
```
