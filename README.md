# A/B Numerai

## Models

- Phase out Keras in favor of torch
- Extract adversarial models as their parameters, scan through ratio
- Try more epochs for GAN, oracle suggested 500 but perhaps I could start with 100, up batch size by a factor of 2
- [sklearn.neural_network](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)
- [Graph Neural Networks](https://scikit-network.readthedocs.io/en/latest/tutorials/gnn/gnn_classifier.html)
- TPOT: remove downsampling, or switch to era embargo downsampling to try different metrics or to skip era from features, original inspiration used population size of 100
- Catboost
- Distillation / transfer learning & continuous learning / tuning

## Automated

- [Auto-ViML](https://github.com/AutoViML/Auto_ViML)
- [AutoML Toolkit](https://github.com/automl/amltk)
- [autokeras](https://github.com/keras-team/autokeras)

## Metrics

- Sharpe > Drawdown > MMC, revisit, stake on number of eras accepted
- Try scoring.contributive_correlation as a proxy for MMC?
- Try FNC - [Feature Neutral Correlation](https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation)

## Features

- Switch from small to medium or fncv3_features (though some evidence suggests the gains ma be marginal
- Feature Selection (analyse which features influence model performance most):
  - [Medium: Is this the Best Feature Selection Algorithm "BorutaShap"?](https://medium.com/analytics-vidhya/is-this-the-best-feature-selection-algorithm-borutashap-8bc238aa1677)
  - [Numerai forum post: Feature Selection with BorutaShap](https://forum.numer.ai/t/feature-selection-with-borutashap/4145)
  - [GitHub: manuel-calzolari/sklearn-genetic](https://github.com/manuel-calzolari/sklearn-genetic)
  - May be relevant for the models which do not have it built in (i.e. boosted models have a parameter which governs percentage of features visible to individual tree)
  - Only on the additional features (rather than all)?
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model
- Model individual feature selection? (for feature diversity among models)

## Targets

- [Numerai: Target Ensemble Tutorial](https://numer.ai/tutorial/target-ensemble)
- https://github.com/numerai/example-scripts/blob/master/numerai/target_ensemble.ipynb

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
- [V7 Labs Blog: The Complete Guide to Ensemble Learning](https://www.v7labs.com/blog/ensemble-learning#h3)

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
- If era-aware cross-validation splitter & scorer cause issues then dropping eras can be an alternative (era embargo larger than 4 weeks / 20 days makes sense only if you use target which operates on 12 weeks / 60 days)

## Neutralization

- Check numerai_tools and see if the neutralization there works better
- Would it make sense to rework code to use NumerBlox ([Numerai post: Preview - NumerBlox 1.0](https://forum.numer.ai/t/preview-numerblox-1-0/6696))? (it also has ensemble, feature neutralization and is scikit-learn compatible; see e.g. [NumerBlox Preprocessing](https://crowdcent.github.io/numerblox/preprocessing/))
- The oracle says that L1 & L2 regularization addresses feature exposure so perhaps I could drop neutralization for models which apply it?
Try no neutralization - applicability seems to vary over time and ensebles kind of do that anyway
Find out which features are exposed on your model (highest correlated to target?) and neutralize against those
Check if your models are regularized - then maybe no neutralization?
https://numer.ai/tutorial/feature-neutralization
https://github.com/numerai/example-scripts/blob/master/numerai/feature_neutralization.ipynb

## Research Skill

```bash
claude --add-dir ~/workspace/shrubbery
```

## Target Naming

- target - tt
- target_agnes_20 - a2
- target_agnes_60 - a6
- target_alpha_20 - p2
- target_alpha_60 - p2
- target_bravo_20 - b2
- target_bravo_60 - b6
- target_caroline_20 - c2
- target_caroline_60 - c6
- target_charlie_20 - h2
- target_charlie_60 - h6
- target_claudia_20 - u2
- target_claudia_60 - u6
- target_cyrusd_20 - y2
- target_cyrusd_60 - y6
- target_delta_20 - d2
- target_delta_60 - d6
- target_echo_20 - e2
- target_echo_60 - e6
- target_ender_20 - n2
- target_ender_60 - n6
- target_jasper_20 - j2
- target_jasper_60 - j6
- target_ralph_20 - r2
- target_ralph_60 - r6
- target_rowan_20 - o2
- target_rowan_60 - o6
- target_sam_20 - s2
- target_sam_60 - s6
- target_teager2b_20 - t2
- target_teager2b_60 - t6
- target_tyler_20 - l2
- target_tyler_60 - l6
- target_victor_20 - v2
- target_victor_60 - v6
- target_waldo_20 - w2
- target_waldo_60 - w6
- target_xerxes_20 - x2
- target_xerxes_60 - x6
