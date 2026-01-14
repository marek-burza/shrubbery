# A/B Numerai

## Models

- Port Keras embedders to torch
- Up Numerai dataset version to 5.2
- Replace reading targets with `pyarrow` in `get_training_targets` by extracting it from feature sets JSON file and remove the dependency
- Replace hydra by Python files
- Extract pairwise & adversarial models as their parameters
- Try more epochs for GAN, oracle suggested 500 but perhaps I could start with 100, up batch size by a factor of 2, adjust RF config based on CV
- [sklearn.neural_network](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)
- [Graph Neural Networks](https://scikit-network.readthedocs.io/en/latest/tutorials/gnn/gnn_classifier.html)
- Catboost
- Distillation / transfer learning & continuous learning / tuning

## Automated

- [Auto-ViML](https://github.com/AutoViML/Auto_ViML)
- [AutoML Toolkit](https://github.com/automl/amltk)
- [autokeras](https://github.com/keras-team/autokeras)
- Constant features as a gene in evolutionary training with shared weights between specimens

## Metrics

- Sharpe > Drawdown > MMC, revisit, stake on number of eras accepted
- Try scoring.contributive_correlation as a proxy for MMC?
- Try FNC - [Feature Neutral Correlation](https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation)

## Features

- Switch from small to medium or fncv3_features
- Feature Selection (analyse which features influence model performance most):
  - [Medium: Is this the Best Feature Selection Algorithm "BorutaShap"?](https://medium.com/analytics-vidhya/is-this-the-best-feature-selection-algorithm-borutashap-8bc238aa1677)
  - [Numerai forum post: Feature Selection with BorutaShap](https://forum.numer.ai/t/feature-selection-with-borutashap/4145)
  - [GitHub: manuel-calzolari/sklearn-genetic](https://github.com/manuel-calzolari/sklearn-genetic)
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model
- Model individual feature selection?

## Targets

- [Numerai: Target Ensemble Tutorial](https://numer.ai/tutorial/target-ensemble)
- https://github.com/numerai/example-scripts/blob/master/numerai/target_ensemble.ipynb

## Ensembling

- [sklearn.ensemble.StackingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html) with LassoCV/RidgeCV and era-aware splitter
- [Towards Data Science: Advanced Ensemble Learning Techniques](https://towardsdatascience.com/advanced-ensemble-learning-techniques-bf755e38cbfb)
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

## AI IDEs & Coding Agents

- Claude / [Devstral 2](https://mistral.ai/news/devstral-2-vibe-cli) / Deepseek V3.2 / [GLM-4.7](https://z.ai/blog/glm-4.7) / [MiniMax M2.1](https://www.minimaxi.com/news/minimax-m21)
- [Zed](https://zed.dev/) / [Void](https://voideditor.com/) / Cline / Google Antigravity / [Jules](https://jules.google/)
- [block/goose](https://github.com/block/goose) - an open source, extensible AI agent that goes beyond code suggestions - install, execute, edit, and test with any LLM
- [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) - powerful platform that allows you to create, deploy, and manage continuous AI agents that automate complex workflows
- [microsoft/amplifier](http://github.com/microsoft/amplifier) - Amplifier is a coordinated and accelerated development system that turns your expertise into reusable AI tools without requiring code. Describe the step-by-step thinking process for handling a task—a "metacognitive recipe"—and Amplifier builds a tool that executes it reliably.
- [Darwin Gödel Machine](https://arxiv.org/pdf/2505.22954) - Open-Ended Evolution of Self-Improving Agents

