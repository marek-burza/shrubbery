from pathlib import Path

from cuml import TruncatedSVD, UMAP
from cuml.ensemble import RandomForestRegressor
from cuml.svm import SVR
from lightgbm import LGBMRegressor
from psutil import cpu_count
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from shrubbery.constants import COLUMN_INDEX_TARGET
from shrubbery.cross_validation import NumeraiTimeSeriesSplitter
from shrubbery.data.columns import NumeraiFeaturesSelector, NumeraiTargetSelector
from shrubbery.data.downsampling import FitDownsamplerBySample
from shrubbery.embeddings.autoencoder import Autoencoder
from shrubbery.embeddings.gan import GANEmbedder
from shrubbery.embeddings.simple import GenericEmbedder
from shrubbery.embeddings.som import SOM
from shrubbery.ensemble import Ensembler, EnsembleType, EstimatorConfig
from shrubbery.evaluation import NumeraiScorer
from shrubbery.main import NumeraiRunner, WandbGridSearchCV, config_content, main_arguments
from shrubbery.metrics import PerEraSharpe
from shrubbery.neutralization import NumeraiNeutralization
from shrubbery.pairwise import Pairwise
from shrubbery.universe.factorization_machines import FMRegressor
from shrubbery.universe.fnn import FeedforwardNeuralNetworkRegressor
from shrubbery.universe.resnet import ResNetRegressor
from shrubbery.universe.tpot import TPOTRegressorWrapper
from shrubbery.universe.wide_and_deep import ModelType, WideAndDeepRegressor


if __name__ == '__main__':
    arguments = main_arguments()
    NumeraiRunner(
        notes='GAN, neutralization outside, adversarial downsampling',
        numerai_model_id='trail',
        version='latest',
        feature_set_name='small',  # fncv3_features
        retrain=arguments.retrain,
        adversarial_downsampling_ratio=0.4,
        estimator=NumeraiNeutralization(
            neutralization_cap=50,
            neutralization_proportion=1.0,
            neutralization_normalize=True,
            estimator=Pipeline(
                steps=[
                    (
                        'embedder',
                        GenericEmbedder(
                            target_column_index=COLUMN_INDEX_TARGET,
                            # 1. Early on this used to use https://github.com/danielfrg/tsne
                            # 2. Abandoned MulticoreTSNE(n_components=3,perplexity=30,angle=0.5) because it is too time-consuming to train
                            # 3. Abandoned openTSNE(perplexity=[30,50]) because they were too large to store
                            # 4. Switched from slow TSNE to UMAP (with n_neighbors = 3 * perplexity)
                            # 5. Tried Isomap and KernelPCA but because they resulted in OOM I needed to downsample too much
                            estimators=[
                                # TruncatedSVD(
                                #     n_components=10,  # Note: Must be less than number of columns, one-quarter to one-half is a rule of thumb
                                #     verbose=True,
                                # ),
                                # SOM(),
                                # Autoencoder(
                                #     batch_size=1024,
                                #     epochs=30,
                                #     layer_units=[32, 16, 8],  # TF: [32, 24, 16]
                                #     denoise=True,
                                #     learning_rate=1e-3,  # TF: 1e-4
                                # ),
                                GANEmbedder(
                                    batch_size=128,
                                    epochs=20,  # Was: 30
                                    latent_dim=10,
                                    generator_layer_units=[16, 24, 32],
                                    discriminator_layer_units=[32, 24, 16],
                                ),
                                # UMAP(n_components=2, n_neighbors=15),
                                # UMAP(n_components=2, n_neighbors=30),
                                # UMAP(n_components=2, n_neighbors=45),
                                # UMAP(n_components=5, n_neighbors=15, metric='cosine', min_dist=0.0, random_state=1337),
                                # UMAP(n_components=5, n_neighbors=30, metric='cosine', min_dist=0.0, random_state=1337),
                                # UMAP(n_components=5, n_neighbors=45, metric='cosine', min_dist=0.0, random_state=1337),
                            ],
                        ),
                    ),
                    (
                        'ensembler',
                        Ensembler(
                            ensemble_metric_function=PerEraSharpe(),
                            ensemble_metric_greater_is_better=True,
                            ensemble_type=EnsembleType.SUM_AND_RANK,
                            mix_combinatorial_cap=100,
                            estimators=[
                                EstimatorConfig(
                                    name='lgb',
                                    estimator=WandbGridSearchCV(
                                        model_name='lgb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=LGBMRegressor(
                                                            # Parameters we shall use to train all of lightgbm models.
                                                            # Ideal params would be more like 20000, 0.001, 6, 2**6-1, 0.1,
                                                            # but this is slow enough as it is.
                                                            # Better yet: https://forum.numer.ai/t/super-massive-lgbm-grid-search/6463
                                                            device='gpu',  # Putting cuda does not change the time but results in: XGBoostError - CUDA-capable device(s) is/are busy or unavailable
                                                            verbose=-1,
                                                            n_estimators=30000,
                                                            learning_rate=0.001,
                                                            max_depth=10,  # 5, 6, 7, 10
                                                            num_leaves=1023,  # 2**max_depth - 1
                                                            colsample_bytree=0.1,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='2xgb',
                                    estimator=WandbGridSearchCV(
                                        model_name='2xgb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=Pairwise(
                                                            estimator=XGBRegressor(
                                                                device='cuda',
                                                                tree_method='approx',
                                                            ),
                                                            n_shuffles_fit=2,
                                                            n_shuffles_predict=20,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='xgb',
                                    estimator=WandbGridSearchCV(
                                        model_name='xgb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=XGBRegressor(
                                                            # Parameters inspired by: https://github.com/Jeremy123W/Numerai
                                                            # Later adjusted: https://forum.numer.ai/t/super-massive-lgbm-grid-search/6463
                                                            device='cuda',
                                                            tree_method='approx',
                                                            n_estimators=30000,
                                                            objective='reg:logistic',
                                                            booster='gbtree',
                                                            eval_metric='logloss',
                                                            learning_rate=0.001,
                                                            max_depth=10,
                                                            max_leaves=1023,
                                                            subsample=1,
                                                            colsample_bytree=0.1,
                                                            min_child_weight=1,
                                                            # early_stopping_rounds=20,
                                                            verbosity=1,
                                                            n_jobs=-1,
                                                            random_state=1337,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='gb',
                                    estimator=WandbGridSearchCV(
                                        model_name='gb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=Pipeline(
                                                            steps=[
                                                                ('scaler', StandardScaler()),
                                                                (
                                                                    'gbt',
                                                                    GradientBoostingRegressor(
                                                                        # The following makes it too slow:
                                                                        # n_estimators: 30000
                                                                        # learning_rate: 0.001
                                                                        # max_depth: 10
                                                                        # max_leaf_nodes: 1023
                                                                    ),
                                                                ),
                                                            ],
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='2rf',
                                    estimator=WandbGridSearchCV(
                                        model_name='2rf',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=Pairwise(
                                                            estimator=RandomForestRegressor(
                                                                n_estimators=1000,
                                                                min_samples_leaf=300,
                                                            ),
                                                            n_shuffles_fit=2,  # Was: 10 (OOM; also 4)
                                                            n_shuffles_predict=10,  # Was: 100 (OOM; also 20)
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rf',
                                    estimator=WandbGridSearchCV(
                                        model_name='rf',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=RandomForestRegressor(
                                                            # Notes:
                                                            # * http://techinpink.com/2016/09/21/numerai-artificial-intelligence-tournament
                                                            # * https://github.com/zygmuntz/numer.ai
                                                            verbose=True,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                            'target__estimator__n_estimators': [100, 500, 1000],
                                            'target__estimator__random_state': [0],
                                            'target__estimator__max_features': [2],
                                            'target__estimator__min_samples_leaf': [200, 250, 300],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='sv',
                                    estimator=WandbGridSearchCV(
                                        model_name='sv',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=SVR(
                                                            C=0.01,  # 1.0 was not converging with max_iter of 1000000, and between 0.1 and 0.01 the later was clearly better
                                                            kernel='rbf',
                                                            tol=5e-2,  # Checked: [5e-2, 1e-1]
                                                            epsilon=0.2,  # Checked: [0.1, 0.2] - In order of decreasing impact on predictive performance: C, tol, epsilon
                                                            gamma='auto',
                                                            cache_size=4000,
                                                            max_iter=400000,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='tp',
                                    estimator=NumeraiTargetSelector(
                                        estimator=FitDownsamplerBySample(
                                            estimator=TPOTRegressorWrapper(
                                                generations=20,
                                                max_time_mins=None,
                                                max_eval_time_mins=15.0,
                                                population_size=30,
                                                scorers=NumeraiScorer(
                                                    metric=PerEraSharpe(),
                                                    greater_is_better=True,
                                                ),
                                                cv=NumeraiTimeSeriesSplitter(
                                                    cv=3,
                                                    embargo=12,
                                                ),
                                                n_jobs=cpu_count(logical=False),
                                                memory='/tmp/tpot',
                                                verbose=3,
                                                random_state=1337,
                                            ),
                                            sample_stride=10,
                                        ),
                                        target='target',
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rn',
                                    estimator=WandbGridSearchCV(
                                        model_name='rn',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=ResNetRegressor(
                                                            hidden_dim=128,  # Options: [64, 128, 256, 512]
                                                            num_blocks=3,  # Options: [2, 3, 4, 6]
                                                            dropout_rate=0.2,  # Options: [0.1, 0.2]
                                                            learning_rate=0.001,  # Options: [0.001, 3e-4]
                                                            weight_decay=1e-4,
                                                            epochs=50,  # Options: [20, 50, 100]
                                                            batch_size=2048,  # Options: [64, 128, 256, 1024, 2048]
                                                            device='cuda',
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='nn',
                                    estimator=WandbGridSearchCV(
                                        model_name='nn',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=FeedforwardNeuralNetworkRegressor(
                                                            layer_units=[32, 16],
                                                            learning_rate=1e-4,
                                                            regularization_scale=1e-3,
                                                            epochs=24,  # 30
                                                            batch_size=2048,
                                                            device='cuda',
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='2nn',
                                    estimator=WandbGridSearchCV(
                                        model_name='2nn',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=Pairwise(
                                                            estimator=FeedforwardNeuralNetworkRegressor(
                                                                layer_units=[32, 16],
                                                                learning_rate=1e-4,
                                                                regularization_scale=1e-3,
                                                                epochs=2,  # Pairwise feeds enough data for the model to improve over less epochs
                                                                batch_size=2048,
                                                                device='cuda',
                                                            ),
                                                            n_shuffles_fit=4,
                                                            n_shuffles_predict=10,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='wd',
                                    estimator=WandbGridSearchCV(
                                        model_name='wd',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=WideAndDeepRegressor(
                                                            model_type=ModelType.WIDE_AND_DEEP,
                                                            batch_size=256,  # 32
                                                            epochs=2,  # 1
                                                            dropout_rate=0.1,
                                                            units=[50, 50, 50, 50, 50, 50],
                                                            # optimizer_type='sgd',
                                                            # optimizer_type='adagrad',
                                                            # optimizer_learning_rate=0.1,
                                                            # optimizer_l1_regularization_strength=0.001,
                                                            # optimizer_l2_regularization_strength=0.001,
                                                            optimizer_type='adam',
                                                            optimizer_learning_rate=0.001,
                                                            optimizer_l1_regularization_strength=0.0,  # Not implemented
                                                            optimizer_l2_regularization_strength=0.0,  # Not implemented
                                                            device='cuda',
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                        },
                                    ),
                                ),
                                EstimatorConfig(
                                    name='fm',
                                    estimator=WandbGridSearchCV(
                                        model_name='fm',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        estimator=FMRegressor(
                                                            rank=8,
                                                            init_stdev=0.1,
                                                            random_seed=42,
                                                            alpha_0=2e-2,  # 1.0
                                                            beta_0=1e-2,  # 1.0
                                                            gamma_0=1.0,
                                                            mu_0=0.0,
                                                            reg_0=1.0,
                                                            fit_w0=True,
                                                            fit_linear=True,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                        cv=NumeraiTimeSeriesSplitter(
                                            cv=3,
                                            embargo=12,
                                        ),
                                        scoring=NumeraiScorer(
                                            metric=PerEraSharpe(),
                                            greater_is_better=True,
                                        ),
                                        param_grid={
                                            'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                            'target__estimator__rank': [8, 10],  # Was: [8, 10, 15]
                                            'target__estimator__init_stdev': [0.01],  # Small values around zero to avoid large initial weights
                                            'target__estimator__random_seed': [1337],
                                            'target__estimator__alpha_0': [0.02, 2.0, 5.0],
                                            'target__estimator__beta_0': [0.1, 2.0],  # Was: [0.1, 2.0, 5.0]
                                            'target__estimator__gamma_0': [0.000001, 1.0],
                                            'target__estimator__mu_0': [0.5],  # Mean of the target values
                                            'target__estimator__reg_0': [0.000001],  # Typically inferred from data; direct tuning is rare but if needed use value close to zero
                                            'target__estimator__fit_w0': [True],
                                            'target__estimator__fit_linear': [True],
                                        },
                                    ),
                                ),
                            ],
                        ),
                    ),
                ],
            ),
        ),
    ).run(config_content(__file__), 'run_config.py')
