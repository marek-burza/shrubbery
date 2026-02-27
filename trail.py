from cuml import TruncatedSVD, UMAP
from cuml.ensemble import RandomForestRegressor
from cuml.svm import SVR
from lightgbm import LGBMRegressor
from psutil import cpu_count
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from shrubbery.constants import COLUMN_INDEX_TARGET
from shrubbery.cross_validation import NumeraiTimeSeriesSplitter
from shrubbery.data.columns import NumeraiFeaturesSelector, NumeraiTargetSelector
from shrubbery.data.downsampling import FitDownsamplerBySample
from shrubbery.embeddings.autoencoder import AutoencoderEmbedder
from shrubbery.embeddings.gan import GANEmbedder
from shrubbery.embeddings.simple import GenericEmbedder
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
    metric = PerEraSharpe()
    greater_is_better = True
    scorer = NumeraiScorer(metric=metric, greater_is_better=greater_is_better)
    splitter = NumeraiTimeSeriesSplitter(cv=3, embargo=12)
    NumeraiRunner(
        notes='GAN, neutralization outside, adversarial downsampling 0.8, target ensemble',
        numerai_model_id='trail',
        version='latest',
        feature_set_name='small',  # fncv3_features
        retrain=arguments.retrain,
        adversarial_downsampling_ratio=0.8,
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
                            # 6. SOM was not consistently an advantage as an additional embedder
                            estimators=[
                                # TruncatedSVD(
                                #     n_components=10,  # Note: Must be less than number of columns, one-quarter to one-half is a rule of thumb
                                # ),
                                # AutoencoderEmbedder(
                                #     batch_size=1024,
                                #     epochs=30,
                                #     layer_units=[32, 24, 16],
                                #     denoise=True,
                                #     learning_rate=1e-4,
                                #     batch_norm_eps=1e-3,
                                #     device='cuda',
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
                            ensemble_metric_function=metric,
                            ensemble_metric_greater_is_better=greater_is_better,
                            ensemble_type=EnsembleType.SUM_AND_RANK,
                            mix_combinatorial_cap=300,
                            estimators=[
                                # EstimatorConfig(
                                #     name='lbcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='lbcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=LGBMRegressor(
                                #                             # Parameters we shall use to train all of lightgbm models.
                                #                             # Ideal params would be more like 20000, 0.001, 6, 2**6-1, 0.1,
                                #                             # but this is slow enough as it is.
                                #                             # Better yet: https://forum.numer.ai/t/super-massive-lgbm-grid-search/6463
                                #                             device='gpu',  # Putting cuda does not change the time but results in: XGBoostError - CUDA-capable device(s) is/are busy or unavailable
                                #                             verbose=-1,
                                #                             n_estimators=30000,
                                #                             learning_rate=0.001,
                                #                             max_depth=10,  # 5, 6, 7, 10
                                #                             num_leaves=1023,  # 2**max_depth - 1
                                #                             colsample_bytree=0.1,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='lbtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=LGBMRegressor(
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
                                ),
                                EstimatorConfig(
                                    name='lbr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=LGBMRegressor(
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
                                ),
                                EstimatorConfig(
                                    name='lby6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=LGBMRegressor(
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
                                ),
                                # EstimatorConfig(
                                #     name='2xbcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='2xbcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=Pairwise(
                                #                             estimator=XGBRegressor(
                                #                                 device='cuda',
                                #                                 tree_method='approx',
                                #                             ),
                                #                             n_shuffles_fit=2,
                                #                             n_shuffles_predict=20,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='2xbtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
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
                                ),
                                EstimatorConfig(
                                    name='2xbr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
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
                                ),
                                EstimatorConfig(
                                    name='2xby6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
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
                                ),
                                # EstimatorConfig(
                                #     name='xbcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='xbcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=XGBRegressor(
                                #                             # Parameters inspired by: https://github.com/Jeremy123W/Numerai
                                #                             # Later adjusted: https://forum.numer.ai/t/super-massive-lgbm-grid-search/6463
                                #                             device='cuda',
                                #                             tree_method='approx',
                                #                             n_estimators=30000,
                                #                             objective='reg:logistic',
                                #                             booster='gbtree',
                                #                             eval_metric='logloss',
                                #                             learning_rate=0.001,
                                #                             max_depth=10,
                                #                             max_leaves=1023,
                                #                             subsample=1,
                                #                             colsample_bytree=0.1,
                                #                             min_child_weight=1,
                                #                             # early_stopping_rounds=20,
                                #                             verbosity=1,
                                #                             n_jobs=-1,
                                #                             random_state=1337,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='xbtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=XGBRegressor(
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
                                                        verbosity=1,
                                                        n_jobs=-1,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='xbr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=XGBRegressor(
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
                                                        verbosity=1,
                                                        n_jobs=-1,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='xby6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=XGBRegressor(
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
                                                        verbosity=1,
                                                        n_jobs=-1,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='2rfcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='2rfcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=Pairwise(
                                #                             estimator=RandomForestRegressor(
                                #                                 n_estimators=1000,
                                #                                 min_samples_leaf=300,
                                #                             ),
                                #                             n_shuffles_fit=2,  # Was: 10 (OOM; also 4)
                                #                             n_shuffles_predict=10,  # Was: 100 (OOM; also 20)
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='2rftt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=Pairwise(
                                                        estimator=RandomForestRegressor(
                                                            n_estimators=1000,
                                                            min_samples_leaf=300,
                                                        ),
                                                        n_shuffles_fit=2,
                                                        n_shuffles_predict=10,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='2rfr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=Pairwise(
                                                        estimator=RandomForestRegressor(
                                                            n_estimators=1000,
                                                            min_samples_leaf=300,
                                                        ),
                                                        n_shuffles_fit=2,
                                                        n_shuffles_predict=10,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='2rfy6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=Pairwise(
                                                        estimator=RandomForestRegressor(
                                                            n_estimators=1000,
                                                            min_samples_leaf=300,
                                                        ),
                                                        n_shuffles_fit=2,
                                                        n_shuffles_predict=10,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='rfcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='rfcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=RandomForestRegressor(
                                #                             # Notes:
                                #                             # * http://techinpink.com/2016/09/21/numerai-artificial-intelligence-tournament
                                #                             # * https://github.com/zygmuntz/numer.ai
                                #                             n_estimators=1000,
                                #                             min_samples_leaf=300,
                                #                             max_features=2,
                                #                             random_state=1337,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #             'target__estimator__n_estimators': [100, 500, 1000],
                                #             'target__estimator__min_samples_leaf': [200, 250, 300],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='rftt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=RandomForestRegressor(
                                                        n_estimators=1000,
                                                        min_samples_leaf=300,
                                                        max_features=2,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rfr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=RandomForestRegressor(
                                                        n_estimators=1000,
                                                        min_samples_leaf=300,
                                                        max_features=2,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rfy6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=RandomForestRegressor(
                                                        n_estimators=1000,
                                                        min_samples_leaf=300,
                                                        max_features=2,
                                                        random_state=1337,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='svcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='svcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=SVR(
                                #                             C=0.01,
                                #                             kernel='rbf',
                                #                             tol=5e-2,
                                #                             epsilon=0.2,
                                #                             gamma='auto',
                                #                             cache_size=4000,
                                #                             max_iter=400000,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #             # In order of decreasing impact on predictive performance: C, tol, epsilon
                                #             'target__estimator__C': [0.01, 0.1],  # 1.0 was not converging with max_iter of 1000000
                                #             'target__estimator__tol': [5e-2, 1e-1],
                                #             'target__estimator__epsilon': [0.1, 0.2],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='svtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=SVR(
                                                        C=0.01,
                                                        kernel='rbf',
                                                        tol=5e-2,
                                                        epsilon=0.2,
                                                        gamma='auto',
                                                        cache_size=4000,
                                                        max_iter=400000,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='svr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=SVR(
                                                        C=0.01,
                                                        kernel='rbf',
                                                        tol=5e-2,
                                                        epsilon=0.2,
                                                        gamma='auto',
                                                        cache_size=4000,
                                                        max_iter=400000,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='svy6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=SVR(
                                                        C=0.01,
                                                        kernel='rbf',
                                                        tol=5e-2,
                                                        epsilon=0.2,
                                                        gamma='auto',
                                                        cache_size=4000,
                                                        max_iter=400000,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='tp',
                                    estimator=NumeraiTargetSelector(
                                        estimator=FitDownsamplerBySample(
                                            estimator=TPOTRegressorWrapper(
                                                generations=20,
                                                early_stop=4,
                                                max_time_mins=None,
                                                max_eval_time_mins=15.0,
                                                population_size=50,
                                                scorers=scorer,
                                                cv=splitter,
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
                                # EstimatorConfig(
                                #     name='rncv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='rncv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=ResNetRegressor(
                                #                             hidden_dim=128,
                                #                             num_blocks=3,
                                #                             dropout_rate=0.2,
                                #                             learning_rate=0.001,
                                #                             weight_decay=1e-4,
                                #                             epochs=50,
                                #                             batch_size=2048,
                                #                             device='cuda',
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #             'target__estimator__hidden_dim': [64, 128, 256, 512],
                                #             'target__estimator__num_blocks': [2, 3, 4, 6],
                                #             'target__estimator__dropout_rate': [0.1, 0.2],
                                #             'target__estimator__learning_rate': [0.001, 3e-4],
                                #             'target__estimator__epochs': [20, 50, 100],
                                #             'target__estimator__batch_size': [64, 128, 256, 1024, 2048],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='rntt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=ResNetRegressor(
                                                        hidden_dim=128,
                                                        num_blocks=3,
                                                        dropout_rate=0.2,
                                                        learning_rate=0.001,
                                                        weight_decay=1e-4,
                                                        epochs=50,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rnr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=ResNetRegressor(
                                                        hidden_dim=128,
                                                        num_blocks=3,
                                                        dropout_rate=0.2,
                                                        learning_rate=0.001,
                                                        weight_decay=1e-4,
                                                        epochs=50,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='rny6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=ResNetRegressor(
                                                        hidden_dim=128,
                                                        num_blocks=3,
                                                        dropout_rate=0.2,
                                                        learning_rate=0.001,
                                                        weight_decay=1e-4,
                                                        epochs=50,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='nncv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='nncv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=FeedforwardNeuralNetworkRegressor(
                                #                             layer_units=[32, 16],
                                #                             learning_rate=1e-4,
                                #                             regularization_scale=1e-3,
                                #                             epochs=24,  # 30
                                #                             batch_size=2048,
                                #                             device='cuda',
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='nntt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=FeedforwardNeuralNetworkRegressor(
                                                        layer_units=[32, 16],
                                                        learning_rate=1e-4,
                                                        regularization_scale=1e-3,
                                                        epochs=24,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='nnr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=FeedforwardNeuralNetworkRegressor(
                                                        layer_units=[32, 16],
                                                        learning_rate=1e-4,
                                                        regularization_scale=1e-3,
                                                        epochs=24,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='nny6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=FeedforwardNeuralNetworkRegressor(
                                                        layer_units=[32, 16],
                                                        learning_rate=1e-4,
                                                        regularization_scale=1e-3,
                                                        epochs=24,
                                                        batch_size=2048,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='2nncv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='2nncv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=Pairwise(
                                #                             estimator=FeedforwardNeuralNetworkRegressor(
                                #                                 layer_units=[32, 16],
                                #                                 learning_rate=1e-4,
                                #                                 regularization_scale=1e-3,
                                #                                 epochs=2,  # Pairwise feeds enough data for the model to improve over less epochs
                                #                                 batch_size=2048,
                                #                                 device='cuda',
                                #                             ),
                                #                             n_shuffles_fit=4,
                                #                             n_shuffles_predict=10,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='2nntt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=Pairwise(
                                                        estimator=FeedforwardNeuralNetworkRegressor(
                                                            layer_units=[32, 16],
                                                            learning_rate=1e-4,
                                                            regularization_scale=1e-3,
                                                            epochs=2,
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
                                ),
                                EstimatorConfig(
                                    name='2nnr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=Pairwise(
                                                        estimator=FeedforwardNeuralNetworkRegressor(
                                                            layer_units=[32, 16],
                                                            learning_rate=1e-4,
                                                            regularization_scale=1e-3,
                                                            epochs=2,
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
                                ),
                                EstimatorConfig(
                                    name='2nny6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=Pairwise(
                                                        estimator=FeedforwardNeuralNetworkRegressor(
                                                            layer_units=[32, 16],
                                                            learning_rate=1e-4,
                                                            regularization_scale=1e-3,
                                                            epochs=2,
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
                                ),
                                # EstimatorConfig(
                                #     name='wdcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='wdcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=WideAndDeepRegressor(
                                #                             model_type=ModelType.WIDE_AND_DEEP,
                                #                             batch_size=256,  # 32
                                #                             epochs=2,  # 1
                                #                             dropout_rate=0.1,
                                #                             units=[50, 50, 50, 50, 50, 50],
                                #                             # optimizer_type='sgd',
                                #                             # optimizer_type='adagrad',
                                #                             # optimizer_learning_rate=0.1,
                                #                             # optimizer_l1_regularization_strength=0.001,
                                #                             # optimizer_l2_regularization_strength=0.001,
                                #                             optimizer_type='adam',
                                #                             optimizer_learning_rate=0.001,
                                #                             optimizer_l1_regularization_strength=0.0,  # Not implemented
                                #                             optimizer_l2_regularization_strength=0.0,  # Not implemented
                                #                             device='cuda',
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='wdtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=WideAndDeepRegressor(
                                                        model_type=ModelType.WIDE_AND_DEEP,
                                                        batch_size=256,
                                                        epochs=2,
                                                        dropout_rate=0.1,
                                                        units=[50, 50, 50, 50, 50, 50],
                                                        optimizer_type='adam',
                                                        optimizer_learning_rate=0.001,
                                                        optimizer_l1_regularization_strength=0.0,
                                                        optimizer_l2_regularization_strength=0.0,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='wdr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=WideAndDeepRegressor(
                                                        model_type=ModelType.WIDE_AND_DEEP,
                                                        batch_size=256,
                                                        epochs=2,
                                                        dropout_rate=0.1,
                                                        units=[50, 50, 50, 50, 50, 50],
                                                        optimizer_type='adam',
                                                        optimizer_learning_rate=0.001,
                                                        optimizer_l1_regularization_strength=0.0,
                                                        optimizer_l2_regularization_strength=0.0,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='wdy6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=WideAndDeepRegressor(
                                                        model_type=ModelType.WIDE_AND_DEEP,
                                                        batch_size=256,
                                                        epochs=2,
                                                        dropout_rate=0.1,
                                                        units=[50, 50, 50, 50, 50, 50],
                                                        optimizer_type='adam',
                                                        optimizer_learning_rate=0.001,
                                                        optimizer_l1_regularization_strength=0.0,
                                                        optimizer_l2_regularization_strength=0.0,
                                                        device='cuda',
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                # EstimatorConfig(
                                #     name='fmcv',
                                #     estimator=WandbGridSearchCV(
                                #         model_name='fmcv',
                                #         estimator=Pipeline(
                                #             steps=[
                                #                 ('features', NumeraiFeaturesSelector()),
                                #                 (
                                #                     'target',
                                #                     NumeraiTargetSelector(
                                #                         estimator=FMRegressor(
                                #                             rank=8,
                                #                             init_stdev=0.01,  # Small values around zero to avoid large initial weights
                                #                             random_seed=1337,
                                #                             alpha_0=0.02,
                                #                             beta_0=0.1,
                                #                             gamma_0=0.000001,
                                #                             mu_0=0.5,  # Mean of the target values
                                #                             reg_0=0.000001,  # Typically inferred from data; direct tuning is rare but if needed use value close to zero
                                #                             fit_w0=True,
                                #                             fit_linear=True,
                                #                         ),
                                #                     ),
                                #                 ),
                                #             ],
                                #         ),
                                #         cv=splitter,
                                #         scoring=scorer,
                                #         param_grid={
                                #             'target__target': ['target', 'target_ralph_60', 'target_cyrusd_60'],
                                #             'estimator__rank': [8, 10, 15],
                                #             'estimator__alpha_0': [0.02, 1.0, 2.0, 5.0],
                                #             'estimator__beta_0': [0.01, 0.1, 1.0, 2.0, 5.0],
                                #             'target__estimator__gamma_0': [0.000001, 1.0],
                                #         },
                                #     ),
                                # ),
                                EstimatorConfig(
                                    name='fmtt',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target',
                                                    estimator=FMRegressor(
                                                        rank=8,
                                                        init_stdev=0.01,
                                                        random_seed=1337,
                                                        alpha_0=0.02,
                                                        beta_0=0.1,
                                                        gamma_0=0.000001,
                                                        mu_0=0.5,
                                                        reg_0=0.000001,
                                                        fit_w0=True,
                                                        fit_linear=True,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='fmr6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_ralph_60',
                                                    estimator=FMRegressor(
                                                        rank=8,
                                                        init_stdev=0.01,
                                                        random_seed=1337,
                                                        alpha_0=0.02,
                                                        beta_0=0.1,
                                                        gamma_0=0.000001,
                                                        mu_0=0.5,
                                                        reg_0=0.000001,
                                                        fit_w0=True,
                                                        fit_linear=True,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                                EstimatorConfig(
                                    name='fmy6',
                                    estimator=Pipeline(
                                        steps=[
                                            ('features', NumeraiFeaturesSelector()),
                                            (
                                                'target',
                                                NumeraiTargetSelector(
                                                    target='target_cyrusd_60',
                                                    estimator=FMRegressor(
                                                        rank=8,
                                                        init_stdev=0.01,
                                                        random_seed=1337,
                                                        alpha_0=0.02,
                                                        beta_0=0.1,
                                                        gamma_0=0.000001,
                                                        mu_0=0.5,
                                                        reg_0=0.000001,
                                                        fit_w0=True,
                                                        fit_linear=True,
                                                    ),
                                                ),
                                            ),
                                        ],
                                    ),
                                ),
                            ],
                        ),
                    ),
                ],
            ),
        ),
    ).run(config_content(__file__), 'run_config.py')
