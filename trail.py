from pathlib import Path

from catboost import CatBoostRegressor
from cuml import UMAP
from cuml.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from optuna.distributions import CategoricalDistribution
from optuna_integration.sklearn import OptunaSearchCV
from psutil import cpu_count
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn_genetic import GASearchCV
from sklearn_genetic.config import EvolutionConfig, OptimizationConfig, PopulationConfig, RuntimeConfig
from sklearn_genetic.schedules import ExponentialAdapter, InverseAdapter
from sklearn_genetic.space import Categorical
from xgboost import XGBRegressor

from shrubbery.adapter import (
    CompilerBackend,
    EarlyStopping,
    LearningSchedule,
    SchedulerType,
)
from shrubbery.constants import COLUMN_INDEX_TARGET, RANDOM_SEED
from shrubbery.data.columns import NumeraiFeaturesSelector, NumeraiTargetSelector
from shrubbery.data.downsampling import FitDownsamplerByEra
from shrubbery.embeddings.autoencoder import AutoencoderEmbedder
from shrubbery.embeddings.gan import GenerativeAdversarialNetworkEmbedder
from shrubbery.embeddings.simple import GenericEmbedder
from shrubbery.ensemble import CombinatorialEnsembler, EnsembleType, EstimatorConfig
from shrubbery.evaluation import NumeraiScorer
from shrubbery.main import NumeraiRunner, WandbGridSearchCV, config_content, main_arguments
from shrubbery.metrics import (
    CompositeMetric,
    FeatureNeutralCorrelation,
    MaxFeatureExposure,
    MSE,
    PerEraMaxAPY,
    PerEraMaxDrawdown,
    PerEraSharpe,
)
from shrubbery.neutralization import NumeraiNeutralization
from shrubbery.pairwise import Pairwise
from shrubbery.universe.factorization_machines import FMRegressor
from shrubbery.universe.fnn import FeedforwardNeuralNetworkRegressor
from shrubbery.universe.resnet import ResNetRegressor
from shrubbery.universe.tpot import TPOTRegressorWrapper
from shrubbery.universe.wide_and_deep import ModelType, WideAndDeepRegressor
from shrubbery.validation import NumeraiTimeSeriesSplitter


if __name__ == '__main__':
    arguments = main_arguments()
    metric = CompositeMetric(
        variables={
            'sharpe': PerEraSharpe(),
            'fnc': FeatureNeutralCorrelation(),
        },
        formula='sharpe + 8 * fnc',
    )
    greater_is_better = True
    scorer = NumeraiScorer(metric=metric, greater_is_better=greater_is_better)
    splitter = NumeraiTimeSeriesSplitter(cv=3, embargo=12)
    NumeraiRunner(
        notes='Composite',
        numerai_model_id=Path(__file__).stem,
        version='latest',
        feature_set_name='small',  # fncv3_features
        retrain=arguments.retrain,
        deterministic=False,
        estimator=FitDownsamplerByEra(
            era_stride=arguments.training_era_stride,
            era_offset=0,
            estimator=NumeraiNeutralization(
                neutralization_cap=None,
                neutralization_proportion=0.5,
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
                                # 6. SOM was fequently a disadvantage as an additional embedder
                                # 7. TruncatedSVD was not adding anything in terms of performance
                                estimators=[
                                    AutoencoderEmbedder(
                                        batch_size=1024,
                                        epochs=30,
                                        layer_units=[32, 24, 16],
                                        denoise=True,
                                        learning_rate=1e-4,
                                        batch_norm_eps=1e-3,
                                        device='cuda',
                                        compiler=CompilerBackend.JIT,
                                        learning_schedule=LearningSchedule(
                                            scheduler=SchedulerType.COSINE,
                                            warmup_epochs=2,
                                            warmup_start_factor=0.1,
                                            cosine_min_lr_ratio=0.01,
                                        ),
                                        early_stopping=EarlyStopping(
                                            val_fraction=0.1,
                                            patience=3,
                                            min_epochs=3,
                                        ),
                                        autocast=True,
                                    ),
                                    GenerativeAdversarialNetworkEmbedder(
                                        batch_size=256,
                                        epochs=20,
                                        latent_dim=10,
                                        generator_layer_units=[16, 24, 32],
                                        discriminator_layer_units=[32, 24, 16],
                                        learning_rate=1e-4,
                                        device='cuda',
                                        compiler=CompilerBackend.JIT,
                                        learning_schedule=LearningSchedule(
                                            scheduler=SchedulerType.COSINE,
                                            warmup_epochs=1,
                                            warmup_start_factor=0.1,
                                            cosine_min_lr_ratio=0.01,
                                        ),
                                        autocast=False,
                                    ),
                                    UMAP(n_components=3, n_neighbors=15, random_state=1337),
                                    UMAP(n_components=3, n_neighbors=30, random_state=1337),
                                    UMAP(n_components=3, n_neighbors=45, random_state=1337),
                                ],
                                # estimators=[
                                #     Pipeline(
                                #         steps=[
                                #             (
                                #                 'embedder',
                                #                 AutoencoderEmbedder(
                                #                     batch_size=1024,
                                #                     epochs=30,
                                #                     layer_units=[32, 24, 16],
                                #                     denoise=True,
                                #                     learning_rate=1e-4,
                                #                     batch_norm_eps=1e-3,
                                #                     device='cuda',
                                #                     compiler=CompilerBackend.JIT,
                                #                     learning_schedule=LearningSchedule(
                                #                         scheduler=SchedulerType.COSINE,
                                #                         warmup_epochs=2,
                                #                         warmup_start_factor=0.1,
                                #                         cosine_min_lr_ratio=0.01,
                                #                     ),
                                #                     early_stopping=EarlyStopping(
                                #                         val_fraction=0.1,
                                #                         patience=3,
                                #                         min_epochs=3,
                                #                     ),
                                #                     autocast=True,
                                #                 ),
                                #             ),
                                #             (
                                #                 'quantile',
                                #                 QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=RANDOM_SEED),
                                #             )
                                #         ],
                                #     ),
                                #     Pipeline(
                                #         steps=[
                                #             (
                                #                 'embedder',
                                #                 GenerativeAdversarialNetworkEmbedder(
                                #                     batch_size=256,
                                #                     epochs=20,
                                #                     latent_dim=10,
                                #                     generator_layer_units=[16, 24, 32],
                                #                     discriminator_layer_units=[32, 24, 16],
                                #                     learning_rate=1e-4,
                                #                     device='cuda',
                                #                     compiler=CompilerBackend.JIT,
                                #                     learning_schedule=LearningSchedule(
                                #                         scheduler=SchedulerType.COSINE,
                                #                         warmup_epochs=1,
                                #                         warmup_start_factor=0.1,
                                #                         cosine_min_lr_ratio=0.01,
                                #                     ),
                                #                     autocast=False,
                                #                 ),
                                #             ),
                                #             (
                                #                 'quantile',
                                #                 QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=RANDOM_SEED),
                                #             )
                                #         ],
                                #     ),
                                #     Pipeline(
                                #         steps=[
                                #             (
                                #                 'embedder',
                                #                 UMAP(n_components=3, n_neighbors=15, random_state=RANDOM_SEED),
                                #             ),
                                #             (
                                #                 'quantile',
                                #                 QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=RANDOM_SEED),
                                #             ),
                                #         ],
                                #     ),
                                #     Pipeline(
                                #         steps=[
                                #             (
                                #                 'embedder',
                                #                 UMAP(n_components=3, n_neighbors=30, random_state=RANDOM_SEED),
                                #             ),
                                #             (
                                #                 'quantile',
                                #                 QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=RANDOM_SEED),
                                #             ),
                                #         ],
                                #     ),
                                #     Pipeline(
                                #         steps=[
                                #             (
                                #                 'embedder',
                                #                 UMAP(n_components=3, n_neighbors=45, random_state=RANDOM_SEED),
                                #             ),
                                #             (
                                #                 'quantile',
                                #                 QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=RANDOM_SEED),
                                #             ),
                                #         ],
                                #     ),
                                # ],
                            ),
                        ),
                        (
                            'ensembler',
                            CombinatorialEnsembler(
                                ensemble_metric_function=metric,
                                ensemble_metric_greater_is_better=greater_is_better,
                                ensemble_type=EnsembleType.SUM_AND_RANK,
                                mix_combinatorial_cap=300,
                                cv=NumeraiTimeSeriesSplitter(cv=5, embargo=12),
                                estimators=[
                                    # EstimatorConfig(
                                    #     name='mp',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='mp',
                                    #         estimator=Pipeline(
                                    #             steps=[
                                    #                 ('features', NumeraiFeaturesSelector()),
                                    #                 (
                                    #                     'target',
                                    #                     NumeraiTargetSelector(
                                    #                         estimator=MLPRegressor(
                                    #                             hidden_layer_sizes=(256, 128),
                                    #                             activation='tanh',
                                    #                             alpha=1e-5,
                                    #                             learning_rate_init=1e-4,
                                    #                             learning_rate='constant',
                                    #                             solver='adam',
                                    #                             max_iter=600,
                                    #                             early_stopping=True,
                                    #                             validation_fraction=0.15,
                                    #                             n_iter_no_change=25,
                                    #                             batch_size=128,
                                    #                             random_state=1337,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_victor_20', 'target', 'target_ender_20', 'target_charlie_20', 'target_claudia_20', 'target_waldo_20', 'target_tyler_20', 'target_ralph_20', 'target_sam_20', 'target_xerxes_20', 'target_echo_20', 'target_caroline_20', 'target_rowan_20', 'target_cyrusd_20', 'target_delta_20', 'target_teager2b_20', 'target_jasper_20', 'target_alpha_20', 'target_bravo_20', 'target_agnes_20', 'target_ender_60', 'target_teager2b_60', 'target_waldo_60', 'target_xerxes_60', 'target_claudia_60', 'target_charlie_60', 'target_tyler_60', 'target_ralph_60', 'target_alpha_60', 'target_jasper_60', 'target_rowan_60', 'target_echo_60', 'target_cyrusd_60', 'target_caroline_60', 'target_sam_60', 'target_bravo_60', 'target_victor_60', 'target_agnes_60', 'target_delta_60'],
                                    #             'target__estimator__hidden_layer_sizes': [(64,), (128,), (128, 64), (256, 128)],
                                    #             'target__estimator__activation': ['relu', 'tanh'],
                                    #             'target__estimator__alpha': [1e-5, 1e-3, 1e-2],
                                    #             'target__estimator__learning_rate_init': [1e-4, 1e-3],
                                    #             'target__estimator__learning_rate': ['constant', 'adaptive'],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='mp',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_victor_20',
                                                        estimator=MLPRegressor(
                                                            hidden_layer_sizes=(256, 128),
                                                            activation='tanh',
                                                            alpha=1e-5,
                                                            learning_rate_init=1e-4,
                                                            learning_rate='constant',
                                                            solver='adam',
                                                            max_iter=600,
                                                            early_stopping=True,
                                                            validation_fraction=0.15,
                                                            n_iter_no_change=25,
                                                            random_state=1337,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='cb',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='cb',
                                    #         estimator=Pipeline(
                                    #             steps=[
                                    #                 ('features', NumeraiFeaturesSelector()),
                                    #                 (
                                    #                     'target',
                                    #                     NumeraiTargetSelector(
                                    #                         estimator=CatBoostRegressor(
                                    #                             depth=6,
                                    #                             learning_rate=0.03,
                                    #                             l2_leaf_reg=10,
                                    #                             bagging_temperature=1,
                                    #                             rsm=0.7,
                                    #                             border_count=128,
                                    #                             loss_function='Huber:delta=1.0',
                                    #                             eval_metric='RMSE',
                                    #                             iterations=1200,  # large sample size benefits from long boosting; 1500 if learning rate is small
                                    #                             random_strength=5,  # useful when many latent dimensions compete: helps reduce greedy split overfitting, especially useful when UMAP dimensions dominate splits
                                    #                             bootstrap_type='Bayesian',
                                    #                             verbose=0,
                                    #                             thread_count=-1,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_sam_20', 'target_victor_20', 'target_caroline_20', 'target_cyrusd_20', 'target_xerxes_20', 'target_echo_20', 'target_tyler_20', 'target_ralph_20', 'target_waldo_20', 'target_victor_60', 'target', 'target_ender_20', 'target_charlie_20', 'target_teager2b_20', 'target_bravo_20', 'target_alpha_20', 'target_caroline_60', 'target_delta_20', 'target_sam_60', 'target_waldo_60', 'target_ender_60', 'target_claudia_20', 'target_rowan_20', 'target_cyrusd_60', 'target_tyler_60', 'target_ralph_60', 'target_teager2b_60', 'target_agnes_20', 'target_jasper_60', 'target_xerxes_60', 'target_jasper_20', 'target_charlie_60', 'target_claudia_60', 'target_rowan_60', 'target_echo_60', 'target_alpha_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60'],
                                    #             'target__estimator__depth': [4, 6],  # embeddings can make deeper trees unstable; start shallow
                                    #             'target__estimator__learning_rate': [0.02, 0.03],  # 0.03 often strongest default; 0.01 if using many iterations; avoid large >0.1 for noisy targets
                                    #             'target__estimator__l2_leaf_reg': [10, 30],  # embeddings often need stronger regularization; higher values reduce overfitting; 3 baseline; 10–20 often surprisingly strong for Numerai
                                    #             'target__estimator__bagging_temperature': [1, 3],  # very important when target is noisy; 0 = deterministic baseline, 1–3 = stochastic improves regularization (for Numerai this often improves validation stability)
                                    #             'target__estimator__rsm': [0.5, 0.7],  # feature subsampling often improves orthogonality
                                    #             'target__estimator__border_count': [64, 128],  # this controls quantization granularity; worth including once because embeddings react to quantization
                                    #             'target__estimator__loss_function': ['RMSE', 'Huber:delta=1.0'],  # RMSE gives stronger fit; Huber often gives smoother residual signal
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='cb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_sam_20',
                                                        estimator=CatBoostRegressor(
                                                            depth=6,
                                                            learning_rate=0.03,
                                                            l2_leaf_reg=10,
                                                            bagging_temperature=1,
                                                            rsm=0.7,
                                                            border_count=128,
                                                            loss_function='Huber:delta=1.0',
                                                            eval_metric='RMSE',
                                                            iterations=1200,
                                                            random_strength=5,
                                                            bootstrap_type='Bayesian',
                                                            verbose=0,
                                                            thread_count=-1,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='lb',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='lb',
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
                                    #             'target__target': ['target_tyler_20', 'target_teager2b_20', 'target_cyrusd_20', 'target_ender_20', 'target_ralph_20', 'target', 'target_caroline_20', 'target_echo_20', 'target_waldo_20', 'target_victor_20', 'target_sam_20', 'target_rowan_20', 'target_xerxes_20', 'target_charlie_20', 'target_alpha_20', 'target_claudia_20', 'target_bravo_20', 'target_jasper_20', 'target_delta_20', 'target_ender_60', 'target_claudia_60', 'target_agnes_20', 'target_teager2b_60', 'target_jasper_60', 'target_rowan_60', 'target_caroline_60', 'target_charlie_60', 'target_sam_60', 'target_cyrusd_60', 'target_ralph_60', 'target_xerxes_60', 'target_waldo_60', 'target_victor_60', 'target_alpha_60', 'target_tyler_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60'],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='lb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_teager2b_20',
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
                                    #     name='xb',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='xb',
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
                                    #             'target__target': ['target_tyler_20', 'target_teager2b_20', 'target_cyrusd_20', 'target_ender_20', 'target_ralph_20', 'target', 'target_caroline_20', 'target_echo_20', 'target_waldo_20', 'target_victor_20', 'target_sam_20', 'target_rowan_20', 'target_xerxes_20', 'target_charlie_20', 'target_alpha_20', 'target_claudia_20', 'target_bravo_20', 'target_jasper_20', 'target_delta_20', 'target_ender_60', 'target_claudia_60', 'target_agnes_20', 'target_teager2b_60', 'target_jasper_60', 'target_rowan_60', 'target_caroline_60', 'target_charlie_60', 'target_sam_60', 'target_cyrusd_60', 'target_ralph_60', 'target_xerxes_60', 'target_waldo_60', 'target_victor_60', 'target_alpha_60', 'target_tyler_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60'],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='xb',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_teager2b_20',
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
                                    #     name='rf3',
                                    #     estimator=OptunaSearchCV(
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
                                    #                             random_state=1337,
                                    #                             max_depth=16,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_distributions={
                                    #             'target__target': CategoricalDistribution(['target_teager2b_20', 'target', 'target_ender_20', 'target_waldo_20', 'target_alpha_20', 'target_tyler_20', 'target_rowan_20', 'target_claudia_20', 'target_jasper_20', 'target_caroline_20', 'target_ralph_20', 'target_ender_60', 'target_charlie_20', 'target_bravo_20', 'target_cyrusd_20', 'target_victor_20', 'target_echo_20', 'target_sam_20', 'target_xerxes_20', 'target_teager2b_60', 'target_jasper_60', 'target_claudia_60', 'target_rowan_60', 'target_delta_20', 'target_waldo_60', 'target_charlie_60', 'target_cyrusd_60', 'target_ralph_60', 'target_victor_60', 'target_caroline_60', 'target_alpha_60', 'target_xerxes_60', 'target_tyler_60', 'target_agnes_20', 'target_sam_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60']),
                                    #             'target__estimator__n_estimators': CategoricalDistribution([100, 500, 1000]),
                                    #             'target__estimator__min_samples_leaf': CategoricalDistribution([200, 250, 300]),
                                    #             'target__estimator__max_features': CategoricalDistribution([1.0, 2]),
                                    #         },
                                    #         max_iter=80,
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    # EstimatorConfig(
                                    #     name='rf2',
                                    #     estimator=GASearchCV(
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
                                    #                             random_state=1337,
                                    #                             max_depth=16,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': Categorical(['target_teager2b_20', 'target', 'target_ender_20', 'target_waldo_20', 'target_alpha_20', 'target_tyler_20', 'target_rowan_20', 'target_claudia_20', 'target_jasper_20', 'target_caroline_20', 'target_ralph_20', 'target_ender_60', 'target_charlie_20', 'target_bravo_20', 'target_cyrusd_20', 'target_victor_20', 'target_echo_20', 'target_sam_20', 'target_xerxes_20', 'target_teager2b_60', 'target_jasper_60', 'target_claudia_60', 'target_rowan_60', 'target_delta_20', 'target_waldo_60', 'target_charlie_60', 'target_cyrusd_60', 'target_ralph_60', 'target_victor_60', 'target_caroline_60', 'target_alpha_60', 'target_xerxes_60', 'target_tyler_60', 'target_agnes_20', 'target_sam_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60']),
                                    #             'target__estimator__n_estimators': Categorical([100, 500, 1000]),
                                    #             'target__estimator__min_samples_leaf': Categorical([200, 250, 300]),
                                    #             'target__estimator__max_features': Categorical([1.0, 2]),
                                    #         },
                                    #         verbose=1,
                                    #         evolution_config=EvolutionConfig(
                                    #             population_size=16,
                                    #             generations=12,
                                    #             crossover_probability=ExponentialAdapter(0.85, 0.45, 0.08),
                                    #             mutation_probability=InverseAdapter(0.18, 0.55, 0.12),
                                    #         ),
                                    #         population_config=PopulationConfig(
                                    #             initializer='smart',
                                    #         ),
                                    #         runtime_config=RuntimeConfig(n_jobs=1, parallel_backend='auto', use_cache=True, verbose=True),
                                    #         optimization_config=OptimizationConfig(
                                    #             local_search=True,
                                    #             local_search_top_k=2,
                                    #             local_search_steps=2,
                                    #             diversity_control=True,
                                    #             random_immigrants_fraction=0.15,
                                    #             fitness_sharing=True,
                                    #         ),
                                    #     ),
                                    # ),
                                    # EstimatorConfig(
                                    #     name='rf1',
                                    #     estimator=RandomizedSearchCV(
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
                                    #                             random_state=1337,
                                    #                             max_depth=16,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_distributions={
                                    #             'target__target': ['target_teager2b_20', 'target', 'target_ender_20', 'target_waldo_20', 'target_alpha_20', 'target_tyler_20', 'target_rowan_20', 'target_claudia_20', 'target_jasper_20', 'target_caroline_20', 'target_ralph_20', 'target_ender_60', 'target_charlie_20', 'target_bravo_20', 'target_cyrusd_20', 'target_victor_20', 'target_echo_20', 'target_sam_20', 'target_xerxes_20', 'target_teager2b_60', 'target_jasper_60', 'target_claudia_60', 'target_rowan_60', 'target_delta_20', 'target_waldo_60', 'target_charlie_60', 'target_cyrusd_60', 'target_ralph_60', 'target_victor_60', 'target_caroline_60', 'target_alpha_60', 'target_xerxes_60', 'target_tyler_60', 'target_agnes_20', 'target_sam_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60'],
                                    #             'target__estimator__n_estimators': [100, 500, 1000],
                                    #             'target__estimator__min_samples_leaf': [200, 250, 300],
                                    #             'target__estimator__max_features': [1.0, 2],
                                    #         },
                                    #         n_iter=80,
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    # EstimatorConfig(
                                    #     name='rf',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='rf',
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
                                    #                             random_state=1337,
                                    #                             max_depth=16,
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_teager2b_20', 'target', 'target_ender_20', 'target_waldo_20', 'target_alpha_20', 'target_tyler_20', 'target_rowan_20', 'target_claudia_20', 'target_jasper_20', 'target_caroline_20', 'target_ralph_20', 'target_ender_60', 'target_charlie_20', 'target_bravo_20', 'target_cyrusd_20', 'target_victor_20', 'target_echo_20', 'target_sam_20', 'target_xerxes_20', 'target_teager2b_60', 'target_jasper_60', 'target_claudia_60', 'target_rowan_60', 'target_delta_20', 'target_waldo_60', 'target_charlie_60', 'target_cyrusd_60', 'target_ralph_60', 'target_victor_60', 'target_caroline_60', 'target_alpha_60', 'target_xerxes_60', 'target_tyler_60', 'target_agnes_20', 'target_sam_60', 'target_echo_60', 'target_bravo_60', 'target_delta_60', 'target_agnes_60'],
                                    #             'target__estimator__n_estimators': [100, 500, 1000],
                                    #             'target__estimator__min_samples_leaf': [200, 250, 300],
                                    #             'target__estimator__max_features': [1.0, 2],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='rf',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_teager2b_20',
                                                        estimator=RandomForestRegressor(
                                                            n_estimators=1000,
                                                            min_samples_leaf=300,
                                                            max_features=2,
                                                            random_state=1337,
                                                            max_depth=16,
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    EstimatorConfig(
                                        name='tp',
                                        estimator=NumeraiTargetSelector(
                                            estimator=FitDownsamplerByEra(
                                                estimator=TPOTRegressorWrapper(
                                                    generations=1,
                                                    max_time_mins=None,
                                                    max_eval_time_mins=15.0,
                                                    population_size=100,
                                                    scorers=scorer,
                                                    cv=splitter,
                                                    n_jobs=cpu_count(logical=False),
                                                    memory='/tmp/tpot',
                                                    verbose=3,
                                                    random_state=1337,
                                                ),
                                                era_stride=12,
                                                era_offset=0,
                                            ),
                                            target='target',
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='rn',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='rn',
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
                                    #                             compiler=CompilerBackend.JIT,
                                    #                             learning_schedule=LearningSchedule(
                                    #                                 scheduler=SchedulerType.ONE_CYCLE,
                                    #                                 one_cycle_pct_start=0.1,
                                    #                             ),
                                    #                             early_stopping=EarlyStopping(
                                    #                                 val_fraction=0.1,
                                    #                                 patience=5,
                                    #                                 min_epochs=3,
                                    #                             ),
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_caroline_20', 'target_ralph_20', 'target_xerxes_20', 'target_victor_20', 'target_rowan_20', 'target', 'target_cyrusd_20', 'target_teager2b_60', 'target_ender_20', 'target_cyrusd_60', 'target_waldo_20', 'target_charlie_20', 'target_claudia_20', 'target_teager2b_20', 'target_sam_20', 'target_caroline_60', 'target_echo_20', 'target_ralph_60', 'target_claudia_60', 'target_tyler_20', 'target_bravo_20', 'target_sam_60', 'target_delta_20', 'target_alpha_20', 'target_xerxes_60', 'target_delta_60', 'target_agnes_20', 'target_victor_60', 'target_tyler_60', 'target_jasper_20', 'target_ender_60', 'target_charlie_60', 'target_rowan_60', 'target_waldo_60', 'target_jasper_60', 'target_echo_60', 'target_alpha_60', 'target_bravo_60', 'target_agnes_60'],
                                    #             # 'target__estimator__hidden_dim': [64, 128, 256, 512],
                                    #             # 'target__estimator__num_blocks': [2, 3, 4, 6],
                                    #             # 'target__estimator__dropout_rate': [0.1, 0.2],
                                    #             # 'target__estimator__learning_rate': [0.001, 3e-4],
                                    #             # 'target__estimator__epochs': [20, 50, 100],
                                    #             # 'target__estimator__batch_size': [64, 128, 256, 1024, 2048],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='rn',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_caroline_20',
                                                        estimator=ResNetRegressor(
                                                            hidden_dim=128,
                                                            num_blocks=3,
                                                            dropout_rate=0.2,
                                                            learning_rate=0.001,
                                                            weight_decay=1e-4,
                                                            epochs=50,
                                                            batch_size=2048,
                                                            device='cuda',
                                                            compiler=CompilerBackend.JIT,
                                                            learning_schedule=LearningSchedule(
                                                                scheduler=SchedulerType.ONE_CYCLE,
                                                                one_cycle_pct_start=0.1,
                                                            ),
                                                            early_stopping=EarlyStopping(
                                                                val_fraction=0.1,
                                                                patience=5,
                                                                min_epochs=3,
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='nn',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='nn',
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
                                    #                             compiler=CompilerBackend.JIT,
                                    #                             autocast=True,
                                    #                             learning_schedule=LearningSchedule(
                                    #                                 scheduler=SchedulerType.ONE_CYCLE,
                                    #                                 one_cycle_pct_start=0.1,
                                    #                             ),
                                    #                             early_stopping=EarlyStopping(
                                    #                                 val_fraction=0.1,
                                    #                                 patience=5,
                                    #                                 min_epochs=3,
                                    #                             ),
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_caroline_60', 'target_xerxes_20', 'target_tyler_20', 'target_victor_60', 'target_victor_20', 'target_caroline_20', 'target_waldo_60', 'target_teager2b_60', 'target_rowan_60', 'target_ender_20', 'target_ralph_60', 'target_agnes_20', 'target_ralph_20', 'target_cyrusd_20', 'target_tyler_60', 'target_sam_60', 'target_ender_60', 'target_charlie_20', 'target_delta_20', 'target_jasper_20', 'target_echo_20', 'target_claudia_20', 'target_charlie_60', 'target_rowan_20', 'target_echo_60', 'target_sam_20', 'target_teager2b_20', 'target_bravo_60', 'target', 'target_waldo_20', 'target_xerxes_60', 'target_claudia_60', 'target_cyrusd_60', 'target_delta_60', 'target_bravo_20', 'target_alpha_60', 'target_alpha_20', 'target_jasper_60', 'target_agnes_60'],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='nn',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_caroline_60',
                                                        estimator=FeedforwardNeuralNetworkRegressor(
                                                            layer_units=[32, 16],
                                                            learning_rate=1e-4,
                                                            regularization_scale=1e-3,
                                                            epochs=24,
                                                            batch_size=2048,
                                                            device='cuda',
                                                            compiler=CompilerBackend.JIT,
                                                            autocast=True,
                                                            learning_schedule=LearningSchedule(
                                                                scheduler=SchedulerType.ONE_CYCLE,
                                                                one_cycle_pct_start=0.1,
                                                            ),
                                                            early_stopping=EarlyStopping(
                                                                val_fraction=0.1,
                                                                patience=5,
                                                                min_epochs=3,
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='wd',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='wd',
                                    #         estimator=Pipeline(
                                    #             steps=[
                                    #                 ('features', NumeraiFeaturesSelector()),
                                    #                 (
                                    #                     'target',
                                    #                     NumeraiTargetSelector(
                                    #                         estimator=WideAndDeepRegressor(
                                    #                             model_type=ModelType.WIDE_AND_DEEP,
                                    #                             batch_size=256,  # 32
                                    #                             # 6 hidden layers of 50 units + a wide path needs more than
                                    #                             # the previous 2 epochs to converge. Small batch (256) gives
                                    #                             # many gradient updates per epoch, so 15 leaves room for the
                                    #                             # cosine decay window without overtraining on the noisy
                                    #                             # 60-day target.
                                    #                             epochs=15,
                                    #                             dropout_rate=0.1,
                                    #                             units=[50, 50, 50, 50, 50, 50],
                                    #                             # optimizer_type='sgd',
                                    #                             # optimizer_type='adagrad',
                                    #                             # optimizer_l1_regularization_strength=0.001,
                                    #                             # optimizer_l2_regularization_strength=0.001,
                                    #                             # learning_rate=0.1,
                                    #                             optimizer_type='adam',
                                    #                             optimizer_l1_regularization_strength=0.0,  # Not implemented
                                    #                             optimizer_l2_regularization_strength=0.0,  # Not implemented
                                    #                             learning_rate=0.001,
                                    #                             device='cuda',
                                    #                             compiler=CompilerBackend.JIT,
                                    #                             autocast=True,
                                    #                             learning_schedule=LearningSchedule(
                                    #                                 scheduler=SchedulerType.COSINE,
                                    #                                 warmup_epochs=1,
                                    #                                 warmup_start_factor=0.1,
                                    #                                 cosine_min_lr_ratio=0.01,
                                    #                             ),
                                    #                             early_stopping=EarlyStopping(
                                    #                                 val_fraction=0.1,
                                    #                                 patience=3,
                                    #                                 min_epochs=5,
                                    #                             ),
                                    #                         ),
                                    #                     ),
                                    #                 ),
                                    #             ],
                                    #         ),
                                    #         cv=splitter,
                                    #         scoring=scorer,
                                    #         param_grid={
                                    #             'target__target': ['target_jasper_60', 'target_tyler_60', 'target_ralph_20', 'target_rowan_60', 'target_sam_20', 'target_waldo_60', 'target_jasper_20', 'target_waldo_20', 'target_victor_60', 'target_caroline_60', 'target_xerxes_20', 'target_victor_20', 'target_ender_60', 'target_alpha_20', 'target_caroline_20', 'target_echo_60', 'target_echo_20', 'target_charlie_20', 'target_ralph_60', 'target_cyrusd_60', 'target_rowan_20', 'target_teager2b_60', 'target_teager2b_20', 'target_delta_20', 'target_claudia_20', 'target_bravo_20', 'target_charlie_60', 'target_tyler_20', 'target', 'target_xerxes_60', 'target_alpha_60', 'target_claudia_60', 'target_sam_60', 'target_agnes_20', 'target_agnes_60', 'target_bravo_60', 'target_ender_20', 'target_cyrusd_20', 'target_delta_60'],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='wd',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_jasper_60',
                                                        estimator=WideAndDeepRegressor(
                                                            model_type=ModelType.WIDE_AND_DEEP,
                                                            batch_size=256,
                                                            # 6 hidden layers of 50 units + a wide path needs more than
                                                            # the previous 2 epochs to converge. Small batch (256) gives
                                                            # many gradient updates per epoch, so 15 leaves room for the
                                                            # cosine decay window without overtraining on the noisy
                                                            # 60-day target.
                                                            epochs=15,
                                                            dropout_rate=0.1,
                                                            units=[50, 50, 50, 50, 50, 50],
                                                            optimizer_type='adam',
                                                            optimizer_l1_regularization_strength=0.0,
                                                            optimizer_l2_regularization_strength=0.0,
                                                            learning_rate=0.001,
                                                            device='cuda',
                                                            compiler=CompilerBackend.JIT,
                                                            autocast=True,
                                                            learning_schedule=LearningSchedule(
                                                                scheduler=SchedulerType.COSINE,
                                                                warmup_epochs=1,
                                                                warmup_start_factor=0.1,
                                                                cosine_min_lr_ratio=0.01,
                                                            ),
                                                            early_stopping=EarlyStopping(
                                                                val_fraction=0.1,
                                                                patience=3,
                                                                min_epochs=5,
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                    # EstimatorConfig(
                                    #     name='fm',
                                    #     estimator=WandbGridSearchCV(
                                    #         model_name='fm',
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
                                    #             'target__target': ['target_victor_20', 'target_tyler_20', 'target_caroline_20', 'target_sam_20', 'target_waldo_20', 'target_echo_20', 'target_ralph_20', 'target_cyrusd_20', 'target_tyler_60', 'target_victor_60', 'target_bravo_20', 'target_xerxes_20', 'target_charlie_20', 'target', 'target_ender_20', 'target_teager2b_20', 'target_sam_60', 'target_delta_20', 'target_caroline_60', 'target_alpha_20', 'target_waldo_60', 'target_ralph_60', 'target_agnes_20', 'target_rowan_20', 'target_echo_60', 'target_cyrusd_60', 'target_claudia_20', 'target_alpha_60', 'target_jasper_20', 'target_charlie_60', 'target_bravo_60', 'target_jasper_60', 'target_ender_60', 'target_xerxes_60', 'target_teager2b_60', 'target_rowan_60', 'target_delta_60', 'target_claudia_60', 'target_agnes_60'],
                                    #             # 'target__estimator__rank': [8, 10, 15],
                                    #             # 'target__estimator__alpha_0': [0.02, 1.0, 2.0, 5.0],
                                    #             # 'target__estimator__beta_0': [0.01, 0.1, 1.0, 2.0, 5.0],
                                    #             # 'target__estimator__gamma_0': [0.000001, 1.0],
                                    #         },
                                    #         verbose=10,
                                    #     ),
                                    # ),
                                    EstimatorConfig(
                                        name='fm',
                                        estimator=Pipeline(
                                            steps=[
                                                ('features', NumeraiFeaturesSelector()),
                                                (
                                                    'target',
                                                    NumeraiTargetSelector(
                                                        target='target_victor_20',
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
        ),
    ).run(config_content(__file__), 'run_config.py')
