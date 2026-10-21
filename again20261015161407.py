# FractalNet, TabM, TabNet
import gc
import io
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Generator, Protocol, cast

import numexpr
import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
from catboost import CatBoostRegressor
from numerai_tools.scoring import neutralize, numerai_corr
from pandas.api.typing import DataFrameGroupBy
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.base import (
    BaseEstimator,
    MetaEstimatorMixin,
    RegressorMixin,
    TransformerMixin,
)
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import BaseCrossValidator, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm
from xgboost import XGBRegressor

COLUMN_ERA = 'date'
COLUMN_FEATURE_PREFIX = 'feature'
COLUMN_ID = 'numerai_ticker'
COLUMN_PREDICTION = 'prediction'
COLUMN_INDEX_ERA = 0
COLUMN_INDEX_TARGET = 0
COLUMN_TARGET = 'target'
COLUMN_Y_PRED = 'y_pred'
COLUMN_Y_TRUE = 'y_true'
COLUMN_TRUE_CONTRIBUTION = 'tc'
COLUMN_ROUND_NUMBER = 'roundNumber'
COLUMN_MMC = 'mmc'
COLUMN_V2_CORR20 = 'v2_corr20'

RANDOM_SEED = 1337

logger = logging.getLogger('shrubbery')


def model_to_string(model: Any) -> str:
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    model_name = model.__class__.__name__
    model_parameters = model.get_params(deep=False)
    description = f'{model_name}; {model_parameters}'
    return description.replace(' ', '').replace('\n', '')


class PrintableModelMixin:
    def __str__(self) -> str:
        return model_to_string(self)

    def __repr__(self) -> str:
        return model_to_string(self)


class FitDownsamplerByEra(
    BaseEstimator, MetaEstimatorMixin, PrintableModelMixin
):
    def __init__(
        self, estimator: Any, era_stride: int, era_offset: int
    ) -> None:
        self.estimator = estimator
        self.era_stride = era_stride
        self.era_offset = era_offset

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs: dict[str, Any],
    ) -> 'FitDownsamplerByEra':
        if self.era_stride > 1:
            eras = sorted(np.unique(x[:, COLUMN_INDEX_ERA]).tolist())
            eras_last_index = len(eras) - 1 - self.era_offset
            eras_first_index = eras_last_index % self.era_stride
            eras_downsampled = eras[eras_first_index :: self.era_stride]
            downsampled = np.isin(x[:, COLUMN_INDEX_ERA], eras_downsampled)
            result = self.estimator.fit(
                x[downsampled], y[downsampled], **kwargs
            )
        else:
            result = self.estimator.fit(x, y, **kwargs)
        self.fitted_ = True
        return result

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.estimator.predict(x)


class NumeraiFeaturesSelector(ColumnTransformer):
    def __init__(self) -> None:
        super().__init__(
            transformers=[('drop_era', 'drop', COLUMN_INDEX_ERA)],
            remainder='passthrough',
        )


class NumeraiTargetSelector(RegressorMixin, MetaEstimatorMixin, BaseEstimator):
    def __init__(
        self, estimator: Any, target: int = COLUMN_INDEX_TARGET
    ) -> None:
        self.estimator = estimator
        self.target = target

    def fit(
        self, x: np.ndarray, y: np.ndarray, **kwargs: dict[str, Any]
    ) -> 'NumeraiTargetSelector':
        target = self.target
        if target >= y.shape[1]:
            target = COLUMN_INDEX_TARGET
        self.estimator.fit(x, y[:, [target]].ravel())
        self.fitted_ = True
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.estimator.predict(x)


class SchedulerType(str, Enum):
    COSINE = 'cosine'
    ONE_CYCLE = 'one_cycle'


def chronological_cut(rows: int, validation_fraction: float) -> int:
    return rows - math.ceil(validation_fraction * rows)


@dataclass(frozen=True)
class LearningSchedule:
    scheduler: SchedulerType
    warmup_epochs: int = 0
    warmup_start_factor: float = 0.1
    cosine_min_lr_ratio: float = 0.01
    one_cycle_pct_start: float = 0.1


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule: LearningSchedule | None,
    learning_rate: float,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """
    Build an LR scheduler from a LearningSchedule config, stepped once per epoch.
    Returns None when no scheduling is requested.
    """
    if schedule is None:
        return None
    main: torch.optim.lr_scheduler.LRScheduler | None = None
    match schedule.scheduler:
        case SchedulerType.ONE_CYCLE:
            if schedule.warmup_epochs > 0:
                raise ValueError(
                    'ONE_CYCLE has built-in warmup via pct_start; warmup_epochs must be 0'
                )
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=learning_rate,
                total_steps=epochs,
                pct_start=schedule.one_cycle_pct_start,
            )
        case SchedulerType.COSINE:
            main = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs - schedule.warmup_epochs,
                eta_min=learning_rate * schedule.cosine_min_lr_ratio,
            )
    if schedule.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=schedule.warmup_start_factor,
            total_iters=schedule.warmup_epochs,
        )
        if main is not None:
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, main],
                milestones=[schedule.warmup_epochs],
            )
        return warmup
    return main


@dataclass(frozen=True)
class EarlyStopping:
    val_fraction: float = 0.1
    patience: int = 5
    min_delta: float = 0.0
    min_epochs: int = 1


class EarlyStoppingState:
    def __init__(self, config: EarlyStopping) -> None:
        self.config = config
        self._best_loss = float('inf')
        self._epochs_without_improvement = 0

    def step(
        self,
        epoch: int,
        validation_loss: float,
    ) -> bool:
        """Update state; returns True when training should stop."""
        config = self.config
        if validation_loss < self._best_loss - config.min_delta:
            self._best_loss = validation_loss
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1
        if (
            epoch + 1 >= config.min_epochs
            and self._epochs_without_improvement >= config.patience
        ):
            return True
        return False


class ModelWrapper(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


class TorchEstimator(BaseEstimator, TransformerMixin, RegressorMixin):
    def __init__(
        self,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_schedule = learning_schedule
        self.early_stopping = early_stopping

    @property
    def _device(self) -> torch.device:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def train(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        x_training, y_training, x_validation, y_validation = x, y, None, None
        if self.early_stopping is not None:
            cut = chronological_cut(
                x.shape[0], self.early_stopping.val_fraction
            )
            x_training, x_validation = x[:cut], x[cut:]
            y_training, y_validation = y[:cut], y[cut:]
        module = self.module(input_dim=x_training.shape[1])
        model = ModelWrapper(module).to(self._device)
        rows = x_training.shape[0]
        optimizer, criterion = self.prepare(model)
        scheduler = make_scheduler(
            optimizer, self.learning_schedule, self.learning_rate, self.epochs
        )
        early_stopping_state = (
            EarlyStoppingState(self.early_stopping)
            if self.early_stopping is not None
            else None
        )
        for epoch in range(self.epochs):
            model.train()
            order = torch.randperm(rows, device=x_training.device)
            starts = range(0, rows, self.batch_size)
            for start in (progress := tqdm(starts)):
                indices = order[start : start + self.batch_size]
                x_batch, y_batch = x_training[indices], y_training[indices]
                optimizer.zero_grad()
                outputs = model(x_batch)
                metric = criterion(outputs.squeeze(), y_batch)
                metric.backward()
                optimizer.step()
                progress.set_description(
                    f'Training - epoch: {epoch}; metric: {metric:.4f}'
                )
            if scheduler is not None:
                scheduler.step()
            if (
                early_stopping_state is not None
                and x_validation is not None
                and y_validation is not None
            ):
                model.eval()
                with torch.no_grad():
                    validation_output = self._forward_in_chunks(
                        model, x_validation
                    )
                    validation_loss = criterion(
                        validation_output.squeeze(), y_validation
                    ).item()
                if early_stopping_state.step(epoch, validation_loss):
                    break
        return model

    def fit(self, x: np.ndarray, y: np.ndarray) -> 'TorchEstimator':
        x_tensor = torch.tensor(x, dtype=torch.float32).to(self._device)
        y_tensor = torch.tensor(y, dtype=torch.float32).to(self._device)
        model = self.train(x_tensor, y_tensor)
        self.serialized_model_ = io.BytesIO()
        torch.save(model.state_dict(), self.serialized_model_)
        self.serialized_model_.seek(0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_tensor = torch.tensor(x, dtype=torch.float32)
        self.serialized_model_.seek(0)
        module = self.module(input_dim=x.shape[1])
        model = ModelWrapper(module)
        # Load only weights (avoid executing arbitrary pickle code risk)
        model.load_state_dict(
            torch.load(
                self.serialized_model_,
                map_location=self._device,
                weights_only=True,
            )
        )
        self.serialized_model_.seek(0)
        model.eval().to(self._device)
        if self._device.type != 'cpu':
            torch.set_float32_matmul_precision('highest')
            model = torch.compile(
                model,
                backend='inductor',
                mode='max-autotune',
                dynamic=True,
            )
        with torch.inference_mode():
            result = self._forward_in_chunks(model, x_tensor)
        return result.cpu().numpy().squeeze()

    def _forward_in_chunks(
        self, model: nn.Module, x: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            [
                model(chunk.to(self._device)).clone()
                for chunk in x.split(self.batch_size)
            ]
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.transform(x)

    def module(self, input_dim: int) -> nn.Module:
        raise NotImplementedError('TorchEstimator.module not implemented')

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        raise NotImplementedError('TorchEstimator.module not implemented')


def variance_scaling_initializer_with_fan_in(module: nn.Module) -> None:
    """Initialize weights using variance scaling (with fan-in and factor of 1.0)."""
    for submodule in module.modules():
        if isinstance(submodule, nn.Linear):
            fan_in = submodule.weight.size(1)
            std = (1.0 / fan_in) ** 0.5
            nn.init.trunc_normal_(
                submodule.weight, mean=0.0, std=std, a=-2 * std, b=2 * std
            )
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)


class AutoencoderNetwork(nn.Module):
    def __init__(
        self, input_dim: int, layer_units: list[int], batch_norm_eps: float
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.layer_units = layer_units
        # Encoder
        encoder_layer_units = layer_units
        encoder_layers = []
        previous_units = input_dim
        for units in encoder_layer_units:
            encoder_layers.extend(
                [
                    nn.Linear(previous_units, units),
                    nn.BatchNorm1d(units, eps=batch_norm_eps),
                    nn.Sigmoid(),
                ]
            )
            previous_units = units
        # Decoder (symmetric)
        decoder_layer_units = layer_units[:-1][::-1] + [input_dim]
        decoder_layers = []
        for units in decoder_layer_units:
            decoder_layers.extend(
                [
                    nn.Linear(previous_units, units),
                    nn.BatchNorm1d(units, eps=batch_norm_eps),
                    nn.Sigmoid(),
                ]
            )
            previous_units = units
        # Two parts of the model
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)
        # Initialize weights
        variance_scaling_initializer_with_fan_in(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderEmbedder(TorchEstimator):
    def __init__(
        self,
        batch_size: int,
        epochs: int,
        layer_units: list[int],
        denoise: bool,
        learning_rate: float,
        batch_norm_eps: float,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.layer_units = layer_units
        self.denoise = denoise
        self.batch_norm_eps = batch_norm_eps

    def train(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        x = x.to(self._device)
        x_training, x_validation = x, None
        if self.early_stopping is not None:
            cut = chronological_cut(
                x.shape[0], self.early_stopping.val_fraction
            )
            x_training, x_validation = x[:cut], x[cut:]
        # Autoencoder
        input_dim = x_training.shape[1]
        module = AutoencoderNetwork(
            input_dim, self.layer_units, self.batch_norm_eps
        ).to(self._device)
        # Training
        x_clean = x_training
        rows = x_clean.shape[0]
        x_stddev = x_clean.var(dim=0).sqrt()
        optimizer = torch.optim.Adam(
            module.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-3,
        )
        criterion = nn.MSELoss()
        scheduler = make_scheduler(
            optimizer, self.learning_schedule, self.learning_rate, self.epochs
        )
        early_stopping_state = (
            EarlyStoppingState(self.early_stopping)
            if self.early_stopping is not None
            else None
        )
        for epoch in range(self.epochs):
            x_training = (
                x_clean + torch.randn_like(x_clean) * (0.1 * x_stddev)
                if self.denoise
                else x_clean
            )
            module.train()
            metric_sum = 0.0
            order = torch.randperm(rows, device=x_clean.device)
            starts = range(0, rows, self.batch_size)
            for i, start in enumerate(progress := tqdm(starts)):
                indices = order[start : start + self.batch_size]
                x_training_batch = x_training[indices]
                x_clean_batch = x_clean[indices]
                optimizer.zero_grad()
                outputs = module(x_training_batch)
                metric = criterion(outputs, x_clean_batch)
                metric.backward()
                torch.nn.utils.clip_grad_norm_(
                    module.parameters(), max_norm=1.0
                )
                optimizer.step()
                metric_sum += metric.item()
                metric_average = metric_sum / (i + 1)
                progress.set_description(
                    f'Training - epoch: {epoch}; loss: {metric_average:.4f}'
                )
            if scheduler is not None:
                scheduler.step()
            if early_stopping_state is not None and x_validation is not None:
                module.eval()
                with torch.no_grad():
                    validation_loss = criterion(
                        module(x_validation), x_validation
                    ).item()
                if early_stopping_state.step(epoch, validation_loss):
                    break
        return ModelWrapper(module.encoder)

    def module(self, input_dim: int) -> nn.Module:
        return AutoencoderNetwork(
            input_dim, self.layer_units, self.batch_norm_eps
        ).encoder


class GenericEmbedder(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        estimators: list,
        target_column_index: int,
    ) -> None:
        self.estimators = estimators
        self.target_column_index = target_column_index

    def fit(self, x: np.ndarray, y: np.ndarray) -> 'GenericEmbedder':
        x_training = x[:, (COLUMN_INDEX_ERA + 1) :].astype(np.float32)
        y_training = y[:, self.target_column_index].astype(np.float32)
        for estimator in self.estimators:
            all_indices = list(range(x_training.shape[0]))
            indices = np.array(all_indices)
            embedder_string = model_to_string(estimator)
            logger.info(f'Running embedder training {embedder_string}')
            before = time.time()
            estimator.fit_transform(x_training[indices], y_training[indices])
            after = time.time()
            delta = int(after - before)
            logger.info(f'Completed embedder training in {delta} seconds')
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        eras = x[:, : (COLUMN_INDEX_ERA + 1)]
        features = x[:, (COLUMN_INDEX_ERA + 1) :].astype(np.float32)
        embeddings = []
        for estimator in self.estimators:
            embedder_string = model_to_string(estimator)
            logger.info(f'Running embedder transformation {embedder_string}')
            embedded = estimator.transform(features)
            if embedded.dtype == np.int64:
                embedded = embedded.astype(np.float32)
            embeddings.append(embedded)
        return np.concatenate([eras] + [features] + embeddings, axis=1)


def relu_initializer(tensor: torch.Tensor) -> torch.Tensor:
    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(tensor)
    scale = 2.0 / max(1.0, fan_in)
    std = scale**0.5
    return nn.init.normal_(tensor, mean=0.0, std=std)


def output_initializer(tensor: torch.Tensor) -> torch.Tensor:
    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(tensor)
    scale = 1.0 / max(1.0, fan_in)
    std = scale**0.5
    return nn.init.normal_(tensor, mean=0.0, std=std)


def mse_with_weight_regularization(
    module: nn.Module, scale: float
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    mse = nn.MSELoss()

    def l2_regularization(
        y_prediction: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        reg_loss = sum(
            param.pow(2).sum()
            for param in module.parameters()
            if param.ndim > 1
        )
        return mse(y_prediction, y_true) + scale * reg_loss

    return l2_regularization


class FeedforwardNeuralNetworkRegressor(TorchEstimator):
    def __init__(
        self,
        layer_units: list[int],
        batch_size: int,
        learning_rate: float,
        regularization_scale: float,
        epochs: int,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.layer_units = layer_units
        self.regularization_scale = regularization_scale

    def module(self, input_dim: int) -> nn.Module:
        layers: list[nn.Module] = []
        # Embedder / feature extractor
        for units in self.layer_units:
            dense = nn.Linear(input_dim, units)
            relu_initializer(dense.weight)
            layers.append(dense)
            layers.append(nn.BatchNorm1d(units))
            layers.append(nn.LeakyReLU())
            input_dim = units
        # Regressor
        dense = nn.Linear(input_dim, 1)
        output_initializer(dense.weight)
        nn.init.zeros_(dense.bias)
        layers.append(dense)
        module = nn.Sequential(*layers)
        return module

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer = optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=0.0
        )
        criterion = mse_with_weight_regularization(
            model, self.regularization_scale
        )
        return (optimizer, criterion)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout_rate: float) -> None:
        super().__init__()
        self.dense1 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.dense2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.dense1(x)
        out = self.bn1(out)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.dense2(out)
        out = self.bn2(out)
        out = out + residual  # Skip connection
        out = self.activation(out)
        return out


class ResNetRegressor(TorchEstimator):
    def __init__(
        self,
        hidden_dim: int,
        num_blocks: int,
        dropout_rate: float,
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout_rate = dropout_rate
        self.weight_decay = weight_decay

    def module(self, input_dim: int) -> nn.Module:
        layers: list[nn.Module] = []
        # Input projection to hidden dimension
        layers.append(nn.Linear(input_dim, self.hidden_dim))
        layers.append(nn.BatchNorm1d(self.hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(self.dropout_rate))
        # Residual blocks
        for _ in range(self.num_blocks):
            layers.append(ResidualBlock(self.hidden_dim, self.dropout_rate))
        # Output projection (two-layer head with bottleneck)
        layers.append(nn.Linear(self.hidden_dim, self.hidden_dim // 2))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(self.dropout_rate))
        layers.append(nn.Linear(self.hidden_dim // 2, 1))
        layers.append(nn.Sigmoid())
        # Model
        module = nn.Sequential(*layers)
        return module

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.BCELoss()
        return (optimizer, criterion)


class WideAndDeepType(str, Enum):
    WIDE = 'wide'
    DEEP = 'deep'
    WIDE_AND_DEEP = 'wide_and_deep'


class OptimizerType(str, Enum):
    SGD = 'sgd'
    ADAM = 'adam'
    ADAGRAD = 'adagrad'


class WideModule(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        # Build a wide model using Sequential API
        # (linear regression with no activation)
        layers: list[nn.Module] = []
        layers.append(nn.BatchNorm1d(input_dim))
        layers.append(nn.Linear(input_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DeepModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        units: list[int],
        dropout_rate: float,
    ) -> None:
        super().__init__()
        # Build a deep model using Sequential API
        # (focusing solely on a deep neural network for regression)
        layers: list[nn.Module] = []
        for unit in units:
            layers.append(nn.Linear(input_dim, unit))
            layers.append(nn.BatchNorm1d(unit))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = unit
        # Output layer, no activation for regression
        layers.append(nn.Linear(input_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class WideAndDeepModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        units: list[int],
        dropout_rate: float,
    ) -> None:
        super().__init__()
        # The Wide and Deep architecture is a specific neural network
        # architecture introduced by Google for handling a combination
        # of memorization
        # (shallow, wide paths for memorizing sparse features)
        # and generalization
        # (deep paths for learning abstract representations).
        #
        # Define the deep path
        deep_layers: list[nn.Module] = []
        deep_input_dim = input_dim
        for unit in units:
            deep_layers.append(nn.Linear(deep_input_dim, unit))
            deep_layers.append(nn.BatchNorm1d(unit))
            deep_layers.append(nn.ReLU())
            deep_layers.append(nn.Dropout(dropout_rate))
            deep_input_dim = unit
        self.deep_model = nn.Sequential(*deep_layers)
        # Define the wide path (linear model)
        wide_layers: list[nn.Module] = []
        wide_input_dim = input_dim
        wide_layers.append(nn.BatchNorm1d(wide_input_dim))
        self.wide_model = nn.Sequential(*wide_layers)
        # Final output layer
        self.output_layer = nn.Linear(deep_input_dim + wide_input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide_output = self.wide_model(x)
        deep_output = self.deep_model(x)
        # Concatenate deep and wide paths
        combined = torch.cat([wide_output, deep_output], dim=1)
        return self.output_layer(combined)


def mse_with_l1_regularization(
    module: nn.Module, l1_scale: float
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    mse = nn.MSELoss()

    def regularized_loss(
        y_prediction: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        l1_loss = sum(param.abs().sum() for param in module.parameters())
        return mse(y_prediction, y_true) + l1_scale * l1_loss

    return regularized_loss


class WideAndDeepRegressor(TorchEstimator):
    def __init__(
        self,
        model_type: WideAndDeepType,
        batch_size: int,
        epochs: int,
        dropout_rate: float,
        units: list[int],
        optimizer_type: OptimizerType,
        optimizer_l1_regularization_strength: float,
        optimizer_l2_regularization_strength: float,
        learning_rate: float,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.model_type = model_type
        self.dropout_rate = dropout_rate
        self.units = units
        self.optimizer_type = optimizer_type
        self.optimizer_l1_regularization_strength = (
            optimizer_l1_regularization_strength
        )
        self.optimizer_l2_regularization_strength = (
            optimizer_l2_regularization_strength
        )

    def module(self, input_dim: int) -> nn.Module:
        module: nn.Module
        match self.model_type:
            case WideAndDeepType.WIDE:
                module = WideModule(input_dim)
            case WideAndDeepType.DEEP:
                module = DeepModule(
                    input_dim,
                    self.units,
                    self.dropout_rate,
                )
            case WideAndDeepType.WIDE_AND_DEEP:
                module = WideAndDeepModule(
                    input_dim,
                    self.units,
                    self.dropout_rate,
                )
            case _:
                raise NotImplementedError()
        return module

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer: torch.optim.Optimizer
        match self.optimizer_type:
            case OptimizerType.SGD:
                optimizer = optim.SGD(
                    model.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.optimizer_l2_regularization_strength,
                )
            case OptimizerType.ADAM:
                optimizer = optim.Adam(
                    model.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.optimizer_l2_regularization_strength,
                )
            case OptimizerType.ADAGRAD:
                optimizer = optim.Adagrad(
                    model.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.optimizer_l2_regularization_strength,
                )
            case _:
                raise NotImplementedError()
        criterion = mse_with_l1_regularization(
            model,
            self.optimizer_l1_regularization_strength,
        )
        return (optimizer, criterion)


def dense_block(
    input_dim: int, output_dim: int, dropout_rate: float
) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.BatchNorm1d(output_dim),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
    )


def sample_kept_paths(paths: int, drop_rate: float) -> list[bool]:
    kept = torch.rand(paths) >= drop_rate
    if not kept.any():
        kept[torch.randint(paths, (1,))] = True
    return kept.tolist()


class FractalBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        columns: int,
        dropout_rate: float,
        local_drop_rate: float,
    ) -> None:
        super().__init__()
        self.local_drop_rate = local_drop_rate
        self.shallow = dense_block(hidden_dim, hidden_dim, dropout_rate)
        self.deep = nn.ModuleList(
            FractalBlock(
                hidden_dim, columns - 1, dropout_rate, local_drop_rate
            )
            for _ in range(2 if columns > 1 else 0)
        )

    def _deep_path(self, x: torch.Tensor, column: int | None) -> torch.Tensor:
        for block in self.deep:
            x = block(x, column)
        return x

    def forward(self, x: torch.Tensor, column: int | None) -> torch.Tensor:
        if not self.deep or column == 0:
            return self.shallow(x)
        if column is not None:
            return self._deep_path(x, column - 1)
        kept = (
            sample_kept_paths(2, self.local_drop_rate)
            if self.training
            else [True, True]
        )
        outputs = []
        if kept[0]:
            outputs.append(self.shallow(x))
        if kept[1]:
            outputs.append(self._deep_path(x, None))
        return torch.stack(outputs).mean(dim=0)


class FractalNetModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        columns: int,
        blocks: int,
        dropout_rate: float,
        local_drop_rate: float,
        global_drop_ratio: float,
    ) -> None:
        super().__init__()
        self.columns = columns
        self.global_drop_ratio = global_drop_ratio
        self.input_layer = dense_block(input_dim, hidden_dim, dropout_rate)
        self.blocks = nn.ModuleList(
            FractalBlock(hidden_dim, columns, dropout_rate, local_drop_rate)
            for _ in range(blocks)
        )
        self.output_layer = nn.Linear(hidden_dim, 1)

    def _sample_global_column(self) -> int | None:
        if self.training and torch.rand(()) < self.global_drop_ratio:
            return int(torch.randint(self.columns, ()))
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        column = self._sample_global_column()
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x, column)
        return self.output_layer(x)


class FractalNetRegressor(TorchEstimator):
    def __init__(
        self,
        hidden_dim: int,
        columns: int,
        blocks: int,
        dropout_rate: float,
        local_drop_rate: float,
        global_drop_ratio: float,
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.hidden_dim = hidden_dim
        self.columns = columns
        self.blocks = blocks
        self.dropout_rate = dropout_rate
        self.local_drop_rate = local_drop_rate
        self.global_drop_ratio = global_drop_ratio
        self.weight_decay = weight_decay

    def module(self, input_dim: int) -> nn.Module:
        return FractalNetModule(
            input_dim,
            self.hidden_dim,
            self.columns,
            self.blocks,
            self.dropout_rate,
            self.local_drop_rate,
            self.global_drop_ratio,
        )

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        return (optimizer, nn.MSELoss())


class BatchEnsembleLinear(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, members: int, first: bool
    ) -> None:
        super().__init__()
        linear = nn.Linear(input_dim, output_dim)
        self.weight = linear.weight
        self.bias = nn.Parameter(linear.bias.detach().repeat(members, 1))
        self.r = nn.Parameter(
            torch.randint(0, 2, (members, input_dim)).float() * 2 - 1
            if first
            else torch.ones(members, input_dim)
        )
        self.s = nn.Parameter(torch.ones(members, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.r) @ self.weight.T * self.s + self.bias


class MemberHeads(nn.Module):
    def __init__(self, input_dim: int, members: int) -> None:
        super().__init__()
        bound = 1 / math.sqrt(input_dim)
        self.weight = nn.Parameter(
            torch.empty(members, input_dim).uniform_(-bound, bound)
        )
        self.bias = nn.Parameter(torch.empty(members).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.weight).sum(dim=-1) + self.bias


class TabMModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        members: int,
        hidden_dim: int,
        blocks: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.members = members
        layers: list[nn.Module] = []
        for block in range(blocks):
            layers.append(
                BatchEnsembleLinear(
                    input_dim, hidden_dim, members, first=block == 0
                )
            )
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.heads = MemberHeads(hidden_dim, members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1).expand(-1, self.members, -1)
        predictions = self.heads(self.backbone(x))
        if self.training:
            return predictions
        return predictions.mean(dim=1, keepdim=True)


def mean_member_mse(
    y_prediction: torch.Tensor, y_true: torch.Tensor
) -> torch.Tensor:
    if y_prediction.ndim == 2:
        y_true = y_true.unsqueeze(1)
    return (y_prediction - y_true).pow(2).mean()


class TabMRegressor(TorchEstimator):
    def __init__(
        self,
        members: int,
        hidden_dim: int,
        blocks: int,
        dropout_rate: float,
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.members = members
        self.hidden_dim = hidden_dim
        self.blocks = blocks
        self.dropout_rate = dropout_rate
        self.weight_decay = weight_decay

    def module(self, input_dim: int) -> nn.Module:
        return TabMModule(
            input_dim,
            self.members,
            self.hidden_dim,
            self.blocks,
            self.dropout_rate,
        )

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        return (optimizer, mean_member_mse)


def entmax15_threshold(x: torch.Tensor) -> torch.Tensor:
    x_sorted = torch.sort(x, dim=-1, descending=True).values
    rho = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    mean = x_sorted.cumsum(dim=-1) / rho
    mean_squared = x_sorted.pow(2).cumsum(dim=-1) / rho
    delta = (1 - rho * (mean_squared - mean.pow(2))) / rho
    tau = mean - delta.clamp(min=0).sqrt()
    support = (tau <= x_sorted).sum(dim=-1, keepdim=True)
    return tau.gather(-1, support - 1)


class Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.max(dim=-1, keepdim=True).values) / 2
        y = (x - entmax15_threshold(x)).clamp(min=0).pow(2)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        y_sqrt = y.sqrt()
        grad_input = grad_output * y_sqrt
        q = grad_input.sum(dim=-1, keepdim=True) / y_sqrt.sum(
            dim=-1, keepdim=True
        )
        return grad_input - q * y_sqrt


class GhostBatchNorm(nn.Module):
    def __init__(
        self, dim: int, virtual_batch_size: int, momentum: float
    ) -> None:
        super().__init__()
        self.virtual_batch_size = virtual_batch_size
        self.bn = nn.BatchNorm1d(dim, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self.bn(x)
        chunks = math.ceil(x.shape[0] / self.virtual_batch_size)
        return torch.cat([self.bn(chunk) for chunk in x.chunk(chunks)])


class GLULayer(nn.Module):
    def __init__(
        self,
        fc: nn.Linear,
        output_dim: int,
        virtual_batch_size: int,
        momentum: float,
    ) -> None:
        super().__init__()
        self.fc = fc
        self.bn = GhostBatchNorm(2 * output_dim, virtual_batch_size, momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.glu(self.bn(self.fc(x)), dim=-1)


class TabNetFeatureTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        shared_fcs: nn.ModuleList,
        independent_layers: int,
        virtual_batch_size: int,
        momentum: float,
    ) -> None:
        super().__init__()
        fcs = list(shared_fcs)
        layer_input_dim = output_dim if fcs else input_dim
        for _ in range(independent_layers):
            fcs.append(nn.Linear(layer_input_dim, 2 * output_dim, bias=False))
            layer_input_dim = output_dim
        self.layers = nn.ModuleList(
            GLULayer(fc, output_dim, virtual_batch_size, momentum)
            for fc in fcs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers[0](x)
        for layer in self.layers[1:]:
            x = (x + layer(x)) * math.sqrt(0.5)
        return x


class TabNetAttentiveTransformer(nn.Module):
    def __init__(
        self,
        attention_dim: int,
        input_dim: int,
        virtual_batch_size: int,
        momentum: float,
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(attention_dim, input_dim, bias=False)
        self.bn = GhostBatchNorm(input_dim, virtual_batch_size, momentum)

    def forward(
        self, prior: torch.Tensor, attention: torch.Tensor
    ) -> torch.Tensor:
        return Entmax15.apply(self.bn(self.fc(attention)) * prior)


def make_shared_fcs(
    input_dim: int, output_dim: int, layers: int
) -> nn.ModuleList:
    return nn.ModuleList(
        nn.Linear(
            input_dim if layer == 0 else output_dim,
            2 * output_dim,
            bias=False,
        )
        for layer in range(layers)
    )


def mask_entropy(mask: torch.Tensor) -> torch.Tensor:
    return -(mask * torch.log(mask + 1e-15)).sum(dim=1).mean()


class TabNetModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        decision_dim: int,
        attention_dim: int,
        steps: int,
        relaxation: float,
        shared_layers: int,
        independent_layers: int,
        virtual_batch_size: int,
        momentum: float,
    ) -> None:
        super().__init__()
        self.decision_dim = decision_dim
        self.relaxation = relaxation
        self.sparsity_loss = torch.zeros(())
        self.input_bn = nn.BatchNorm1d(input_dim, momentum=0.01)
        output_dim = decision_dim + attention_dim
        shared_fcs = make_shared_fcs(input_dim, output_dim, shared_layers)
        self.feature_transformers = nn.ModuleList(
            TabNetFeatureTransformer(
                input_dim,
                output_dim,
                shared_fcs,
                independent_layers,
                virtual_batch_size,
                momentum,
            )
            for _ in range(steps + 1)
        )
        self.attentive_transformers = nn.ModuleList(
            TabNetAttentiveTransformer(
                attention_dim, input_dim, virtual_batch_size, momentum
            )
            for _ in range(steps)
        )
        self.output_layer = nn.Linear(decision_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_bn(x)
        prior = torch.ones_like(x)
        attention = self.feature_transformers[0](x)[:, self.decision_dim :]
        decision = torch.zeros(
            x.shape[0], self.decision_dim, device=x.device, dtype=x.dtype
        )
        entropies = []
        for attentive_transformer, feature_transformer in zip(
            self.attentive_transformers, self.feature_transformers[1:]
        ):
            mask = attentive_transformer(prior, attention)
            entropies.append(mask_entropy(mask))
            prior = prior * (self.relaxation - mask)
            output = feature_transformer(mask * x)
            decision = decision + torch.relu(output[:, : self.decision_dim])
            attention = output[:, self.decision_dim :]
        if self.training:
            self.sparsity_loss = torch.stack(entropies).mean()
        return self.output_layer(decision)


def mse_with_sparsity_regularization(
    model: nn.Module, scale: float
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    mse = nn.MSELoss()

    def regularized_loss(
        y_prediction: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        loss = mse(y_prediction, y_true)
        if model.training:
            loss = loss + scale * model.module.sparsity_loss
        return loss

    return regularized_loss


class TabNetRegressor(TorchEstimator):
    def __init__(
        self,
        decision_dim: int,
        attention_dim: int,
        steps: int,
        relaxation: float,
        shared_layers: int,
        independent_layers: int,
        virtual_batch_size: int,
        momentum: float,
        sparsity_scale: float,
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        learning_schedule: LearningSchedule | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_schedule=learning_schedule,
            early_stopping=early_stopping,
        )
        self.decision_dim = decision_dim
        self.attention_dim = attention_dim
        self.steps = steps
        self.relaxation = relaxation
        self.shared_layers = shared_layers
        self.independent_layers = independent_layers
        self.virtual_batch_size = virtual_batch_size
        self.momentum = momentum
        self.sparsity_scale = sparsity_scale
        self.weight_decay = weight_decay

    def module(self, input_dim: int) -> nn.Module:
        return TabNetModule(
            input_dim,
            self.decision_dim,
            self.attention_dim,
            self.steps,
            self.relaxation,
            self.shared_layers,
            self.independent_layers,
            self.virtual_batch_size,
            self.momentum,
        )

    def prepare(
        self, model: nn.Module
    ) -> tuple[
        torch.optim.Optimizer,
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ]:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = mse_with_sparsity_regularization(
            model, self.sparsity_scale
        )
        return (optimizer, criterion)


def _calculate_validation_correlations(
    x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    validation_data = pd.DataFrame(
        np.concatenate(
            [
                x[:, COLUMN_INDEX_ERA].reshape(-1, 1),
                y_true.reshape(-1, 1),
                y_pred.reshape(-1, 1),
            ],
            axis=1,
        )
    ).set_axis([COLUMN_ERA, COLUMN_Y_TRUE, COLUMN_Y_PRED], axis=1)
    validation_correlations = validation_data.groupby(
        COLUMN_ERA, group_keys=False
    ).apply(
        lambda group: numerai_corr(
            group[[COLUMN_Y_PRED]], group[COLUMN_Y_TRUE]
        ).iloc[0],
        include_groups=False,
    )
    return validation_correlations


def _get_validation_data_grouped(
    x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[DataFrameGroupBy, list[int]]:
    feature_indices = list(range(COLUMN_INDEX_ERA + 1, x.shape[1]))
    validation_data = pd.DataFrame(
        np.concatenate(
            [
                x,
                y_true.reshape(-1, 1),
                y_pred.reshape(-1, 1),
            ],
            axis=1,
        )
    )
    columns = validation_data.columns.to_list()
    columns[COLUMN_INDEX_ERA] = COLUMN_ERA
    columns[-2] = COLUMN_Y_TRUE
    columns[-1] = COLUMN_Y_PRED
    validation_data = validation_data.set_axis(columns, axis=1)
    return (
        validation_data.groupby(COLUMN_ERA, group_keys=False),
        feature_indices,
    )


class Metric(Protocol):
    __name__: str
    greater_is_better: bool

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float: ...


# Numerai-specific sharpe ratio scorer
class PerEraSharpe:
    __name__ = 'Sharpe'
    greater_is_better = True

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        validation_correlations = _calculate_validation_correlations(
            x, y_true, y_pred
        )
        mean = validation_correlations.mean()
        std = validation_correlations.std(ddof=0)
        sharpe = mean / std
        return sharpe


# Max Drawdown
# Caution: It produces 0 when applied in-sample
# (running validation on the training dataset).
# The leakage happens because embedders are trained on the entire training set
# and only CombinatorialEnsembler splits off a hold-out set.
class PerEraMaxDrawdown:
    __name__ = 'Max Drawdown'
    greater_is_better = True

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        validation_correlations = _calculate_validation_correlations(
            x, y_true, y_pred
        )
        rolling_max = (
            (validation_correlations + 1)
            .cumprod()
            .rolling(window=9000, min_periods=1)  # arbitrarily large
            .max()
        )
        daily_value = (validation_correlations + 1).cumprod()
        max_drawdown = -((rolling_max - daily_value) / rolling_max).max()
        return max_drawdown


# APY
# Caution: It produces constant value when applied in-sample
# (running validation on the training dataset).
# The leakage happens because embedders are trained on the entire training set
# and only CombinatorialEnsembler splits off a hold-out set.
class PerEraMaxAPY:
    __name__ = 'APY'
    greater_is_better = True

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        validation_correlations = _calculate_validation_correlations(
            x, y_true, y_pred
        )
        payout_scores = validation_correlations.clip(-0.25, 0.25)
        payout_daily_value = (payout_scores + 1).cumprod()
        apy = (
            (
                (payout_daily_value.dropna().iloc[-1])
                ** (1 / len(payout_scores))
            )
            ** 49  # 52 weeks of compounding minus 3 for stake compounding lag
            - 1
        ) * 100
        return apy


# TODO: Max Feature Exposure causes: RuntimeWarning: invalid value encountered in divide
# Max Feature Exposure
class MaxFeatureExposure:
    __name__ = 'Max Feature Exposure'
    greater_is_better = False

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        # Check the feature exposure of your validation predictions
        validation_data_grouped, feature_indices = (
            _get_validation_data_grouped(x, y_true, y_pred)
        )
        max_per_era = cast(
            pd.Series,
            validation_data_grouped.apply(
                lambda group: (
                    group[feature_indices]
                    .corrwith(group[COLUMN_Y_PRED])
                    .abs()
                    .max()
                ),
                include_groups=False,
            ),
        )
        return float(max_per_era.mean())


# Feature Neutral Correlation
# https://docs.numer.ai/numerai-tournament/scoring/feature-neutral-correlation
class FeatureNeutralCorrelation:
    __name__ = 'FNC'
    greater_is_better = True

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        x = x[:, COLUMN_INDEX_ERA + 1 :]
        sub = (scipy.stats.rankdata(y_pred, method='ordinal') - 0.5) / len(
            y_pred
        )
        sub -= x.dot(np.linalg.pinv(x, rcond=1e-6).dot(sub))
        sub /= sub.std(ddof=0)
        fnc = np.corrcoef(scipy.stats.rankdata(sub, method='ordinal'), y_true)[
            0, 1
        ]
        return fnc


# Composite metric defined by a formula over named sub-metrics
class CompositeMetric:
    __name__ = 'Composite'

    def __init__(
        self,
        variables: dict[str, Callable],
        formula: str,
        greater_is_better: bool,
    ) -> None:
        self.variables = variables
        self.formula = formula
        self.greater_is_better = greater_is_better

    def __call__(
        self, x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        values: dict[str, float] = {
            name: metric(x, y_true, y_pred)
            for name, metric in self.variables.items()
        }
        return float(numexpr.evaluate(self.formula, local_dict=values))


class NumeraiScorer:
    def __init__(
        self,
        metric: Metric,
    ) -> None:
        self.metric = metric
        self.greater_is_better = metric.greater_is_better
        if hasattr(metric, '__name__'):
            self.__name__ = metric.__name__
        elif hasattr(metric, '__class__'):
            self.__name__ = metric.__class__.__name__
        else:
            self.__name__ = str(metric)

    def __call__(self, estimator: Any, x: np.ndarray, y: np.ndarray) -> float:
        ascending = 1.0 if self.greater_is_better else -1.0
        y_true = y
        if y.ndim > 1 and 1 not in y.shape:
            y_true = y_true[:, [COLUMN_INDEX_TARGET]]
        y_true = y_true.ravel()
        y_pred = estimator.predict(x)
        return ascending * self.metric(x, y_true, y_pred)

    def __str__(self) -> str:
        return str(self.__name__)


METRIC_PREDICTION_ID = 'Prediction ID'
METRIC_PREDICTION_VALUE = 'Metric'


def validation_metrics(
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_function: Callable,
    validation_stats: list[dict[str, float]],
    prediction_id: str,
) -> None:
    evaluation: dict[str, Any] = {METRIC_PREDICTION_ID: prediction_id}
    result = metric_function(x, y_true, y_pred)
    evaluation[METRIC_PREDICTION_VALUE] = result
    validation_stats.append(evaluation)
    logger.info(f'Validation {prediction_id}: {result}')
    return result


class NumeraiTimeSeriesSplitter(BaseCrossValidator):
    def __init__(self, cv: int, embargo: int) -> None:
        self.cv = cv
        self.embargo = embargo

    def get_n_splits(
        self, x: np.ndarray, y: np.ndarray, groups: Any = None
    ) -> int:  # ty: ignore[invalid-method-override]
        # See also:
        # - https://scikit-learn.org/stable/glossary.html#term-get_n_splits
        return self.cv

    def split(
        self, x: np.ndarray, y: np.ndarray, groups: Any = None
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:  # ty: ignore[invalid-method-override]
        # See also:
        # - https://scikit-learn.org/stable/glossary.html#term-split
        assert x is not None, 'Training vector was not provided'
        assert y is not None, 'Target values were not provided'
        assert x.shape[0] == y.shape[0], 'Mismatch of input shapes'

        eras = x[:, COLUMN_INDEX_ERA]
        all_train_eras = np.unique(eras)
        len_split = len(all_train_eras) // self.cv
        test_splits = [
            all_train_eras[i * len_split : (i + 1) * len_split]
            for i in range(self.cv)
        ]
        # Fix the last test split to have all the last eras,
        # in case the number of eras wasn't divisible by cv
        remainder = len(all_train_eras) % self.cv
        if remainder != 0:
            test_splits[-1] = np.append(
                test_splits[-1], all_train_eras[-remainder:]
            )

        train_splits = []
        for test_split in test_splits:
            test_split_max = int(np.max(test_split))
            test_split_min = int(np.min(test_split))
            # Get all of the eras that aren't in the test split
            train_split_not_embargoed = [
                e
                for e in all_train_eras
                if not (test_split_min <= int(e) <= test_split_max)
            ]
            # Embargo the train split so we have no leakage.
            # one era is length 5, so we need to embargo
            # by target_length/5 eras.
            # To be consistent for all targets, let's embargo everything
            # by 60/5 == 12 eras.
            train_split = [
                e
                for e in train_split_not_embargoed
                if abs(int(e) - test_split_max) > self.embargo
                and abs(int(e) - test_split_min) > self.embargo
            ]
            train_splits.append(train_split)

        # Convenient way to iterate over train and test splits
        training_data = pd.DataFrame(x)
        train_test_zip = zip(train_splits, test_splits)
        for train_test_split in train_test_zip:
            train_split, test_split = train_test_split
            train_split_index = training_data[COLUMN_INDEX_ERA].isin(
                train_split
            )
            test_split_index = training_data[COLUMN_INDEX_ERA].isin(test_split)
            train_split_shape = train_split_index[train_split_index].shape
            test_split_shape = test_split_index[test_split_index].shape
            logger.info(f'Train split shape: {train_split_shape}')
            logger.info(f'Test split shape: {test_split_shape}')
            # Using `.copy(deep=True)` for better performance
            train_split_array = train_split_index.copy(deep=True).to_numpy(
                dtype=np.bool_
            )
            test_split_array = test_split_index.copy(deep=True).to_numpy(
                dtype=np.bool_
            )
            yield train_split_array, test_split_array


def _encode(decoded: set[str]) -> str:
    return '_'.join(sorted(list(decoded)))


def _decode(encoded: str) -> set[str]:
    return set(encoded.split('_'))


def _sort_reports(lut: dict, ascending: bool) -> list:
    return sorted(lut.items(), key=lambda item: item[1], reverse=not ascending)


def next_mix(lut: dict, ascending: bool) -> str | None:
    reports = _sort_reports(lut, ascending)
    length = len(reports)
    if length < 2:
        return None
    for i in range(length - 1):
        a = _decode(reports[i][0])
        for j in range(i + 1, length):
            b = _decode(reports[j][0])
            ab = _encode(a.union(b))
            if ab not in lut:
                return ab
    return None


def top_mix(lut: dict, ascending: bool) -> str | None:
    reports = _sort_reports(lut, ascending)
    return reports[0][0] if reports else None


def mix_by_sum_and_rank(y_preds: np.ndarray) -> np.ndarray:
    return pd.DataFrame(y_preds).sum(axis=1).rank(pct=True).to_numpy()


def mix_predictions(
    predictions: dict[str, np.ndarray],
    pred_cols: list[str],
) -> np.ndarray:
    return mix_by_sum_and_rank(
        np.concatenate(
            [predictions[pred_col].reshape(-1, 1) for pred_col in pred_cols],
            axis=1,
        )
    )


def mix_all(
    x: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    ensemble_metric_function: Callable,
    validation_stats: list[dict[str, float]],
    pred_cols: list[str],
) -> None:
    predictions_name = _encode(set(pred_cols))
    y_prediction = mix_predictions(predictions, pred_cols)
    predictions[predictions_name] = y_prediction
    validation_metrics(
        x,
        y_true,
        y_prediction,
        ensemble_metric_function,
        validation_stats,
        predictions_name,
    )


def mix_combinatorial(
    x: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    ensemble_metric_function: Callable,
    validation_stats: list[dict[str, float]],
    sort_by: str,
    sort_ascending: bool,
    cap: int | None,
) -> list[str] | None:
    lut = {
        item[METRIC_PREDICTION_ID]: item[sort_by]
        for item in validation_stats
        if item[METRIC_PREDICTION_ID] in predictions.keys()
    }
    if cap is None:
        cap = 2 ** len(predictions.keys())
    for _ in range(cap):
        mix = next_mix(lut, sort_ascending)
        if mix is None:
            break
        mix_all(
            x,
            y_true,
            predictions,
            ensemble_metric_function,
            validation_stats,
            list(_decode(mix)),
        )
        lut = {
            item[METRIC_PREDICTION_ID]: item[sort_by]
            for item in validation_stats
        }
        ranking = pd.DataFrame(
            lut.items(), columns=pd.Series([COLUMN_PREDICTION, sort_by])
        ).sort_values(by=sort_by, ascending=sort_ascending)
        logger.info(
            f'Highest ranked {ranking.iloc[0][COLUMN_PREDICTION]}: {ranking.iloc[0][sort_by]}'
        )
    top = top_mix(lut, sort_ascending)
    if top:
        return list(_decode(top))
    return None


class CombinatorialEnsembler(
    BaseEstimator, MetaEstimatorMixin, RegressorMixin, PrintableModelMixin
):
    def __init__(
        self,
        estimators: list[tuple[str, Any]],
        ensemble_metric_function: Metric,
        mix_combinatorial_cap: int | None,
        cv: Any,
        refit: bool,
    ) -> None:
        self.estimators = estimators
        self.ensemble_metric_function = ensemble_metric_function
        self.ensemble_metric_greater_is_better = (
            ensemble_metric_function.greater_is_better
        )
        self.mix_combinatorial_cap = mix_combinatorial_cap
        self.cv = cv
        self.refit = refit
        self.estimator_names_best_ = [name for name, _ in estimators]

    def fit(
        self, x: np.ndarray, y: np.ndarray, **kwargs: dict[str, Any]
    ) -> 'CombinatorialEnsembler':
        # Consume all splits and keep the last one. For
        # NumeraiTimeSeriesSplitter the final fold trains on the earliest
        # eras and validates on the latest (era-disjoint, embargoed), which
        # keeps the holdout genuinely out-of-sample so time-ordered metrics
        # like Max Drawdown are meaningful instead of collapsing to 0.
        *_, (training_index, holdout_index) = self.cv.split(x, y)
        x_training = x[training_index]
        y_training = y[training_index]
        x_holdout = x[holdout_index]
        y_holdout = y[holdout_index]
        for name, estimator in self.estimators:
            # Now do a full train
            logger.info(f'Training ensemble model: {name}')
            logger.info(f'Ensemble model config: {model_to_string(estimator)}')
            estimator = estimator.fit(x_training, y_training)
            # Garbage collection gets rid of unused data and frees up memory
            gc.collect()
        # Keep track of prediction columns and stats
        predictions: dict[str, np.ndarray] = {}
        validation_stats: list[dict[str, float]] = []
        for name, estimator in self.estimators:
            logger.info(f'Predicting ensemble model: {name}')
            logger.info(f'Ensemble model config: {model_to_string(estimator)}')
            y_predictions = estimator.predict(x_holdout).clip(0.0, 1.0)
            predictions[name] = y_predictions
            validation_metrics(
                x_holdout,
                y_holdout[:, COLUMN_INDEX_TARGET].ravel(),
                y_predictions,
                self.ensemble_metric_function,
                validation_stats,
                name,
            )
            gc.collect()
        logger.info('Creating ensemble')
        ensemble_metric_function = self.ensemble_metric_function
        ensemble_metric_ascending = not self.ensemble_metric_greater_is_better
        best = mix_combinatorial(
            x_holdout,
            y_holdout[:, COLUMN_INDEX_TARGET].ravel(),
            predictions,
            ensemble_metric_function,
            validation_stats,
            sort_by=METRIC_PREDICTION_VALUE,
            sort_ascending=ensemble_metric_ascending,
            cap=self.mix_combinatorial_cap,
        )
        gc.collect()
        if best:
            logger.info(f'Ensemble with highest score: {best}')
            self.estimator_names_best_ = best
        if self.refit:
            self._refit_best(x, y)
        self._drop_unselected()
        return self

    def _drop_unselected(self) -> None:
        self.estimators = [
            (name, estimator)
            for name, estimator in self.estimators
            if name in self.estimator_names_best_
        ]
        gc.collect()

    def _refit_best(self, x: np.ndarray, y: np.ndarray) -> None:
        for name, estimator in self.estimators:
            if name in self.estimator_names_best_:
                logger.info(f'Refitting ensemble model on all data: {name}')
                estimator = estimator.fit(x, y)
                gc.collect()

    def predict(self, x: np.ndarray) -> np.ndarray:
        predictions: dict[str, np.ndarray] = {}
        for name, estimator in self.estimators:
            if name in self.estimator_names_best_:
                logger.info(f'Predicting ensemble model: {name}')
                logger.info(
                    f'Ensemble model config: {model_to_string(estimator)}'
                )
                predictions[name] = estimator.predict(
                    x.astype(np.float32)
                ).clip(0.0, 1.0)
                gc.collect()
        logger.info('Creating ensemble')
        logger.info(f'Ensemble: {self.estimator_names_best_}')
        return mix_predictions(predictions, self.estimator_names_best_)


def _combine_x_y_into_frame(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    feature_count = x.shape[1] - COLUMN_INDEX_ERA - 1
    feature_columns = [
        f'{COLUMN_FEATURE_PREFIX}_{index}' for index in range(feature_count)
    ]
    frame = pd.DataFrame(x, columns=pd.Index([COLUMN_ERA] + feature_columns))
    frame[COLUMN_TARGET] = np.asarray(y).reshape(-1)
    return frame


class NumeraiToolsNeutralization(
    BaseEstimator, MetaEstimatorMixin, RegressorMixin, PrintableModelMixin
):
    def __init__(
        self,
        estimator: Any,
        neutralization_proportion: float,
    ) -> None:
        self.estimator = estimator
        self.neutralization_proportion = neutralization_proportion

    def fit(
        self, x: np.ndarray, y: np.ndarray, **kwargs: dict[str, Any]
    ) -> 'NumeraiToolsNeutralization':
        self.estimator = self.estimator.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        predictions = self.estimator.predict(x)
        frame = _combine_x_y_into_frame(x, predictions)
        feature_columns = [
            column
            for column in frame.columns
            if column.startswith(COLUMN_FEATURE_PREFIX)
        ]
        neutralized = frame.groupby(COLUMN_ERA, group_keys=False).apply(
            lambda group: neutralize(
                group[[COLUMN_TARGET]].copy(),
                group[feature_columns].copy(),
                self.neutralization_proportion,
            ),
            include_groups=False,
        )
        frame[COLUMN_TARGET] = neutralized[COLUMN_TARGET]
        # Ranking per era so columns combine safely on the same scales.
        # https://forum.numer.ai/t/neutralization-output-in-5-5-range/6324
        ranked = frame.groupby(COLUMN_ERA, group_keys=False)[
            COLUMN_TARGET
        ].rank(pct=True)
        return ranked.to_numpy().reshape(-1, 1)


METRIC = CompositeMetric(
    variables={
        'sharpe': PerEraSharpe(),
        'fnc': FeatureNeutralCorrelation(),
    },
    formula='sharpe + 8 * fnc',
    greater_is_better=True,
)
SCORER = NumeraiScorer(metric=METRIC)
SPLITTER = NumeraiTimeSeriesSplitter(cv=3, embargo=12)
ESTIMATOR = NumeraiToolsNeutralization(
    neutralization_proportion=0.8,
    estimator=Pipeline(
        steps=[
            (
                'embedder',
                GenericEmbedder(
                    target_column_index=COLUMN_INDEX_TARGET,
                    estimators=[
                        Pipeline(
                            steps=[
                                (
                                    'embedder',
                                    AutoencoderEmbedder(
                                        batch_size=1024,
                                        epochs=30,
                                        layer_units=[32, 24, 16],
                                        denoise=True,
                                        learning_rate=1e-4,
                                        batch_norm_eps=1e-3,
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
                                    ),
                                ),
                                (
                                    'quantile',
                                    QuantileTransformer(
                                        n_quantiles=1000,
                                        output_distribution='uniform',
                                        random_state=RANDOM_SEED,
                                    ),
                                ),
                            ],
                        ),
                    ],
                ),
            ),
            (
                'ensembler',
                CombinatorialEnsembler(
                    ensemble_metric_function=METRIC,
                    mix_combinatorial_cap=300,
                    cv=SPLITTER,
                    refit=True,
                    estimators=[
                        # (
                        #     'mp',
                        #     GridSearchCV(
                        #         estimator=Pipeline(
                        #             steps=[
                        #                 ('features', NumeraiFeaturesSelector()),
                        #                 (
                        #                     'target',
                        #                     NumeraiTargetSelector(
                        #                         estimator=MLPRegressor(
                        #                             hidden_layer_sizes=(128, 64),
                        #                             activation='tanh',
                        #                             alpha=1e-3,
                        #                             learning_rate_init=1e-3,
                        #                             learning_rate='constant',
                        #                             solver='adam',
                        #                             max_iter=600,
                        #                             early_stopping=True,
                        #                             validation_fraction=0.15,
                        #                             n_iter_no_change=25,
                        #                             batch_size=128,
                        #                             random_state=RANDOM_SEED,
                        #                         ),
                        #                     ),
                        #                 ),
                        #             ],
                        #         ),
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__hidden_layer_sizes': [(64,), (128, 64), (256, 128)],
                        #             'target__estimator__alpha': [1e-3, 3e-3, 1e-2],
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'mp',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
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
                                                random_state=RANDOM_SEED,
                                            ),
                                        ),
                                    ),
                                ],
                            ),
                        ),
                        # (
                        #     'cb',
                        #     GridSearchCV(
                        #         estimator=Pipeline(
                        #             steps=[
                        #                 ('features', NumeraiFeaturesSelector()),
                        #                 (
                        #                     'target',
                        #                     NumeraiTargetSelector(
                        #                         estimator=CatBoostRegressor(
                        #                             depth=4,
                        #                             learning_rate=0.03,
                        #                             l2_leaf_reg=30,
                        #                             bagging_temperature=3,
                        #                             rsm=0.5,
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
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__depth': [3, 4, 5],  # embeddings can make deeper trees unstable; start shallow
                        #             'target__estimator__bagging_temperature': [1, 3, 10],  # very important when target is noisy; 0 = deterministic baseline, 1–3 = stochastic improves regularization (for Numerai this often improves validation stability)
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'cb',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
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
                        # (
                        #     'lb',
                        #     GridSearchCV(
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
                        #                             num_leaves=31,
                        #                             colsample_bytree=0.3,
                        #                             min_child_samples=1000,
                        #                         ),
                        #                     ),
                        #                 ),
                        #             ],
                        #         ),
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__num_leaves': [15, 31, 63],  # capacity knob under max_depth=10; smaller trees often generalize better on noisy targets
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'lb',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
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
                        # (
                        #     'xb',
                        #     GridSearchCV(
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
                        #                             max_depth=5,
                        #                             max_leaves=1023,
                        #                             subsample=0.7,
                        #                             colsample_bytree=0.1,
                        #                             min_child_weight=1000,
                        #                             # early_stopping_rounds=20,
                        #                             verbosity=1,
                        #                             n_jobs=-1,
                        #                             random_state=RANDOM_SEED,
                        #                         ),
                        #                     ),
                        #                 ),
                        #             ],
                        #         ),
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__max_depth': [4, 5, 6],  # the actual capacity knob under the default grow_policy='depthwise'
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'xb',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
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
                                                random_state=RANDOM_SEED,
                                            ),
                                        ),
                                    ),
                                ],
                            ),
                        ),
                        # (
                        #     'rf',
                        #     GridSearchCV(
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
                        #                             min_samples_leaf=200,
                        #                             max_features=2,
                        #                             random_state=RANDOM_SEED,
                        #                             max_depth=16,
                        #                             n_jobs=-1,
                        #                         ),
                        #                     ),
                        #                 ),
                        #             ],
                        #         ),
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__min_samples_leaf': [100, 200, 400],
                        #             'target__estimator__max_features': [1, 2, 4],
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'rf',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=RandomForestRegressor(
                                                n_estimators=1000,
                                                min_samples_leaf=300,
                                                max_features=2,
                                                random_state=RANDOM_SEED,
                                                max_depth=16,
                                                n_jobs=-1,
                                            ),
                                        ),
                                    ),
                                ],
                            ),
                        ),
                        # (
                        #     'rn',
                        #     GridSearchCV(
                        #         estimator=Pipeline(
                        #             steps=[
                        #                 ('features', NumeraiFeaturesSelector()),
                        #                 (
                        #                     'target',
                        #                     NumeraiTargetSelector(
                        #                         estimator=ResNetRegressor(
                        #                             hidden_dim=64,
                        #                             num_blocks=3,
                        #                             dropout_rate=0.2,
                        #                             learning_rate=3e-4,
                        #                             weight_decay=1e-4,
                        #                             epochs=50,
                        #                             batch_size=2048,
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
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__hidden_dim': [32, 64, 128],
                        #             'target__estimator__dropout_rate': [0.2, 0.3, 0.4],
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'rn',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=ResNetRegressor(
                                                hidden_dim=128,
                                                num_blocks=3,
                                                dropout_rate=0.2,
                                                learning_rate=0.001,
                                                weight_decay=1e-4,
                                                epochs=50,
                                                batch_size=2048,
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
                        # (
                        #     'nn',
                        #     GridSearchCV(
                        #         estimator=Pipeline(
                        #             steps=[
                        #                 ('features', NumeraiFeaturesSelector()),
                        #                 (
                        #                     'target',
                        #                     NumeraiTargetSelector(
                        #                         estimator=FeedforwardNeuralNetworkRegressor(
                        #                             layer_units=[32, 16],
                        #                             learning_rate=1e-3,
                        #                             regularization_scale=1e-3,
                        #                             epochs=50,  # 30
                        #                             batch_size=2048,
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
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__layer_units': [(16, 8), (32, 16), (64, 32)],  # tuples keep the value hashable for the search cache
                        #             'target__estimator__regularization_scale': [1e-3, 1e-2, 1e-1],  # the explicit L2 in mse_with_weight_regularization matters more here than the learning rate
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'nn',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=FeedforwardNeuralNetworkRegressor(
                                                layer_units=[32, 16],
                                                learning_rate=1e-4,
                                                regularization_scale=1e-3,
                                                epochs=24,
                                                batch_size=2048,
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
                        # (
                        #     'wd',
                        #     GridSearchCV(
                        #         estimator=Pipeline(
                        #             steps=[
                        #                 ('features', NumeraiFeaturesSelector()),
                        #                 (
                        #                     'target',
                        #                     NumeraiTargetSelector(
                        #                         estimator=WideAndDeepRegressor(
                        #                             model_type=WideAndDeepType.WIDE_AND_DEEP,
                        #                             batch_size=256,  # 32
                        #                             # 6 hidden layers of 50 units + a wide path needs more than
                        #                             # the previous 2 epochs to converge. Small batch (256) gives
                        #                             # many gradient updates per epoch, so 15 leaves room for the
                        #                             # cosine decay window without overtraining on the noisy
                        #                             # 60-day target.
                        #                             epochs=15,
                        #                             dropout_rate=0.3,
                        #                             units=[50, 50, 50, 50, 50, 50],
                        #                             # optimizer_type='sgd',
                        #                             # optimizer_type='adagrad',
                        #                             # optimizer_l1_regularization_strength=0.001,
                        #                             # optimizer_l2_regularization_strength=0.001,
                        #                             # learning_rate=0.1,
                        #                             optimizer_type=OptimizerType.ADAM,
                        #                             optimizer_l1_regularization_strength=0.0,  # Not implemented
                        #                             optimizer_l2_regularization_strength=0.0,  # Not implemented
                        #                             learning_rate=0.001,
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
                        #         cv=SPLITTER,
                        #         scoring=SCORER,
                        #         param_grid={
                        #             'target__estimator__units': [(50, 50, 50, 50), (50, 50, 50, 50, 50, 50), (50, 50, 50, 50, 50, 50, 50, 50)],  # depth of the deep path; tuples keep the value hashable for the search cache
                        #             'target__estimator__dropout_rate': [0.3, 0.4, 0.5],  # the only regularization on the deep path, since both L1/L2 strengths are unimplemented
                        #         },
                        #         verbose=10,
                        #     ),
                        # ),
                        (
                            'wd',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=WideAndDeepRegressor(
                                                model_type=WideAndDeepType.WIDE_AND_DEEP,
                                                batch_size=256,
                                                # 6 hidden layers of 50 units + a wide path needs more than
                                                # the previous 2 epochs to converge. Small batch (256) gives
                                                # many gradient updates per epoch, so 15 leaves room for the
                                                # cosine decay window without overtraining on the noisy
                                                # 60-day target.
                                                epochs=15,
                                                dropout_rate=0.1,
                                                units=[50, 50, 50, 50, 50, 50],
                                                optimizer_type=OptimizerType.ADAM,
                                                optimizer_l1_regularization_strength=0.0,
                                                optimizer_l2_regularization_strength=0.0,
                                                learning_rate=0.001,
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
                        (
                            'fn',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=FractalNetRegressor(
                                                hidden_dim=64,
                                                columns=3,
                                                blocks=1,
                                                dropout_rate=0.2,
                                                local_drop_rate=0.15,
                                                global_drop_ratio=0.5,
                                                learning_rate=0.001,
                                                weight_decay=1e-4,
                                                epochs=20,
                                                batch_size=2048,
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
                        (
                            'tm',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=TabMRegressor(
                                                members=32,
                                                hidden_dim=128,
                                                blocks=2,
                                                dropout_rate=0.1,
                                                learning_rate=0.001,
                                                weight_decay=1e-4,
                                                epochs=20,
                                                batch_size=2048,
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
                        (
                            'tn',
                            Pipeline(
                                steps=[
                                    ('features', NumeraiFeaturesSelector()),
                                    (
                                        'target',
                                        NumeraiTargetSelector(
                                            target=COLUMN_INDEX_TARGET,
                                            estimator=TabNetRegressor(
                                                decision_dim=8,
                                                attention_dim=8,
                                                steps=3,
                                                relaxation=1.3,
                                                shared_layers=2,
                                                independent_layers=2,
                                                virtual_batch_size=256,
                                                momentum=0.02,
                                                sparsity_scale=1e-4,
                                                learning_rate=0.01,
                                                weight_decay=1e-5,
                                                epochs=20,
                                                batch_size=4096,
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
                    ],
                ),
            ),
        ],
    ),
)
