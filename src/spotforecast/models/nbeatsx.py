"""NBEATSx (Olivares et al. 2022), the interpretable configuration, for phase 4 (ROADMAP.md, section "Model v4", A6
and C3). Own implementation in PyTorch.

A stack of blocks reads the price history of the last L hours (the backcast window) together with the exogenous
covariates of the backcast window and of day D. Every block b is a small MLP that outputs coefficients theta, and
turns them into a backcast and a forecast with a fixed basis:

- trend: polynomials of degree p in the time t, counted in backcast lengths (negative in the backcast),
- seasonality: sin and cos of 2 pi k t / 24 for k = 1 ... K, the daily profile,
- exogenous: the covariates themselves, forecast = sum_j theta_j X_j over the 24 hours of day D, so a block can
  scale the load forecast of day D into a price profile.

The blocks are chained doubly residually: block b + 1 sees the history minus the backcast of block b, and the forecast
is the sum of the forecasts of all blocks; each stack can be read as the part of the forecast that trend, daily
profile and covariates explain.

Outputs: a point forecast (loss "mae", "mse" or "huber"), several quantiles (the mean pinball loss of the levels, or
the CRPS on their grid, each level weighted by the share of [0, 1] it stands for) or the parameters of a Johnson SU
distribution (negative log-likelihood); the forecasts of the quantile levels are returned, the median is the point
forecast. The prices and covariates are normalized by their median and MAD on the training days, the covariates
followed by asinh (the "invariant" transformation of LEAR), the prices optionally; with the anchor, the mean price of day D-1 is subtracted from the
history and the target and added back to the forecast. Training: Adam, the learning rate halved three times, early
stopping on days of the training data (the last ones or random ones), which are then not trained on (no early stopping
on evaluated days, ROADMAP.md rules), optional weights of the training days and a warm start from the model of the
last refit.
"""
import copy
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from spotforecast.backtest import QUANTILES, level_weights  # the levels shared by all members of v4
from spotforecast.data.features import CALENDAR_FEATURES

MAD_TO_STD = 1.4826


@dataclass
class NBeatsXConfig:
    backcast: int = 168
    horizon: int = 24
    stacks: tuple = ("trend", "seasonality", "exogenous")
    blocks_per_stack: int = 1
    layers: int = 2
    units: int = 512
    dropout: float = 0.0
    degree: int = 2
    harmonics: int = 11
    output: str = "point"  # "point", "quantiles" or "jsu"
    loss: str = "mae"  # of the point output: "mae", "mse" or "huber"; of the quantiles: "pinball" or "crps"
    quantiles: tuple = QUANTILES
    scaling: str = "median"  # of the price: "median" (median and MAD) or "asinh" (the same, then asinh)
    # of the covariates: "asinh" (median and MAD, then asinh), "median", or "price" (as the price, the setting of the first
    # screen of C3): a covariate that is zero half of the time, like the solar forecast, has a small MAD, so median and
    # MAD alone put its peaks a hundred units out
    covariate_scaling: str = "asinh"
    # the time of the trend basis in backcast lengths, so that its powers stay within [-1, 1], or "day" (t / 24, the
    # setting of the first screen, whose square reaches 49 at the start of a backcast of a week)
    trend_time: str = "backcast"
    anchor: bool = False  # the mean price of day D-1 subtracted from history and target and added back
    lr: float = 1e-3
    lr_halvings: int = 3
    batch_size: int = 128
    max_steps: int = 3000
    eval_every: int = 100
    patience: int = 10  # evaluations without improvement
    val_days: int = 56
    val_mode: str = "last"  # the early-stopping days: the last val_days training days, or "random" ones
    warm_steps: int = 500  # steps of a warm start
    seed: int = 1
    device: str = "cpu"

    @property
    def output_size(self) -> int:
        return {"point": 1, "quantiles": len(self.quantiles), "jsu": 4}[self.output]


# ------------------------------------------------------------------------------------------------------------ inputs

@dataclass
class Columns:
    exogenous_future: list[int]  # in the targets, day D
    exogenous_past: list[Optional[int]]  # the same variables in the features, or None (zeros in the backcast)
    static: list[int]  # history features that are not covariates of day D: their last value


def columns(features: list[str], targets: list[str]) -> Columns:
    future = targets[1:]
    return Columns(exogenous_future=[targets.index(_n) for _n in future],
                   exogenous_past=[features.index(_n) if _n in features and _n not in CALENDAR_FEATURES else None
                                   for _n in future],
                   static=[i for i, _n in enumerate(features) if i > 0 and _n not in future])


class Scaler:
    """Median and MAD per variable on the training days, optionally followed by asinh."""

    def __init__(self, data: np.ndarray, asinh: bool):
        flat = data.reshape(-1, data.shape[-1]) if data.ndim > 1 else data.reshape(-1, 1)
        self.median = np.median(flat, axis=0)
        mad = np.median(np.abs(flat - self.median), axis=0) * MAD_TO_STD
        std = flat.std(axis=0)
        self.scale = np.where(mad > 1e-6, mad, np.where(std > 0, std, 1.0))
        self.asinh = asinh

    def transform(self, data: np.ndarray) -> np.ndarray:
        scaled = (data - self.median) / self.scale
        return np.arcsinh(scaled) if self.asinh else scaled

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return (np.sinh(data) if self.asinh else data) * self.scale + self.median


class Inputs:
    """Turns the day windows into the tensors of the network: the price history (n, L), the exogenous covariates
    over backcast and forecast (n, E, L + H) and the static inputs (n, S), all normalized."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, cols: Columns, config: NBeatsXConfig):
        self.cols, self.config = cols, config
        if config.scaling not in ("median", "asinh") or config.covariate_scaling not in ("median", "asinh", "price"):
            raise ValueError(f"Unknown scaling {config.scaling} or {config.covariate_scaling}")
        asinh = config.scaling == "asinh"
        covariates_asinh = asinh if config.covariate_scaling == "price" else config.covariate_scaling == "asinh"
        self.price = Scaler(X[:, -config.backcast:, 0][..., None], asinh)  # one median and MAD for all hours
        self.exogenous = Scaler(Y[:, :, cols.exogenous_future], covariates_asinh) if cols.exogenous_future else None
        self.static = Scaler(X[:, -1, cols.static], covariates_asinh) if cols.static else None

    def level(self, X: np.ndarray) -> np.ndarray:
        """The anchor (n, 1) in normalized prices: the mean of day D-1 with config.anchor, else 0."""
        if not self.config.anchor:
            return np.zeros((len(X), 1))
        return self.price.transform(X[:, -24:, 0]).mean(axis=1, keepdims=True)

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L, n = self.config.backcast, len(X)
        history = self.price.transform(X[:, -L:, 0]) - self.level(X)
        exogenous = np.zeros((n, len(self.cols.exogenous_future), L + self.config.horizon), dtype=np.float32)
        for k, (j_future, j_past) in enumerate(zip(self.cols.exogenous_future, self.cols.exogenous_past)):
            if j_past is not None:
                exogenous[:, k, :L] = X[:, -L:, j_past]
            exogenous[:, k, L:] = Y[:, :, j_future]
        if self.exogenous is not None:
            scaled = self.exogenous.transform(exogenous.transpose(0, 2, 1)).transpose(0, 2, 1)
            past_known = np.array([_p is not None for _p in self.cols.exogenous_past])
            scaled[:, ~past_known, :L] = 0.0  # covariates of day D only: no backcast part
            exogenous = scaled
        static = self.static.transform(X[:, -1, self.cols.static]) if self.static is not None else np.zeros((n, 0))
        as_tensor = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.config.device)
        return as_tensor(history), as_tensor(exogenous), as_tensor(static)


# ----------------------------------------------------------------------------------------------------------- network

def trend_basis(degree: int, times: np.ndarray, unit: float=24.0) -> torch.Tensor:
    """Polynomials of degree 0 to degree in the time in units of `unit` hours."""
    return torch.tensor(np.stack([(times / unit) ** p for p in range(degree + 1)]), dtype=torch.float32)


def seasonality_basis(harmonics: int, times: np.ndarray) -> torch.Tensor:
    rows = [f(2 * np.pi * k * times / 24.0) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)]
    return torch.tensor(np.stack(rows), dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, kind: str, input_size: int, n_exogenous: int, config: NBeatsXConfig):
        super().__init__()
        self.kind, self.config = kind, config
        L, H = config.backcast, config.horizon
        past, future = np.arange(-L, 0, dtype=np.float64), np.arange(H, dtype=np.float64)
        if kind == "trend":
            if config.trend_time not in ("backcast", "day"):
                raise ValueError(f"Unknown trend_time {config.trend_time}")
            unit = float(L) if config.trend_time == "backcast" else 24.0
            self.register_buffer("basis_back", trend_basis(config.degree, past, unit))
            self.register_buffer("basis_fore", trend_basis(config.degree, future, unit))
            size = config.degree + 1
        elif kind == "seasonality":
            self.register_buffer("basis_back", seasonality_basis(config.harmonics, past))
            self.register_buffer("basis_fore", seasonality_basis(config.harmonics, future))
            size = 2 * config.harmonics
        elif kind == "exogenous":
            size = n_exogenous
        else:
            raise ValueError(f"Unknown stack {kind}")
        layers, width = [], input_size
        for _ in range(config.layers):
            layers += [nn.Linear(width, config.units), nn.ReLU()] + ([nn.Dropout(config.dropout)] if config.dropout
                                                                      else [])
            width = config.units
        self.mlp = nn.Sequential(*layers)
        self.theta_back = nn.Linear(width, size)
        self.theta_fore = nn.Linear(width, size * config.output_size)
        self.size = size

    def forward(self, residual: torch.Tensor, exogenous: torch.Tensor, static: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.mlp(torch.cat([residual, exogenous.flatten(1), static], dim=1))
        theta_back = self.theta_back(h)
        theta_fore = self.theta_fore(h).view(len(h), self.config.output_size, self.size)
        L = self.config.backcast
        if self.kind == "exogenous":
            backcast = torch.einsum("be,bel->bl", theta_back, exogenous[:, :, :L])
            forecast = torch.einsum("bke,beh->bkh", theta_fore, exogenous[:, :, L:])
        else:
            backcast = theta_back @ self.basis_back
            forecast = theta_fore @ self.basis_fore
        return backcast, forecast


class NBeatsX(nn.Module):
    def __init__(self, n_exogenous: int, n_static: int, config: NBeatsXConfig):
        super().__init__()
        self.config = config
        input_size = config.backcast + n_exogenous * (config.backcast + config.horizon) + n_static
        kinds = [_k for _k in config.stacks if _k != "exogenous" or n_exogenous > 0]
        self.blocks = nn.ModuleList([Block(_k, input_size, n_exogenous, config)
                                     for _k in kinds for _ in range(config.blocks_per_stack)])

    def forward(self, history: torch.Tensor, exogenous: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """The output (batch, output_size, horizon), the sum of the forecasts of the blocks."""
        residual = history
        forecast = 0.0
        for block in self.blocks:
            backcast, block_forecast = block(residual, exogenous, static)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


# -------------------------------------------------------------------------------------------------- outputs and losses

def jsu_parameters(output: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Location, scale, skewness and tail weight of the Johnson SU distribution from the four outputs."""
    xi, raw_scale, gamma, raw_delta = output.unbind(1)
    return xi, nn.functional.softplus(raw_scale) + 1e-3, gamma, nn.functional.softplus(raw_delta) + 1e-3


def jsu_nll(output: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the Johnson SU distribution per hour (scipy.stats.johnsonsu with a = gamma,
    b = delta)."""
    xi, scale, gamma, delta = jsu_parameters(output)
    u = (y - xi) / scale
    z = gamma + delta * torch.asinh(u)
    return -torch.log(delta) + torch.log(scale) + 0.5 * math.log(2 * math.pi) + 0.5 * torch.log1p(u ** 2) + 0.5 * z ** 2


def jsu_quantiles(output: torch.Tensor, levels: tuple) -> torch.Tensor:
    """The quantiles (batch, horizon, levels): xi + scale * sinh((Phi^-1(level) - gamma) / delta)."""
    xi, scale, gamma, delta = jsu_parameters(output)
    normal = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(levels, device=output.device))
    return xi[..., None] + scale[..., None] * torch.sinh((normal - gamma[..., None]) / delta[..., None])


def loss_per_hour(output: torch.Tensor, y: torch.Tensor, config: NBeatsXConfig) -> torch.Tensor:
    """The loss (batch, horizon) of the output (batch, output_size, horizon) for the normalized prices y."""
    if config.output == "point":
        error = output[:, 0] - y
        if config.loss == "mae":
            return error.abs()
        if config.loss == "mse":
            return error ** 2
        return nn.functional.huber_loss(output[:, 0], y, reduction="none", delta=1.0)
    if config.output == "quantiles":
        levels = torch.tensor(config.quantiles, device=output.device)[None, :, None]
        diff = y[:, None, :] - output
        pinball = torch.maximum(levels * diff, (levels - 1) * diff)
        if config.loss != "crps":  # the mean pinball loss of the levels
            return pinball.mean(dim=1)
        # the CRPS on the grid of levels: every level weighted by the share of [0, 1] it stands for (the weights sum
        # to 1, so the scale is that of the mean pinball loss; the CRPS is twice this sum)
        weights = torch.tensor(level_weights(list(config.quantiles)), dtype=output.dtype, device=output.device)
        return (pinball * weights[None, :, None]).sum(dim=1)
    return jsu_nll(output, y)


def forecast_levels(output: torch.Tensor, config: NBeatsXConfig) -> torch.Tensor:
    """The forecast in normalized prices: (batch, horizon) for a point output, else (batch, horizon, levels) with the
    quantiles sorted (no crossing)."""
    if config.output == "point":
        return output[:, 0]
    if config.output == "quantiles":
        return torch.sort(output.transpose(1, 2), dim=-1).values
    return jsu_quantiles(output, config.quantiles)


# ---------------------------------------------------------------------------------------------------------- training

@dataclass
class Fitted:
    network: NBeatsX
    inputs: Inputs
    config: NBeatsXConfig
    steps: int = 0
    seconds: float = 0.0
    history: list = field(default_factory=list)


def train(X: np.ndarray, Y: np.ndarray, weights: Optional[np.ndarray], config: NBeatsXConfig, inputs: Inputs,
          start: Optional[Fitted]=None) -> Fitted:
    """Trains on the training days without config.val_days of them (the last ones, or with config.val_mode "random"
    days drawn with the seed), which decide the early stopping. With start, continues from its weights for
    config.warm_steps steps at the last learning rate (warm start); a warm start keeps the normalization of start, so
    pass start.inputs as inputs."""
    began = time.monotonic()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    n_val = min(config.val_days, len(X) // 5) if config.val_days else 0
    if config.val_mode == "random":
        val_idx = np.sort(rng.choice(len(X), size=n_val, replace=False))
        train_idx = np.setdiff1d(np.arange(len(X)), val_idx)
    elif config.val_mode == "last":
        train_idx, val_idx = np.arange(len(X) - n_val), np.arange(len(X) - n_val, len(X))
    else:
        raise ValueError(f"Unknown val_mode {config.val_mode}")
    tensors = inputs(X, Y)
    target = torch.as_tensor((inputs.price.transform(Y[:, :, 0]) - inputs.level(X)).astype(np.float32),
                             device=config.device)
    w = torch.as_tensor(np.ones(len(X)) if weights is None else weights / weights[train_idx].mean(),
                        dtype=torch.float32, device=config.device)

    network = copy.deepcopy(start.network) if start is not None else \
        NBeatsX(tensors[1].shape[1], tensors[2].shape[1], config).to(config.device)
    steps = config.warm_steps if start is not None else config.max_steps
    lr = config.lr / 2 ** config.lr_halvings if start is not None else config.lr
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    halvings = [] if start is not None else [int(steps * (k + 1) / (config.lr_halvings + 1))
                                             for k in range(config.lr_halvings)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=halvings, gamma=0.5)

    def validation_loss() -> float:
        if not n_val:
            return float("nan")
        network.eval()
        with torch.no_grad():
            output = network(*(t[val_idx] for t in tensors))
            loss = (loss_per_hour(output, target[val_idx], config).mean(dim=1) * w[val_idx]).mean()
        network.train()
        return float(loss)

    best, best_state, best_step, waited, history = float("inf"), None, 0, 0, []
    network.train()
    for step in range(1, steps + 1):
        batch = rng.choice(train_idx, size=min(config.batch_size, len(train_idx)), replace=False)
        output = network(*(t[batch] for t in tensors))
        loss = (loss_per_hour(output, target[batch], config).mean(dim=1) * w[batch]).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % config.eval_every == 0 or step == steps:
            current = validation_loss()
            history.append((step, float(loss.detach()), current))
            if not n_val or current < best:
                best, best_state, best_step, waited = current, copy.deepcopy(network.state_dict()), step, 0
            else:
                waited += 1
                if waited >= config.patience:
                    break
    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    previous = start.steps if start is not None else 0
    return Fitted(network, inputs, config, previous + best_step, time.monotonic() - began, history)


class NBeatsXModel:
    """fit and predict for spotforecast.backtest. With warm_start, every refit after the first continues the model
    of the refit before (ROADMAP.md, C4)."""

    def __init__(self, features: list[str], targets: list[str], config: Optional[NBeatsXConfig]=None,
                 warm_start: bool=False):
        self.cols = columns(features, targets)
        self.config = config or NBeatsXConfig()
        self.warm_start = warm_start
        self.last: Optional[Fitted] = None

    def fit(self, X: np.ndarray, Y: np.ndarray, weights: Optional[np.ndarray]=None) -> Fitted:
        if self.warm_start and self.last is not None:
            fitted = train(X, Y, weights, self.config, self.last.inputs, start=self.last)
        else:
            fitted = train(X, Y, weights, self.config, Inputs(X, Y, self.cols, self.config))
        self.last = fitted
        return fitted

    def predict(self, fitted: Fitted, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """The forecast in EUR/MWh: (days, 24) for a point output, else (days, 24, levels)."""
        with torch.no_grad():
            output = fitted.network(*fitted.inputs(X, Y))
            levels = forecast_levels(output, fitted.config).cpu().numpy()
        anchor = fitted.inputs.level(X)
        return fitted.inputs.price.inverse(levels + (anchor if levels.ndim == 2 else anchor[..., None]))

    @property
    def quantiles(self) -> Optional[list[float]]:
        return None if self.config.output == "point" else list(self.config.quantiles)
