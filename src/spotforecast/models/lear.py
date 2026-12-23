"""LEAR, the LASSO Estimated AutoRegressive model of the open benchmark of day-ahead price forecasting (Lago et al.
2021, epftoolbox), for phase 4 (ROADMAP.md, section "Model v4", A6 and C2).

For every hour h of day D a linear model

    y_{D,h} = sum_k beta_k x_k ,

estimated by the LASSO on the inputs of one day: the prices of all 24 hours of D-1, D-2, D-3 and D-7, every exogenous
forecast for the 24 hours of D and, if it is also a history feature, of D-1 and D-7, and the calendar of D (monday,
saturday, sunday, holiday). Before the fit every input and the target are normalized by their median and their median
absolute deviation on the calibration window and transformed by asinh, which damps the spikes ("invariant"
transformation of the benchmark). Inputs that are only known until the forecast time, such as the gas and CO2 price
(`last_values`), enter with their last known value, one input per day (phase 4, C2; not in the benchmark); the forecast is transformed back. The penalty of each LASSO is chosen by the AIC
on the LARS path, then the LASSO is refitted with it. The forecast is the mean of four models with the calibration
windows of 56, 84, 1092 and 1456 days (8 and 12 weeks, 3 and 4 years), the last days before the forecast day; LEAR
is recalibrated every day in the benchmark (python scripts/backtest.py with the interval "day").

LEAR has no weights of the training days: the short windows are its way to follow recent prices.
"""
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC

from spotforecast.data.features import CALENDAR_FEATURES

WINDOWS = [56, 84, 1092, 1456]
PRICE_LAGS = [1, 2, 3, 7]  # days
MAD_TO_STD = 1.4826  # the median absolute deviation of a normal distribution times this is its standard deviation


@dataclass
class Columns:
    """Where LEAR finds its inputs in the day windows: exogenous forecasts of day D in Y and, for their lags, in X;
    the history features whose last known value is an input."""
    exogenous: list[int]
    exogenous_history: list[int]
    calendar: list[int]
    last_values: list[int] = field(default_factory=list)


def columns(features: list[str], targets: list[str], last_values: Optional[list[str]]=None) -> Columns:
    future = targets[1:]
    exogenous = [_n for _n in future if _n not in CALENDAR_FEATURES]
    return Columns(exogenous=[targets.index(_n) for _n in exogenous],
                   exogenous_history=[features.index(_n) for _n in exogenous if _n in features],
                   calendar=[targets.index(_n) for _n in future if _n in CALENDAR_FEATURES],
                   last_values=[features.index(_n) for _n in last_values or []])


def day_inputs(X: np.ndarray, Y: np.ndarray, cols: Columns) -> tuple[np.ndarray, np.ndarray]:
    """The inputs of every day (days, inputs) that are transformed, and the calendar dummies (days, k) that are not."""
    if X.shape[1] < 24 * max(PRICE_LAGS):
        raise ValueError(f"LEAR needs a history of at least {24 * max(PRICE_LAGS)} hours")
    lag = lambda k, j: X[:, X.shape[1] - 24 * k:X.shape[1] - 24 * (k - 1), j]
    parts = [lag(k, 0) for k in PRICE_LAGS]
    parts += [Y[:, :, j] for j in cols.exogenous]
    parts += [lag(k, j) for j in cols.exogenous_history for k in (1, 7)]
    parts += [X[:, -1:, j] for j in cols.last_values]
    return np.concatenate(parts, axis=1), Y[:, 0, cols.calendar]


class Invariant:
    """asinh((x - median) / (MAD * 1.4826)) per column, with the statistics of the calibration window."""

    def __init__(self, data: np.ndarray):
        self.median = np.median(data, axis=0)
        mad = np.median(np.abs(data - self.median), axis=0) * MAD_TO_STD
        # a column that hardly varies (e.g. solar at night) would be blown up; its std or 1 instead
        fallback = np.where(np.std(data, axis=0) > 0, np.std(data, axis=0), 1.0)
        self.scale = np.where(mad > 1e-6, mad, fallback)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return np.arcsinh((data - self.median) / self.scale)

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return np.sinh(data) * self.scale + self.median


class Median(Invariant):
    """(x - median) / (MAD * 1.4826) per column without the asinh: the same scale for the penalty of the LASSO, the
    price level untransformed (the "median" normalization of epftoolbox; phase 4, B2)."""

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.median) / self.scale

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return data * self.scale + self.median


class Identity:
    def __init__(self, data: np.ndarray):
        pass

    def transform(self, data: np.ndarray) -> np.ndarray:
        return data

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return data


TRANSFORMS = {"asinh": Invariant, "median": Median, "none": Identity}


def fit_hour(inputs: np.ndarray, target: np.ndarray) -> Lasso:
    """The LASSO of one hour, its penalty chosen by the AIC on the LARS path. The noise variance of the AIC is the
    variance of the target, as in the scikit-learn versions of the benchmark; it also works for windows with fewer days
    than inputs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        alpha = LassoLarsIC(criterion="aic", max_iter=2500, noise_variance=max(float(np.var(target)), 1e-12)
                            ).fit(inputs, target).alpha_
        return Lasso(alpha=alpha, max_iter=2500).fit(inputs, target)


@dataclass
class WindowModel:
    x_transform: object
    y_transform: object
    hours: list[Lasso]


def fit_lear(X: np.ndarray, Y: np.ndarray, cols: Columns, windows: list[int]=WINDOWS, transform: str="asinh"
             ) -> list[WindowModel]:
    """One model per calibration window, each on the last days of the training data."""
    inputs, calendar = day_inputs(X, Y, cols)
    prices = Y[:, :, 0]
    models = []
    for window in windows:
        x, c, y = inputs[-window:], calendar[-window:], prices[-window:]
        x_transform, y_transform = TRANSFORMS[transform](x), TRANSFORMS[transform](y)
        design = np.c_[x_transform.transform(x), c]
        target = y_transform.transform(y)
        models.append(WindowModel(x_transform, y_transform, [fit_hour(design, target[:, h]) for h in range(y.shape[1])]))
    return models


def predict_lear(models: list[WindowModel], X: np.ndarray, Y: np.ndarray, cols: Columns) -> np.ndarray:
    """The mean of the forecasts of the windows, in EUR/MWh, shape (days, 24)."""
    inputs, calendar = day_inputs(X, Y, cols)
    forecasts = []
    for model in models:
        design = np.c_[model.x_transform.transform(inputs), calendar]
        transformed = np.stack([_m.predict(design) for _m in model.hours], axis=1)
        forecasts.append(model.y_transform.inverse(transformed))
    return np.mean(forecasts, axis=0)


def lear(features: list[str], targets: list[str], windows: Optional[list[int]]=None, transform: str="asinh",
         last_values: Optional[list[str]]=None):
    """fit and predict for spotforecast.backtest; the weights of the training days are not used. last_values: history
    features whose last known value is an input (e.g. "gas price_lag12")."""
    cols = columns(features, targets, last_values)
    fit = lambda X, Y, w: fit_lear(X, Y, cols, windows or WINDOWS, transform)
    predict = lambda models, X, Y: predict_lear(models, X, Y, cols)
    return fit, predict
