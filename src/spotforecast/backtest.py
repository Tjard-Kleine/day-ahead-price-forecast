"""The yardstick of model v4 (ROADMAP.md, section "Model v4", step A5): forecasts of a split as in live operation, with
a model that is retrained every month, week or day on the days before, optionally with weights of the training days,
and the metrics of the rules of phase 4.

Every model is given as two functions, fit(X, Y, weights) and predict(model, X, Y), on unscaled arrays: X holds the
history of every forecast day (days, window, features; the price first, its last 24 hours are day D-1), Y the price of
day D and the future covariates (days, 24, targets). predict returns the point forecast (days, 24) or quantiles (days,
24, levels). LightGBM is the model of stage B; LEAR and NBEATSx bring their own functions (A6).

The forecasts are saved per period in logs/backtest/<name>/, so an interrupted run continues where it stopped.

    python scripts/backtest.py --config lgbm_b1 --interval month                   # LightGBM, 3 seeds
    python scripts/backtest.py --model lear --config lear_benchmark --interval day  # LEAR as in the benchmark
    python scripts/backtest.py --model nbeatsx --config lear_benchmark --interval month --output quantiles
"""
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from spotforecast.config import PROJECT_ROOT, load_data_config
from spotforecast.data.dataset import data_paths, load_preprocessed_data
from spotforecast.data.features import add_derived_features_, with_derived_features
from spotforecast.models.baselines import fit_lgbm, predict_lgbm

OUTPUT_DIR = PROJECT_ROOT / "logs" / "backtest"
# pandas frequencies of the retraining: the first of a month, every Monday, every day
INTERVALS = {"month": "MS", "week": "W-MON", "day": "D"}
# the extreme prices of the second criterion of the rules, EUR/MWh
SPIKE, NEGATIVE = 250.0, 0.0
# the quantile levels of every probabilistic member of v4 (stage C), the same for all, so that they can be combined per
# level (D1): every 5 % from 0.05 to 0.95, and 0.01, 0.025, 0.975 and 0.99 for the tails, where the extreme prices lie
# (about 1 % of the hours are above SPIKE)
QUANTILES = (0.01, 0.025, *[round(0.05 * _k, 2) for _k in range(1, 20)], 0.975, 0.99)


@dataclass
class DayData:
    """The windows of every forecast day; days are the local dates of day D. price is the hourly price of every row of
    the data and starts the row of the first hour of each day D (X holds the rows before it, Y the 24 rows from it on):
    what a transformation of the price that needs the whole series takes (spotforecast.studies.transforms)."""
    X: np.ndarray
    Y: np.ndarray
    days: pd.DatetimeIndex
    features: list[str]
    targets: list[str]
    price: Optional[np.ndarray] = None
    starts: Optional[np.ndarray] = None

    def select(self, mask: np.ndarray) -> "DayData":
        return DayData(self.X[mask], self.Y[mask], self.days[mask], self.features, self.targets, self.price,
                       None if self.starts is None else self.starts[mask])


def day_data(df: pd.DataFrame, features: list[str], targets: list[str], window: int, datetime_col: str="Date",
             horizon: int=24) -> DayData:
    """The unscaled windows of every day whose 24 hours start at local midnight (the two days of the clock change are
    skipped, as in build_datasets) and which has a full history before it. The derived features are added as in the
    other models (Spot_roll_168 for the price)."""
    features = with_derived_features(features)
    if any(_f not in df for _f in features):
        df = df.copy()
        add_derived_features_(df)
    if features[0] != "Spot" or targets[0] != "Spot":
        raise ValueError("The price has to be the first feature and the first target")
    dates = pd.DatetimeIndex(df[datetime_col])
    day = dates.tz_localize(None).normalize() if dates.tz is not None else dates.normalize()
    hours_of_day = pd.Series(day).map(pd.Series(day).value_counts()).to_numpy()
    starts = np.flatnonzero((dates.hour == 0) & (hours_of_day == horizon))
    starts = starts[(starts >= window) & (starts + horizon <= len(df))]
    F = df[features].to_numpy(dtype=np.float32)
    T = df[targets].to_numpy(dtype=np.float32)
    X = np.stack([F[_s - window:_s] for _s in starts])
    Y = np.stack([T[_s:_s + horizon] for _s in starts])
    return DayData(X, Y, day[starts], features, targets, df["Spot"].to_numpy(dtype=np.float64), starts)


def load_days(config: dict, end: Optional[str]=None) -> DayData:
    """The day windows of a model config with its data config; end ("YYYY-MM-DD") drops the days from it on."""
    data_config = load_data_config(config)
    kwargs = dict(data_config["preprocessing"])
    for key in ["valid_cutoff_datetime", "test_cutoff_datetime"]:
        kwargs.pop(key)
    with contextlib.redirect_stdout(io.StringIO()):  # the preprocessing log is long
        df = load_preprocessed_data(data_paths(data_config), list(dict.fromkeys(config["features"] + config["targets"])),
                                    kwargs)
    data = day_data(df, config["features"], config["targets"], config["forecast_history"],
                    kwargs.get("datetime_col", "Date"), config["forecast_horizon"])
    return data if end is None else data.select(data.days < pd.Timestamp(end))


def periods(start: pd.Timestamp, end: pd.Timestamp, interval: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The periods [s, e) from start to end; the model is retrained at the start of each. A week starts on Monday;
    "none" is one period, the fixed split (fitted once on the days before start)."""
    if interval == "none":
        return [(start, end)]
    starts = sorted({start} | set(pd.date_range(start, end, freq=INTERVALS[interval], inclusive="left")))
    bounds = [_s for _s in starts if _s < end] + [end]
    return list(zip(bounds[:-1], bounds[1:]))


def recency_weights(days: pd.DatetimeIndex, now: pd.Timestamp, memory_years: float) -> np.ndarray:
    """Weights (1 - gamma)^age of the training days, age in days before now, with an effective memory of
    1 / gamma = memory_years years (Hirsch, Berrisch and Ziel); scaled to a mean of 1."""
    gamma = 1.0 / (365.25 * memory_years)
    age = ((now - days) / pd.Timedelta(days=1)).to_numpy()
    weights = (1.0 - gamma) ** age
    return weights / weights.mean()


def seasonal_naive(data: DayData) -> np.ndarray:
    """The reference of the rMAE (Lago et al. 2021): the prices of D-7 on Monday, Saturday and Sunday, of D-1 on the
    other days."""
    weekly = np.isin(data.days.dayofweek, [0, 5, 6])[:, None]
    return np.where(weekly, data.X[:, -168:-144, 0], data.X[:, -24:, 0])


def walk_forward(data: DayData, start: str, end: str, interval: str, fit: Callable, predict: Callable,
                 weights: Optional[Callable]=None, exclude_days=(), quantiles: Optional[list[float]]=None,
                 cache: Optional[Path]=None, log: Callable=print, decomposition=None) -> pd.DataFrame:
    """One row per hour of the days from start to end with the actual price, the seasonal naive forecast and the
    forecast ("pred", and "q<level>" for quantile forecasts, then "pred" is the median). For every period the model is
    fitted on all days before it (without the exclude_days) and forecasts the days of the period. weights(days, now)
    gives the weights of the training days. A decomposition (spotforecast.studies.transforms.SeasonalComponent) gives the
    model the price without its long-term component and adds the component of day D back to the forecast."""
    excluded = data.days.isin(pd.to_datetime(list(exclude_days)))
    frames = []
    for period_start, period_end in periods(pd.Timestamp(start), pd.Timestamp(end), interval):
        test = (data.days >= period_start) & (data.days < period_end)
        if not test.any():
            continue
        path = None if cache is None else cache / f"{period_start:%Y-%m-%d}.npz"
        if path is not None and path.exists():
            pred = np.load(path)["pred"]
        else:
            train = (data.days < period_start) & ~excluded
            w = None if weights is None else weights(data.days[train], period_start)
            if decomposition is None:
                model = fit(data.X[train], data.Y[train], w)
                pred = np.asarray(predict(model, data.X[test], data.Y[test]), dtype=np.float32)
            else:
                model = fit(*decomposition.training(data, train, test), w)
                X_test, Y_test, level = decomposition.forecast_days(data, test)
                pred = np.asarray(predict(model, X_test, Y_test))
                pred = (pred + level.reshape(level.shape + (1,) * (pred.ndim - 2))).astype(np.float32)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, pred=pred)
            log(f"  {period_start:%Y-%m-%d}: trained on {int(train.sum())} days, "
                f"MAE {np.abs(pred_point(pred, quantiles) - data.Y[test, :, 0]).mean():.2f} on {int(test.sum())} days")
        frames.append(forecast_table(data.select(test), pred, quantiles))
    return pd.concat(frames, ignore_index=True)


def pred_point(pred: np.ndarray, quantiles: Optional[list[float]]) -> np.ndarray:
    """The point forecast: the forecast itself, or the median of quantile forecasts."""
    return pred if quantiles is None else pred[..., quantiles.index(0.5)]


def forecast_table(data: DayData, pred: np.ndarray, quantiles: Optional[list[float]]=None) -> pd.DataFrame:
    n, horizon = data.Y.shape[:2]
    table = pd.DataFrame({"day": np.repeat(data.days, horizon), "hour": np.tile(np.arange(horizon), n),
                          "actual": data.Y[:, :, 0].reshape(-1), "naive": seasonal_naive(data).reshape(-1),
                          "pred": pred_point(pred, quantiles).reshape(-1)})
    for i, level in enumerate(quantiles or []):
        table[f"q{level:g}"] = pred[..., i].reshape(-1)
    return table


# ------------------------------------------------------------------------------------------------------------ metrics

def pinball(q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """The pinball loss of the quantile forecast q at the level for the price y."""
    diff = y - q
    return np.maximum(level * diff, (level - 1.0) * diff)


def quantile_columns(table: pd.DataFrame) -> dict[float, str]:
    return {float(_c[1:]): _c for _c in table if _c.startswith("q") and _c[1:].replace(".", "").isdigit()}


def level_weights(levels: list[float]) -> np.ndarray:
    """The share of [0, 1] that each level stands for: from the midpoint to the level below to the midpoint to the
    level above, from 0 for the lowest and to 1 for the highest. The weights of the CRPS integral on a grid that is not
    evenly spaced; for a symmetric grid their mean level is 0.5."""
    levels = np.sort(np.asarray(levels, dtype=np.float64))
    bounds = np.r_[0.0, (levels[1:] + levels[:-1]) / 2, 1.0]
    return np.diff(bounds)


def crps_hourly(table: pd.DataFrame) -> np.ndarray:
    """The CRPS of every row (hour) of the table, approximated by the quantile forecasts, CRPS = 2 * integral of the
    pinball loss over the levels: twice the pinball losses of the levels weighted by level_weights. For a point
    forecast (all quantiles equal) on a symmetric grid it is the absolute error."""
    columns = dict(sorted(quantile_columns(table).items()))
    weights = level_weights(list(columns))
    y = table["actual"].to_numpy()
    return 2 * sum(_w * pinball(table[_c].to_numpy(), y, _l) for _w, (_l, _c) in zip(weights, columns.items()))


def crps(table: pd.DataFrame) -> float:
    """The CRPS of the table, the mean of crps_hourly."""
    return float(crps_hourly(table).mean())


def brier(probability: np.ndarray, event: np.ndarray) -> float:
    return float(np.mean((probability - event.astype(float)) ** 2))


def reliability(probability: np.ndarray, event: np.ndarray, bins: int=10) -> pd.DataFrame:
    """Mean forecast probability against the observed frequency per bin of the probability."""
    groups = np.minimum((probability * bins).astype(int), bins - 1)
    frame = pd.DataFrame({"bin": groups, "forecast": probability, "observed": event.astype(float)})
    return frame.groupby("bin").agg(forecast=("forecast", "mean"), observed=("observed", "mean"),
                                    hours=("observed", "size"))


def extremes(table: pd.DataFrame, column: str="pred") -> dict:
    """The second criterion of the rules: the MAE on the hours above SPIKE or below NEGATIVE, with the hits and the
    false alarms (hours forecast above SPIKE or below NEGATIVE that were not)."""
    actual, pred = table["actual"].to_numpy(), table[column].to_numpy()
    spike, negative = actual > SPIKE, actual < NEGATIVE
    extreme = spike | negative
    return {"extreme MAE": float(np.abs(pred - actual)[extreme].mean()) if extreme.any() else np.nan,
            "extreme hours": int(extreme.sum()),
            "spikes hit": int((spike & (pred > SPIKE)).sum()), "spikes": int(spike.sum()),
            "spike false alarms": int((~spike & (pred > SPIKE)).sum()),
            "negative hit": int((negative & (pred < NEGATIVE)).sum()), "negative": int(negative.sum()),
            "negative false alarms": int((~negative & (pred < NEGATIVE)).sum())}


def metrics(table: pd.DataFrame, column: str="pred") -> dict:
    """The metrics of the rules: MAE, RMSE, rMAE against the seasonal naive forecast, bias, the extreme hours, and for
    quantile forecasts the CRPS and the pinball loss of the outer levels."""
    error = table[column] - table["actual"]
    result = {"MAE": float(error.abs().mean()), "RMSE": float(np.sqrt((error ** 2).mean())),
              "rMAE": float(error.abs().mean() / (table["naive"] - table["actual"]).abs().mean()),
              "bias": float(error.mean()), **extremes(table, column)}
    levels = quantile_columns(table)
    if levels and column == "pred":
        result["CRPS"] = crps(table)
        for level in (min(levels), max(levels)):
            result[f"pinball {level:g}"] = float(pinball(table[levels[level]].to_numpy(),
                                                         table["actual"].to_numpy(), level).mean())
        # the calibration: the share of the prices below a level should be the level; the central 90 % interval
        for level in (0.05, 0.95):
            if level in levels:
                result[f"below q{level:g}"] = float((table["actual"] < table[levels[level]]).mean())
    return result


def by_period(table: pd.DataFrame, column: str="pred", freq: str="Q") -> pd.DataFrame:
    """MAE and bias per quarter ("Q", the folds of the rules) or month ("M")."""
    error = table[column] - table["actual"]
    period = pd.to_datetime(table["day"]).dt.to_period(freq).astype(str)
    return pd.DataFrame({"MAE": error.abs().groupby(period).mean(), "bias": error.groupby(period).mean()})


def diebold_mariano(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test on the daily mean absolute errors of two forecasts of shape (days, hours), the variant for
    day-ahead prices of Lago et al. (2021): with d_t the difference of the daily MAE of a and b, the statistic
    mean(d) / sqrt(var(d) / n) is asymptotically standard normal. Returns it and the one-sided p-value of "a is more
    accurate than b"; a negative statistic means a has the smaller errors."""
    return diebold_mariano_losses(np.abs(pred_a - y), np.abs(pred_b - y))


def diebold_mariano_losses(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float]:
    """The Diebold-Mariano test of diebold_mariano on any losses of shape (days, hours), e.g. the CRPS of every hour
    for quantile forecasts: d_t is the difference of the daily mean losses."""
    loss_diff = loss_a.mean(axis=1) - loss_b.mean(axis=1)
    statistic = loss_diff.mean() / np.sqrt(loss_diff.var(ddof=1) / len(loss_diff))
    return float(statistic), float(norm.cdf(statistic))


def compare(table: pd.DataFrame, candidate: str, reference: str, threshold: float=0.1) -> dict:
    """The decision rule of stage B: the change of the MAE overall and per quarter (negative is better), the number
    of quarters in which the candidate is at least threshold better, and Diebold-Mariano (candidate against
    reference, a small p-value: the candidate is more accurate)."""
    quarters = by_period(table, reference)["MAE"] - by_period(table, candidate)["MAE"]
    shape = (-1, 24)
    statistic, p = diebold_mariano(table[candidate].to_numpy().reshape(shape),
                                   table[reference].to_numpy().reshape(shape), table["actual"].to_numpy().reshape(shape))
    mae = lambda c: (table[c] - table["actual"]).abs().mean()
    return {"MAE change": float(mae(candidate) - mae(reference)), "quarters better": int((quarters >= threshold).sum()),
            "quarters": int(len(quarters)), "DM statistic": statistic, "DM p": p}


# ----------------------------------------------------------------------------------------------------------- LightGBM

def lightgbm(params: dict, seed: int) -> tuple[Callable, Callable]:
    """fit and predict of LightGBM (fit_lgbm), the weights of the days given to all their hours."""
    fit = lambda X, Y, w: fit_lgbm(X, Y, seed, sample_weight=w, **params)
    return fit, predict_lgbm



def lightgbm_quantiles(params: dict, seed: int, levels: list[float]) -> tuple[Callable, Callable]:
    """fit and predict of one LightGBM per quantile level, each trained on the pinball loss of its level (objective
    "quantile"); predict returns (days, 24, levels), sorted along the levels so that the quantiles do not cross
    (rearrangement, Chernozhukov, Fernandez-Val and Galichon 2010)."""
    def fit(X, Y, w):
        return [fit_lgbm(X, Y, seed, sample_weight=w, **{**params, "objective": "quantile", "alpha": _l})
                for _l in levels]

    def predict(models, X, Y):
        return np.sort(np.stack([predict_lgbm(_m, X, Y) for _m in models], axis=-1), axis=-1)

    return fit, predict
