"""The yardstick of model v4 (ROADMAP.md, section "Model v4", step A5): forecasts of a split as in live operation, with
a model that is retrained every month, week or day on the days before, optionally with weights of the training days,
and the metrics of the rules of phase 4.

Every model is given as two functions, fit(X, Y, weights) and predict(model, X, Y), on unscaled arrays: X holds the
history of every forecast day (days, window, features; the price first, its last 24 hours are day D-1), Y the price of
day D and the future covariates (days, 24, targets). predict returns the point forecast (days, 24) or quantiles (days,
24, levels). LightGBM is the model of stage B; LEAR and NBEATSx bring their own functions (A6).

The forecasts are saved per period in logs/backtest/<name>/, so an interrupted run continues where it stopped.

    python -m spotforecast.backtest --config lgbm_v3 --interval month                   # LightGBM, 3 seeds
    python -m spotforecast.backtest --model lear --config lear_benchmark --interval day  # LEAR as in the benchmark
    python -m spotforecast.backtest --model nbeatsx --config lear_benchmark --interval month --output quantiles
"""
import argparse
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch

from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.data.dataset import data_paths, load_preprocessed_data
from spotforecast.data.features import add_derived_features_, with_derived_features
from spotforecast.evaluate import diebold_mariano
from spotforecast.models.baselines import fit_lgbm, predict_lgbm
from spotforecast.models.lear import lear
from spotforecast.models.nbeatsx import NBeatsXConfig, NBeatsXModel

OUTPUT_DIR = PROJECT_ROOT / "logs" / "backtest"
# pandas frequencies of the retraining: the first of a month, every Monday, every day
INTERVALS = {"month": "MS", "week": "W-MON", "day": "D"}
# the extreme prices of the second criterion of the rules, EUR/MWh
SPIKE, NEGATIVE = 250.0, 0.0


@dataclass
class DayData:
    """The windows of every forecast day; days are the local dates of day D."""
    X: np.ndarray
    Y: np.ndarray
    days: pd.DatetimeIndex
    features: list[str]
    targets: list[str]

    def select(self, mask: np.ndarray) -> "DayData":
        return DayData(self.X[mask], self.Y[mask], self.days[mask], self.features, self.targets)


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
    return DayData(X, Y, day[starts], features, targets)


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
    """The periods [s, e) from start to end; the model is retrained at the start of each. A week starts on Monday."""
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
                 cache: Optional[Path]=None, log: Callable=print) -> pd.DataFrame:
    """One row per hour of the days from start to end with the actual price, the seasonal naive forecast and the
    forecast ("pred", and "q<level>" for quantile forecasts, then "pred" is the median). For every period the model is
    fitted on all days before it (without the exclude_days) and forecasts the days of the period. weights(days, now)
    gives the weights of the training days."""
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
            model = fit(data.X[train], data.Y[train], w)
            pred = np.asarray(predict(model, data.X[test], data.Y[test]), dtype=np.float32)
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


def crps(table: pd.DataFrame) -> float:
    """The CRPS approximated by the quantile forecasts on an evenly spaced grid of levels: twice the mean pinball loss
    over the levels."""
    columns = quantile_columns(table)
    losses = [pinball(table[_c].to_numpy(), table["actual"].to_numpy(), _l) for _l, _c in columns.items()]
    return float(2 * np.mean(losses))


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
    return result


def by_period(table: pd.DataFrame, column: str="pred", freq: str="Q") -> pd.DataFrame:
    """MAE and bias per quarter ("Q", the folds of the rules) or month ("M")."""
    error = table[column] - table["actual"]
    period = pd.to_datetime(table["day"]).dt.to_period(freq).astype(str)
    return pd.DataFrame({"MAE": error.abs().groupby(period).mean(), "bias": error.groupby(period).mean()})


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


def main():
    parser = argparse.ArgumentParser(description="A model retrained every month, week or day on the validation year, "
                                                 "with the metrics of phase 4.")
    parser.add_argument("--model", default="lgbm", choices=["lgbm", "lear", "nbeatsx"])
    parser.add_argument("--output", default="point", choices=["point", "quantiles", "jsu"], help="NBEATSx only")
    parser.add_argument("--warm-start", action="store_true", help="NBEATSx: continue the model of the last refit")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="NBEATSx only")
    parser.add_argument("--config", default="lgbm_v3")
    parser.add_argument("--interval", default="month", choices=list(INTERVALS))
    parser.add_argument("--memory", type=float, help="recency weights with this effective memory in years")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: the seeds of the config")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = load_data_config(config)
    start = data_config["preprocessing"]["valid_cutoff_datetime"][:10]
    end = data_config["preprocessing"]["test_cutoff_datetime"][:10]
    print(f"Loading the data of {args.config}...", flush=True)
    data = load_days(config, end)
    weights = None if args.memory is None else (lambda days, now: recency_weights(days, now, args.memory))
    name = f"{args.model}_{args.config}_{args.interval}" + ("" if args.memory is None else f"_memory{args.memory:g}")
    if args.model == "nbeatsx":
        name += f"_{args.output}" + ("_warm" if args.warm_start else "")
    tables, quantiles = [], None
    for seed in [0] if args.model == "lear" else (args.seeds or config.get("seeds", [1])):
        print(f"{args.model}, seed {seed}:", flush=True)
        if args.model == "lgbm":
            fit, predict = lightgbm(config.get("params", {}), seed)
        elif args.model == "lear":
            fit, predict = lear(data.features, data.targets)
        else:
            model = NBeatsXModel(data.features, data.targets,
                                 NBeatsXConfig(backcast=min(168, config["forecast_history"]), output=args.output,
                                               seed=seed, device=args.device, **config.get("nbeatsx", {})),
                                 warm_start=args.warm_start)
            fit, predict, quantiles = model.fit, model.predict, model.quantiles
        tables.append(walk_forward(data, start, end, args.interval, fit, predict, weights,
                                   config.get("exclude_days", []), quantiles=quantiles,
                                   cache=OUTPUT_DIR / name / f"seed{seed}", log=lambda line: print(line, flush=True)))
    table = tables[0].copy()
    forecast_columns = ["pred"] + [_c for _c in table if _c.startswith("q") and _c[1:].replace(".", "").isdigit()]
    for column in forecast_columns:
        table[column] = np.mean([_t[column] for _t in tables], axis=0)
    table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    print(f"\n{name}, validation year {start} to {end}" + (f", mean of {len(tables)} seeds:" if args.model != "lear" else ":"))
    print(pd.Series(metrics(table)).round(3).to_string())
    print(by_period(table).round(2).to_string())


if __name__ == "__main__":
    main()
