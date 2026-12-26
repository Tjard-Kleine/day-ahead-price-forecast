"""The forecasts of model v3 for a period as in live operation (ROADMAP.md, phase 3, step P5): the period is cut into
months (or quarters, or fitted once with "none"). For every month LightGBM, the LSTM and Ridge are fitted on all days
before it, with the scaling of these days, and forecast the days of the month. The LSTM trains a fixed number of
epochs without early stopping ("final_epochs" of configs/lstm_v3.toml). LightGBM and the LSTM are the means of the
seeds 1 to 3; model v3 is the mean of both. The prices of day D-1 are kept as the naive reference.

The forecasts are saved in EUR/MWh per period, model and seed in logs/walk_forward/<split>_<interval>/, so an
interrupted run continues where it stopped, and the models can run on different machines (LightGBM locally, the LSTM
on Colab) into the same folder. At the end everything that is complete is written to
logs/walk_forward/<split>_<interval>.csv, one row per hour.

    python scripts/v3_walk_forward.py --models lgbm ridge     # the validation year, locally, a few minutes
    python scripts/v3_walk_forward.py --models lstm           # on Colab, 36 LSTM runs

The split "live" holds the live days from 29 October 2026 on, the test of model v4 (phase 4, E2), against which v3 is
compared; its first period runs from 29 October to the end of that month, then whole months.
"""
import contextlib
import copy
import io
from typing import Optional

import numpy as np
import pandas as pd
import torch

from spotforecast.config import PROJECT_ROOT, load_data_config
from spotforecast.data.dataset import EnergyDataset, build_datasets, data_paths, load_preprocessed_data
from spotforecast.models.baselines import day_before, fit_lgbm, fit_ridge, predict_lgbm, predict_ridge, stack_windows
from spotforecast.v3.training import predict, train

SEEDS = [1, 2, 3]
OUTPUT_DIR = PROJECT_ROOT / "logs" / "walk_forward"
# pandas frequencies of the period starts; "none" fits once before the split
INTERVALS = {"none": None, "quarter": "QS", "month": "MS"}
# the forecasts that are saved: the models and the naive reference "naive", the prices of day D-1
MODELS = ["lgbm", "lstm", "ridge", "naive"]
# the first live day, the test of model v4 (phase 4, E2)
LIVE_START = pd.Timestamp("2026-10-29")


def seeds_of(model: str) -> list[int]:
    """LightGBM and the LSTM are fitted with several seeds, Ridge and the naive reference have none."""
    return SEEDS if model in ("lgbm", "lstm") else [0]


def periods(start: pd.Timestamp, end: pd.Timestamp, interval: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The periods [s, e) of the split from start to end; the models are refitted at the start of each."""
    freq = INTERVALS[interval]
    starts = [start] if freq is None else sorted({start} | set(pd.date_range(start, end, freq=freq, inclusive="left")))
    bounds = starts + [end]
    return list(zip(bounds[:-1], bounds[1:]))


def to_eur(pred: np.ndarray, ds: EnergyDataset) -> np.ndarray:
    """Scaled spot prices in EUR/MWh; every period has its own scaling."""
    return pred * ds.target_scaler.scale_[0] + ds.target_scaler.mean_[0]


def cache_file(directory, model: str, seed: int, start: pd.Timestamp):
    return directory / f"{model}_seed{seed}_{start:%Y-%m-%d}.npz"


def collect(directory, starts: list[pd.Timestamp]) -> pd.DataFrame:
    """One row per forecast hour with the actual price and the forecast of every model whose seeds are complete in
    every period (the mean of the seeds), plus model v3 when LightGBM and the LSTM are there."""
    complete = [m for m in MODELS if all(cache_file(directory, m, s, start).exists()
                                         for start in starts for s in seeds_of(m))]
    if not complete:
        return pd.DataFrame()
    frames = []
    for start in starts:
        columns = {}
        for model in complete:
            runs = [np.load(cache_file(directory, model, s, start)) for s in seeds_of(model)]
            columns[model] = np.mean([r["pred"] for r in runs], axis=0).reshape(-1)
            columns["actual"], days = runs[0]["actual"].reshape(-1), runs[0]["days"]
        horizon = len(columns["actual"]) // len(days)
        frames.append(pd.DataFrame({"day": np.repeat(days, horizon), "hour": np.tile(np.arange(horizon), len(days)),
                                    **columns}))
    table = pd.concat(frames, ignore_index=True)
    if {"lgbm", "lstm"} <= set(complete):
        table["v3"] = (table["lgbm"] + table["lstm"]) / 2
    return table


def load_frame(configs: dict[str, dict]) -> tuple[pd.DataFrame, dict]:
    """The preprocessed hourly data with the columns of all model configs, which share one data config, and the
    preprocessing settings of that data config (with the split cutoffs) plus "end", the day after the last hour."""
    data_config = load_data_config(next(iter(configs.values())))
    kwargs = dict(data_config["preprocessing"])
    cutoffs = {key: kwargs.pop(key) for key in ["valid_cutoff_datetime", "test_cutoff_datetime"]}
    print("Loading the data...", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):  # the preprocessing log is long
        df = load_preprocessed_data(data_paths(data_config),
                                    list(dict.fromkeys(c for cfg in configs.values()
                                                       for c in cfg["features"] + cfg["targets"])), kwargs)
    datetime_col = kwargs.get("datetime_col", "Date")
    end = pd.Timestamp(df[datetime_col].max()).tz_localize(None).normalize() + pd.Timedelta(days=1)
    return df, {**kwargs, **cutoffs, "datetime_col": datetime_col, "end": end}


def run(config: dict, lgbm_config: dict, split: str, interval: str, models: list[str],
        epochs: Optional[int]=None, end: Optional[str]=None) -> pd.DataFrame:
    """Fits and forecasts every period of the split ("val", "test" or "live") that is not saved yet for the models (and
    the naive reference), then returns the table of collect, which is also written to
    logs/walk_forward/<split>_<interval>.csv. epochs: those of the LSTM, default its "final_epochs"; end: the day after
    the last day of the live split (default: the end of the data)."""
    configs = {"lstm": config, "lgbm": lgbm_config}  # Ridge and the naive reference use the data of the LSTM
    df, settings = load_frame(configs)
    datetime_col = settings["datetime_col"]
    valid_cutoff, test_cutoff = settings["valid_cutoff_datetime"], settings["test_cutoff_datetime"]
    if split == "val":
        start, end = pd.Timestamp(valid_cutoff), pd.Timestamp(test_cutoff)
    elif split == "live":
        start, end = LIVE_START, pd.Timestamp(end) if end else settings["end"]
    else:
        start, end = pd.Timestamp(test_cutoff), settings["end"]
    split_periods = periods(start, end, interval)
    directory = OUTPUT_DIR / f"{split}_{interval}"
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or config["final_epochs"]
    print(f"{len(split_periods)} periods from {start:%Y-%m-%d} to {end:%Y-%m-%d}, models {models}, device {device}",
          flush=True)

    for period_start, period_end in split_periods:
        windows = {}  # per feature set: the datasets and stacked windows of this period
        for model in models + ["naive"]:
            family = "lgbm" if model == "lgbm" else "lstm"
            for seed in seeds_of(model):
                path = cache_file(directory, model, seed, period_start)
                if path.exists():
                    continue
                if family not in windows:
                    cfg = configs[family]
                    cutoffs = [f"{period_start:%Y-%m-%d %H:%M:%S}", f"{period_end:%Y-%m-%d %H:%M:%S}"]
                    train_ds, period_ds, _ = build_datasets(df, cfg["features"], cfg["targets"],
                                                            cfg["forecast_history"], cfg["forecast_horizon"],
                                                            datetime_col, *cutoffs, cfg.get("exclude_days", []))
                    windows[family] = (train_ds, period_ds, stack_windows(train_ds), stack_windows(period_ds))
                train_ds, period_ds, (X_train, Y_train), (X, Y) = windows[family]
                if model == "naive":
                    pred = day_before(X, Y.shape[1])
                elif model == "lgbm":
                    pred = predict_lgbm(fit_lgbm(X_train, Y_train, seed, **lgbm_config.get("params", {})), X, Y)
                elif model == "ridge":
                    pred = predict_ridge(fit_ridge(train_ds), X, Y)
                else:
                    seed_config = copy.deepcopy(config)
                    seed_config.update(seed=seed, epochs=epochs)
                    with contextlib.redirect_stdout(io.StringIO()):
                        lstm = train(seed_config, train_ds, device)
                    pred = predict(lstm, period_ds, device)[0]
                pred, actual = to_eur(pred, period_ds), to_eur(Y[:, :, 0], period_ds)
                days = np.array(period_ds.forecast_starts().strftime("%Y-%m-%d"), dtype="U10")
                np.savez(path, pred=pred, actual=actual, days=days)
                fitted = "no fit" if model == "naive" else f"trained on {len(train_ds)} days" + \
                    (f" for {epochs} epochs" if model == "lstm" else "")
                print(f"  {period_start:%Y-%m-%d} {model:5s} seed {seed}: {fitted}, "
                      f"MAE {np.abs(pred - actual).mean():.2f} on {len(X)} days", flush=True)

    table = collect(directory, [s for s, _ in split_periods])
    if not table.empty:
        table.to_csv(OUTPUT_DIR / f"{split}_{interval}.csv", index=False)
    return table


def summary(table: pd.DataFrame) -> str:
    """The MAE of every forecast of the table overall and per quarter."""
    models = [c for c in ["lgbm", "lstm", "ridge", "naive", "v3"] if c in table]
    errors = table[models].sub(table["actual"], axis=0).abs()
    quarter = pd.to_datetime(table["day"]).dt.to_period("Q").astype(str)
    return errors.mean().round(2).to_frame("MAE").T.to_string() + "\n" + \
        errors.groupby(quarter).mean().round(2).to_string()
