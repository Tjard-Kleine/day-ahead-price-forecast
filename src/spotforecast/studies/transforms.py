"""Transformations of the price for model v4 (ROADMAP.md, section "Model v4", step B2): what the models learn instead
of the price level, measured on LightGBM and LEAR in the walk-forward over the validation year.

**asinh.** The price is normalized by its median and its median absolute deviation on the training days and damped by
the area hyperbolic sine (Uniejewski, Weron and Ziel 2018),

    y = asinh((P - Med) / (1.4826 MAD)),        P = 1.4826 MAD sinh(y) + Med,

which grows like the logarithm for large arguments, so spikes weigh less in the fit, and stays defined for negative
prices. The forecast is transformed back; since sinh is monotone, a forecast of the median of y becomes the median of
the price. LEAR transforms each of its inputs and the target with their own statistics (spotforecast.models.lear;
"median" there is the same normalization without the asinh). For LightGBM the price inputs and the target are
transformed with the statistics of the target: trees do not change under a monotone transformation of an input, only
of the target.

**Long-term seasonal component** (Chęć, Uniejewski and Weron 2025). The price is split additively, P = T + Y, with T
the centered moving average of the hourly price over n days,

    T_t = 1/m * sum_{j=-k..k} P_{t+j},        m = 2k + 1 = 24 n + 1,

whose window shrinks at the ends of the series (the mean of the hours it holds there). The model learns Y, in its
price inputs and in its target, and forecasts Y of day D; the price forecast is that plus T of day D. For the training
days T comes from the smoother over all prices before the period (in-sample, on both sides). For day D it has to be
extrapolated: copying the last 24 values of T lost against the models without the decomposition in the study, so the
prices before day D are extended by a first forecast of day D, from the same model without the decomposition, and T
is computed on the extended series; its last 24 values are T of day D. The forecast is the mean over the windows
n = 1, 7, 28, 56 and 91 days, as in the study ("-MA"); asinh, where used, transforms Y. For LightGBM this means that
the trees forecast a deviation from the current level instead of a level, which they cannot extrapolate (model v2
broke down with the price rise of 2026).

Everything is causal: T of a training day uses only prices before the period, T of a forecast day only the prices
before that day and the first forecast (tests in tests/test_transforms.py).

    python scripts/transform_target.py --study target_transform_v4   # about 1 hour on the laptop

The forecasts are saved per period in logs/backtest/<study>/, so a run continues where it stopped and a second run
only reads them; the metrics go to logs/<study>.csv.
"""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from spotforecast.backtest import OUTPUT_DIR, DayData, by_period, compare, lightgbm, load_days, metrics, walk_forward
from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.models.lear import MAD_TO_STD, lear
from spotforecast.studies.selection import REPORTED, gain, passes, quarter_columns, spike_flags

ROLL = "Spot_roll_168"  # the derived mean of the last 168 prices, a price input as well
# the variants of B2: the transformation of the (remaining) price and whether the seasonal component is removed first;
# the first forecast of a decomposed variant is the variant with the same transformation without the decomposition
VARIANTS = {"level": ("level", False), "asinh": ("asinh", False), "seasonal": ("level", True),
            "seasonal asinh": ("asinh", True)}


def centered_mean(values: np.ndarray, half: int) -> np.ndarray:
    """The centered moving average over 2 half + 1 values; at the ends the mean of the values the window holds."""
    total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    i = np.arange(len(values))
    low, high = np.maximum(i - half, 0), np.minimum(i + half + 1, len(values))
    return (total[high] - total[low]) / (high - low)


def trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """The mean of the last window values up to each one (fewer at the start), as Spot_roll_168 of the price."""
    total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    i = np.arange(len(values))
    low = np.maximum(i + 1 - window, 0)
    return (total[i + 1] - total[low]) / (i + 1 - low)


class SeasonalComponent:
    """The decomposition P = T + Y for spotforecast.backtest.walk_forward, with the window of `days` days and the first
    forecasts of the forecast days ({day: 24 prices}) for the extrapolation of T."""

    def __init__(self, days: int, first_forecast: dict):
        self.days, self.half, self.first = days, 12 * days, first_forecast

    def _remove(self, X: np.ndarray, Y: np.ndarray, starts: np.ndarray, trend: np.ndarray, offset: int,
                features: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X and Y without T in their prices, and T of the 24 hours of each day; trend holds T of the rows from
        offset on."""
        window, horizon = X.shape[1], Y.shape[1]
        history = (starts - offset)[:, None] + np.arange(-window, 0)
        future = (starts - offset)[:, None] + np.arange(horizon)
        X, Y = X.astype(np.float64), Y.astype(np.float64)
        X[:, :, 0] -= trend[history]
        if ROLL in features:
            X[:, :, features.index(ROLL)] -= trailing_mean(trend, 168)[history]
        Y[:, :, 0] -= trend[future]
        return X.astype(np.float32), Y.astype(np.float32), trend[future]

    def training(self, data: DayData, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The training windows with T in-sample: the smoother over all prices before the first forecast day."""
        end = int(data.starts[test].min())
        trend = centered_mean(data.price[:end], self.half)
        return self._remove(data.X[train], data.Y[train], data.starts[train], trend, 0, data.features)[:2]

    def forecast_days(self, data: DayData, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The windows of the forecast days with T extrapolated by the first forecast, and T of their 24 hours."""
        window = data.X.shape[1]
        parts = []
        for i in np.flatnonzero(test):
            start, day = int(data.starts[i]), pd.Timestamp(data.days[i])
            if day not in self.first:
                raise KeyError(f"No first forecast of {day:%Y-%m-%d} for the seasonal component")
            # enough rows before the window that T and its trailing mean there have their full windows
            offset = max(start - window - 168 - self.half, 0)
            trend = centered_mean(np.concatenate([data.price[offset:start], self.first[day]]), self.half)
            parts.append(self._remove(data.X[i:i + 1], data.Y[i:i + 1], data.starts[i:i + 1], trend, offset,
                                      data.features))
        return tuple(np.concatenate(_p) for _p in zip(*parts))


def first_forecasts(table: pd.DataFrame) -> dict:
    """{day: the 24 forecast prices} of a forecast table of walk_forward."""
    wide = table.pivot(index="day", columns="hour", values="pred")
    return {pd.Timestamp(_d): _row.to_numpy(np.float64) for _d, _row in wide.iterrows()}


@dataclass
class PriceScale:
    median: float
    scale: float

    def transform(self, price: np.ndarray) -> np.ndarray:
        return np.arcsinh((price - self.median) / self.scale)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return np.sinh(y) * self.scale + self.median


def price_scale(prices: np.ndarray) -> PriceScale:
    """Median and 1.4826 MAD of the prices (their standard deviation, or 1, if the MAD is 0)."""
    median = float(np.median(prices))
    mad = float(np.median(np.abs(prices - median))) * MAD_TO_STD
    return PriceScale(median, mad if mad > 1e-6 else (float(np.std(prices)) or 1.0))


def with_asinh(fit: Callable, predict: Callable, features: list[str]) -> tuple[Callable, Callable]:
    """fit and predict of a model on the asinh of the normalized price (inputs and target), the forecast transformed
    back; the statistics are those of the training targets."""
    columns = [0] + ([features.index(ROLL)] if ROLL in features else [])

    def scaled(X, Y, scale):
        X, Y = X.astype(np.float64), Y.astype(np.float64)
        X[:, :, columns] = scale.transform(X[:, :, columns])
        Y[:, :, 0] = scale.transform(Y[:, :, 0])
        return X.astype(np.float32), Y.astype(np.float32)

    def fit_scaled(X, Y, w):
        scale = price_scale(Y[:, :, 0].astype(np.float64))
        return scale, fit(*scaled(X, Y, scale), w)

    def predict_scaled(model, X, Y):
        scale, inner = model
        return scale.inverse(np.asarray(predict(inner, *scaled(X, Y, scale)), dtype=np.float64))

    return fit_scaled, predict_scaled


def model_functions(kind: str, config: dict, data: DayData, transform: str, seed: int) -> tuple[Callable, Callable]:
    if kind == "lgbm":
        fit, predict = lightgbm(config.get("params", {}), seed)
        return with_asinh(fit, predict, data.features) if transform == "asinh" else (fit, predict)
    if kind == "lear":
        return lear(data.features, data.targets, transform="asinh" if transform == "asinh" else "median")
    raise ValueError(f"Unknown model {kind}")


class Study:
    """Runs the variants of B2 for the models of a study config and keeps their metrics."""

    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.rows, self.started = [], time.time()

    def forecast(self, label: str, kind: str, config: dict, data: DayData, transform: str, decomposition=None
                 ) -> pd.DataFrame:
        """The forecast table of one variant (and one window), the mean over the seeds."""
        began, tables = time.time(), []
        verbose = kind == "lear"  # LEAR takes long per period, so its periods are shown
        for seed in [0] if kind == "lear" else config.get("seeds", [1]):
            fit, predict = model_functions(kind, config, data, transform, seed)
            folder = OUTPUT_DIR / self.name / label.replace(" ", "_") / f"seed{seed}"
            tables.append(walk_forward(data, self.start, self.end, self.study["interval"], fit, predict,
                                       exclude_days=config.get("exclude_days", []), cache=folder,
                                       log=(lambda line: print(f"    {line}", flush=True)) if verbose else
                                       (lambda line: None), decomposition=decomposition))
        table = tables[0].copy()
        table["pred"] = np.mean([_t["pred"] for _t in tables], axis=0)
        mae = (table["pred"] - table["actual"]).abs().mean()
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {label}: MAE {mae:.2f}; {time.time() - began:.0f} s",
              flush=True)
        return table

    def record(self, model: str, variant: str, table: pd.DataFrame, reference: pd.DataFrame, part: bool=False):
        values = metrics(table)
        row = {"model": model, "variant": variant, **{_k: float(values[_k]) for _k in REPORTED}}
        row.update({f"MAE {_q}": float(_v) for _q, _v in by_period(table)["MAE"].items()})
        if reference is not None:
            ref = {**{_k: float(_v) for _k, _v in metrics(reference).items()},
                   **{f"MAE {_q}": float(_v) for _q, _v in by_period(reference)["MAE"].items()}}
            mean_gain, better = gain(ref, row)
            both = reference.assign(candidate=table["pred"].to_numpy())
            row.update({"gain": mean_gain, "better quarters": better, "DM p": compare(both, "candidate", "pred")["DM p"],
                        "passes": passes(ref, row, self.study["min_gain"], self.study["min_better_quarters"]),
                        "discuss": spike_flags(ref, row)})
        row["window only"] = part
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.results_path, index=False)

    def run(self, model: str, spec: dict):
        kind, config = spec["model"], load_config(spec["config"])
        preprocessing = load_data_config(config)["preprocessing"]
        self.start, self.end = preprocessing["valid_cutoff_datetime"][:10], preprocessing["test_cutoff_datetime"][:10]
        print(f"\n{model} ({spec['config']}): loading the data...", flush=True)
        data = load_days(config, self.end)
        tables = {}
        for variant, (transform, decomposed) in VARIANTS.items():
            label = f"{model} {variant}"
            if not decomposed:
                tables[variant] = self.forecast(label, kind, config, data, transform)
            else:
                first = first_forecasts(tables[transform])
                windows = []
                for days in self.study["seasonal_days"]:
                    windows.append(self.forecast(f"{label} {days}d", kind, config, data, transform,
                                                 SeasonalComponent(days, first)))
                    self.record(model, f"{variant} {days}d", windows[-1], tables["level"], part=True)
                tables[variant] = windows[0].copy()
                tables[variant]["pred"] = np.mean([_w["pred"] for _w in windows], axis=0)
            self.record(model, variant, tables[variant], None if variant == "level" else tables["level"])
            tables[variant].to_csv(OUTPUT_DIR / self.name / f"{label.replace(' ', '_')}.csv", index=False)

    def summary(self):
        frame = pd.DataFrame(self.rows)
        columns = ["model", "variant", "MAE", "RMSE", "bias", "extreme MAE", "spike false alarms",
                   "negative false alarms", *quarter_columns(self.rows[0]), "gain", "better quarters", "DM p",
                   "passes", "discuss"]
        print(f"\nVariants against the level of the same model (a variant needs at least {self.study['min_gain']} "
              f"EUR/MWh and {self.study['min_better_quarters']} better quarters; \"discuss\": the second criterion):")
        print(frame.loc[~frame["window only"], columns].round(3).to_string(index=False))
        print("\nThe single windows of the seasonal component (information, not candidates):")
        print(frame.loc[frame["window only"], ["model", "variant", "MAE", "RMSE", "extreme MAE", "gain",
                                               "better quarters"]].round(3).to_string(index=False))
        for model, rows in frame.loc[~frame["window only"]].groupby("model", sort=False):
            good = rows[rows["passes"] == True]  # noqa: E712 (NaN for the level)
            best = good.loc[good["MAE"].idxmin(), "variant"] if len(good) else "level"
            print(f"{model}: {best}" + ("" if len(good) else " (no variant passes the rule)"))
        print(f"\nMetrics in {self.results_path.relative_to(PROJECT_ROOT)}")
