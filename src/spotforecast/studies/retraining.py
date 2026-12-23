"""The weighting of the training days and the retraining interval of model v4 (ROADMAP.md, section "Model v4", step
B3), as a grid on LightGBM in the walk-forward over the validation year.

Each cell of the grid is one weighting of the training days and one interval at which the model is retrained on all
days before (month, week, day). The weightings:

**none.** Every training day weighs 1, as in models v2 and v3.

**recency.** A day of age a (in days before the retraining) weighs (1 - gamma)^a with gamma = 1 / (365.25 m), an
effective memory of m years (Hirsch, Berrisch and Ziel, online distributional regression; m = 1, 2, 4). Old days
still count, but a level that has moved is learned faster.

**similar days.** The k training days nearest to the first forecast day of the period in the inputs that set the
level, the gas price and the forecast residual load, weigh 1, the others 0 (the calibration sample chosen by the
similarity of the explanatory variables, Serafin and Nitka 2025). The distance is Euclidean in the inputs divided by
1.4826 times their median absolute deviation on the training days, not by their standard deviation, which the gas
crisis of 2022 inflates so far that the gas price would hardly count. The gas price is the last known value (at 12:00
on D-1), the residual load the mean of the forecast of day D. With daily retraining the reference is day D itself,
with monthly retraining the first day of the month.

**window average.** One model on the last 1, 2 and 4 years of training days and one on all days, the forecast is
their mean (Hubicka, Marcjasz and Weron 2019: the mean over calibration windows beat even the best single window
chosen in hindsight). A short window follows a new level, a long one stays stable.

The procedure: every cell with one seed (the grid), then the best cells by the MAE (the finalists) and the reference,
no weighting and monthly as in B1 and B2, with three seeds. The decision goes through the finalists from the cheapest
to the most expensive (cheaper: the earlier interval of the config, then the earlier weighting): a finalist replaces
the current choice, at first the reference, only if it passes the rule of B against it (at least 0.1 EUR/MWh lower
MAE and lower in 3 of 4 quarters), so the cheaper cell wins a tie. The spike criterion is reported for every cell.

    python scripts/retraining.py --study retraining_v4   # several hours on the laptop, see the config

The forecasts are saved per period in logs/backtest/<study>/, so a run continues where it stopped; the metrics go to
logs/<study>.csv.
"""
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

from spotforecast.backtest import (OUTPUT_DIR, DayData, by_period, compare, lightgbm, load_days, metrics,
                                   recency_weights, walk_forward)
from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.models.lear import MAD_TO_STD
from spotforecast.studies.selection import REPORTED, gain, passes, quarter_columns, spike_flags


def robust_scale(values: np.ndarray) -> np.ndarray:
    """1.4826 times the median absolute deviation of each column (its standard deviation, or 1, where that is 0)."""
    scale = np.median(np.abs(values - np.median(values, axis=0)), axis=0) * MAD_TO_STD
    std = values.std(axis=0)
    return np.where(scale > 1e-9, scale, np.where(std > 1e-9, std, 1.0))


def similarity_weights(data: DayData, inputs: list[str], neighbours: int) -> Callable:
    """weights(days, now) for walk_forward: 1 for the `neighbours` training days nearest to the first day of data from
    now on in the inputs scaled by median and MAD of the training days, 0 for the others, scaled to a mean of 1. An
    input of the targets is the mean of its 24 values of day D, one of the features only its last known value (the
    last hour of the history)."""
    columns = []
    for name in inputs:
        if name in data.targets:
            columns.append(data.Y[:, :, data.targets.index(name)].mean(axis=1))
        elif name in data.features:
            columns.append(data.X[:, -1, data.features.index(name)])
        else:
            raise KeyError(f"{name} is neither a feature nor a target of the model")
    values = np.stack(columns, axis=1).astype(np.float64)
    index = pd.DatetimeIndex(data.days)

    def weights(days: pd.DatetimeIndex, now: pd.Timestamp) -> np.ndarray:
        train = values[index.get_indexer(days)]
        reference = values[min(int(index.searchsorted(now)), len(index) - 1)]
        distance = np.sqrt((((train - reference) / robust_scale(train)) ** 2).sum(axis=1))
        result = np.zeros(len(days))
        result[np.argsort(distance, kind="stable")[:neighbours]] = 1.0
        return result / result.mean()

    return weights


def window_average(fit: Callable, predict: Callable, windows: list[int]) -> tuple[Callable, Callable]:
    """fit and predict of the mean of one model on each of the last `windows` training days and one on all of them
    (a window that holds all days is fitted once)."""
    def fit_windows(X, Y, w):
        sizes = sorted({min(_n, len(X)) for _n in windows} | {len(X)})
        return [fit(X[-_n:], Y[-_n:], None if w is None else w[-_n:]) for _n in sizes]

    def predict_windows(models, X, Y):
        return np.mean([np.asarray(predict(_m, X, Y), dtype=np.float64) for _m in models], axis=0)

    return fit_windows, predict_windows


def cell_functions(weighting: dict, config: dict, data: DayData, seed: int
                   ) -> tuple[Callable, Callable, Optional[Callable]]:
    """fit, predict and weights of one weighting of the study config."""
    return weighted(weighting, *lightgbm(config.get("params", {}), seed), data)


def weighted(weighting: dict, fit: Callable, predict: Callable, data: DayData
             ) -> tuple[Callable, Callable, Optional[Callable]]:
    """fit, predict and weights(days, now) of a model with one weighting of the training days (kind "none",
    "recency", "similar" or "windows", the keys as in configs/retraining_v4.toml)."""
    kind = weighting["kind"]
    if kind == "none":
        return fit, predict, None
    if kind == "recency":
        memory = weighting["memory_years"]
        return fit, predict, lambda days, now: recency_weights(days, now, memory)
    if kind == "similar":
        return fit, predict, similarity_weights(data, weighting["inputs"], weighting["neighbours"])
    if kind == "windows":
        return (*window_average(fit, predict, weighting["windows"]), None)
    raise ValueError(f"Unknown weighting {kind}")


class Study:
    """The grid of B3, its finalists and the decision."""

    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.config = load_config(study["config"])
        preprocessing = load_data_config(self.config)["preprocessing"]
        self.start = preprocessing["valid_cutoff_datetime"][:10]
        self.end = preprocessing["test_cutoff_datetime"][:10]
        self.weightings = {_w["name"]: _w for _w in study["weightings"]}
        self.cells = [(_i, _w) for _i in study["intervals"] for _w in self.weightings]  # the cheaper first
        self.reference = self.cells[0]
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.rows, self.started, self.data = [], time.time(), None

    @staticmethod
    def label(cell: tuple[str, str]) -> str:
        return f"{cell[0]} {cell[1]}"

    def forecast(self, cell: tuple[str, str], seeds: list[int]) -> pd.DataFrame:
        """The forecast table of one cell, the mean over the seeds; one progress line per month of the year."""
        interval, weighting = cell
        began, tables = time.time(), []
        for seed in seeds:
            fit, predict, weights = cell_functions(self.weightings[weighting], self.config, self.data, seed)
            folder = OUTPUT_DIR / self.name / self.label(cell).replace(" ", "_") / f"seed{seed}"
            shown = set()

            def log(line, seed=seed, shown=shown):
                month = line.strip()[:7]
                if month not in shown:
                    shown.add(month)
                    print(f"    seed {seed} {line.strip()}", flush=True)

            tables.append(walk_forward(self.data, self.start, self.end, interval, fit, predict, weights,
                                       self.config.get("exclude_days", []), cache=folder, log=log))
        table = tables[0].copy()
        table["pred"] = np.mean([_t["pred"] for _t in tables], axis=0)
        table.to_csv(OUTPUT_DIR / self.name / f"{self.label(cell).replace(' ', '_')}_seeds{len(seeds)}.csv",
                     index=False)
        mae = (table["pred"] - table["actual"]).abs().mean()
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {self.label(cell)}, {len(seeds)} seed(s): "
              f"MAE {mae:.2f}; {time.time() - began:.0f} s", flush=True)
        return table

    def record(self, stage: str, cell: tuple[str, str], table: pd.DataFrame, reference: pd.DataFrame) -> dict:
        """The metrics of a cell and, against the reference of the same seeds, the rule and the spike criterion."""
        values = metrics(table)
        row = {"stage": stage, "interval": cell[0], "weighting": cell[1],
               **{_k: float(values[_k]) for _k in REPORTED},
               **{f"MAE {_q}": float(_v) for _q, _v in by_period(table)["MAE"].items()}}
        if cell != self.reference:
            ref = self.metrics_row(reference)
            mean_gain, better = gain(ref, row)
            both = reference.assign(candidate=table["pred"].to_numpy())
            row.update({"gain": mean_gain, "better quarters": better,
                        "DM p": compare(both, "candidate", "pred")["DM p"],
                        "passes": passes(ref, row, self.study["min_gain"], self.study["min_better_quarters"]),
                        "discuss": spike_flags(ref, row)})
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.results_path, index=False)
        return row

    @staticmethod
    def metrics_row(table: pd.DataFrame) -> dict:
        return {**{_k: float(_v) for _k, _v in metrics(table).items()},
                **{f"MAE {_q}": float(_v) for _q, _v in by_period(table)["MAE"].items()}}

    def run(self) -> tuple[str, str]:
        OUTPUT_DIR.joinpath(self.name).mkdir(parents=True, exist_ok=True)
        print(f"{self.name} ({self.study['config']}): loading the data...", flush=True)
        self.data = load_days(self.config, self.end)

        grid_seeds, final_seeds = self.study["grid_seeds"], self.study["final_seeds"]
        print(f"\nThe grid, seeds {grid_seeds}: {len(self.cells)} cells", flush=True)
        grid = {}
        for cell in self.cells:
            grid[cell] = self.forecast(cell, grid_seeds)
            self.record("grid", cell, grid[cell], grid[self.reference])

        ranked = sorted((_c for _c in self.cells if _c != self.reference),
                        key=lambda c: float((grid[c]["pred"] - grid[c]["actual"]).abs().mean()))
        finalists = ranked[:self.study["finalists"]]
        print(f"\nThe finalists, seeds {final_seeds}: {', '.join(map(self.label, finalists))}", flush=True)
        final = {self.reference: self.forecast(self.reference, final_seeds)}
        self.record("final", self.reference, final[self.reference], final[self.reference])
        for cell in finalists:
            final[cell] = self.forecast(cell, final_seeds)
            self.record("final", cell, final[cell], final[self.reference])

        chosen = self.reference
        print("\nThe decision, from the cheapest finalist on (a finalist replaces the choice only if it passes the "
              "rule against it):", flush=True)
        for cell in sorted(finalists, key=self.cells.index):
            current, candidate = self.metrics_row(final[chosen]), self.metrics_row(final[cell])
            mean_gain, better = gain(current, candidate)
            ok = passes(current, candidate, self.study["min_gain"], self.study["min_better_quarters"])
            flags = spike_flags(current, candidate)
            print(f"  {self.label(cell)} against {self.label(chosen)}: {mean_gain:+.2f} EUR/MWh, {better} quarters "
                  f"better -> {'replaces it' if ok else 'stays out'}" + (f"; discuss: {flags}" if flags else ""),
                  flush=True)
            if ok:
                chosen = cell
        return chosen

    def summary(self, chosen: tuple[str, str]):
        frame = pd.DataFrame(self.rows)
        columns = ["interval", "weighting", "MAE", "RMSE", "bias", "extreme MAE", "spikes hit", "spike false alarms",
                   "negative hit", "negative false alarms", *quarter_columns(self.rows[0]), "gain",
                   "better quarters", "DM p", "passes", "discuss"]
        for stage in ["grid", "final"]:
            print(f"\n{stage}, against {self.label(self.reference)} of the same seeds:")
            print(frame.loc[frame["stage"] == stage, columns].round(3).to_string(index=False))
        print(f"\nChoice: {self.label(chosen)}")
        print(f"Metrics in {self.results_path.relative_to(PROJECT_ROOT)}")
