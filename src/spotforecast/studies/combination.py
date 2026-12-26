"""Stage D1 of model v4 (ROADMAP.md, section "Model v4"): the combination of the members chosen in stage C, online over
the two years of C5. The weights start equal on the first day of the warm-up year (April 2023) and learn from then on;
only the validation year (April 2024 to March 2025) is scored, so the weights there have a year of history.

A study config (configs/combination_v4.toml) lists the point members and the quantile members, each either a saved
table (`file`, e.g. the QRA of a model) or a variant of a study of stage C (`study`, `variant`, optionally the
first day of its walk-forward `start`, e.g. a Monday for weekly retraining) whose forecasts are taken from its cache (logs/backtest/<study>/; a forecast that is not cached would be computed, for NBEATSx on the CPU:
copy its cache from Drive first). Every member must forecast the same hours.

The methods, each online (spotforecast.combination):
- point: every member alone, equal weights, and BOA on the absolute error (one weight per member, for the day or per
  hour, the settings chosen online on the grid `[grid.point]`);
- quantiles: every member alone, equal weights (the mean of the quantiles), BOA on the CRPS (one weight per member for
  the whole distribution, `[grid.boa]`) and CRPS learning (weights per level, smoothed over the levels,
  `[grid.crps_learning]`).

The probabilistic methods report their median with the metrics of a point forecast. Each method is compared with the
best member of its kind (Diebold-Mariano on the daily MAE or CRPS). The forecasts go to logs/backtest/<study>/<method>.csv,
the metrics to logs/<study>.csv; the decision is D4.
"""
import time

import numpy as np
import pandas as pd

from spotforecast.backtest import OUTPUT_DIR, QUANTILES, crps_hourly, diebold_mariano, diebold_mariano_losses, metrics
from spotforecast.combination import Combination, combine, equal, grid
from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.studies.selection import REPORTED
from spotforecast.studies.variants import PROBABILISTIC, Study, quarterly

LEVELS = list(QUANTILES)
HOURS = 24


def load_forecast(spec: dict, start: str, end: str, studies: dict[str, Study]) -> pd.DataFrame:
    """The forecast table of the days [start, end): a saved table (`file`) or a variant of a study of stage C
    (`study`, `variant`, optionally the first day of its walk-forward `start`) from its cache; the studies loaded so
    far are kept in `studies`."""
    if "file" in spec:
        table = pd.read_csv(PROJECT_ROOT / spec["file"], parse_dates=["day"])
    else:
        if spec["study"] not in studies:
            study = Study(spec["study"], load_config(spec["study"]))
            study.load()
            studies[spec["study"]] = study
        study = studies[spec["study"]]
        # a variant retrained weekly starts on a Monday ("start"), so that its weeks are those of its cache
        table, _ = study.forecast(study.variants[spec["variant"]], spec.get("start", start), end)
    day = pd.to_datetime(table["day"])
    return table[(day >= pd.Timestamp(start)) & (day < pd.Timestamp(end))].reset_index(drop=True)


class CombinationStudy:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.start, self.evaluate, self.end = study["start"], study["evaluate"], study["end"]
        self.folder = OUTPUT_DIR / name
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.studies: dict[str, Study] = {}
        self.days = pd.DatetimeIndex([])
        self.started = time.time()

    def member(self, name: str, spec: dict) -> pd.DataFrame:
        table = load_forecast(spec, self.start, self.end, self.studies)
        print(f"  member {name}: {table['day'].nunique()} days from {table['day'].min().date()}", flush=True)
        return table

    def members(self, kind: str) -> dict[str, pd.DataFrame]:
        tables = {_n: self.member(_n, _s) for _n, _s in self.study[kind].items()}
        first = next(iter(tables.values()))
        for name, table in tables.items():
            same = (len(table) == len(first) and (table["day"].to_numpy() == first["day"].to_numpy()).all()
                    and (table["hour"].to_numpy() == first["hour"].to_numpy()).all())
            if not same:
                raise ValueError(f"the member {name} does not forecast the same hours as {next(iter(tables))}")
        return tables

    def table(self, base: pd.DataFrame, point: np.ndarray=None, quantiles: np.ndarray=None) -> pd.DataFrame:
        """A forecast table like those of the backtest: the point forecast, or the quantiles and their median."""
        table = base[["day", "hour", "actual", "naive"]].copy()
        if quantiles is not None:
            for i, level in enumerate(LEVELS):
                table[f"q{level:g}"] = quantiles[..., i].reshape(-1)
        table["pred"] = (point if point is not None else quantiles[..., LEVELS.index(0.5)]).reshape(-1)
        return table

    def run(self) -> pd.DataFrame:
        shared = sorted(set(self.study["point"]) & set(self.study["quantiles"]))
        if shared:
            raise ValueError(f"a point and a quantile member share a name, which would mix up their rows: {shared}")
        print(f"{self.name}: loading the members...", flush=True)
        point = self.members("point")
        quantile = self.members("quantiles")
        base = next(iter(point.values()))
        n_days = base["day"].nunique()
        self.days = pd.DatetimeIndex(pd.unique(pd.to_datetime(base["day"])))
        y = base["actual"].to_numpy(np.float64).reshape(n_days, HOURS)
        stack = lambda tables, columns: np.stack(
            [_t[columns].to_numpy(np.float64).reshape(n_days, HOURS, len(columns)) for _t in tables.values()], axis=-1)
        columns = [f"q{_l:g}" for _l in LEVELS]
        X_point, X_quantile = stack(point, ["pred"]), stack(quantile, columns)
        if not np.allclose(next(iter(quantile.values()))["actual"].to_numpy(), base["actual"].to_numpy()):
            raise ValueError("the point and the quantile members have different prices")

        tables, notes = {}, {}
        for name, member in point.items():
            tables[name] = ("point member", member)
        tables["equal"] = ("point", self.table(base, equal(X_point)))
        result = self.timed("point BOA", lambda: combine(X_point, y, [0.5], grid(self.study["grid"]["point"])))
        tables["boa"] = ("point", self.table(base, result.forecast))
        notes["boa"] = self.describe(result, list(point), levels=[0.5])
        for name, member in quantile.items():
            tables[name] = ("quantile member", member)
        tables["equal_quantiles"] = ("quantiles", self.table(base, quantiles=equal(X_quantile)))
        for method, levels_mode in (("boa_crps", "shared"), ("crps_learning", "each")):
            spec = {**self.study["grid"][method], "levels_mode": [levels_mode]}
            result = self.timed(method, lambda: combine(X_quantile, y, LEVELS, grid(spec)))
            tables[method] = ("quantiles", self.table(base, quantiles=result.forecast))
            notes[method] = self.describe(result, list(quantile), levels=LEVELS)

        self.folder.mkdir(parents=True, exist_ok=True)
        for name, (kind, table) in tables.items():
            if "member" not in kind:
                table.to_csv(self.folder / f"{name}.csv", index=False)
        results = self.scores(tables)
        results.to_csv(self.results_path, index=False)
        self.summary(results, notes)
        return results

    def timed(self, label: str, compute) -> Combination:
        began = time.time()
        result = compute()
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {label}: {time.time() - began:.0f} s", flush=True)
        return result

    def describe(self, result: Combination, members: list[str], levels: list[float]) -> str:
        """The mean weights on the validation year (at the levels 0.05, 0.5 and 0.95) and the settings chosen."""
        scored = np.asarray(self.days >= pd.Timestamp(self.evaluate))
        mean = result.weights[scored].mean(axis=(0, 1))  # (levels, members)
        shown = [_l for _l in (0.05, 0.5, 0.95) if _l in levels]
        lines = [f"    mean weights {', '.join(members)}: " + "; ".join(
            f"q{_l:g} " + " ".join(f"{_w:.2f}" for _w in mean[levels.index(_l)]) for _l in shown)]
        chosen = pd.Series(result.choice[scored]).value_counts(normalize=True).head(3)
        lines.append("    settings chosen: " + "; ".join(
            f"{_share:.0%} {self.label(result.settings[_i], len(levels) > 1)}" for _i, _share in chosen.items()))
        return "\n".join(lines)

    @staticmethod
    def label(settings: dict, several_levels: bool) -> str:
        text = [f"hours {settings['hours']}", f"forget {settings['forget']:g}"]
        if settings["levels_mode"] == "each" and several_levels:
            text.append(f"smoothing {settings['smoothing']:g}")
        return ", ".join(text)

    def scores(self, tables: dict) -> pd.DataFrame:
        validation = lambda t: t[pd.to_datetime(t["day"]) >= pd.Timestamp(self.evaluate)].reset_index(drop=True)
        scored = {_n: (_k, validation(_t)) for _n, (_k, _t) in tables.items()}
        best_point = min((_n for _n, (_k, _) in scored.items() if _k == "point member"),
                         key=lambda _n: metrics(scored[_n][1])["MAE"])
        best_quantile = min((_n for _n, (_k, _) in scored.items() if _k == "quantile member"),
                            key=lambda _n: metrics(scored[_n][1])["CRPS"])
        rows = []
        for name, (kind, table) in scored.items():
            probabilistic = "quantile" in kind
            values = metrics(table)
            measure = "CRPS" if probabilistic else "MAE"
            # a point member taken from a quantile table (the median of NBEATSx) is scored as a point forecast only
            row = {"method": name, "kind": kind, **{_k: values.get(_k, np.nan) for _k in REPORTED},
                   **({_k: values.get(_k, np.nan) for _k in PROBABILISTIC} if probabilistic else {}),
                   **{f"{measure} {_q}": _v for _q, _v in quarterly(table, measure).items()}}
            best = best_quantile if probabilistic else best_point
            if name != best:
                reference = scored[best][1]
                row["against"] = best
                row["gain"] = metrics(reference)[measure] - values[measure]
                if probabilistic:
                    hourly = lambda t: crps_hourly(t).reshape(-1, HOURS)
                    row["DM p"] = diebold_mariano_losses(hourly(table), hourly(reference))[1]
                else:
                    shape = (-1, HOURS)
                    row["DM p"] = diebold_mariano(table["pred"].to_numpy().reshape(shape),
                                                  reference["pred"].to_numpy().reshape(shape),
                                                  table["actual"].to_numpy().reshape(shape))[1]
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self, results: pd.DataFrame, notes: dict):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        for kinds, title in ((("point member", "point"), "point forecasts"),
                             (("quantile member", "quantiles"), "quantile forecasts")):
            part = results[results["kind"].isin(kinds)].dropna(axis=1, how="all")
            print(f"\n{title}, validation year (the weights learn from {self.start} on):")
            print(part.drop(columns="kind").round(3).to_string(index=False))
            for method in part["method"]:
                if method in notes:
                    print(f"  {method}:\n{notes[method]}")
        print(f"\nMetrics in {self.results_path.relative_to(PROJECT_ROOT)}, forecasts in "
              f"{self.folder.relative_to(PROJECT_ROOT)}")
