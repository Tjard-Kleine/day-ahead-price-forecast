"""Stage D2 of model v4 (ROADMAP.md, section "Model v4"): the hourly forecasts of LightGBM reconciled with forecasts
of the means of blocks of 2 to 24 hours (THieF, spotforecast.reconciliation), online over the two years of C5.

The base forecasts:
- the hours: the daily LightGBM of C1 and C5 (`hourly`, a variant of a study of stage C, from its cache);
- the blocks: one LightGBM per block length (spotforecast.models.blocks) with the inputs of B1, the window average of
  B3, retrained every `interval` (weekly: B3 found weekly only 0.1 worse than daily for the hours, at a seventh of
  the refits; the blocks cost about three times as much per refit as the hours), the mean of the seeds. Their
  forecasts are saved per period in logs/backtest/<study>/blocks/seed<k>/, so a run continues after an interruption
  and can be split over processes (`--blocks`).

From `source_start` on all base forecasts are computed; from `start` on every day is reconciled with W estimated
from the errors of the `window` days before it, so the days from `start` to `evaluate` warm up nothing but give
the member of the combination its first year, and only the validation year from `evaluate` on is scored. Each
hierarchy (`[[variants]]`: its levels and its covariance) is judged against the choice before it, at first the
hourly LightGBM, by the rule of the study (the cheaper first, so it wins a tie); for the full hierarchy the MAE of
every level before and after the reconciliation is reported as well. The reconciled hourly forecasts go to
logs/backtest/<study>/<variant>.csv, the metrics to logs/<study>.csv and logs/<study>_levels.csv.

For the combination (D4) the QRA on the hourly LightGBM (`quantiles`) is moved by the change the reconciliation made
to its forecast, q' = q + (reconciled - hourly), into logs/backtest/<study>/<variant>_<name>.csv: a QRA fitted on
the reconciled forecasts would need `window` days of them and would start only with the validation year, so the
combination would have no year to warm up on. The spread stays that of the QRA, the centre follows the reconciliation.
"""
import time
from typing import Optional

import numpy as np
import pandas as pd

from spotforecast.backtest import OUTPUT_DIR, diebold_mariano, load_days, metrics, periods
from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.models.blocks import lightgbm_blocks
from spotforecast.reconciliation import ALL_LEVELS, HOURS, reconcile_online, summing_matrix
from spotforecast.studies.combination import load_forecast
from spotforecast.studies.retraining import weighted
from spotforecast.studies.selection import REPORTED, spike_flags
from spotforecast.studies.variants import quarterly

LENGTHS = [_k for _k in ALL_LEVELS if _k > 1]  # the block lengths of the base models, 36 blocks a day


def block_columns(levels: tuple[int, ...]) -> list[int]:
    """The columns of the block forecasts (ordered by LENGTHS) that belong to the block lengths in levels."""
    offsets = np.cumsum([0] + [HOURS // _k for _k in LENGTHS])
    return [_c for _i, _k in enumerate(LENGTHS) if _k in levels for _c in range(offsets[_i], offsets[_i + 1])]


def shifted(quantiles: pd.DataFrame, hourly: pd.DataFrame, reconciled: pd.DataFrame) -> pd.DataFrame:
    """The quantile forecasts of a QRA on the hourly forecast moved by the change the reconciliation made to it,
    q' = q + (reconciled - hourly), the point column `pred` too; all three tables cover the same hours."""
    for table in (hourly, reconciled):
        same = (len(table) == len(quantiles)
                and (pd.to_datetime(table["day"]).to_numpy() == pd.to_datetime(quantiles["day"]).to_numpy()).all()
                and (table["hour"].to_numpy() == quantiles["hour"].to_numpy()).all())
        if not same:
            raise ValueError("the quantiles, the hourly and the reconciled forecasts must cover the same hours")
    change = reconciled["pred"].to_numpy(np.float64) - hourly["pred"].to_numpy(np.float64)
    columns = [_c for _c in quantiles.columns if _c.startswith("q")] + ["pred"]
    moved = quantiles.copy()
    moved[columns] = quantiles[columns].to_numpy(np.float64) + change[:, None]
    return moved


class ReconciliationStudy:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.config = load_config(study["config"])
        self.folder = OUTPUT_DIR / name
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.data = None
        self.started = time.time()

    def load(self):
        if self.data is None:
            end = load_data_config(self.config)["preprocessing"]["test_cutoff_datetime"][:10]
            print(f"{self.name} ({self.study['config']}): loading the data...", flush=True)
            self.data = load_days(self.config, end)

    def blocks(self, seed: int, start: str, end: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
        """The days from start to end and the forecasts of their 36 blocks (days, 36) of one seed, from the cache or
        computed period by period."""
        self.load()
        data = self.data
        fit, predict, weights = weighted(self.study["weighting"],
                                         *lightgbm_blocks(self.config.get("params", {}), seed, LENGTHS), data)
        folder = self.folder / "blocks" / f"seed{seed}"
        excluded = data.days.isin(pd.to_datetime(self.config.get("exclude_days", [])))
        days, preds = [], []
        for period_start, period_end in periods(pd.Timestamp(start), pd.Timestamp(end), self.study["interval"]):
            test = (data.days >= period_start) & (data.days < period_end)
            if not test.any():
                continue
            path = folder / f"{period_start:%Y-%m-%d}.npz"
            if path.exists():
                pred = np.load(path)["pred"]
            else:
                began = time.time()
                train = (data.days < period_start) & ~excluded
                w = None if weights is None else weights(data.days[train], period_start)
                model = fit(data.X[train], data.Y[train], w)
                pred = np.asarray(predict(model, data.X[test], data.Y[test]), dtype=np.float32)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, pred=pred)
                daily = np.abs(pred[:, -1] - data.Y[test, :, 0].mean(axis=1)).mean()
                print(f"    seed {seed} {period_start:%Y-%m-%d}: trained on {int(train.sum())} days, daily mean "
                      f"MAE {daily:.2f} on {int(test.sum())} days; {time.time() - began:.0f} s", flush=True)
            days.append(data.days[test])
            preds.append(pred)
        return pd.DatetimeIndex(np.concatenate(days)), np.concatenate(preds)

    def base(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """The hourly LightGBM from source_start (table), the mean of the block forecasts of the seeds on its days
        (days, 36) and the prices (days, 24)."""
        start, end = self.study["source_start"], self.study["end"]
        hourly = load_forecast(self.study["hourly"], start, end, {})
        days = pd.DatetimeIndex(pd.unique(pd.to_datetime(hourly["day"])))
        blocks = []
        for seed in self.study["seeds"]:
            block_days, pred = self.blocks(seed, start, end)
            if not block_days.equals(days):
                raise ValueError(f"the blocks of seed {seed} are not forecast for the days of the hours")
            blocks.append(pred)
        print(f"  [{(time.time() - self.started) / 60:.0f} min] base forecasts: {len(days)} days from "
              f"{days[0].date()}, the hours and {np.shape(blocks[0])[1]} blocks", flush=True)
        actual = hourly["actual"].to_numpy(np.float64).reshape(len(days), HOURS)
        return hourly, np.mean(blocks, axis=0, dtype=np.float64), actual

    def run(self) -> pd.DataFrame:
        hourly, blocks, actual = self.base()
        days = pd.DatetimeIndex(pd.unique(pd.to_datetime(hourly["day"])))
        first = int(np.searchsorted(days, pd.Timestamp(self.study["start"])))
        hours = hourly["pred"].to_numpy(np.float64).reshape(len(days), HOURS)
        member = hourly[pd.to_datetime(hourly["day"]) >= pd.Timestamp(self.study["start"])].reset_index(drop=True)
        tables, shrinkage = {"hourly": member}, {}
        self.folder.mkdir(parents=True, exist_ok=True)
        for variant in self.study["variants"]:
            levels = tuple(sorted(variant["levels"]))
            if levels[0] != 1:
                raise ValueError("a hierarchy holds the hours (level 1)")
            base = np.c_[hours, blocks[:, block_columns(levels)]]
            began = time.time()
            reconciled, lam = reconcile_online(base, actual, levels, self.study["window"], first,
                                               variant.get("covariance", "shrunk"))
            table = member.copy()
            table["pred"] = reconciled.reshape(-1)
            table.to_csv(self.folder / f"{variant['name']}.csv", index=False)
            for name, path in self.study.get("quantiles", {}).items():
                quantiles = load_forecast({"file": path}, self.study["start"], self.study["end"], {})
                shifted(quantiles, member, table).to_csv(self.folder / f"{variant['name']}_{name}.csv", index=False)
            tables[variant["name"]], shrinkage[variant["name"]] = table, lam
            print(f"  [{(time.time() - self.started) / 60:.0f} min] {variant['name']} (levels {levels}): "
                  f"{time.time() - began:.0f} s", flush=True)
        results = self.scores(tables, shrinkage)
        results.to_csv(self.results_path, index=False)
        levels = self.levels(hours, blocks, actual, tables, first)
        levels.to_csv(self.results_path.with_name(f"{self.name}_levels.csv"))
        self.summary(results, levels)
        return results

    def validation(self, table: pd.DataFrame) -> pd.DataFrame:
        return table[pd.to_datetime(table["day"]) >= pd.Timestamp(self.study["evaluate"])].reset_index(drop=True)

    def scores(self, tables: dict[str, pd.DataFrame], shrinkage: dict[str, np.ndarray]) -> pd.DataFrame:
        """Every hierarchy against the choice before it (at first the hourly LightGBM) by the rule of the study."""
        rows, chosen = [], "hourly"
        n_evaluated = len(self.validation(tables["hourly"])) // HOURS
        for name, table in tables.items():
            scored = self.validation(table)
            values = metrics(scored)
            quarters = quarterly(scored, "MAE")
            row = {"variant": name, **{_k: values[_k] for _k in REPORTED},
                   **{f"MAE {_q}": _v for _q, _v in quarters.items()}}
            if name in shrinkage:
                row["mean lambda"] = float(np.nanmean(shrinkage[name][-n_evaluated:]))
            daily = scored.groupby("day")[["pred", "actual"]].mean()
            row["daily mean MAE"] = float((daily["pred"] - daily["actual"]).abs().mean())
            if name != "hourly":
                reference = self.validation(tables[chosen])
                ref_values, ref_quarters = metrics(reference), quarterly(reference, "MAE")
                gain = ref_values["MAE"] - values["MAE"]
                better = int((quarters < ref_quarters).sum())
                shape = (-1, HOURS)
                dm_p = diebold_mariano(scored["pred"].to_numpy().reshape(shape),
                                       reference["pred"].to_numpy().reshape(shape),
                                       scored["actual"].to_numpy().reshape(shape))[1]
                passes = bool(gain >= self.study["min_gain"] and better >= self.study["min_better_quarters"])
                row.update({"against": chosen, "gain": gain, "better quarters": better, "DM p": dm_p,
                            "passes": passes, "discuss": spike_flags(ref_values, values)})
                print(f"  {name}: MAE {values['MAE']:.3f}; {gain:+.3f} against {chosen}, {better} quarters better, "
                      f"DM p {dm_p:.3f} -> {'replaces it' if passes else 'stays out'}", flush=True)
                if passes:
                    chosen = name
            rows.append(row)
        print(f"\nChoice: {chosen}")
        return pd.DataFrame(rows)

    def levels(self, hours: np.ndarray, blocks: np.ndarray, actual: np.ndarray, tables: dict[str, pd.DataFrame],
               first: int) -> pd.DataFrame:
        """The MAE of every level on the validation year: the base forecasts and every reconciled hierarchy (whose
        blocks are the means of its reconciled hours)."""
        days = pd.DatetimeIndex(pd.unique(pd.to_datetime(tables["hourly"]["day"])))
        scored = np.asarray(days >= pd.Timestamp(self.study["evaluate"]))
        S = summing_matrix(ALL_LEVELS)
        truth = (actual[first:] @ S.T)[scored]
        offsets = np.cumsum([0] + [HOURS // _k for _k in ALL_LEVELS])
        per_level = lambda nodes: [float(np.abs(nodes[:, offsets[_i]:offsets[_i + 1]] - truth[:, offsets[_i]:offsets[_i + 1]]).mean())
                                   for _i in range(len(ALL_LEVELS))]
        rows = {"base": per_level(np.c_[hours, blocks][first:][scored])}
        for name, table in tables.items():
            if name != "hourly":
                reconciled = table["pred"].to_numpy(np.float64).reshape(-1, HOURS)
                rows[name] = per_level((reconciled @ S.T)[scored])
        return pd.DataFrame(rows, index=[f"{_k}H" for _k in ALL_LEVELS]).T

    def summary(self, results: pd.DataFrame, levels: pd.DataFrame):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        print(f"\nhierarchies, validation year, each against the choice before it:")
        print(results.round(3).to_string(index=False))
        print(f"\nMAE per level, validation year (base: the forecasts before the reconciliation):")
        print(levels.round(3).to_string())
        print(f"\nMetrics in {self.results_path.relative_to(PROJECT_ROOT)} and "
              f"{self.results_path.with_name(f'{self.name}_levels.csv').relative_to(PROJECT_ROOT)}")


def precompute(name: str, seed: int, start: str, end: str, study: Optional[dict]=None):
    """The block forecasts of one seed from start to end into the cache (one process of a split run)."""
    runner = ReconciliationStudy(name, study or load_config(name))
    days, _ = runner.blocks(seed, start, end)
    print(f"  [{(time.time() - runner.started) / 60:.0f} min] blocks, seed {seed}: {len(days)} days from "
          f"{days[0].date()} to {days[-1].date()}", flush=True)
