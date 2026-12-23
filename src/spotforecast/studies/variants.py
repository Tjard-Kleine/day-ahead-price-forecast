"""Stage C of model v4 (ROADMAP.md, section "Model v4"): variants of the training of one model, each in the
walk-forward over the validation year, decided against the current choice by the rules of phase 4.

A study config (configs/lear_variants_v4.toml, configs/lgbm_variants_v4.toml) names the model config of the inputs and lists the
variants in the order of the decision, the reference first:

- **point variants**: the model ("lgbm" or "lear"), its retraining interval, for LightGBM the weighting of the training
  days (the kinds of B3), its settings (`params`) and the price scale (`transform`: "level" or "asinh"; for LEAR
  "median" or "asinh"), for LEAR the history inputs taken with their last value (`last_values`); the forecast is the
  mean over the seeds;
- **quantile variants** (`quantiles = true`): one LightGBM per level of QUANTILES, each trained on the pinball loss of
  its level; the quantiles are averaged over the seeds and the windows (the mean of quantiles keeps their order);
- **QRA variants** (`model = "qra"`): quantile regression on the point forecasts of a point variant (`of`, "chosen"
  for the point variant chosen so far), spotforecast.models.qra; the point variant is run from `source_start` on, so
  that `window` days of its forecasts lie before the validation year;
- **NBEATSx variants** (`model = "nbeatsx"`): spotforecast.models.nbeatsx with the settings of `[nbeatsx]` in the model
  config and in the variant (output, loss, architecture, anchor, early-stopping days), optionally the weighting of B3
  and a warm start; a point or a probabilistic variant by its output; on the GPU if there is one.

The retraining interval is that of the variant, else that of the study (`interval`), else monthly; "none" is the fixed
split, one fit on the days before the validation year (C3).

The decision. A point variant replaces the current choice (at first the reference) only if it passes the rule of the
study against it: at least `min_gain` lower MAE, lower in at least `min_better_quarters` quarters and, with
`every_seed`, with every one of its seeds below the average single seed of the choice, like with like (the rule of a
model change: 0.5 EUR/MWh with every seed; of an input group: 0.1 EUR/MWh in 3 of 4 quarters; a variant can carry its
own rule, e.g. a transformation of the price the rule of B). The variants come in the order of the config, the cheaper
first, so the cheaper one wins a tie. Probabilistic variants are decided the same way by the CRPS, with Diebold-Mariano
on the daily CRPS (the first one is the first choice); their median is reported with the metrics of a point forecast.
The spike criterion is flagged for every variant: more false alarms, or an extreme MAE more than 1 EUR/MWh higher.
With `screen = true` every variant is judged against the first of its kind instead (one change each against the
reference); the variants that pass are combined in a second round.

    python scripts/model_variants.py --study lear_variants_v4      # C2
    python scripts/model_variants.py --study lgbm_variants_v4      # C1
    python scripts/model_variants.py --study nbeatsx_variants_v4   # C3, on a GPU

Every forecast is saved per period in logs/backtest/<study>/, the metrics in logs/<study>.csv, so an interrupted run
continues where it stopped.
"""
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

from spotforecast.backtest import (OUTPUT_DIR, QUANTILES, DayData, compare, crps, crps_hourly,
                                   diebold_mariano_losses, lightgbm, lightgbm_quantiles, load_days, metrics,
                                   quantile_columns, walk_forward)
from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.models.lear import lear
from spotforecast.models.qra import qra
from spotforecast.studies.retraining import weighted
from spotforecast.studies.selection import REPORTED, spike_flags
from spotforecast.studies.transforms import with_asinh

PROBABILISTIC = ["CRPS", "pinball 0.01", "pinball 0.99", "below q0.05", "below q0.95"]


def variant_functions(variant: dict, config: dict, data: DayData, seed: int
                      ) -> tuple[Callable, Callable, Optional[Callable], Optional[list[float]]]:
    """fit, predict, weights and the quantile levels (None for a point forecast) of a point or quantile variant."""
    model = variant.get("model", "lgbm")
    if model == "lgbm":
        params = {**config.get("params", {}), **variant.get("params", {})}
        levels = list(QUANTILES) if variant.get("quantiles") else None
        fit, predict = lightgbm(params, seed) if levels is None else lightgbm_quantiles(params, seed, levels)
        if variant.get("transform", "level") == "asinh":
            fit, predict = with_asinh(fit, predict, data.features)
        return (*weighted(variant.get("weighting", {"kind": "none"}), fit, predict, data), levels)
    if model == "lear":
        fit, predict = lear(data.features, data.targets, variant.get("windows"), variant.get("transform", "median"),
                            variant.get("last_values"))
        return fit, predict, None, None
    if model == "nbeatsx":
        network = nbeatsx_model(variant, config, data, seed)
        weighting = variant.get("weighting", {"kind": "none"})
        if network.warm_start and weighting["kind"] == "windows":
            raise ValueError("a warm start continues one model, the window average fits several")
        return (*weighted(weighting, network.fit, network.predict, data), network.quantiles)
    raise ValueError(f"Unknown model {model}")


def nbeatsx_model(variant: dict, config: dict, data: DayData, seed: int):
    """The NBEATSx of a variant: the defaults of NBeatsXConfig with a backcast of at most 168 hours, overridden by the
    [nbeatsx] of the model config and of the variant; on the GPU if there is one (torch is only imported here)."""
    import torch

    from spotforecast.models.nbeatsx import NBeatsXConfig, NBeatsXModel
    settings = {"backcast": min(168, config["forecast_history"]),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                **config.get("nbeatsx", {}), **variant.get("nbeatsx", {}), "seed": seed}
    return NBeatsXModel(data.features, data.targets, NBeatsXConfig(**settings), variant.get("warm_start", False))


def quarterly(table: pd.DataFrame, measure: str) -> pd.Series:
    """The MAE or the CRPS per quarter."""
    quarter = pd.to_datetime(table["day"]).dt.to_period("Q").astype(str)
    if measure == "MAE":
        return (table["pred"] - table["actual"]).abs().groupby(quarter).mean()
    return pd.Series({_q: crps(_t) for _q, _t in table.groupby(quarter)})


class Study:
    """The variants of one study config, their metrics and the decision."""

    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.config = load_config(study["config"])
        preprocessing = load_data_config(self.config)["preprocessing"]
        self.start = preprocessing["valid_cutoff_datetime"][:10]
        self.end = preprocessing["test_cutoff_datetime"][:10]
        self.variants = {_v["name"]: _v for _v in study["variants"]}
        self.folder = OUTPUT_DIR / name
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.rows, self.started, self.data = [], time.time(), None
        self.passed: list[str] = []  # with screen = true: the variants that pass against the first of their kind

    def seeds(self, variant: dict) -> list[int]:
        return [0] if variant.get("model", "lgbm") == "lear" else variant.get("seeds", self.study.get("seeds", [1]))

    def interval(self, variant: dict) -> str:
        """The retraining interval of a variant, default that of the study, else monthly ("none": the fixed split)."""
        return variant.get("interval", self.study.get("interval", "month"))

    def load(self):
        if self.data is None:
            print(f"{self.name} ({self.study['config']}): loading the data...", flush=True)
            self.data = load_days(self.config, self.end)
            if any(_v.get("model") == "nbeatsx" for _v in self.study["variants"]):
                import torch
                print("NBEATSx on " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else
                                       f"the CPU, {torch.get_num_threads()} threads"), flush=True)

    def forecast(self, variant: dict, start: Optional[str]=None, end: Optional[str]=None
                 ) -> tuple[pd.DataFrame, list[float]]:
        """The forecast table of a point or quantile variant from start (default: the validation year) to end
        (default: its end), the mean over the seeds, and the MAE of every seed on the validation year; one progress
        line per month and seed."""
        start, end = start or self.start, end or self.end
        began, tables = time.time(), []
        for seed in self.seeds(variant):
            fit, predict, weights, levels = variant_functions(variant, self.config, self.data, seed)
            shown = set()

            def log(line, seed=seed, shown=shown):
                month = line.strip()[:7]
                if month not in shown:
                    shown.add(month)
                    print(f"    {variant['name']}, seed {seed} {line.strip()}", flush=True)

            tables.append(walk_forward(self.data, start, end, self.interval(variant), fit, predict,
                                       weights, self.config.get("exclude_days", []), quantiles=levels,
                                       cache=self.folder / variant["name"] / f"seed{seed}", log=log))
        table = tables[0].copy()
        for column in ["pred", *quantile_columns(table).values()]:
            table[column] = np.mean([_t[column] for _t in tables], axis=0)
        validation = lambda t: t[t["day"] >= pd.Timestamp(self.start)]
        seed_mae = [float((validation(_t)["pred"] - validation(_t)["actual"]).abs().mean()) for _t in tables]
        seed_mae = [_m for _m in seed_mae if np.isfinite(_m)]
        score = f"MAE {np.mean(seed_mae):.2f} (validation year)" if seed_mae else f"{start} to {end}"
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {variant['name']}, {len(tables)} seed(s): "
              f"{score}; {time.time() - began:.0f} s", flush=True)
        return table, seed_mae

    def qra_forecast(self, variant: dict, source: str) -> pd.DataFrame:
        """The quantiles of a QRA variant on the point forecasts of the variant source (saved, as they take minutes)."""
        path = self.folder / f"{variant['name']}_of_{source}.csv"
        if path.exists():
            return pd.read_csv(path, parse_dates=["day"])
        table, _ = self.forecast(self.variants[source], variant["source_start"])
        began = time.time()
        result = qra(table, list(QUANTILES), variant["window"], variant.get("transform", "level"), self.start)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False)
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {variant['name']} on {source}: "
              f"{time.time() - began:.0f} s", flush=True)
        return result

    def record(self, variant: dict, kind: str, table: pd.DataFrame, seed_mae: Optional[list[float]],
               against: Optional[str], reference: Optional[tuple[pd.DataFrame, Optional[list[float]]]]) -> dict:
        """The metrics of a variant and, against the current choice, the rule and the spike criterion."""
        values = metrics(table)
        measure = "MAE" if kind == "point" else "CRPS"
        quarters = quarterly(table, measure)
        row = {"variant": variant["name"], "kind": kind, **{_k: values.get(_k, np.nan) for _k in REPORTED},
               **{_k: values.get(_k, np.nan) for _k in PROBABILISTIC},
               **{f"{measure} {_q}": _v for _q, _v in quarters.items()},
               "seed MAE": "" if seed_mae is None else " ".join(f"{_m:.2f}" for _m in seed_mae), "against": against}
        if reference is not None:
            ref_table, ref_seed_mae = reference
            if not (ref_table[["day", "hour"]].to_numpy() == table[["day", "hour"]].to_numpy()).all():
                raise ValueError(f"{variant['name']} and {against} do not forecast the same hours")
            ref_values, ref_quarters = metrics(ref_table), quarterly(ref_table, measure)
            gain = ref_values[measure] - values[measure]
            better = int(sum(ref_quarters[_q] - quarters[_q] > 0 for _q in quarters.index))
            rule = {_k: variant.get(_k, self.study.get(_k)) for _k in ("min_gain", "min_better_quarters", "every_seed")}
            # like with like: every seed of the variant against the average single seed of the choice (the mean
            # forecast of several seeds of a network is much better than one of them; decided 2026-12-23)
            single = float(np.mean(ref_seed_mae)) if ref_seed_mae else ref_values["MAE"]
            seeds_ok = (kind != "point" or not rule["every_seed"] or seed_mae is None
                        or all(_m < single for _m in seed_mae))
            if kind == "point":
                dm_p = compare(ref_table.assign(candidate=table["pred"].to_numpy()), "candidate", "pred")["DM p"]
            else:  # on the daily mean CRPS
                hourly = lambda t: crps_hourly(t).reshape(-1, 24)
                dm_p = diebold_mariano_losses(hourly(table), hourly(ref_table))[1]
            row.update({"gain": gain, "better quarters": better, "DM p": dm_p,
                        "passes": bool(gain >= rule["min_gain"] and better >= rule["min_better_quarters"]
                                       and seeds_ok),
                        "discuss": spike_flags(ref_values, values)})
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.results_path, index=False)
        return row

    def run(self) -> dict[str, Optional[str]]:
        """Every variant in the order of the config; returns the chosen point and probabilistic variant. With
        `screen = true` in the study config every variant is judged against the first variant of its kind (the
        reference), which stays the choice; the variants that pass are collected in self.passed, for a second round
        that combines them."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.load()
        screen = self.study.get("screen", False)
        chosen: dict[str, Optional[str]] = {"point": None, "probabilistic": None}
        results = {}
        for variant in self.study["variants"]:
            name = variant["name"]
            if variant.get("model") == "qra":
                source = chosen["point"] if variant["of"] == "chosen" else variant["of"]
                table, seed_mae = self.qra_forecast(variant, source), None
            else:
                table, seed_mae = self.forecast(variant)
            table = table[table["day"] >= pd.Timestamp(self.start)].reset_index(drop=True)
            kind = "probabilistic" if quantile_columns(table) else "point"
            against = chosen[kind]
            row = self.record(variant, kind, table, seed_mae, against, results.get(against))
            results[name] = (table, seed_mae)
            if against is None or (row["passes"] and not screen):
                chosen[kind] = name
            if screen and against is not None and row["passes"]:
                self.passed.append(name)
            outcome = ("passes" if row.get("passes") else "fails") if screen else \
                ("replaces it" if row.get("passes") else "stays out")
            measure = "MAE" if kind == "point" else "CRPS"
            verdict = ("the first choice" if against is None else
                       f"{row['gain']:+.2f} {measure} against {against}, {row['better quarters']} quarters better, "
                       f"DM p {row['DM p']:.3f} -> {outcome}"
                       + (f"; discuss: {row['discuss']}" if row["discuss"] else ""))
            print(f"  {name} ({kind}): {measure} {row[measure]:.3f}; {verdict}", flush=True)
        return chosen

    def summary(self, chosen: dict[str, Optional[str]]):
        frame = pd.DataFrame(self.rows)
        screen = self.study.get("screen", False)
        for kind in ["point", "probabilistic"]:
            part = frame[frame["kind"] == kind].dropna(axis=1, how="all")
            if len(part):
                print(f"\n{kind} variants, each against {'the reference' if screen else 'the choice before it'}:")
                print(part.drop(columns=["kind"]).round(3).to_string(index=False))
        if screen:
            print(f"\nReference: point {chosen['point']}, probabilistic {chosen['probabilistic']}; "
                  f"passed: {', '.join(self.passed) or 'none'}")
        else:
            print(f"\nChoice: point {chosen['point']}, probabilistic {chosen['probabilistic']}")
        print(f"Metrics in {self.results_path.relative_to(PROJECT_ROOT)}")
