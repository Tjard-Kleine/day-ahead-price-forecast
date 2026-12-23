"""Forward selection of feature groups in the walk-forward of phase 4 (ROADMAP.md, section "Model v4", step B1).

Every set of groups is evaluated like a model of v4: LightGBM retrained at the interval of the selection config over
the validation year, the mean forecast of several seeds (spotforecast.backtest). Starting from the base groups, the
group that lowers the MAE most is added, as long as it lowers it by at least min_gain and is better in at least
min_better_quarters of the four quarters. Then every group of the result has to pass the same rule against the result
without it; otherwise the group whose removal costs least is removed (the cheaper variant wins), until all pass. The
second criterion of the rules, the error in the hours above 250 and below 0 EUR/MWh with the false alarms, is reported
for every step and flagged where the rules ask for a discussion with the user.

    python scripts/select_features.py --selection feature_selection_v4     # about 1.5 hours on the laptop
    python scripts/select_features.py --selection feature_selection_v4 --summary

Every evaluated set is saved in logs/<selection>.csv and every walk-forward per period and seed in
logs/backtest/<selection>/, so an interrupted run continues where it stopped (delete both after changing the data or
the settings).
"""
import hashlib
import time
from typing import Callable

import numpy as np
import pandas as pd

from spotforecast.backtest import (OUTPUT_DIR, DayData, by_period, lightgbm, load_days, metrics, walk_forward)
from spotforecast.config import PROJECT_ROOT, load_config, load_data_config
from spotforecast.data.features import add_feature_groups, with_derived_features

# a step is discussed with the user if it raises the error in the extreme hours by more than this (EUR/MWh)
EXTREME_TOLERANCE = 1.0
REPORTED = ["MAE", "RMSE", "rMAE", "bias", "extreme MAE", "spikes hit", "spike false alarms", "negative hit",
            "negative false alarms"]


def quarter_columns(result: dict) -> list[str]:
    return sorted(_k for _k in result if _k.startswith("MAE 20"))


def gain(reference: dict, candidate: dict) -> tuple[float, int]:
    """How much lower the MAE of candidate is than that of reference, and in how many quarters it is lower."""
    quarters = quarter_columns(reference)
    return reference["MAE"] - candidate["MAE"], sum(reference[_q] - candidate[_q] > 0 for _q in quarters)


def passes(reference: dict, candidate: dict, min_gain: float, min_better: int) -> bool:
    """The rule of the plan: at least min_gain lower and lower in at least min_better quarters."""
    mean_gain, better = gain(reference, candidate)
    return mean_gain >= min_gain and better >= min_better


def spike_flags(before: dict, after: dict) -> str:
    """What the second criterion asks to discuss when the result goes from before to after."""
    flags = []
    extreme = after["extreme MAE"] - before["extreme MAE"]
    if extreme > EXTREME_TOLERANCE:
        flags.append(f"extreme MAE {extreme:+.1f}")
    alarms = lambda r: r["spike false alarms"] + r["negative false alarms"]
    if alarms(after) > alarms(before):
        flags.append(f"false alarms {alarms(after) - alarms(before):+.0f}")
    return ", ".join(flags)


def select(evaluate: Callable[[tuple], dict], base: list[str], candidates: list[str], min_gain: float,
           min_better: int) -> tuple[tuple, list[dict]]:
    """The selected groups and the steps that led there. evaluate gets a tuple of groups (always in the order base,
    candidates) and returns the metrics of that set with the MAE per quarter ("MAE 2024Q2", ...)."""
    order = list(base) + [_g for _g in candidates if _g not in base]
    key = lambda groups: tuple(_g for _g in order if _g in groups)
    chosen, steps = key(base), []
    current = evaluate(chosen)
    while True:  # forward: the best group that passes the rule
        tried = {_g: evaluate(key(chosen + (_g,))) for _g in order if _g not in chosen}
        good = {_g: _r for _g, _r in tried.items() if passes(current, _r, min_gain, min_better)}
        if not good:
            break
        best = min(good, key=lambda _g: good[_g]["MAE"])
        steps.append(step("add", best, current, good[best]))
        chosen, current = key(chosen + (best,)), good[best]
    while True:  # backward: every group has to be worth keeping next to the others
        without = {_g: evaluate(key([_c for _c in chosen if _c != _g])) for _g in chosen}
        weak = {_g: _r for _g, _r in without.items() if not passes(_r, current, min_gain, min_better)}
        if not weak:
            break
        cheapest = min(weak, key=lambda _g: weak[_g]["MAE"])
        steps.append(step("remove", cheapest, current, weak[cheapest]))
        chosen, current = key([_c for _c in chosen if _c != cheapest]), weak[cheapest]
    return chosen, steps


def step(action: str, group: str, before: dict, after: dict) -> dict:
    mean_gain, better = gain(before, after)
    return {"step": action, "group": group, "MAE before": before["MAE"], "MAE after": after["MAE"],
            "better quarters": better, "extreme MAE after": after["extreme MAE"],
            "false alarms after": after["spike false alarms"] + after["negative false alarms"],
            "discuss": spike_flags(before, after)}


class Evaluator:
    """Evaluates sets of groups once and remembers them in the results file."""

    def __init__(self, name: str, selection: dict, results_path, evaluate_new: bool=True):
        self.name, self.selection, self.results_path = name, selection, results_path
        self.results = pd.read_csv(results_path).set_index("groups").to_dict("index") if results_path.exists() else {}
        self.data, self.started, self.count = None, time.time(), 0
        if evaluate_new:
            self._load()

    def _load(self):
        selection = self.selection
        features, targets = add_feature_groups(selection["base_features"], selection["base_targets"],
                                               selection["groups"], list(selection["groups"]))
        self.model = load_config(selection["model"])
        config = {**self.model, "data": selection["data"], "features": features, "targets": targets}
        preprocessing = load_data_config(config)["preprocessing"]
        self.start, self.end = preprocessing["valid_cutoff_datetime"][:10], preprocessing["test_cutoff_datetime"][:10]
        print(f"Loading the data of {selection['data']} with all {len(selection['groups'])} groups...", flush=True)
        self.data = load_days(config, self.end)

    def subset(self, groups: tuple) -> DayData:
        features, targets = add_feature_groups(self.selection["base_features"], self.selection["base_targets"],
                                               self.selection["groups"], groups)
        features = with_derived_features(features)
        f = [self.data.features.index(_c) for _c in features]
        t = [self.data.targets.index(_c) for _c in targets]
        return DayData(self.data.X[:, :, f], self.data.Y[:, :, t], self.data.days, features, targets, self.data.price,
                       self.data.starts)

    def __call__(self, groups: tuple) -> dict:
        name = "+".join(groups) or "-"
        if name in self.results:
            return self.results[name]
        if self.data is None:
            raise KeyError(f"{name} is not in {self.results_path.name} yet; run without --summary")
        began, data, tables = time.time(), self.subset(groups), []
        folder = OUTPUT_DIR / self.name / hashlib.md5(name.encode()).hexdigest()[:10]
        for seed in self.selection["seeds"]:
            fit, predict = lightgbm(self.model.get("params", {}), seed)
            tables.append(walk_forward(data, self.start, self.end, self.selection["interval"], fit, predict,
                                       exclude_days=self.model.get("exclude_days", []), cache=folder / f"seed{seed}",
                                       log=lambda line: None))
        table = tables[0].copy()
        table["pred"] = np.mean([_t["pred"] for _t in tables], axis=0)
        values = metrics(table)
        result = {_k: float(values[_k]) for _k in REPORTED}
        result.update({f"MAE {_q}": float(_v) for _q, _v in by_period(table)["MAE"].items()})
        self.results[name] = result
        frame = pd.DataFrame.from_dict(self.results, orient="index")
        frame.index.name = "groups"
        frame.to_csv(self.results_path)
        self.count += 1
        print(f"[{self.count}, {(time.time() - self.started) / 60:.0f} min] {name}: MAE {result['MAE']:.2f} "
              f"(quarters {', '.join(f'{result[_q]:.2f}' for _q in quarter_columns(result))}), extreme MAE "
              f"{result['extreme MAE']:.1f}, false alarms {result['spike false alarms']:.0f} + "
              f"{result['negative false alarms']:.0f}; {time.time() - began:.0f} s", flush=True)
        return result
