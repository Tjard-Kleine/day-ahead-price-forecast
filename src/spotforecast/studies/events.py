"""Stage D3 of model v4 (ROADMAP.md, section "Model v4"): the probabilities of a price above 250 and below 0 EUR/MWh
from the quantile forecasts of the members and of the combinations of D1 (spotforecast.events), raw and recalibrated
online, over the two years of C5: the recalibration learns from the first day on, only the validation year is scored.

A study config (configs/events_v4.toml) lists the quantile forecasts (`[sources]`, saved tables with the columns
q<level>, from the combination or a member) and the events (`[events]`, `above` or `below` a price). The scores per
source and event:
- the Brier score, mean (p - 1{event})^2, and its skill against the climatology (the frequency of the event in the
  same hour over the last 365 days), 1 - Brier / Brier of the climatology: above 0 the forecast knows more than the
  season;
- the Brier score of the point forecast taken as a probability of 0 or 1 (the median of the source above 250 counts
  as 1), the yes-or-no answer of the point forecast;
- the calibration: the mean probability against the frequency, and the reliability per bin of the probability.

The versions of every source: raw, recalibrated by the Platt scaling ("platt", the window chosen online) and, with
`methods = ["platt", "isotonic"]`, by the Platt scaling or the isotonic regression ("platt or isotonic", method and
window chosen online). The choice (decision 13 of the user): the probabilities come from the source `reference`, the
quantiles chosen in D4; along its versions, the simpler first, a version replaces the one before it if its Brier score
is lower and significantly so (one-sided Diebold-Mariano on the daily mean Brier score, p < alpha). Another source is
taken for an event only if its version of the same kind is significantly better than the chosen one.

The probabilities go to logs/backtest/<study>/<source>.csv, the scores to logs/<study>.csv.
"""
import numpy as np
import pandas as pd

from spotforecast.backtest import NEGATIVE, OUTPUT_DIR, SPIKE, brier, diebold_mariano_losses, quantile_columns
from spotforecast.config import PROJECT_ROOT
from spotforecast.events import climatology, event_probability, recalibrate

HOURS = 24
BINS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def reliability(probability: np.ndarray, event: np.ndarray, bins: list[float]=BINS) -> pd.DataFrame:
    """The mean probability against the frequency of the event per bin; the bins are finer at small probabilities,
    where a rare event has most of its hours."""
    group = pd.cut(probability, bins, include_lowest=True)
    frame = pd.DataFrame({"bin": group, "forecast": probability, "observed": event.astype(float)})
    return frame.groupby("bin", observed=True).agg(forecast=("forecast", "mean"), observed=("observed", "mean"),
                                                   hours=("observed", "size"))


class EventStudy:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.start, self.evaluate, self.end = study["start"], study["evaluate"], study["end"]
        self.events = study.get("events", {"spike": {"above": SPIKE}, "negative": {"below": NEGATIVE}})
        self.min_events = study.get("min_events", 10)
        self.windows = tuple(study.get("windows", [0]))
        self.methods = tuple(study.get("methods", ["platt"]))
        self.alpha = study.get("alpha", 0.05)
        self.folder = OUTPUT_DIR / name
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"

    def source(self, path: str) -> pd.DataFrame:
        table = pd.read_csv(PROJECT_ROOT / path, parse_dates=["day"])
        day = table["day"]
        return table[(day >= pd.Timestamp(self.start)) & (day < pd.Timestamp(self.end))].reset_index(drop=True)

    def run(self) -> pd.DataFrame:
        rows, curves, self.squared = [], {}, {}
        self.folder.mkdir(parents=True, exist_ok=True)
        for source, path in self.study["sources"].items():
            table = self.source(path)
            n_days = table["day"].nunique()
            columns = dict(sorted(quantile_columns(table).items()))
            levels = list(columns)
            Q = np.sort(table[list(columns.values())].to_numpy(np.float64).reshape(n_days, HOURS, len(levels)), axis=-1)
            y = table["actual"].to_numpy(np.float64).reshape(n_days, HOURS)
            point = table["pred"].to_numpy(np.float64).reshape(n_days, HOURS)
            scored = np.asarray(pd.DatetimeIndex(pd.unique(table["day"])) >= pd.Timestamp(self.evaluate))
            saved = table[["day", "hour", "actual"]].copy()
            for event, spec in self.events.items():
                happened = y > spec["above"] if "above" in spec else y < spec["below"]
                raw = event_probability(Q, levels, **spec)
                versions = {"raw": raw, "platt": recalibrate(raw, happened, self.min_events, self.windows)}
                if "isotonic" in self.methods:
                    versions["platt or isotonic"] = recalibrate(raw, happened, self.min_events, self.windows,
                                                                ("platt", "isotonic"))
                yes_no = point > spec["above"] if "above" in spec else point < spec["below"]
                reference = brier(climatology(happened)[scored].ravel(), happened[scored].ravel())
                for version, probability in versions.items():
                    p, e = probability[scored].ravel(), happened[scored].ravel()
                    score = brier(p, e)
                    rows.append({"source": source, "event": event, "version": version, "events": int(e.sum()),
                                 "frequency": e.mean(), "mean probability": p.mean(), "Brier": score,
                                 "Brier skill": 1 - score / reference, "Brier climatology": reference,
                                 "Brier point": brier(yes_no[scored].ravel().astype(float), e)})
                    curves[(source, event, version)] = reliability(p, e)
                    self.squared[(source, event, version)] = (probability[scored] - happened[scored]) ** 2
                    saved[f"{event} {version}"] = probability.ravel()
            saved.to_csv(self.folder / f"{source}.csv", index=False)
            print(f"  {source}: {n_days} days", flush=True)
        results = pd.DataFrame(rows)
        if "reference" in self.study:
            results = self.decide(results)
        results.to_csv(self.results_path, index=False)
        self.summary(results, curves)
        return results

    def decide(self, results: pd.DataFrame) -> pd.DataFrame:
        """The choice per event (decision 13): the versions of the reference source, the simpler first, then the
        other sources with the version chosen; each replaces the choice if its Brier score is significantly lower."""
        reference = self.study["reference"]
        versions = list(dict.fromkeys(results["version"]))
        results = results.copy()
        results["chosen"] = False
        for event in self.events:
            chosen = (reference, versions[0])
            for version in versions[1:]:
                chosen = self.step(results, event, chosen, (reference, version))
            for source in self.study["sources"]:
                if source != reference:
                    chosen = self.step(results, event, chosen, (source, chosen[1]))
            mask = (results["event"] == event) & (results["source"] == chosen[0]) & (results["version"] == chosen[1])
            results.loc[mask, "chosen"] = True
            print(f"  {event}: the choice is {chosen[0]}, {chosen[1]}", flush=True)
        return results

    def step(self, results: pd.DataFrame, event: str, chosen: tuple, candidate: tuple) -> tuple:
        """The candidate (source, version) against the choice: it replaces it if its Brier score is lower and the
        one-sided DM p-value on the daily mean Brier score is below alpha."""
        loss, before = self.squared[(candidate[0], event, candidate[1])], self.squared[(chosen[0], event, chosen[1])]
        p = diebold_mariano_losses(loss, before)[1]
        row = (results["source"] == candidate[0]) & (results["event"] == event) & (results["version"] == candidate[1])
        results.loc[row, "against"] = f"{chosen[0]}, {chosen[1]}"
        results.loc[row, "DM p"] = p
        return candidate if loss.mean() < before.mean() and p < self.alpha else chosen

    def summary(self, results: pd.DataFrame, curves: dict):
        pd.set_option("display.width", 250)
        for event in self.events:
            part = results[results["event"] == event].drop(columns="event")
            print(f"\n{event}, validation year ({int(part['events'].iloc[0])} hours of "
                  f"{part['frequency'].iloc[0]:.2%}):")
            print(part.drop(columns=["events", "frequency"]).round(4).to_string(index=False))
            best = (part[part["chosen"]].iloc[0] if "chosen" in part else
                    part[part["version"] != "raw"].sort_values("Brier").iloc[0])
            print(f"  reliability of {best['source']}, {best['version']}:")
            print(curves[(best["source"], event, best["version"])].round(3).to_string())
        print(f"\nScores in {self.results_path.relative_to(PROJECT_ROOT)}, probabilities in "
              f"{self.folder.relative_to(PROJECT_ROOT)}")
