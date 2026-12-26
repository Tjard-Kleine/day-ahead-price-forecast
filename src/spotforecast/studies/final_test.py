"""Stage E2 of model v4 (ROADMAP.md, section "Model v4"): the single test of the frozen model (decided by the user on
2026-12-26, decision 1).

Model v4 is a procedure, not one fitted model: LightGBM is retrained every day, NBEATSx every week, the QRA is fitted
every day on the 364 days before, and the combination learns its weights every day from the days before. The test runs
this procedure on from the day after the validation year to the last day of a new download, exactly as it was frozen
in D4 (configs/final_v4.toml, the candidates named in the study config):

- the point members come before the test from their caches of C5 and in the test from the walk-forward of E2
  (configs/test_v4_lgbm.toml, configs/test_v4_nbeatsx.toml, the same variants on the new data);
- the QRA of a test day is fitted on the point forecasts of the 364 days before it, which reach back into the
  validation year;
- the combinations run from 1 April 2023 without a break, so their weights and settings enter the test as they left
  the validation year; the event probabilities come from the combined quantiles without recalibration (D3).

Before anything of the test is scored, the run reproduces what D4 saved for the two years before the test: the QRA of
the last days before the test, and the combined point forecast and quantiles of both years. If one differs, it stops.

Two periods are scored, and the whole test: the live days from 29 October 2026, which nothing has seen, the clean
test; and the seen period from April 2025 to 28 October 2026, on which model v3 was tested and whose errors of v3
shaped the plan of phase 4, although no setting of v4 was chosen on it. Model v4 is compared with model v3, refitted
every month (its forecasts of the seen period from its test of phase 3, of the live days from
scripts/v3_walk_forward.py --split live): the metrics of the rules, Diebold-Mariano on the daily MAE, the change of the
MAE on the hours of a spike and of a negative price with a 95 % interval from a bootstrap over the days (decision 14);
for the quantiles the CRPS (for a point forecast the absolute error, so the MAE of v3 is its CRPS) and the calibration;
for the events the Brier score against the climatology and against the yes or no of the point forecasts.
"""
import subprocess
import time
from typing import Optional

import numpy as np
import pandas as pd

from spotforecast.backtest import NEGATIVE, OUTPUT_DIR, SPIKE, brier, compare, crps, metrics, periods
from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.events import climatology, event_probability
from spotforecast.models.qra import qra
from spotforecast.studies.combination import HOURS, load_forecast
from spotforecast.studies.final_selection import COLUMNS, LEVELS, FinalSelection, extreme_change

EVENTS = {"spike": {"above": SPIKE}, "negative": {"below": NEGATIVE}}
TOLERANCE = 1e-6   # the largest difference allowed when D4 is reproduced (the saved tables are CSV)
# the QRA of C5 on NBEATSx was fitted on its forecasts in double precision, which were then saved in single precision
# (week_from_2023-04-01.csv), the file the test fits on: the quantiles differ by about 1e-4 EUR/MWh (checked 2026-12-26)
QRA_TOLERANCE = 1e-3


def clock_change(day: pd.Timestamp) -> bool:
    """Whether the day has 23 or 25 hours in Germany; the walk-forward skips these days."""
    hours = pd.date_range(day, day + pd.Timedelta(days=1), freq="h", tz="Europe/Berlin", inclusive="left")
    return len(hours) != HOURS


def missing_periods(spec: dict, start: str, end: str) -> list[str]:
    """The periods of a variant of a study whose forecasts are not in its cache, "<seed>/<first day>"; loading such a
    variant would train them, which for NBEATSx on the laptop takes hours."""
    study = load_config(spec["study"])
    variant = next(_v for _v in study["variants"] if _v["name"] == spec["variant"])
    interval = variant.get("interval", study.get("interval", "month"))
    folder = OUTPUT_DIR / spec["study"] / spec["variant"]
    return [f"seed{_s}/{_p:%Y-%m-%d}" for _s in variant.get("seeds", study.get("seeds", [1]))
            for _p, _ in periods(pd.Timestamp(spec.get("start", start)), pd.Timestamp(end), interval)
            if not (folder / f"seed{_s}" / f"{_p:%Y-%m-%d}.npz").exists()
            and not (interval == "day" and clock_change(_p))]


def joined(before: pd.DataFrame, test: pd.DataFrame, name: str) -> pd.DataFrame:
    """The forecasts of a member before the test and in it, as one table."""
    if before["day"].max() >= test["day"].min():
        raise ValueError(f"{name}: the forecasts before the test and in it overlap")
    columns = [_c for _c in before.columns if _c in test.columns]
    return pd.concat([before[columns], test[columns]], ignore_index=True)


def commit() -> str:
    """The commit of the code and whether files differ from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=PROJECT_ROOT, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "scripts"],
                                 capture_output=True, text=True, cwd=PROJECT_ROOT, check=True).stdout.strip()
        return head + (f" ({len(changed.splitlines())} files of src, configs or scripts not committed)" if changed
                       else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Members(FinalSelection):
    """The selection of D4 on member tables in memory instead of files; the same checks as FinalSelection.load."""

    def __init__(self, name: str, study: dict, tables: dict[str, dict[str, pd.DataFrame]]):
        super().__init__(name, study)
        self.tables = tables

    def load(self):
        first = None
        end = pd.Timestamp(self.end)
        for kind, tables in self.tables.items():
            self.members[kind] = {}
            for name, table in tables.items():
                table = table[table["day"] < end].reset_index(drop=True)
                if first is None:
                    first = (name, table)
                same = (len(table) == len(first[1])
                        and (table["day"].to_numpy() == first[1]["day"].to_numpy()).all()
                        and (table["hour"].to_numpy() == first[1]["hour"].to_numpy()).all()
                        and np.allclose(table["actual"].to_numpy(), first[1]["actual"].to_numpy()))
                if not same:
                    raise ValueError(f"the member {name} does not forecast the same hours and prices as {first[0]}")
                self.members[kind][name] = table
        base = first[1]
        self.base = base[["day", "hour", "actual", "naive"]].copy()
        self.days = pd.DatetimeIndex(pd.unique(pd.to_datetime(base["day"])))
        self.y = base["actual"].to_numpy(np.float64).reshape(len(self.days), HOURS)


class FinalTest:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.final = load_config(study["final"])
        self.start = self.final["start"]
        self.test, self.live, self.end = study["test"], study["live"], study["end"]
        self.folder = OUTPUT_DIR / name
        self.studies = {}
        self.started = time.time()

    def log(self, text: str):
        print(f"  [{(time.time() - self.started) / 60:.0f} min] {text}", flush=True)

    def spec(self, kind: str) -> dict:
        """The frozen candidate of a kind in the config of D4."""
        return next(_s for _s in self.final[kind] if _s["name"] == self.study["chosen"][kind])

    # ------------------------------------------------------------------------------------------------- the forecasts

    def point_members(self, until: str) -> dict[str, pd.DataFrame]:
        tables = {}
        for name, spec in self.study["members"]["point"].items():
            table = load_forecast(spec["before"], self.start, self.test, self.studies)
            if pd.Timestamp(until) > pd.Timestamp(self.test):
                missing = missing_periods(spec["test"], self.test, until)
                if missing:
                    raise RuntimeError(f"{name}: {len(missing)} periods of the test are not computed yet, e.g. "
                                       f"{missing[0]} (logs/backtest/{spec['test']['study']}/)")
                table = joined(table, load_forecast(spec["test"], self.test, until, self.studies), name)
            tables[name] = table
            self.log(f"point member {name}: {table['day'].nunique()} days from {table['day'].min().date()} to "
                     f"{table['day'].max().date()}")
        return tables

    def quantile_members(self, points: dict[str, pd.DataFrame], until: str) -> dict[str, pd.DataFrame]:
        tables = {}
        for name, spec in self.study["members"]["quantiles"].items():
            if "member" in spec:   # the quantiles of a point member, NBEATSx
                tables[name] = points[spec["member"]]
                continue
            table = load_forecast(spec["before"], self.start, self.test, self.studies)
            source = points[spec["of"]]
            self.check_qra(name, spec, table, source)
            if pd.Timestamp(until) > pd.Timestamp(self.test):
                began = time.time()
                test = qra(source, LEVELS, self.study["window"], spec["transform"], self.test)
                table = joined(table, test, name)
                self.log(f"QRA {name} on the test: {time.time() - began:.0f} s")
            tables[name] = table
        return tables

    def check_qra(self, name: str, spec: dict, saved: pd.DataFrame, source: pd.DataFrame):
        """The QRA of the last check_days days before the test, fitted again, must give the quantiles of C5."""
        first = pd.Timestamp(self.test) - pd.Timedelta(days=self.study["check_days"])
        again = qra(source[source["day"] < pd.Timestamp(self.test)], LEVELS, self.study["window"], spec["transform"],
                    first)
        saved = saved[saved["day"] >= first].reset_index(drop=True)
        same = len(again) == len(saved) and (again["day"].to_numpy() == saved["day"].to_numpy()).all()
        difference = float(np.abs(again[COLUMNS].to_numpy(np.float64) - saved[COLUMNS].to_numpy(np.float64)).max()) \
            if same else np.inf
        if difference > QRA_TOLERANCE:
            raise RuntimeError(f"{name}: the QRA before the test differs from C5 (largest difference {difference})")
        self.log(f"QRA {name}: the last {self.study['check_days']} days before the test reproduced "
                 f"(largest difference {difference:.1e})")

    def combined(self, points: dict[str, pd.DataFrame], quantiles: dict[str, pd.DataFrame], until: str
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The frozen point forecast and quantiles of D4, combined online from the start of D4 to until. The members
        are handed over as they were read, not through a file: a CSV written and read again can change the last
        digit, and on the first days of the combination, where its settings tie, that changes the online choice."""
        q_spec, p_spec = self.spec("quantiles"), self.spec("point")
        selection = Members(self.name, {**self.final, "end": until, "quantiles": [q_spec], "point": [p_spec]},
                            {"point": points, "quantiles": quantiles})
        selection.load()
        folder = self.folder / "members"
        folder.mkdir(parents=True, exist_ok=True)
        for kind, tables in selection.members.items():
            for name, table in tables.items():
                table.to_csv(folder / f"{kind}_{name}.csv", index=False)
        began = time.time()
        quantile_table = selection.candidate("quantiles", q_spec)
        selection.chosen["quantiles"], selection.choice["quantiles"] = q_spec["name"], quantile_table
        point_table = selection.candidate("point", p_spec)
        self.log(f"combinations: {time.time() - began:.0f} s; " + "; ".join(f"{_k}: {_v}"
                                                                          for _k, _v in selection.notes.items()))
        return point_table, quantile_table

    def check_frozen(self, point: pd.DataFrame, quantiles: pd.DataFrame):
        """The combined forecasts before the test must be those that D4 saved."""
        for kind, table, columns in (("quantiles", quantiles, [*COLUMNS, "pred"]), ("point", point, ["pred"])):
            frozen = pd.read_csv(PROJECT_ROOT / self.study["frozen"] / f"{kind}_{self.study['chosen'][kind]}.csv",
                                 parse_dates=["day"])
            part = table[table["day"] < pd.Timestamp(self.test)].reset_index(drop=True)
            same = (len(part) == len(frozen) and (part["day"].to_numpy() == frozen["day"].to_numpy()).all()
                    and (part["hour"].to_numpy() == frozen["hour"].to_numpy()).all())
            difference = float(np.abs(part[columns].to_numpy(np.float64)
                                      - frozen[columns].to_numpy(np.float64)).max()) if same else np.inf
            if difference > TOLERANCE:
                raise RuntimeError(f"{kind}: the forecasts before the test differ from D4 (largest difference "
                                   f"{difference}); the test is not scored")
            self.log(f"{kind} {self.study['chosen'][kind]}: D4 reproduced on {self.start} to {self.test} "
                     f"(largest difference {difference:.1e})")

    def forecasts(self, until: str) -> pd.DataFrame:
        """One row per hour from the start of D4 to until: the point forecast, the quantiles and the probabilities of
        model v4, with the climatology of the events."""
        points = self.point_members(until)
        quantiles = self.quantile_members(points, until)
        point, quantile = self.combined(points, quantiles, until)
        self.check_frozen(point, quantile)
        table = quantile[["day", "hour", "actual", "naive", *COLUMNS]].assign(pred=point["pred"].to_numpy())
        Q = np.sort(table[COLUMNS].to_numpy(np.float64).reshape(-1, HOURS, len(LEVELS)), axis=-1)   # as in D3
        y = table["actual"].to_numpy(np.float64).reshape(-1, HOURS)
        for event, spec in EVENTS.items():
            happened = y > spec["above"] if "above" in spec else y < spec["below"]
            table[f"P {event}"] = event_probability(Q, LEVELS, **spec).ravel()
            table[f"climatology {event}"] = climatology(happened).ravel()
        table["lgbm"] = points["lgbm"]["pred"].to_numpy()   # the member that the split takes in the extreme hours
        self.check_events(table)
        return table

    def check_events(self, table: pd.DataFrame):
        """The probabilities before the test must be the raw ones of D3."""
        saved = pd.read_csv(PROJECT_ROOT / self.study["events"], parse_dates=["day"])
        part = table[table["day"] < pd.Timestamp(self.test)].reset_index(drop=True)
        same = len(part) == len(saved) and (part["day"].to_numpy() == saved["day"].to_numpy()).all()
        difference = max(float(np.abs(part[f"P {_e}"].to_numpy() - saved[f"{_e} raw"].to_numpy()).max())
                         for _e in EVENTS) if same else np.inf
        if difference > TOLERANCE:
            raise RuntimeError(f"the probabilities before the test differ from D3 (largest difference {difference})")
        self.log(f"probabilities: D3 reproduced on {self.start} to {self.test} (largest difference {difference:.1e})")

    def with_v3(self, table: pd.DataFrame) -> pd.DataFrame:
        parts = [pd.read_csv(PROJECT_ROOT / self.study["v3"][_p], parse_dates=["day"]) for _p in ("seen", "live")]
        v3 = pd.concat([_t[["day", "hour", "v3"]] for _t in parts], ignore_index=True)
        merged = table.merge(v3, on=["day", "hour"], how="left")
        tested = merged["day"] >= pd.Timestamp(self.test)
        missing = merged.loc[tested & merged["v3"].isna(), "day"].dt.date.unique()
        if len(missing):
            raise RuntimeError(f"model v3 has no forecast of {len(missing)} test days, e.g. {missing[0]}")
        return merged

    # ------------------------------------------------------------------------------------------------- the scores

    def periods(self) -> dict[str, tuple[str, str]]:
        return {"live days": (self.live, self.end), "seen period": (self.test, self.live),
                "whole test": (self.test, self.end)}

    @staticmethod
    def point_values(part: pd.DataFrame, column: str) -> dict:
        found = metrics(part, column)
        y, error = part["actual"].to_numpy(), np.abs(part[column].to_numpy() - part["actual"].to_numpy())
        return {**{_k: found[_k] for _k in ("MAE", "RMSE", "rMAE", "bias", "extreme MAE")},
                "spike MAE": float(error[y > SPIKE].mean()) if (y > SPIKE).any() else np.nan,
                "negative MAE": float(error[y < NEGATIVE].mean()) if (y < NEGATIVE).any() else np.nan,
                **{_k: found[_k] for _k in ("spikes", "spikes hit", "spike false alarms", "negative", "negative hit",
                                            "negative false alarms")}}

    def score(self, table: pd.DataFrame) -> dict:
        """The scores of every period: rows of the point forecasts, the comparison with v3, the quantiles, the
        events, and the MAE per month or quarter."""
        result = {}
        for period, (first, last) in self.periods().items():
            day = table["day"]
            part = table[(day >= pd.Timestamp(first)) & (day < pd.Timestamp(last))].reset_index(drop=True)
            point = {"model v4": self.point_values(part, "pred"), "model v3": self.point_values(part, "v3")}
            versus = compare(part, "pred", "v3")
            changes = extreme_change(part.assign(pred=part["v3"]), part)
            y = part["actual"].to_numpy()
            q = lambda level: part[f"q{level:g}"].to_numpy()
            quantiles = {"CRPS": crps(part), "CRPS of v3 (its MAE)": point["model v3"]["MAE"],
                         "pinball 0.01": metrics(part)["pinball 0.01"], "pinball 0.99": metrics(part)["pinball 0.99"],
                         "below q0.05": float((y < q(0.05)).mean()), "above q0.95": float((y > q(0.95)).mean()),
                         "within the 90 % interval": float(((y >= q(0.05)) & (y <= q(0.95))).mean()),
                         "width of the 90 % interval": float((q(0.95) - q(0.05)).mean()),
                         "below q0.01": float((y < q(0.01)).mean()), "above q0.99": float((y > q(0.99)).mean())}
            events = {}
            for event, spec in EVENTS.items():
                happened = y > spec["above"] if "above" in spec else y < spec["below"]
                yes_no = lambda c: (part[c].to_numpy() > spec["above"]) if "above" in spec else \
                    (part[c].to_numpy() < spec["below"])
                reference = brier(part[f"climatology {event}"].to_numpy(), happened)
                score = brier(part[f"P {event}"].to_numpy(), happened)
                events[event] = {"hours": int(happened.sum()), "Brier": score, "Brier climatology": reference,
                                 "skill": 1.0 - score / reference if reference > 0 else np.nan,
                                 "Brier yes/no v4": brier(yes_no("pred").astype(float), happened),
                                 "Brier yes/no v3": brier(yes_no("v3").astype(float), happened)}
            freq = "M" if period == "live days" else "Q"
            label = pd.to_datetime(part["day"]).dt.to_period(freq).astype(str)
            by = pd.DataFrame({"days": part.groupby(label)["day"].nunique(),
                               "v4": (part["pred"] - part["actual"]).abs().groupby(label).mean(),
                               "v3": (part["v3"] - part["actual"]).abs().groupby(label).mean(),
                               "CRPS v4": pd.Series({_k: crps(_t) for _k, _t in part.groupby(label)}),
                               "bias v4": (part["pred"] - part["actual"]).groupby(label).mean(),
                               "bias v3": (part["v3"] - part["actual"]).groupby(label).mean()})
            result[period] = {"days": int(part["day"].nunique()), "first": first, "last": last, "point": point,
                              "versus": versus, "extremes": changes, "quantiles": quantiles, "events": events,
                              "by": by, "freq": freq,
                              "split share": float((part["pred"] == part["lgbm"]).mean())}
        return result

    def rows(self, scores: dict) -> pd.DataFrame:
        rows = []
        for period, s in scores.items():
            for model, values in s["point"].items():
                rows.append({"period": period, "forecast": model, "days": s["days"], **values})
            rows[-2].update({"MAE change against v3": s["versus"]["MAE change"], "DM p against v3": s["versus"]["DM p"],
                             **{f"{_e} MAE change against v3": _c[0] for _e, _c in s["extremes"].items()},
                             **{f"{_e} MAE change low": _c[1] for _e, _c in s["extremes"].items()},
                             **{f"{_e} MAE change high": _c[2] for _e, _c in s["extremes"].items()},
                             **s["quantiles"],
                             **{f"{_e} {_k}": _v for _e, _d in s["events"].items() for _k, _v in _d.items()}})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------------------------------------- the runs

    def check(self):
        """Reproduces D4 before the test; nothing of the test is loaded or scored."""
        print(f"{self.name}: the check before the test, {self.start} to {self.test}", flush=True)
        self.forecasts(self.test)
        print("The run reproduces D4 before the test.", flush=True)

    def run(self) -> dict:
        print(f"{self.name}: the test of model v4, {self.test} to {self.end} (the combinations from {self.start})",
              flush=True)
        table = self.with_v3(self.forecasts(self.end))
        tested = table[table["day"] >= pd.Timestamp(self.test)].reset_index(drop=True)
        forecasts_path = PROJECT_ROOT / self.study["forecasts"]
        forecasts_path.parent.mkdir(parents=True, exist_ok=True)
        tested.drop(columns=["lgbm"]).to_csv(forecasts_path, index=False)
        scores = self.score(tested)
        self.rows(scores).to_csv(PROJECT_ROOT / "logs" / f"{self.name}.csv", index=False)
        text = report(scores, self, commit())
        (PROJECT_ROOT / self.study["report"]).write_text(text, encoding="utf-8")
        print(text, flush=True)
        return scores


# ----------------------------------------------------------------------------------------------------------- report

def markdown(frame: pd.DataFrame, digits: int=2) -> str:
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)
    lines = ["| " + " | ".join(str(_c) for _c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(_v) for _v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def percent(value: float) -> str:
    return f"{100 * value:.1f} %"


def report(scores: dict, test: FinalTest, code: str) -> str:
    live, seen, whole = scores["live days"], scores["seen period"], scores["whole test"]
    last = (pd.Timestamp(test.end) - pd.Timedelta(days=1)).date()
    lines = [
        "# Test results of model v4", "",
        f"Day-ahead forecast of the German spot price, tested once on {pd.Timestamp.now():%Y-%m-%d} with commit "
        f"{code}: the live days from {test.live} to {last} ({live['days']} days) and the seen period from "
        f"{test.test} to {(pd.Timestamp(test.live) - pd.Timedelta(days=1)).date()} ({seen['days']} days).", "",
        "Model v4 was fixed on the validation year (April 2024 to March 2025) in phase 4 of ROADMAP.md and frozen "
        "before this test. It is a procedure that runs every day as it would live, on what is known at 12:00 on "
        "D-1: LightGBM (`configs/lgbm_b1.toml`) retrained every day as the mean of models on the last 1, 2 and 4 "
        "years and on all days, NBEATSx (`configs/nbeatsx_c3.toml`) retrained every week, each with the seeds 1 to "
        "3; quantile regression (QRA) on their forecasts, fitted every day on the 364 days before; the quantiles "
        "combined by Bernstein Online Aggregation on the CRPS, the levels 97.5 % and 99 % from the asinh QRA on "
        "LightGBM; the point forecast LightGBM in the hours in which the 99 % quantile lies above 250 or the 5 % "
        "quantile below 0 EUR/MWh, and the online combination of LightGBM and NBEATSx in all other hours; the "
        "probabilities of a price above 250 and below 0 EUR/MWh from the combined quantiles "
        "(`configs/final_v4.toml`, `configs/test_v4.toml`). The combinations learn without a break from April 2023 "
        "on; before scoring, the run reproduced the forecasts of the validation year exactly.", "",
        "The live days are the clean test: no decision saw them. The seen period was the test period of model v3, "
        "and the errors of v3 there shaped the plan of phase 4 (the level of the price, the spikes, scarcity), "
        "although no setting of v4 was chosen on it; its numbers are therefore somewhat optimistic. Model v3 is "
        "the mean of LightGBM and an LSTM refitted every month (`reports/v3/test_results_v3.md`); on the live days "
        "it was refitted on 29 October, 1 November and 1 December. The wind and solar forecasts on SMARD and "
        "ENTSO-E may be versions of up to 18:00 on D-1 (data/README.md).", "",
        "## Point forecast", "",
        "Errors in EUR/MWh (rMAE: against the seasonal naive forecast; bias: positive when the forecast is too "
        "high; spike and negative MAE: on the hours above 250 and below 0 EUR/MWh; hit and false alarms: hours "
        "forecast above 250 or below 0 that were or were not):", ""]
    columns = ["MAE", "RMSE", "rMAE", "bias", "spike MAE", "negative MAE", "spikes hit", "spike false alarms",
               "negative hit", "negative false alarms"]
    rows = []
    for period, s in scores.items():
        for model, values in s["point"].items():
            rows.append({"period": f"{period} ({s['days']} days)", "forecast": model,
                         **{_c: values[_c] for _c in columns}})
    frame = pd.DataFrame(rows)
    for column in ["spikes hit", "negative hit"]:
        totals = [scores[_p]["point"]["model v4"]["spikes" if column == "spikes hit" else "negative"]
                  for _p in scores for _ in (0, 1)]
        frame[column] = [f"{int(_v)} of {_t}" for _v, _t in zip(frame[column], totals)]
    for column in ["spike false alarms", "negative false alarms"]:
        frame[column] = frame[column].astype(int)
    lines += [markdown(frame), "",
              "Model v4 against model v3: Diebold-Mariano on the daily MAE (one-sided, a small p-value: v4 is more "
              "accurate), and the change of the MAE on the extreme hours with its 95 % interval from a bootstrap "
              "over the days:", ""]
    rows = []
    for period, s in scores.items():
        extremes = {f"{_e} MAE change [95 %]": (f"{_c[0]:+.1f} [{_c[1]:+.1f}, {_c[2]:+.1f}]" if np.isfinite(_c[0])
                                               else "") for _e, _c in s["extremes"].items()}
        rows.append({"period": period, "MAE change": f"{s['versus']['MAE change']:+.2f}",
                     "relative": f"{100 * s['versus']['MAE change'] / s['point']['model v3']['MAE']:+.1f} %",
                     "DM p": f"{s['versus']['DM p']:.4f}", **extremes,
                     "LightGBM alone in": percent(s["split share"]) + " of the hours"})
    lines += [markdown(pd.DataFrame(rows)), ""]
    for period in ("live days", "seen period"):
        s = scores[period]
        name = "month" if s["freq"] == "M" else "quarter"
        by = s["by"].reset_index().rename(columns={"index": name})
        by.columns = [name, "days", "MAE v4", "MAE v3", "CRPS v4", "bias v4", "bias v3"]
        by["days"] = by["days"].astype(int)
        lines += [f"MAE, CRPS and bias per {name}, {period}:", "", markdown(by), ""]
    lines += ["## Quantiles", "",
              "The CRPS of the 23 quantiles (for a point forecast the CRPS is its absolute error, so the MAE of v3 is "
              "its CRPS) and the calibration: the share of the prices below or above a quantile should be its level, "
              "and 90 % of them should lie in the central interval:", ""]
    rows = [{"period": _p, **{_k: (percent(_v) if _k.startswith(("below", "above", "within")) else f"{_v:.2f}")
                              for _k, _v in scores[_p]["quantiles"].items()}} for _p in scores]
    lines += [markdown(pd.DataFrame(rows)), "",
              "## Probabilities of extreme prices", "",
              "The Brier score of the probabilities (lower is better), against the climatology (the frequency of the "
              "event in the same hour over the last year; skill = 1 - Brier / Brier of the climatology) and against "
              "the yes or no of the point forecasts:", ""]
    rows = []
    for period, s in scores.items():
        for event, values in s["events"].items():
            rows.append({"period": period, "event": "price above 250" if event == "spike" else "price below 0",
                         "hours": values["hours"], "Brier": f"{values['Brier']:.4f}",
                         "Brier climatology": f"{values['Brier climatology']:.4f}", "skill": f"{values['skill']:.2f}",
                         "Brier yes/no v4": f"{values['Brier yes/no v4']:.4f}",
                         "Brier yes/no v3": f"{values['Brier yes/no v3']:.4f}"})
    lines += [markdown(pd.DataFrame(rows)), "",
              f"The forecasts of every test hour are in `{test.study['forecasts']}`, the scores in "
              f"`logs/{test.name}.csv`.", ""]
    return "\n".join(lines)
