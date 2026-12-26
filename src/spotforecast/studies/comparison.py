"""Stage D0 of model v4 (ROADMAP.md, section "Model v4"): two comparisons of the models, so that what is due to the
model is not mixed up with what is due to its training (decided with the user on 2026-12-22). There is no decision
here: the members of the combination are chosen in their best form, because that is how they run live.

1. Under equal conditions: every model with the inputs of B on the validation year, retrained every month (the
   interval every model can afford) and averaged over training windows as each model does it (LightGBM the window
   average of B3, LEAR its four windows, NBEATSx the window average of C3). It shows what is due to the model.
2. In its best form: every model with its own interval, loss and output from stage C, as it enters the combination.

A study config (configs/comparison_v4.toml) lists the comparisons, each with its measure (MAE for point forecasts,
CRPS for quantiles) and its models. A model is a saved table or a variant of a study of stage C, as in the
combination. Within a comparison every model is set against the best one; the Diebold-Mariano p-value says whether
the best one is significantly more accurate. Between two comparisons with the same model names (`training`), each
model in the second is set against itself in the first: what its own training adds. Every table must forecast the
same hours. The metrics go to logs/<study>.csv.
"""
import numpy as np
import pandas as pd

from spotforecast.backtest import crps_hourly, diebold_mariano, diebold_mariano_losses, metrics
from spotforecast.config import PROJECT_ROOT
from spotforecast.studies.combination import HOURS, load_forecast
from spotforecast.studies.selection import REPORTED
from spotforecast.studies.variants import PROBABILISTIC, Study, quarterly


def more_accurate(a: pd.DataFrame, b: pd.DataFrame, measure: str) -> float:
    """The one-sided Diebold-Mariano p-value of "a is more accurate than b" on the daily MAE or CRPS."""
    if measure == "MAE":
        shape = (-1, HOURS)
        return diebold_mariano(a["pred"].to_numpy().reshape(shape), b["pred"].to_numpy().reshape(shape),
                               a["actual"].to_numpy().reshape(shape))[1]
    return diebold_mariano_losses(crps_hourly(a).reshape(-1, HOURS), crps_hourly(b).reshape(-1, HOURS))[1]


def better_quarters(a: pd.DataFrame, b: pd.DataFrame, measure: str) -> int:
    """The number of quarters in which a has the lower MAE or CRPS than b."""
    qa, qb = quarterly(a, measure), quarterly(b, measure)
    return int((qa < qb).sum())


class ComparisonStudy:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.start, self.end = study["start"], study["end"]
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.studies: dict[str, Study] = {}

    def load(self) -> dict[str, dict[str, pd.DataFrame]]:
        tables, first = {}, None
        for comparison in self.study["comparisons"]:
            tables[comparison["name"]] = {}
            for model, spec in comparison["models"].items():
                table = load_forecast(spec, self.start, self.end, self.studies)
                if first is None:
                    first = (f"{comparison['name']}/{model}", table)
                same = (len(table) == len(first[1])
                        and (table["day"].to_numpy() == first[1]["day"].to_numpy()).all()
                        and (table["hour"].to_numpy() == first[1]["hour"].to_numpy()).all())
                if not same:
                    raise ValueError(f"{comparison['name']}/{model} does not forecast the same hours as {first[0]}")
                if not np.allclose(table["actual"].to_numpy(), first[1]["actual"].to_numpy()):
                    raise ValueError(f"{comparison['name']}/{model} has other prices than {first[0]}")
                tables[comparison["name"]][model] = table
                print(f"  {comparison['name']}/{model}: {table['day'].nunique()} days", flush=True)
        return tables

    def run(self) -> pd.DataFrame:
        print(f"{self.name}: loading the forecasts...", flush=True)
        tables = self.load()
        measures = {_c["name"]: _c["measure"] for _c in self.study["comparisons"]}
        rows = []
        for name, models in tables.items():
            measure = measures[name]
            values = {_m: metrics(_t)[measure] for _m, _t in models.items()}
            best = min(values, key=values.get)
            for model, table in models.items():
                found = metrics(table)
                row = {"comparison": name, "model": model, "measure": measure, "value": values[model],
                       **{_k: found.get(_k, np.nan) for _k in REPORTED},
                       **({_k: found.get(_k, np.nan) for _k in PROBABILISTIC} if measure == "CRPS" else {}),
                       **{f"{measure} {_q}": _v for _q, _v in quarterly(table, measure).items()}}
                if model != best:
                    row.update({"against": best, "behind": values[model] - values[best],
                                "quarters worse": better_quarters(models[best], table, measure),
                                "DM p": more_accurate(models[best], table, measure)})
                rows.append(row)
        for before, after in self.study.get("training", []):
            measure = measures[after]
            for model in [_m for _m in tables[after] if _m in tables[before]]:
                a, b = tables[before][model], tables[after][model]
                rows.append({"comparison": f"{before} -> {after}", "model": model, "measure": measure,
                             "value": metrics(b)[measure], "against": f"{before}/{model}",
                             "gain": metrics(a)[measure] - metrics(b)[measure],
                             "quarters better": better_quarters(b, a, measure),
                             "DM p": more_accurate(b, a, measure)})
        results = pd.DataFrame(rows)
        results.to_csv(self.results_path, index=False)
        self.summary(results)
        return results

    def summary(self, results: pd.DataFrame):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        titles = {_c["name"]: _c.get("title", _c["name"]) for _c in self.study["comparisons"]}
        for name, part in results.groupby("comparison", sort=False):
            title = titles.get(name, f"{name}: what the own training adds")
            print(f"\n{title}, validation year:")
            print(part.drop(columns=["comparison", "measure"]).dropna(axis=1, how="all").round(3)
                  .to_string(index=False))
        path = self.results_path
        print(f"\nMetrics in {path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path}")
