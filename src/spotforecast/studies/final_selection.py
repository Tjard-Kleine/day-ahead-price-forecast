"""Stage D4 of model v4 (ROADMAP.md, section "Model v4"): the choice of the final forecast among several candidate
solutions, taken from the studies (decided by the user on 2026-12-25, decision 13).

A study config (configs/final_v4.toml) names the members (as in the combination: a saved table or a variant of a
study of stage C) and lists the candidates of each kind, the point forecast and the quantiles, from the simplest to
the most elaborate (fewer models live, fewer steps). A candidate is one member alone or a combination of members,
online over the two years of C5 as in D1 (spotforecast.combination; the settings chosen online on the grid of the
study): for the point forecast BOA on the absolute error, for the quantiles BOA on the CRPS ("boa_crps"), CRPS
learning or equal weights. A quantile candidate can take its outermost levels from one member (`tails`): the member
that had the lowest pinball loss at those levels in the warm-up year, so the choice is made before the validation year.
Such a candidate is decided by the criterion of the task of the outermost levels (`decide_by = "tails"`, decided on
2026-12-24): the CRPS must not get significantly worse, the pinball loss at 0.99 must fall and at 0.01 must not rise.
A point candidate can split the hours between two forecasts (`split`, 2026-12-25): one member in the hours in which
the quantiles chosen here reach an extreme price (the quantile of level `above.level` above `above.price`, or of
`below.level` below `below.price`), the combination in all other hours. With the levels 0.99 and 0.05 and the prices
250 and 0 €/MWh these are the hours in which a spike is more likely than 1 % or a negative price more likely than 5 %
(the distribution function of D3 meets the quantiles at their levels): the member that stays closest to the extreme
prices forecasts them, the combination the rest, where its errors partly cancel. So the quantiles are chosen first.

The decision: each candidate replaces the choice before it (at first the first candidate) if it is better on the main
measure (MAE, CRPS) on the validation year and significantly so (one-sided Diebold-Mariano, p < alpha); otherwise
the simpler one wins the tie. A point forecast must in addition not get significantly worse on the extreme prices
(`extreme_guard`, decision 14 of the user, 2026-12-25), neither against the choice before it nor against the first
candidate: the change of the MAE on the hours of a spike and on the hours of a negative price, each with a 95 %
interval from a bootstrap over the days, must not lie above zero as a whole. The size of the error decides, not the
hits: whether a spike counts as hit depends on a sharp threshold that a forecast of 245 or 255 €/MWh falls on either
side of, so hits and false alarms are only reported. Reported for every candidate: the metrics of the rules per quarter, the gain and the DM
test against the choice before it and against the first candidate, and the second criterion with its flags against
both (a step-by-step chain could hide a loss that adds up), which are shown to the user: for the point forecast the extreme hours and the false alarms, for the quantiles the pinball
loss at 0.01 and 0.99 (flagged when more than `tail_tolerance` above the choice) and the shares beyond the 1 % and 99 %
quantiles. The forecasts go to logs/backtest/<study>/<kind>_<candidate>.csv, the metrics to logs/<study>.csv.
"""
import time

import numpy as np
import pandas as pd

from spotforecast.backtest import NEGATIVE, OUTPUT_DIR, QUANTILES, SPIKE, metrics
from spotforecast.combination import combine, equal, grid
from spotforecast.config import PROJECT_ROOT
from spotforecast.studies.combination import HOURS, load_forecast
from spotforecast.studies.comparison import better_quarters, more_accurate
from spotforecast.studies.selection import REPORTED, spike_flags
from spotforecast.studies.variants import PROBABILISTIC, Study, quarterly

LEVELS = list(QUANTILES)
COLUMNS = [f"q{_l:g}" for _l in LEVELS]
MEASURES = {"point": "MAE", "quantiles": "CRPS"}


def pinball(quantile: np.ndarray, y: np.ndarray, level: float) -> float:
    diff = y - quantile
    return float(np.maximum(level * diff, (level - 1.0) * diff).mean())


def tail_flags(before: dict, after: dict, tolerance: float) -> str:
    """The second criterion of the quantiles: the pinball loss at 0.01 and 0.99 more than tolerance (a share) higher."""
    flags = []
    for key in ("pinball 0.01", "pinball 0.99"):
        change = after[key] / before[key] - 1.0
        if change > tolerance:
            flags.append(f"{key} {100 * change:+.0f} %")
    return ", ".join(flags)


def extreme_change(before: pd.DataFrame, after: pd.DataFrame, draws: int=2000, seed: int=0) -> dict:
    """The change of the MAE of the point forecast from before to after on the hours of a spike (above SPIKE) and of a
    negative price (below NEGATIVE): {event: (change, low, high)}, with the 95 % interval of a bootstrap over the days
    (the hours of a day are drawn together, as their errors are correlated). Both tables cover the same hours."""
    actual = before["actual"].to_numpy(np.float64)
    change = (np.abs(after["pred"].to_numpy(np.float64) - actual)
              - np.abs(before["pred"].to_numpy(np.float64) - actual)).reshape(-1, HOURS)
    y, rng, result = actual.reshape(-1, HOURS), np.random.default_rng(seed), {}
    for event, hours in (("spike", y > SPIKE), ("negative", y < NEGATIVE)):
        days = hours.any(axis=1)
        if not days.any():
            result[event] = (np.nan, np.nan, np.nan)
            continue
        sums, counts = np.where(hours, change, 0.0).sum(axis=1)[days], hours.sum(axis=1)[days]
        pick = rng.integers(0, len(sums), size=(draws, len(sums)))
        drawn = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
        result[event] = (float(sums.sum() / counts.sum()), *map(float, np.percentile(drawn, [2.5, 97.5])))
    return result


def worse_on_extremes(before: pd.DataFrame, after: pd.DataFrame, against: str) -> str:
    """The extreme prices on which after is significantly worse than before (the whole interval above zero)."""
    worse = [f"{event} MAE {c:+.1f} [{low:+.1f}, {high:+.1f}] against {against}"
             for event, (c, low, high) in extreme_change(before, after).items() if low > 0]
    return ", ".join(worse)


class FinalSelection:
    def __init__(self, name: str, study: dict):
        self.name, self.study = name, study
        self.start, self.evaluate, self.end = study["start"], study["evaluate"], study["end"]
        self.folder = OUTPUT_DIR / name
        self.results_path = PROJECT_ROOT / "logs" / f"{name}.csv"
        self.studies: dict[str, Study] = {}
        self.members: dict[str, dict[str, pd.DataFrame]] = {}
        self.notes: dict[str, str] = {}
        self.chosen: dict[str, str] = {}             # the candidate chosen per kind
        self.choice: dict[str, pd.DataFrame] = {}    # its forecast table (both years)
        self.started = time.time()

    def load(self):
        first = None
        for kind in MEASURES:
            self.members[kind] = {}
            for name, spec in self.study["members"][kind].items():
                table = load_forecast(spec, self.start, self.end, self.studies)
                if first is None:
                    first = (name, table)
                same = (len(table) == len(first[1])
                        and (table["day"].to_numpy() == first[1]["day"].to_numpy()).all()
                        and (table["hour"].to_numpy() == first[1]["hour"].to_numpy()).all()
                        and np.allclose(table["actual"].to_numpy(), first[1]["actual"].to_numpy()))
                if not same:
                    raise ValueError(f"the member {name} does not forecast the same hours and prices as {first[0]}")
                self.members[kind][name] = table
                print(f"  member {name}: {table['day'].nunique()} days from {table['day'].min().date()}", flush=True)
        base = first[1]
        self.base = base[["day", "hour", "actual", "naive"]].copy()
        self.days = pd.DatetimeIndex(pd.unique(pd.to_datetime(base["day"])))
        self.y = base["actual"].to_numpy(np.float64).reshape(len(self.days), HOURS)

    def stack(self, kind: str, names: list[str]) -> np.ndarray:
        columns = ["pred"] if kind == "point" else COLUMNS
        return np.stack([self.members[kind][_n][columns].to_numpy(np.float64).reshape(len(self.days), HOURS,
                                                                                         len(columns))
                         for _n in names], axis=-1)

    def table(self, point: np.ndarray=None, quantiles: np.ndarray=None) -> pd.DataFrame:
        table = self.base.copy()
        if quantiles is not None:
            for i, column in enumerate(COLUMNS):
                table[column] = quantiles[..., i].reshape(-1)
        table["pred"] = (point if point is not None else quantiles[..., LEVELS.index(0.5)]).reshape(-1)
        return table

    def candidate(self, kind: str, spec: dict) -> pd.DataFrame:
        names = spec["members"]
        if len(names) == 1 and "tails" not in spec:
            member = self.members[kind][names[0]]
            columns = ["pred"] if kind == "point" else [*COLUMNS, "pred"]
            return pd.concat([self.base, member[columns]], axis=1)
        X = self.stack(kind, names)
        if kind == "point":
            forecast = combine(X, self.y, [0.5], grid(self.study["grid"]["point"])).forecast
            if "split" in spec:
                forecast = self.split(spec, forecast)
            return self.table(point=forecast)
        method = spec.get("method", "boa_crps")
        if len(names) == 1 or method == "equal":
            forecast = equal(X)  # one member: the member itself
        else:
            settings = {**self.study["grid"][method], "levels_mode": ["shared" if method == "boa_crps" else "each"]}
            forecast = combine(X, self.y, LEVELS, grid(settings)).forecast
        if "tails" in spec:
            forecast = self.tails(spec, forecast, X, names)
        return self.table(quantiles=forecast)

    def split(self, spec: dict, forecast: np.ndarray) -> np.ndarray:
        """The point forecast of spec["split"]["member"] in the hours in which the chosen quantiles reach an extreme
        price, the combination (days, hours) in the others."""
        rule, quantiles = spec["split"], self.choice["quantiles"]
        extreme = ((quantiles[f"q{rule['above']['level']:g}"].to_numpy() > rule["above"]["price"])
                   | (quantiles[f"q{rule['below']['level']:g}"].to_numpy() < rule["below"]["price"]))
        member = self.members["point"][rule["member"]]["pred"].to_numpy(np.float64)
        self.notes[spec["name"]] = (f"{rule['member']} in {100 * extreme.mean():.1f} % of the hours (quantiles of "
                                    f"{self.chosen['quantiles']})")
        return np.where(extreme, member, forecast.reshape(-1)).reshape(forecast.shape)

    def tails(self, spec: dict, forecast: np.ndarray, X: np.ndarray, names: list[str]) -> np.ndarray:
        """The levels of spec["tails"]["levels"] from the member with the lowest pinball loss there in the warm-up
        year (or from spec["tails"]["member"]), the quantiles sorted again."""
        warm = np.asarray(self.days < pd.Timestamp(self.evaluate))
        forecast = forecast.copy()
        chosen = []
        for level in spec["tails"]["levels"]:
            i = LEVELS.index(level)
            if "member" in spec["tails"]:
                k = names.index(spec["tails"]["member"])
            else:
                k = int(np.argmin([pinball(X[warm, :, i, _k], self.y[warm], level) for _k in range(len(names))]))
            forecast[:, :, i] = X[:, :, i, k]
            chosen.append(f"q{level:g} from {names[k]}")
        self.notes[spec["name"]] = "; ".join(chosen)
        return np.sort(forecast, axis=2)

    def scored(self, table: pd.DataFrame) -> pd.DataFrame:
        return table[pd.to_datetime(table["day"]) >= pd.Timestamp(self.evaluate)].reset_index(drop=True)

    def values(self, table: pd.DataFrame, kind: str) -> dict:
        found = metrics(table)
        row = {_k: found.get(_k, np.nan) for _k in REPORTED}
        y, error = table["actual"].to_numpy(), np.abs(table["pred"].to_numpy() - table["actual"].to_numpy())
        row["spike MAE"] = float(error[y > SPIKE].mean()) if (y > SPIKE).any() else np.nan
        row["negative MAE"] = float(error[y < NEGATIVE].mean()) if (y < NEGATIVE).any() else np.nan
        if kind == "quantiles":
            row.update({_k: found.get(_k, np.nan) for _k in PROBABILISTIC})
            y = table["actual"].to_numpy()
            row["beyond q0.01"] = float((y < table["q0.01"].to_numpy()).mean())
            row["beyond q0.99"] = float((y > table["q0.99"].to_numpy()).mean())
        measure = MEASURES[kind]
        row.update({f"{measure} {_q}": _v for _q, _v in quarterly(table, measure).items()})
        return row

    def decide(self, kind: str, tables: dict[str, pd.DataFrame]) -> list[dict]:
        measure, alpha = MEASURES[kind], self.study.get("alpha", 0.05)
        names = list(tables)
        scored = {_n: self.scored(_t) for _n, _t in tables.items()}
        values = {_n: self.values(scored[_n], kind) for _n in names}
        rows, chosen, first = [], names[0], names[0]
        for name in names:
            row = {"kind": kind, "candidate": name, "members": " ".join(self.spec(kind, name)["members"]),
                   **values[name]}
            if name != first:
                flag = lambda before, after: (spike_flags(before, after) if kind == "point" else
                                              tail_flags(before, after, self.study.get("tail_tolerance", 0.05)))
                row.update({"gain on first": values[first][measure] - values[name][measure],
                            "DM p on first": more_accurate(scored[name], scored[first], measure),
                            "discuss on first": flag(values[first], values[name])})
                gain = values[chosen][measure] - values[name][measure]
                p = more_accurate(scored[name], scored[chosen], measure)
                if self.spec(kind, name).get("decide_by") == "tails":
                    # the task of the outermost levels (decided 2026-12-24): the CRPS must not get significantly
                    # worse, the pinball loss at 0.99 must fall and at 0.01 must not rise
                    worse = more_accurate(scored[chosen], scored[name], measure) < alpha
                    replaces = bool(not worse and values[name]["pinball 0.99"] < values[chosen]["pinball 0.99"]
                                    and values[name]["pinball 0.01"] <= values[chosen]["pinball 0.01"])
                else:
                    replaces = bool(gain > 0 and p < alpha)
                guard = ""
                if kind == "point" and self.study.get("extreme_guard", False):
                    # decision 14: not significantly worse on the extreme prices, against the choice before it and
                    # against the first candidate, so that small losses cannot add up along the chain
                    guard = ", ".join(_w for _w in dict.fromkeys(
                        worse_on_extremes(scored[_b], scored[name], _b) for _b in (chosen, first)) if _w)
                    replaces = replaces and not guard
                flags = flag(values[chosen], values[name])
                row.update({"against": chosen, "gain": gain,
                            "quarters better": better_quarters(scored[name], scored[chosen], measure),
                            "DM p": p, "worse on extremes": guard, "replaces": replaces, "discuss": flags})
                print(f"  {kind} {name}: {measure} {values[name][measure]:.3f}; {gain:+.3f} against {chosen}, "
                      f"DM p {p:.3f}{'; significantly worse: ' + guard if guard else ''} -> "
                      f"{'replaces it' if replaces else 'stays out'}{'; discuss: ' + flags if flags else ''}",
                      flush=True)
                if replaces:
                    chosen = name
            if name in self.notes:
                row["note"] = self.notes[name]
            rows.append(row)
        rows.append({"kind": kind, "candidate": f"choice: {chosen}"})
        print(f"  {kind}: the choice is {chosen}", flush=True)
        self.chosen[kind], self.choice[kind] = chosen, tables[chosen]
        return rows

    def spec(self, kind: str, name: str) -> dict:
        return next(_s for _s in self.study[kind] if _s["name"] == name)

    def run(self) -> pd.DataFrame:
        print(f"{self.name}: loading the members...", flush=True)
        self.load()
        self.folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for kind in ("quantiles", "point"):   # the quantiles first: a split point forecast uses the chosen ones
            tables = {}
            for spec in self.study[kind]:
                began = time.time()
                tables[spec["name"]] = self.candidate(kind, spec)
                tables[spec["name"]].to_csv(self.folder / f"{kind}_{spec['name']}.csv", index=False)
                print(f"  [{(time.time() - self.started) / 60:.0f} min] {kind} {spec['name']}: "
                      f"{time.time() - began:.0f} s", flush=True)
            rows += self.decide(kind, tables)
        results = pd.DataFrame(rows)
        results.to_csv(self.results_path, index=False)
        self.summary(results)
        return results

    def summary(self, results: pd.DataFrame):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 50)
        for kind in MEASURES:
            part = results[results["kind"] == kind].drop(columns=["kind"]).dropna(axis=1, how="all")
            print(f"\n{kind}, validation year (the combinations learn from {self.start} on), each against the choice "
                  f"before it:")
            print(part.round(3).to_string(index=False))
        print(f"\nMetrics in {self.results_path.relative_to(PROJECT_ROOT)}, forecasts in "
              f"{self.folder.relative_to(PROJECT_ROOT)}")
