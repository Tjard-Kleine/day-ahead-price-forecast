"""Tests of the comparison of the models (stage D0)."""
import numpy as np
import pandas as pd
import pytest

from spotforecast.studies.comparison import ComparisonStudy, more_accurate


def forecast_table(noise: float, seed: int, days: int=120) -> pd.DataFrame:
    """A forecast of the same prices (seed 0) with errors of the scale noise (seed)."""
    prices = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([pd.date_range("2024-04-01", periods=days), range(24)], names=["day", "hour"])
    table = index.to_frame(index=False)
    table["actual"] = 80 + 20 * np.sin(table["hour"] / 24 * 2 * np.pi) + prices.normal(0, 5, len(table))
    table["naive"] = table["actual"] + prices.normal(0, 15, len(table))
    table["pred"] = table["actual"] + np.random.default_rng(seed).normal(0, noise, len(table))
    return table


def study(tmp_path, tables: dict) -> ComparisonStudy:
    files = {}
    for name, table in tables.items():
        files[name] = tmp_path / f"{name.replace('/', '_')}.csv"
        table.to_csv(files[name], index=False)
    config = {"start": "2024-04-01", "end": "2024-08-01", "training": [["equal", "best"]], "comparisons": [
        {"name": _c, "measure": "MAE",
         "models": {_m: {"file": str(files[f"{_c}/{_m}"])} for _m in ("a", "b")}} for _c in ("equal", "best")]}
    result = ComparisonStudy("test_comparison", config)
    result.results_path = tmp_path / "results.csv"
    return result


def test_best_model_and_own_training(tmp_path):
    tables = {"equal/a": forecast_table(10, 1), "equal/b": forecast_table(14, 2),
              "best/a": forecast_table(6, 3), "best/b": forecast_table(14, 4)}
    results = study(tmp_path, tables).run().set_index(["comparison", "model"])
    assert np.isnan(results.loc[("equal", "a"), "behind"])
    assert results.loc[("equal", "b"), "against"] == "a"
    assert results.loc[("equal", "b"), "behind"] > 2
    assert results.loc[("equal", "b"), "quarters worse"] == 2   # April to July: two quarters, worse in both
    assert results.loc[("equal", "b"), "DM p"] < 0.01          # a is significantly better than b
    assert results.loc[("equal -> best", "a"), "gain"] > 2       # the own training of a helps
    assert results.loc[("equal -> best", "a"), "DM p"] < 0.01
    assert abs(results.loc[("equal -> best", "b"), "gain"]) < 1  # that of b does not
    assert (tmp_path / "results.csv").exists()


def test_tables_must_forecast_the_same_hours(tmp_path):
    tables = {"equal/a": forecast_table(10, 1), "equal/b": forecast_table(14, 2, days=119),
              "best/a": forecast_table(6, 3), "best/b": forecast_table(14, 4)}
    with pytest.raises(ValueError, match="the same hours"):
        study(tmp_path, tables).run()


def test_tables_must_have_the_same_prices(tmp_path):
    other = forecast_table(14, 2)
    other["actual"] += 1.0
    tables = {"equal/a": forecast_table(10, 1), "equal/b": other,
              "best/a": forecast_table(6, 3), "best/b": forecast_table(14, 4)}
    with pytest.raises(ValueError, match="other prices"):
        study(tmp_path, tables).run()


def test_more_accurate_is_one_sided():
    good, bad = forecast_table(5, 1), forecast_table(5, 1)
    bad["pred"] = bad["actual"] + np.random.default_rng(9).normal(0, 15, len(bad))
    assert more_accurate(good, bad, "MAE") < 0.01
    assert more_accurate(bad, good, "MAE") > 0.99
