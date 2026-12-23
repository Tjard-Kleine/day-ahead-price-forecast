"""Tests of stage C of model v4: QRA, the quantile grid and the CRPS, the last values as LEAR inputs, LightGBM per
quantile level and the decision of spotforecast.studies.variants."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity

from spotforecast.backtest import QUANTILES, crps, level_weights, lightgbm_quantiles, pinball
from spotforecast.models.lear import columns, day_inputs
from spotforecast.models.qra import qra, quantile_regression
from spotforecast.studies.variants import Study


def exact_quantile_regression(x, y, level):
    n = len(y)
    equality = hstack([csr_matrix(np.c_[np.ones(n), x]), identity(n), -identity(n)], format="csr")
    cost = np.r_[0.0, 0.0, np.full(n, level), np.full(n, 1.0 - level)]
    return linprog(cost, A_eq=equality, b_eq=y, bounds=[(None, None)] * 2 + [(0, None)] * (2 * n),
                   method="highs").x[:2]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_quantile_regression_reaches_the_optimum_of_the_linear_program(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(80, 30, 200)
    y = 10 + 0.8 * x + rng.standard_t(2, 200) * 8
    fast = quantile_regression(x, y, [0.05, 0.5, 0.95])
    for coef, level in zip(fast, [0.05, 0.5, 0.95]):
        exact = exact_quantile_regression(x, y, level)
        loss = lambda c: pinball(c[0] + c[1] * x, y, level).sum()
        assert loss(coef) <= loss(exact) * (1 + 1e-9)


def synthetic_table(days=500, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2023-01-01", periods=days, freq="D")
    pred = rng.normal(100, 40, (days, 24))
    actual = pred + rng.normal(0, 5 + 0.1 * np.abs(pred))  # the error grows with the forecast
    return pd.DataFrame({"day": np.repeat(index, 24), "hour": np.tile(np.arange(24), days),
                         "actual": actual.reshape(-1), "naive": actual.reshape(-1), "pred": pred.reshape(-1)})


@pytest.mark.parametrize("transform", ["level", "asinh"])
def test_qra_is_calibrated_and_only_uses_days_before(transform):
    table = synthetic_table()
    levels = [0.05, 0.5, 0.95]
    result = qra(table, levels, window=300, transform=transform, start="2023-12-01")
    assert result["day"].min() == pd.Timestamp("2023-12-01") and len(result) == (500 - 334) * 24
    assert (result["q0.05"] <= result["q0.5"]).all() and (result["q0.5"] <= result["q0.95"]).all()
    assert abs((result["actual"] < result["q0.05"]).mean() - 0.05) < 0.02
    assert abs((result["actual"] < result["q0.95"]).mean() - 0.95) < 0.02
    # the price of a day and of the days after it does not change the quantiles of that day
    cut = pd.Timestamp("2024-02-01")
    changed = table.copy()
    changed.loc[changed["day"] >= cut, "actual"] += 1000.0
    again = qra(changed, levels, window=300, transform=transform, start="2023-12-01")
    until = result["day"] <= cut
    assert np.allclose(again.loc[until, "q0.5"], result.loc[until, "q0.5"])
    assert not np.allclose(again.loc[~until, "q0.5"], result.loc[~until, "q0.5"])


def test_qra_needs_a_full_window():
    with pytest.raises(ValueError):
        qra(synthetic_table(100), [0.5], window=300, start="2023-02-01")


def test_level_weights_and_the_crps_of_a_point_forecast():
    weights = level_weights(QUANTILES)
    assert np.isclose(weights.sum(), 1.0) and np.isclose(np.dot(weights, QUANTILES), 0.5)
    table = pd.DataFrame({"actual": [10.0, 20.0], **{f"q{_l:g}": [12.0, 15.0] for _l in QUANTILES}})
    assert np.isclose(crps(table), (2 + 5) / 2)


def test_lear_takes_the_last_value_of_a_history_feature():
    rng = np.random.default_rng(0)
    features, targets = ["Spot", "load", "gas"], ["Spot", "load", "monday"]
    X, Y = rng.normal(size=(5, 192, 3)), rng.normal(size=(5, 24, 3))
    base, _ = day_inputs(X, Y, columns(features, targets))
    inputs, _ = day_inputs(X, Y, columns(features, targets, ["gas"]))
    assert inputs.shape[1] == base.shape[1] + 1
    assert np.array_equal(inputs[:, :-1], base) and np.array_equal(inputs[:, -1], X[:, -1, 2])


def test_lightgbm_quantiles_are_sorted_per_level():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(100, 20, (60, 192, 2)), rng.normal(100, 20, (60, 24, 2))
    fit, predict = lightgbm_quantiles({"n_estimators": 20}, seed=1, levels=[0.1, 0.5, 0.9])
    pred = predict(fit(X[:50], Y[:50], None), X[50:], Y[50:])
    assert pred.shape == (10, 24, 3) and (np.diff(pred, axis=-1) >= 0).all()


def test_a_variant_replaces_the_choice_only_with_the_rule(tmp_path):
    days = pd.date_range("2024-04-01", "2025-03-31", freq="D")
    rng = np.random.default_rng(0)
    actual = rng.normal(100, 30, (len(days), 24))
    make = lambda error: pd.DataFrame({"day": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)),
                                       "actual": actual.reshape(-1), "naive": actual.reshape(-1) + 30,
                                       "pred": (actual + error).reshape(-1)})
    reference = make(rng.choice([-12.0, 12.0], actual.shape))
    better = make(rng.choice([-11.0, 11.0], actual.shape))
    study = Study.__new__(Study)
    study.study, study.rows = {"min_gain": 0.5, "min_better_quarters": 0, "every_seed": True}, []
    study.results_path = tmp_path / "study.csv"
    variant = {"name": "b"}
    row = study.record(variant, "point", better, [11.0, 10.9], "a", (reference, [12.0]))
    assert row["passes"] and np.isclose(row["gain"], 1.0)
    row = study.record(variant, "point", better, [11.0, 12.1], "a", (reference, [12.0]))
    assert not row["passes"]  # one seed is worse than the choice
    study.study["min_gain"] = 1.5
    assert not study.record(variant, "point", better, [11.0], "a", (reference, [12.0]))["passes"]


def test_the_hourly_crps_and_the_diebold_mariano_test_on_losses():
    from spotforecast.backtest import crps_hourly, diebold_mariano, diebold_mariano_losses
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"actual": rng.normal(50, 20, 48)})
    for level in QUANTILES:
        table[f"q{level}"] = 50 + 20 * (level - 0.5) + rng.normal(0, 1, 48)
    assert np.isclose(crps_hourly(table).mean(), crps(table))
    pred_a, pred_b, y = rng.normal(0, 1, (30, 24)), rng.normal(0, 2, (30, 24)), np.zeros((30, 24))
    assert diebold_mariano(pred_a, pred_b, y) == diebold_mariano_losses(np.abs(pred_a - y), np.abs(pred_b - y))


def test_the_screen_judges_every_variant_against_the_reference(tmp_path):
    days = pd.date_range("2024-04-01", "2025-03-31", freq="D")
    rng = np.random.default_rng(0)
    actual = rng.normal(100, 30, (len(days), 24))
    signs = rng.choice([-1.0, 1.0], actual.shape)
    make = lambda size: pd.DataFrame({"day": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)),
                                      "actual": actual.reshape(-1), "naive": actual.reshape(-1) + 30,
                                      "pred": (actual + size * signs + rng.normal(0, 1, actual.shape)).reshape(-1)})
    tables = {"reference": make(12.0), "good": make(11.0), "bad": make(13.0), "almost_as_good": make(11.2)}
    study = Study.__new__(Study)
    study.study = {"min_gain": 0.5, "min_better_quarters": 0, "every_seed": True, "screen": True,
                   "variants": [{"name": _n} for _n in tables]}
    study.rows, study.passed, study.results_path, study.folder = [], [], tmp_path / "study.csv", tmp_path
    study.start, study.load = "2024-04-01", lambda: None
    study.forecast = lambda variant: (tables[variant["name"]], None)
    chosen = study.run()
    # without the screen, almost_as_good would be judged against good and stay out
    assert chosen["point"] == "reference" and study.passed == ["good", "almost_as_good"]
    assert [_r["against"] for _r in study.rows] == [None, "reference", "reference", "reference"]


def test_an_nbeatsx_variant_takes_the_settings_of_the_model_config_and_of_the_variant():
    from types import SimpleNamespace

    from spotforecast.studies.variants import nbeatsx_model
    data = SimpleNamespace(features=["Spot", "forecast load"], targets=["Spot", "forecast load", "sunday"])
    config = {"forecast_history": 192, "nbeatsx": {"units": 16, "layers": 3}}
    model = nbeatsx_model({"nbeatsx": {"units": 32, "output": "quantiles"}}, config, data, 2)
    assert (model.config.units, model.config.layers, model.config.seed, model.config.backcast) == (32, 3, 2, 168)
    assert model.quantiles == list(QUANTILES) and not model.warm_start


def test_the_fixed_split_is_one_period():
    from spotforecast.backtest import periods
    start, end = pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01")
    assert periods(start, end, "none") == [(start, end)]


def test_every_seed_is_compared_with_the_average_single_seed_of_the_choice(tmp_path):
    days = pd.date_range("2024-04-01", "2025-03-31", freq="D")
    rng = np.random.default_rng(1)
    actual = rng.normal(100, 30, (len(days), 24))
    make = lambda size: pd.DataFrame({"day": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)),
                                      "actual": actual.reshape(-1), "naive": actual.reshape(-1) + 30,
                                      "pred": (actual + rng.choice([-size, size], actual.shape)).reshape(-1)})
    study = Study.__new__(Study)
    study.study, study.rows = {"min_gain": 0.5, "min_better_quarters": 0, "every_seed": True}, []
    study.results_path = tmp_path / "study.csv"
    # a network: the mean forecast of the reference (12.0) is much better than its single seeds (12.9 on average);
    # the seeds of the variant (12.3, 12.4) are better than those, though not better than the mean forecast
    row = study.record({"name": "b"}, "point", make(11.0), [12.3, 12.4], "a", (make(12.0), [12.8, 13.0]))
    assert row["passes"]
    assert not study.record({"name": "b"}, "point", make(11.0), [12.3, 13.1], "a", (make(12.0), [12.8, 13.0]))["passes"]
