"""Tests of NBEATSx: the bases, the Johnson SU output, the information set and that it learns."""
import numpy as np
import pytest
import torch
from scipy import stats

from spotforecast.backtest import QUANTILES
from spotforecast.models.nbeatsx import (NBeatsXConfig, NBeatsXModel, columns, jsu_nll, jsu_quantiles,
                                         seasonality_basis)

FEATURES = ["Spot", "forecast load", "gas price_lag12"]
TARGETS = ["Spot", "forecast load", "sunday"]


def windows(days: int, seed: int=0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    load = 50 + 10 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 3, (days + 7, 24))
    price = 20 + 1.5 * load + rng.normal(0, 2, load.shape)
    X = np.zeros((days, 168, 3), dtype=np.float32)
    Y = np.zeros((days, 24, 3), dtype=np.float32)
    for d in range(days):
        X[d, :, 0] = price[d:d + 7].reshape(-1)
        X[d, :, 1] = load[d:d + 7].reshape(-1)
        X[d, :, 2] = 30.0
        Y[d, :, 0], Y[d, :, 1] = price[d + 7], load[d + 7]
        Y[d, :, 2] = float(d % 7 == 6)
    return X, Y


def test_the_daily_profile_basis_repeats_every_24_hours():
    basis = seasonality_basis(3, np.arange(-48, 24, dtype=float))
    assert torch.allclose(basis[:, :24], basis[:, 24:48], atol=1e-5) and basis.shape == (6, 72)


def test_the_columns_split_covariates_of_day_d_from_history_features():
    cols = columns(FEATURES, TARGETS)
    assert cols.exogenous_future == [1, 2] and cols.exogenous_past == [1, None] and cols.static == [2]


def test_the_johnson_su_loss_and_quantiles_match_scipy():
    output = torch.tensor([[[1.0], [0.5], [0.3], [1.2]]])  # xi, raw scale, gamma, raw delta for one hour
    scale, delta = torch.nn.functional.softplus(torch.tensor([0.5, 1.2])) + 1e-3
    distribution = stats.johnsonsu(a=0.3, b=float(delta), loc=1.0, scale=float(scale))
    y = torch.tensor([[2.5]])
    assert np.isclose(float(jsu_nll(output, y)), -distribution.logpdf(2.5), atol=1e-5)
    quantiles = jsu_quantiles(output, (0.1, 0.5, 0.9))[0, 0].numpy()
    assert np.allclose(quantiles, distribution.ppf([0.1, 0.5, 0.9]), atol=1e-4)


@pytest.mark.parametrize("output", ["point", "quantiles", "jsu"])
def test_the_forecast_does_not_depend_on_the_price_of_day_d(output):
    X, Y = windows(60)
    config = NBeatsXConfig(units=16, max_steps=20, eval_every=10, val_days=10, output=output)
    model = NBeatsXModel(FEATURES, TARGETS, config)
    fitted = model.fit(X[:50], Y[:50])
    changed = Y[50:].copy()
    changed[:, :, 0] += 1000.0
    first, second = model.predict(fitted, X[50:], Y[50:]), model.predict(fitted, X[50:], changed)
    assert np.array_equal(first, second)
    assert first.shape == ((10, 24) if output == "point" else (10, 24, len(config.quantiles)))
    if output != "point":
        assert (np.diff(first, axis=-1) >= 0).all()  # the quantiles do not cross


def test_nbeatsx_learns_the_price_from_the_load_forecast():
    X, Y = windows(400)
    config = NBeatsXConfig(units=64, max_steps=600, eval_every=50, val_days=40, lr=3e-3, seed=1)
    model = NBeatsXModel(FEATURES, TARGETS, config)
    fitted = model.fit(X[:350], Y[:350])
    error = np.abs(model.predict(fitted, X[350:], Y[350:]) - Y[350:, :, 0]).mean()
    naive = np.abs(X[350:, -24:, 0] - Y[350:, :, 0]).mean()
    assert error < 0.5 * naive


def test_a_warm_start_continues_the_last_model():
    X, Y = windows(80)
    config = NBeatsXConfig(units=16, max_steps=40, eval_every=10, val_days=10, warm_steps=10)
    model = NBeatsXModel(FEATURES, TARGETS, config, warm_start=True)
    first = model.fit(X[:60], Y[:60])
    second = model.fit(X[:70], Y[:70])
    assert second.inputs is first.inputs and second.steps > first.steps


@pytest.mark.parametrize("settings", [{"anchor": True}, {"val_mode": "random"},
                                      {"output": "quantiles", "loss": "crps"}])
def test_the_variants_of_c3_do_not_use_the_price_of_day_d(settings):
    X, Y = windows(60)
    config = NBeatsXConfig(units=16, max_steps=20, eval_every=10, val_days=10, **settings)
    model = NBeatsXModel(FEATURES, TARGETS, config)
    fitted = model.fit(X[:50], Y[:50])
    changed = Y[50:].copy()
    changed[:, :, 0] += 1000.0
    assert np.array_equal(model.predict(fitted, X[50:], Y[50:]), model.predict(fitted, X[50:], changed))


def test_the_anchor_is_the_mean_of_day_d_minus_1_and_is_added_back():
    X, Y = windows(60)
    model = NBeatsXModel(FEATURES, TARGETS, NBeatsXConfig(units=16, max_steps=10, eval_every=10, val_days=10,
                                                          anchor=True))
    fitted = model.fit(X[:50], Y[:50])
    level = fitted.inputs.level(X[50:])
    assert np.allclose(level[:, 0], fitted.inputs.price.transform(X[50:, -24:, 0]).mean(axis=1))
    with torch.no_grad():
        output = fitted.network(*fitted.inputs(X[50:], Y[50:]))[:, 0].numpy()
    assert np.allclose(model.predict(fitted, X[50:], Y[50:]), fitted.inputs.price.inverse(output + level), atol=1e-4)
    without = NBeatsXModel(FEATURES, TARGETS, NBeatsXConfig(units=16, max_steps=10, eval_every=10, val_days=10))
    assert not without.fit(X[:50], Y[:50]).inputs.level(X[50:]).any()


def test_the_crps_loss_weights_every_level_by_its_share_of_the_unit_interval():
    from spotforecast.backtest import level_weights, pinball
    from spotforecast.models.nbeatsx import loss_per_hour
    rng = np.random.default_rng(0)
    config = NBeatsXConfig(output="quantiles", loss="crps")
    output = torch.tensor(np.sort(rng.normal(0, 1, (4, len(QUANTILES), 24)), axis=1), dtype=torch.float32)
    y = torch.tensor(rng.normal(0, 1, (4, 24)), dtype=torch.float32)
    expected = sum(_w * pinball(output[:, _k].numpy(), y.numpy(), _l)
                   for _k, (_w, _l) in enumerate(zip(level_weights(list(QUANTILES)), QUANTILES)))
    assert np.allclose(loss_per_hour(output, y, config).numpy(), expected, atol=1e-6)
    mean = loss_per_hour(output, y, NBeatsXConfig(output="quantiles")).numpy()
    assert np.allclose(mean, np.mean([pinball(output[:, _k].numpy(), y.numpy(), _l)
                                      for _k, _l in enumerate(QUANTILES)], axis=0), atol=1e-6)


def test_a_covariate_that_is_zero_half_of_the_time_stays_bounded_after_the_asinh():
    rng = np.random.default_rng(0)
    X, Y = windows(60)
    solar = np.where(np.arange(24) % 24 < 12, 0.0, rng.uniform(0, 1000, (60, 24)))  # zero at night
    Y[:, :, 1] = solar + 1.0  # the load column stands in for the solar forecast
    from spotforecast.models.nbeatsx import Inputs
    cols = columns(FEATURES, TARGETS)
    peaks = {}
    for scaling in ["asinh", "median", "price"]:
        inputs = Inputs(X, Y, cols, NBeatsXConfig(covariate_scaling=scaling))
        peaks[scaling] = float(inputs(X, Y)[1].abs().max())
    assert peaks["asinh"] < 10 < peaks["median"] and peaks["price"] == peaks["median"]  # "price": as the price, level
    with pytest.raises(ValueError):
        Inputs(X, Y, cols, NBeatsXConfig(covariate_scaling="std"))


def test_the_trend_in_backcast_lengths_stays_within_one():
    from spotforecast.models.nbeatsx import Block
    block = Block("trend", 10, 0, NBeatsXConfig(backcast=168, degree=2))
    assert float(block.basis_back.abs().max()) <= 1.0 and float(block.basis_fore[1:].abs().max()) < 1.0  # row 0: 1
    old = Block("trend", 10, 0, NBeatsXConfig(backcast=168, degree=2, trend_time="day"))
    assert np.isclose(float(old.basis_back.abs().max()), 49.0)
