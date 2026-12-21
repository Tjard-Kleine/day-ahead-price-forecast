"""Tests of NBEATSx: the bases, the Johnson SU output, the information set and that it learns."""
import numpy as np
import pytest
import torch
from scipy import stats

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
