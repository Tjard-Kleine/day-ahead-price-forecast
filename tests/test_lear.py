"""Tests of LEAR: its inputs are those of the benchmark and only known ones, and it learns a linear relation."""
import numpy as np

from spotforecast.models.lear import Invariant, columns, day_inputs, fit_lear, predict_lear

FEATURES = ["Spot", "forecast load", "Spot_roll_168"]
TARGETS = ["Spot", "forecast load", "monday", "sunday"]


def windows(days: int, seed: int=0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(50, 20, (days, 168, 3)).astype(np.float32)
    Y = rng.normal(50, 20, (days, 24, 4)).astype(np.float32)
    Y[:, :, 2:] = rng.integers(0, 2, (days, 1, 2))  # the calendar is the same for every hour of a day
    return X, Y


def test_the_inputs_are_the_prices_of_d1_d2_d3_d7_the_forecasts_of_d_d1_d7_and_the_calendar():
    X, Y = windows(3)
    cols = columns(FEATURES, TARGETS)
    inputs, calendar = day_inputs(X, Y, cols)
    assert inputs.shape == (3, 24 * 4 + 24 * 3) and calendar.shape == (3, 2)
    assert (inputs[:, :24] == X[:, -24:, 0]).all()  # D-1
    assert (inputs[:, 72:96] == X[:, -168:-144, 0]).all()  # D-7
    assert (inputs[:, 96:120] == Y[:, :, 1]).all()  # the load forecast of day D
    assert (inputs[:, 120:144] == X[:, -24:, 1]).all() and (inputs[:, 144:] == X[:, -168:-144, 1]).all()
    # the price of day D is never an input
    assert not any(np.array_equal(inputs[:, i:i + 24], Y[:, :, 0]) for i in range(0, inputs.shape[1] - 23))


def test_the_invariant_transformation_is_reversed():
    data = np.random.default_rng(1).standard_t(2, (500, 3)) * 30 + 60
    transform = Invariant(data)
    assert np.allclose(transform.inverse(transform.transform(data)), data)


def test_lear_learns_a_linear_relation_to_the_load_forecast():
    X, Y = windows(400)
    Y[:, :, 0] = 20 + 0.8 * Y[:, :, 1] + np.random.default_rng(2).normal(0, 1, (400, 24))
    cols = columns(FEATURES, TARGETS)
    models = fit_lear(X[:300], Y[:300], cols, windows=[56, 300], transform="none")
    pred = predict_lear(models, X[300:], Y[300:], cols)
    assert np.abs(pred - Y[300:, :, 0]).mean() < 1.5
