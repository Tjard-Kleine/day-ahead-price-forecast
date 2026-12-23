"""Tests of the weightings of B3: the similar days use only what is known for the first forecast day, the window
average fits each window once and averages, and the study config builds every weighting."""
import numpy as np
import pandas as pd

from spotforecast.backtest import day_data, walk_forward
from spotforecast.config import load_config
from spotforecast.studies.retraining import cell_functions, similarity_weights, window_average


def frame(days: int, seed: int=0) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=24 * days, freq="h", tz="Europe/Berlin")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"Date": dates, "Spot": 80 + rng.normal(0, 5, len(dates)),
                         "gas price_lag12": np.repeat(np.linspace(20, 60, days), 24),
                         "forecast residual load": 40 + rng.normal(0, 5, len(dates))})


def data_of(df: pd.DataFrame):
    return day_data(df, ["Spot", "gas price_lag12"], ["Spot", "forecast residual load"], window=192)


def test_the_similar_days_are_the_nearest_in_the_standardized_inputs():
    df = frame(120)
    data = data_of(df)
    now = pd.Timestamp("2024-03-15")
    train = data.days[data.days < now]
    w = similarity_weights(data, ["gas price_lag12", "forecast residual load"], neighbours=10)(train, now)
    assert (w > 0).sum() == 10 and np.isclose(w.mean(), 1.0)
    # the same from the raw hours: the gas price of the last hour of D-1 and the mean residual load forecast of D
    daily = df.assign(day=df["Date"].dt.tz_localize(None).dt.normalize()).groupby("day")
    values = pd.DataFrame({"gas": daily["gas price_lag12"].last().shift(1),
                           "load": daily["forecast residual load"].mean()})
    known = values.loc[train]
    scale = (known - known.median()).abs().median() * 1.4826
    distance = np.sqrt((((known - values.loc[now]) / scale) ** 2).sum(axis=1))
    assert set(train[w > 0]) == set(distance.nsmallest(10).index)


def test_the_similar_days_use_only_the_first_forecast_day_and_the_training_days():
    df = frame(120)
    now = pd.Timestamp("2024-03-15")
    data = data_of(df)
    before = similarity_weights(data, ["gas price_lag12", "forecast residual load"], 10)(data.days[data.days < now], now)
    changed = df.copy()
    # the residual load forecast of day D is known; everything after it changes
    later = changed["Date"].dt.tz_localize(None) >= now + pd.Timedelta(days=1)
    changed.loc[later, ["Spot", "gas price_lag12", "forecast residual load"]] += 100.0
    data = data_of(changed)
    after = similarity_weights(data, ["gas price_lag12", "forecast residual load"], 10)(data.days[data.days < now], now)
    assert np.array_equal(before, after)


def test_the_window_average_fits_each_window_once_and_averages():
    sizes = []
    fit = lambda X, Y, w: sizes.append(len(X)) or float(Y[:, :, 0].mean())
    predict = lambda model, X, Y: np.full((len(X), 24), model)
    fit_windows, predict_windows = window_average(fit, predict, [5, 10, 400])
    X, Y = np.zeros((50, 48, 1)), np.arange(50, dtype=float)[:, None, None] * np.ones((50, 24, 1))
    models = fit_windows(X, Y, None)
    assert sizes == [5, 10, 50]
    expected = np.mean([np.arange(45, 50).mean(), np.arange(40, 50).mean(), np.arange(50).mean()])
    assert np.allclose(predict_windows(models, X[:2], Y[:2]), expected)


def test_the_window_average_runs_in_the_walk_forward():
    data = data_of(frame(120))
    fit = lambda X, Y, w: float(Y[:, :, 0].mean())
    predict = lambda model, X, Y: np.full((len(X), 24), model)
    table = walk_forward(data, "2024-03-01", "2024-04-01", "week", *window_average(fit, predict, [7, 14]),
                         log=lambda line: None)
    assert len(table) == 30 * 24 and table["pred"].notna().all()  # 31 March 2024 has 23 hours and is skipped


def test_the_study_config_builds_every_weighting():
    study = load_config("retraining_v4")
    config = load_config(study["config"])
    data = data_of(frame(120))
    now = pd.Timestamp("2024-03-15")
    for weighting in study["weightings"]:
        fit, predict, weights = cell_functions(weighting, config, data, seed=1)
        assert callable(fit) and callable(predict)
        if weights is not None:
            w = weights(data.days[data.days < now], now)
            assert len(w) == (data.days < now).sum() and np.isclose(w.mean(), 1.0)
