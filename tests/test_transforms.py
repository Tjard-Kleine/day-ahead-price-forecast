"""Tests of the target transformations of B2: the seasonal component never uses prices of the forecast day or later,
the windows line up with the rows, and every transformation comes back to EUR/MWh."""
import numpy as np
import pandas as pd

from spotforecast.backtest import day_data, walk_forward
from spotforecast.models.lear import Median
from spotforecast.studies.transforms import (ROLL, SeasonalComponent, centered_mean, first_forecasts, price_scale,
                                     trailing_mean, with_asinh)


def prices(days: int, seed: int=0) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=24 * days, freq="h", tz="Europe/Berlin")
    rng = np.random.default_rng(seed)
    hour = np.arange(len(dates))
    spot = 80 + 20 * np.sin(hour / 24 / 30) + 10 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 5, len(dates))
    return pd.DataFrame({"Date": dates, "Spot": spot, "forecast load": 50 + rng.normal(0, 1, len(dates))})


def test_the_moving_averages_shrink_their_window_at_the_ends():
    assert np.allclose(centered_mean(np.array([1.0, 2, 3, 4, 5]), 1), [1.5, 2, 3, 4, 4.5])
    values = np.random.default_rng(1).normal(size=500)
    assert np.allclose(trailing_mean(values, 168), pd.Series(values).rolling(168, min_periods=1).mean())


def remaining_day_before():
    """A model whose forecast of the remaining part is that of the same hours on D-1."""
    fit = lambda X, Y, w: None
    predict = lambda model, X, Y: X[:, -24:, 0].astype(np.float64)
    return fit, predict


def run(df: pd.DataFrame, first: dict, days: int=7) -> pd.DataFrame:
    data = day_data(df, ["Spot"], ["Spot", "forecast load"], window=192)
    fit, predict = remaining_day_before()
    return walk_forward(data, "2024-03-01", "2024-04-15", "month", fit, predict, log=lambda line: None,
                        decomposition=SeasonalComponent(days, first))


def test_the_forecast_of_a_day_does_not_change_with_the_prices_from_that_day_on():
    df = prices(150)
    first = {pd.Timestamp(_d): np.full(24, 70.0) for _d in pd.date_range("2024-03-01", "2024-04-14")}
    before = run(df, first)
    for day in ["2024-03-01", "2024-03-17", "2024-04-01", "2024-04-09"]:
        changed = df.copy()
        later = changed["Date"].dt.tz_localize(None) >= pd.Timestamp(day)
        changed.loc[later, "Spot"] += 500.0
        after = run(changed, first)
        known = pd.to_datetime(before["day"]) <= pd.Timestamp(day)
        assert np.allclose(before.loc[known, "pred"], after.loc[known, "pred"])
        assert not np.allclose(before.loc[~known, "pred"], after.loc[~known, "pred"])


def test_the_forecast_is_the_remaining_part_plus_the_component_of_the_extended_series():
    df = prices(150)
    first = {pd.Timestamp(_d): np.full(24, 70.0) + _i for _i, _d in enumerate(pd.date_range("2024-03-01", "2024-04-14"))}
    table = run(df, first, days=7)
    day = pd.Timestamp("2024-03-20")
    start = int(np.flatnonzero(df["Date"].dt.tz_localize(None) == day)[0])
    trend = centered_mean(np.r_[df["Spot"].to_numpy()[:start], first[day]], 12 * 7)
    spot = df["Spot"].to_numpy()
    expected = spot[start - 24:start] - trend[start - 24:start] + trend[start:start + 24]
    assert np.allclose(table.loc[pd.to_datetime(table["day"]) == day, "pred"], expected, atol=1e-3)


def test_the_rolling_mean_of_the_price_loses_the_same_component_as_the_price():
    df = prices(150)
    data = day_data(df, ["Spot"], ["Spot"], window=192)
    assert ROLL in data.features
    first = {pd.Timestamp(_d): np.full(24, 70.0) for _d in data.days}
    test = (data.days >= pd.Timestamp("2024-03-01")) & (data.days < pd.Timestamp("2024-03-08"))
    train = data.days < pd.Timestamp("2024-03-01")
    component = SeasonalComponent(28, first)
    for X in [component.training(data, train, test)[0], component.forecast_days(data, test)[0]]:
        roll = data.features.index(ROLL)
        assert np.allclose(X[:, -1, roll], X[:, -168:, 0].mean(axis=1), atol=1e-3)


def test_a_constant_price_is_all_component():
    df = prices(150)
    df["Spot"] = 60.0
    first = {pd.Timestamp(_d): np.full(24, 60.0) for _d in pd.date_range("2024-03-01", "2024-04-14")}
    data = day_data(df, ["Spot"], ["Spot", "forecast load"], window=192)
    zero = lambda model, X, Y: np.zeros(Y.shape[:2])
    table = walk_forward(data, "2024-03-01", "2024-04-15", "month", lambda X, Y, w: None, zero,
                         log=lambda line: None, decomposition=SeasonalComponent(56, first))
    assert np.allclose(table["pred"], 60.0)


def test_first_forecasts_are_read_per_day_and_hour():
    table = pd.DataFrame({"day": np.repeat(pd.to_datetime(["2024-03-01", "2024-03-02"]), 24),
                          "hour": np.tile(np.arange(24), 2), "pred": np.arange(48.0)})
    first = first_forecasts(table.sample(frac=1.0, random_state=0))
    assert np.allclose(first[pd.Timestamp("2024-03-02")], np.arange(24.0, 48.0))


def test_asinh_and_the_median_normalization_come_back_to_the_price():
    price = np.array([-50.0, 0.0, 40.0, 80.0, 90.0, 500.0])
    scale = price_scale(price)
    assert np.allclose(scale.inverse(scale.transform(price)), price)
    median = Median(price[:, None])
    assert np.allclose(median.inverse(median.transform(price[:, None])), price[:, None])
    df = prices(60)
    data = day_data(df, ["Spot"], ["Spot", "forecast load"], window=192)
    fit, predict = with_asinh(*remaining_day_before(), data.features)
    model = fit(data.X[:30], data.Y[:30], None)
    assert np.allclose(predict(model, data.X[30:], data.Y[30:]), data.X[30:, -24:, 0], atol=1e-3)
