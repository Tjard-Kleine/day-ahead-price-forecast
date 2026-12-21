"""Tests of the yardstick of model v4: the retraining never sees the days it forecasts, and the metrics."""
import numpy as np
import pandas as pd

from spotforecast.backtest import (DayData, crps, day_data, extremes, periods, recency_weights, seasonal_naive,
                                   walk_forward)


def hourly_frame(start: str, days: int) -> pd.DataFrame:
    dates = pd.date_range(start, periods=24 * days, freq="h", tz="Europe/Berlin")
    return pd.DataFrame({"Date": dates, "Spot": np.arange(len(dates), dtype=float),
                         "forecast load": np.arange(len(dates), dtype=float) * 10})


def test_every_window_ends_right_before_its_day_and_clock_change_days_are_skipped():
    df = hourly_frame("2024-10-20", 14)  # 27 October 2024 has 25 hours
    data = day_data(df, ["Spot"], ["Spot", "forecast load"], window=168)
    assert pd.Timestamp("2024-10-27") not in data.days
    for x, y, day in zip(data.X, data.Y, data.days):
        start = df.index[df["Date"].dt.tz_localize(None) == day][0]
        assert y[0, 0] == df["Spot"][start] and x[-1, 0] == df["Spot"][start - 1]
        assert (y[:, 1] == df["forecast load"][start:start + 24]).all()


def test_periods_of_a_week_start_on_monday():
    weeks = periods(pd.Timestamp("2024-04-03"), pd.Timestamp("2024-04-20"), "week")
    assert [(_s.strftime("%m-%d"), _e.strftime("%m-%d")) for _s, _e in weeks] == \
           [("04-03", "04-08"), ("04-08", "04-15"), ("04-15", "04-20")]
    assert len(periods(pd.Timestamp("2024-04-01"), pd.Timestamp("2024-05-01"), "day")) == 30


def test_the_model_of_a_period_is_trained_only_on_the_days_before_it():
    days = pd.date_range("2024-01-01", periods=60, freq="D")
    X = np.arange(60, dtype=np.float32)[:, None, None] * np.ones((1, 168, 1), dtype=np.float32)
    Y = np.arange(60, dtype=np.float32)[:, None, None] * np.ones((1, 24, 1), dtype=np.float32)
    data = DayData(X, Y, days, ["Spot"], ["Spot"])
    seen = []
    fit = lambda X_train, Y_train, w: (seen.append(Y_train[:, 0, 0].max()), Y_train[:, 0, 0].max())[1]
    predict = lambda last, X_test, Y_test: np.full(Y_test.shape[:2], last)
    table = walk_forward(data, "2024-02-01", "2024-03-01", "week", fit, predict, log=lambda line: None)
    first_days = [pd.Timestamp(_d) for _d in ["2024-02-01", "2024-02-05", "2024-02-12", "2024-02-19", "2024-02-26"]]
    assert seen == [float((_d - days[0]).days - 1) for _d in first_days]
    assert set(table["day"]) == set(pd.date_range("2024-02-01", "2024-02-29"))


def test_the_seasonal_naive_forecast_repeats_d_minus_7_on_monday_and_the_weekend():
    days = pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-06"])  # Monday, Tuesday, Saturday
    X = np.zeros((3, 168, 1), dtype=np.float32)
    X[:, -24:, 0], X[:, -168:-144, 0] = 1.0, 7.0  # D-1 and D-7
    naive = seasonal_naive(DayData(X, np.zeros((3, 24, 1)), pd.DatetimeIndex(days), ["Spot"], ["Spot"]))
    assert naive[:, 0].tolist() == [7.0, 1.0, 7.0]


def test_recency_weights_halve_after_their_half_life():
    days = pd.DatetimeIndex([pd.Timestamp("2024-01-01") - pd.Timedelta(days=d) for d in [0, 253]])
    weights = recency_weights(days, pd.Timestamp("2024-01-01"), memory_years=1.0)
    assert np.isclose(weights.mean(), 1.0)
    assert np.isclose(weights[1] / weights[0], 0.5, atol=0.01)  # (1 - 1/365.25)^253 is about one half


def test_extremes_count_hits_and_false_alarms():
    table = pd.DataFrame({"actual": [300.0, 300.0, 100.0, -10.0, 50.0], "pred": [260.0, 200.0, 280.0, -5.0, -1.0]})
    result = extremes(table)
    assert (result["spikes"], result["spikes hit"], result["spike false alarms"]) == (2, 1, 1)
    assert (result["negative"], result["negative hit"], result["negative false alarms"]) == (1, 1, 1)
    assert np.isclose(result["extreme MAE"], (40 + 100 + 5) / 3)


def test_the_crps_of_equal_quantiles_is_the_absolute_error():
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    table = pd.DataFrame({"actual": [10.0, 20.0], **{f"q{_l:g}": [12.0, 15.0] for _l in levels}})
    assert np.isclose(crps(table), (2 + 5) / 2)
