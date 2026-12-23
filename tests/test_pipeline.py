"""Tests that guard the pipeline against leakage: a forecast may only use what is known at 12:00 on the day before.

The tests at the end need the dataset in data/raw/ and are skipped without it.

    python -m pytest tests
"""
import contextlib
import io
import os

import numpy as np
import pandas as pd
import pytest

from spotforecast.config import PROJECT_ROOT, load_config
from spotforecast.data.dataset import EnergyDataset, fit_trimmed_scaler, load_datasets
from spotforecast.data.features import (NEIGHBOUR_FORECASTS, add_columns_, get_calendar_features, neighbours_residual_load,
                                        source_columns, with_derived_features)
from spotforecast.data.fuel import FUEL_PRICES, check_coverage, hourly
from spotforecast.data.smard import EARLY_PRICES, MEASURED, NEIGHBOUR_PRICES, cache_is_final
from spotforecast.backtest import diebold_mariano


def test_window_history_ends_right_before_its_targets():
    rows = np.arange(100, dtype=np.float32)[:, None]
    ds = EnergyDataset(rows, rows, window=10, horizon=5, target_starts=[10, 30, 97])
    assert len(ds) == 2  # the targets starting at row 97 do not fit into the data
    for i in range(len(ds)):
        x, y = ds[i]
        assert x[-1, 0] + 1 == y[0, 0]
        assert len(x) == 10 and len(y) == 5


def test_scaler_uses_only_the_training_rows():
    data = pd.DataFrame({"a": np.random.default_rng(1).normal(50, 10, 300)})
    train_map = pd.Series(np.arange(300) < 200)
    scaler = fit_trimmed_scaler(data, ["a"], train_map)
    data.loc[200:, "a"] = 1e6  # extreme values after the training rows must not change the scaling
    assert np.allclose(fit_trimmed_scaler(data, ["a"], train_map).scale_, scaler.scale_)
    assert np.allclose(fit_trimmed_scaler(data, ["a"], train_map).mean_, scaler.mean_)


def test_calendar_columns_are_not_scaled():
    data = pd.DataFrame({"saturday": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] * 10})
    scaler = fit_trimmed_scaler(data, ["saturday"], pd.Series([True] * 70))
    assert scaler.mean_[0] == 0 and scaler.scale_[0] == 1


def test_lag_columns_hold_earlier_values():
    data = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=48, freq="h"), "natural gas": np.arange(48.0)})
    add_columns_(data, ["natural gas_lag12"], "Date")
    assert (data["natural gas_lag12"].iloc[12:].to_numpy() == np.arange(36.0)).all()
    assert (data["natural gas_lag12"].iloc[:12] == 0).all()  # no earlier value, the first one is repeated


def test_calendar_features():
    dates = pd.Series(pd.to_datetime(["2024-10-03 12:00", "2024-11-01 12:00", "2024-11-16 12:00", "2024-11-17 12:00",
                                      "2024-11-19 12:00", "2024-12-24 12:00"]).tz_localize("Europe/Berlin"))
    calendar = get_calendar_features(dates)
    assert calendar["holiday"].round(2).tolist() == [1.0, 0.57, 0.0, 0.0, 0.0, 1.0]  # All Saints' Day: 5 of 16 states
    assert calendar["saturday"].tolist() == [0, 0, 1, 0, 0, 0]
    assert calendar["sunday"].tolist() == [0, 0, 0, 1, 0, 0]


def test_derived_features_need_their_sources():
    assert with_derived_features(["Spot", "solar", "solar capacity"])[-2:] == ["Spot_roll_168", "solar_util"]
    # without the measured solar generation, its utilization would leak it into a realistic model
    assert with_derived_features(["Spot", "forecast solar"]) == ["Spot", "forecast solar", "Spot_roll_168"]


# residual load: computed from measured values; the marginal costs: from fuel prices
MEASURED_OR_FUEL = set(MEASURED) | set(FUEL_PRICES) | {"residual load", "gas marginal cost", "lignite marginal cost"}
# prices of day D from the auction of the German price; the Swiss auction ends an hour before the forecast
AUCTION_OF_DAY_D = set(NEIGHBOUR_PRICES) - set(EARLY_PRICES)


def test_only_the_swiss_price_of_day_d_is_known_at_noon():
    assert AUCTION_OF_DAY_D == set(NEIGHBOUR_PRICES) - {"price CH"}


@pytest.mark.parametrize("name", ["lstm_v3", "lgbm_v3", "lear_benchmark", "lgbm_b1", "lear_b1"])
def test_a_model_uses_only_what_is_known_at_noon_before_the_day(name):
    config = load_config(name)
    assert not MEASURED_OR_FUEL & set(config["features"]), "measured values must be shifted, e.g. <column>_lag12"
    assert not (MEASURED_OR_FUEL | AUCTION_OF_DAY_D) & set(config["targets"][1:]), \
        "no inputs of day D from the auction"


@pytest.mark.parametrize("name", ["feature_selection_v4"])
def test_the_feature_groups_use_only_what_is_known_at_noon_before_the_day(name):
    for group in load_config(name)["groups"].values():
        assert not MEASURED_OR_FUEL & set(group["features"])
        assert not (MEASURED_OR_FUEL | AUCTION_OF_DAY_D) & set(group["future"])


def test_fuel_prices_are_known_from_the_next_day():
    daily = pd.Series([10.0, 20.0], index=pd.to_datetime(["2025-03-03", "2025-03-04"]), name="gas price")
    hours = pd.Series(pd.date_range("2025-03-04", periods=48, freq="h", tz="Europe/Berlin"))
    values = hourly(daily, hours)
    assert (values[:24] == 10).all() and (values[24:] == 20).all()


def test_fuel_prices_must_start_before_the_data():
    hours = pd.Series(pd.date_range("2025-03-04", periods=24, freq="h", tz="Europe/Berlin"))
    check_coverage(pd.Series([10.0], index=pd.to_datetime(["2025-03-03"]), name="gas price"), hours)
    with pytest.raises(RuntimeError):  # e.g. a download that returned only the last day
        check_coverage(pd.Series([10.0], index=pd.to_datetime(["2025-03-04"]), name="gas price"), hours)


def test_a_fuel_price_that_stopped_long_before_the_end_is_not_carried_forward():
    hours = pd.Series(pd.date_range("2025-03-04", "2025-03-20", freq="h", tz="Europe/Berlin"))
    days = pd.to_datetime(["2025-03-03", "2025-03-10"])
    check_coverage(pd.Series([10.0, 11.0], index=days, name="CO2 price"), hours)  # auction break: allowed
    with pytest.raises(RuntimeError):
        check_coverage(pd.Series([10.0, 11.0], index=days, name="gas price"), hours)


def test_a_cached_smard_week_is_fetched_again_until_it_is_final(tmp_path):
    week = int(pd.Timestamp("2026-10-26", tz="Europe/Berlin").timestamp() * 1000)
    cache = tmp_path / "week.json"
    cache.write_text("{}")
    fetched = lambda day: os.utime(cache, (pd.Timestamp(day, tz="Europe/Berlin").timestamp(),) * 2)
    fetched("2026-10-29")  # during the week: its last days were not published yet
    assert not cache_is_final(cache, week, "hour")
    fetched("2026-11-20")  # two weeks after its end
    assert cache_is_final(cache, week, "hour")
    fetched("2026-10-29")
    assert cache_is_final(cache, week, "year")  # coarser chunks only refresh the newest one


def test_a_config_extends_its_base():
    config = load_config("data_v3")
    assert config["path"][1] == "data/raw/fuel.parquet"
    assert config["preprocessing"]["resolution_map"]["Spot"] == "hour"  # from configs/data_smard.toml
    assert config["preprocessing"]["resolution_map"]["gas price"] == "day"


def test_the_corrected_load_forecast_uses_only_errors_known_at_noon_before_the_day():
    hours = pd.date_range("2024-01-01", periods=24 * 12, freq="h")
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"Date": hours, "forecast load": 50000 + rng.normal(0, 1000, len(hours))})
    data["conso"] = data["forecast load"] + 500.0  # the operators forecast 500 MW too low
    add_columns_(data, ["corrected forecast load"], "Date")
    day = (data["Date"] >= "2024-01-10") & (data["Date"] < "2024-01-11")
    assert np.allclose(data.loc[day, "corrected forecast load"], data.loc[day, "forecast load"] + 500.0)
    # measured load from 00:00 on D-1 on (only known until about 12:00) must not change the correction of day D
    changed = data[["Date", "forecast load", "conso"]].copy()
    changed.loc[changed["Date"] >= "2024-01-09", "conso"] += 10000.0
    add_columns_(changed, ["corrected forecast load"], "Date")
    assert np.allclose(changed.loc[day, "corrected forecast load"], data.loc[day, "corrected forecast load"])


def test_marginal_costs_and_ramps():
    data = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=3, freq="h"), "gas price": [30.0, 30.0, 40.0],
                         "CO2 price": [70.0, 70.0, 80.0], "forecast residual load": [100.0, 150.0, 120.0]})
    add_columns_(data, ["gas marginal cost_lag12", "lignite marginal cost", "forecast residual load ramp"], "Date")
    assert np.allclose(data["gas marginal cost"], [(30 + 70 * 0.202) / 0.5] * 2 + [(40 + 80 * 0.202) / 0.5])
    assert np.allclose(data["lignite marginal cost"], [70 * 1.1 + 5] * 2 + [80 * 1.1 + 5])
    assert data["forecast residual load ramp"].tolist() == [0.0, 50.0, -30.0]
    assert source_columns(["gas marginal cost_lag12", "margin"]) == \
           ["gas price", "CO2 price", "DE installed dispatchable", "DE unavailable dispatchable", "forecast residual load"]


def test_the_data_of_v4_extends_v3_with_the_new_downloads():
    config = load_config("data_v4")
    assert config["path"] == ["data/raw/smard_2026-12-20.parquet", "data/raw/fuel_2026-12-20.parquet",
                              "data/raw/entsoe_2026-12-20.parquet", "data/raw/entsoe-outages_2026-12-20.parquet"]
    resolution = config["preprocessing"]["resolution_map"]
    assert resolution["gas price"] == "day" and resolution["DE unavailable gas"] == "hour"
    assert resolution["FR installed nuclear"] == "year" and "PL forecast solar" not in resolution
    assert set(resolution) == set(config["preprocessing"]["aggregation_methods_map"])


def test_the_residual_load_of_the_neighbours_sums_what_each_zone_offers():
    columns = {f"{zone} forecast {kind}": [10.0 if kind == "load" else 1.0]
               for zone, kinds in NEIGHBOUR_FORECASTS.items() for kind in kinds}
    # NL, BE, CH and DK1: 10 - 2; CZ (no wind) and PL (no solar): 10 - 1
    assert neighbours_residual_load(pd.DataFrame(columns)).iloc[0] == 4 * 8.0 + 2 * 9.0


def test_source_columns_of_derived_features():
    assert source_columns(["Spot", "residual load", "natural gas_lag12", "saturday"]) == \
           ["Spot", "conso", "onshore wind", "offshore wind", "solar", "natural gas"]


def test_diebold_mariano_prefers_the_smaller_errors():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(90, 24))
    good, bad = y + rng.normal(scale=0.5, size=y.shape), y + rng.normal(scale=1.0, size=y.shape)
    statistic, p_value = diebold_mariano(good, bad, y)
    assert statistic < 0 and p_value < 0.01


# the data of model v3: the SMARD data of the repository and the fuel prices (python scripts/download_data.py --config
# data_v3)
DATA = load_config("data_v3")
needs_data = pytest.mark.skipif(not all((PROJECT_ROOT / _p).exists() for _p in DATA["path"]),
                                reason="the data of model v3 is not in data/raw/")


@pytest.fixture(scope="module")
def splits():
    with contextlib.redirect_stdout(io.StringIO()):
        return dict(zip(["train", "validation", "test"], load_datasets(load_config("lstm_v3"), DATA)))


@needs_data
def test_every_window_ends_before_its_forecast_day(splits):
    for ds in splits.values():
        history_end = ds.dates[ds.usable_idxs + ds.window - 1]
        starts = ds.forecast_starts()
        target_end = ds.dates[ds.usable_idxs + ds.window + ds.horizon - 1]
        assert (starts.hour == 0).all() and (history_end.hour == 23).all()
        assert ((starts - history_end) == pd.Timedelta("1h")).all()
        assert (target_end.date == starts.date).all()  # the 24 targets are the hours of one day


@needs_data
def test_splits_do_not_overlap(splits):
    preprocessing = DATA["preprocessing"]
    valid_cutoff = pd.Timestamp(preprocessing["valid_cutoff_datetime"]).tz_localize("Europe/Berlin")
    test_cutoff = pd.Timestamp(preprocessing["test_cutoff_datetime"]).tz_localize("Europe/Berlin")
    last_target = lambda ds: ds.dates[ds.usable_idxs + ds.window + ds.horizon - 1]
    assert last_target(splits["train"]).max() < valid_cutoff <= splits["validation"].forecast_starts().min()
    assert last_target(splits["validation"]).max() < test_cutoff <= splits["test"].forecast_starts().min()


@needs_data
def test_excluded_days_are_no_training_targets():
    config = dict(load_config("lstm_v3"), exclude_days=["2023-06-14"])
    with contextlib.redirect_stdout(io.StringIO()):
        train_ds, _, _ = load_datasets(config, DATA)
    days = set(train_ds.forecast_starts().strftime("%Y-%m-%d"))
    assert "2023-06-14" not in days and {"2023-06-13", "2023-06-15"} <= days


@needs_data
def test_spot_in_the_history_equals_the_target(splits):
    for ds in splits.values():
        assert (ds.features[:, 0] - ds.target[:, 0]).abs().max() < 1e-5
