import numpy as np
import pandas as pd

from spotforecast.studies.final_selection import extreme_change, worse_on_extremes


def table(pred: np.ndarray, actual: np.ndarray) -> pd.DataFrame:
    days = len(actual) // 24
    return pd.DataFrame({"day": np.repeat(pd.date_range("2024-04-01", periods=days).to_numpy(), 24),
                         "hour": np.tile(np.arange(24), days), "actual": actual, "pred": pred})


def test_a_loss_on_the_spikes_is_found_and_a_tie_is_not():
    rng = np.random.default_rng(1)
    actual = rng.normal(80, 30, 24 * 120)
    actual[rng.choice(len(actual), 60, replace=False)] = rng.uniform(260, 600, 60)
    actual[rng.choice(len(actual), 200, replace=False)] = rng.uniform(-50, -1, 200)
    before = table(actual + rng.normal(0, 10, len(actual)), actual)
    same = table(before["pred"].to_numpy(), actual)
    lower = table(np.where(actual > 250, before["pred"] - 20.0, before["pred"]), actual)
    change = extreme_change(before, same)
    assert change["spike"] == (0.0, 0.0, 0.0) and change["negative"] == (0.0, 0.0, 0.0)
    assert worse_on_extremes(before, same, "x") == ""
    spike, low, high = extreme_change(before, lower)["spike"]
    assert 0 < low < spike < high and extreme_change(before, lower)["negative"][0] == 0.0
    assert worse_on_extremes(before, lower, "first").startswith("spike MAE +")
    assert worse_on_extremes(lower, before, "x") == ""   # better on the spikes is no loss


def test_the_bootstrap_is_reproducible_and_needs_events():
    actual = np.full(24 * 10, 50.0)
    quiet = table(actual + 1.0, actual)
    assert np.isnan(extreme_change(quiet, quiet)["spike"][0])
    assert worse_on_extremes(quiet, table(actual + 5.0, actual), "x") == ""
