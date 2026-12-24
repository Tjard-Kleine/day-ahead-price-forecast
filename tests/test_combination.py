import numpy as np
from scipy.stats import norm

from spotforecast.backtest import QUANTILES
from spotforecast.combination import boa, combine, daily_crps, equal, grid, online_choice, whittaker

LEVELS = list(QUANTILES)


def test_whittaker_keeps_the_sum_and_smooths():
    assert np.allclose(whittaker(23, 0.0), np.eye(23))
    smoother = whittaker(23, 1e4)
    assert np.allclose(smoother.sum(axis=1), 1.0)
    jagged = np.where(np.arange(23) % 2 == 0, 1.0, 0.0)
    assert np.ptp(smoother @ jagged) < 0.1 * np.ptp(jagged)
    line = np.linspace(0.2, 0.8, 23)
    assert np.allclose(smoother @ line, line)  # second differences of a line are zero


def toy(days=400, hours=24, seed=0):
    rng = np.random.default_rng(seed)
    y = 50 + 10 * rng.standard_normal((days, hours))
    good = y + rng.standard_normal((days, hours))
    biased = y + 10 + rng.standard_normal((days, hours))
    return y, np.stack([biased, good], axis=-1)[:, :, None, :]


def test_boa_weights_are_convex_and_find_the_better_member():
    y, X = toy()
    result = boa(X, y, [0.5], hours="shared")
    assert (result.weights >= 0).all() and np.allclose(result.weights.sum(axis=-1), 1.0)
    assert np.allclose(result.weights[0], 0.5)  # equal weights before the first day
    assert result.weights[-1, 0, 0, 1] > 0.95
    late = slice(200, None)
    mae = lambda f: np.abs(f[late] - y[late]).mean()
    assert mae(result.forecast[:, :, 0]) < mae(equal(X)[:, :, 0])
    assert mae(result.forecast[:, :, 0]) < 1.2 * mae(X[:, :, 0, 1])


def test_boa_does_not_look_ahead():
    y, X = toy(days=60)
    base = boa(X, y, [0.5]).forecast
    changed = y.copy()
    changed[30:] += 500.0  # the prices from day 30 on change: the forecasts up to day 30 must not
    other = boa(X, changed, [0.5]).forecast
    assert np.allclose(base[:31], other[:31])
    assert not np.allclose(base[31:], other[31:])


def test_crps_learning_takes_tails_and_centre_from_different_members():
    # the price is N(0, 1); member "narrow" has the right median and too narrow quantiles, member "shifted" the
    # right width and a shifted centre: the centre should come from narrow, the outer levels more from shifted
    rng = np.random.default_rng(1)
    days, hours = 600, 24
    y = rng.standard_normal((days, hours))
    z = norm.ppf(LEVELS)
    narrow = np.broadcast_to(0.2 * z, (days, hours, len(LEVELS)))
    shifted = np.broadcast_to(z + 0.6, (days, hours, len(LEVELS)))
    X = np.stack([narrow, shifted], axis=-1)
    result = boa(X, y, LEVELS, levels_mode="each", smoothing=10.0, hours="shared")
    final = result.weights[-1, 0]  # (levels, members)
    median, low = LEVELS.index(0.5), LEVELS.index(0.01)
    assert final[median, 0] > 0.7
    assert final[low, 1] > final[median, 1] + 0.3
    late = slice(300, None)
    assert daily_crps(result.forecast[late], y[late], LEVELS).mean() < \
        daily_crps(equal(X)[late], y[late], LEVELS).mean()
    assert (np.diff(result.forecast, axis=2) >= 0).all()  # sorted: no crossing


def test_daily_crps_of_the_median_is_the_absolute_error():
    rng = np.random.default_rng(2)
    y, f = rng.standard_normal((5, 24)), rng.standard_normal((5, 24, 1))
    assert np.allclose(daily_crps(f, y, [0.5]), np.abs(f[..., 0] - y).mean(axis=1))


def test_online_choice_uses_only_the_days_before():
    losses = np.array([[1.0, 1.0, 5.0, 5.0], [2.0, 0.5, 0.1, 0.1]])
    # day 0: nothing before -> 0; day 1: 1 against 2 -> 0; day 2: 2 against 2.5 -> 0; day 3: 7 against 2.6 -> 1
    assert list(online_choice(losses)) == [0, 0, 0, 1]


def test_grid_smooths_only_weights_per_level():
    settings = grid({"levels_mode": ["shared", "each"], "smoothing": [0.0, 10.0], "forget": [0.0, 0.01]})
    assert len(settings) == 2 + 4
    assert all(_s["smoothing"] == 0.0 for _s in settings if _s["levels_mode"] == "shared")


def test_combine_follows_the_settings_chosen_each_day():
    y, X = toy(days=80)
    settings = grid({"hours": ["shared", "each"], "forget": [0.0, 0.05]})
    result = combine(X, y, [0.5], settings)
    runs = [boa(X, y, [0.5], **_s).forecast for _s in settings]
    for d in (0, 40, 79):
        assert np.allclose(result.forecast[d], runs[result.choice[d]][d])
    assert np.allclose(result.weights.sum(axis=-1), 1.0)
