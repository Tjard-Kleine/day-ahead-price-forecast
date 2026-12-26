import numpy as np
from scipy.stats import norm

from spotforecast.backtest import QUANTILES, brier
from spotforecast.events import climatology, distribution, event_probability, platt, recalibrate

LEVELS = list(QUANTILES)
NORMAL = norm.ppf(LEVELS)[None, :]


def test_distribution_meets_the_quantiles_and_interpolates():
    for level, q in zip(LEVELS, NORMAL[0]):
        assert np.isclose(distribution(NORMAL, LEVELS, q)[0], level)
    middle = (NORMAL[0, 10] + NORMAL[0, 11]) / 2
    assert np.isclose(distribution(NORMAL, LEVELS, middle)[0], (LEVELS[10] + LEVELS[11]) / 2)
    xs = np.linspace(-5, 5, 201)
    values = np.array([distribution(NORMAL, LEVELS, _x)[0] for _x in xs])
    assert (np.diff(values) >= 0).all() and values[0] > 0 and values[-1] < 1


def test_the_tails_are_continuous_and_fall_off():
    top = NORMAL[0, -1]
    assert np.isclose(event_probability(NORMAL, LEVELS, above=top)[0], 0.01)
    assert np.isclose(event_probability(NORMAL, LEVELS, above=top + 1e-9)[0], 0.01)
    far = event_probability(NORMAL, LEVELS, above=top + 1.0)[0]
    assert 0 < far < 0.01
    # the exponential tail through q0.975 and q0.99 is roughly right for a normal distribution 3 sigma out
    assert 0.2 * norm.sf(3.0) < event_probability(NORMAL, LEVELS, above=3.0)[0] < 5 * norm.sf(3.0)
    assert np.isclose(event_probability(NORMAL, LEVELS, below=-3.0)[0],
                      event_probability(NORMAL, LEVELS, above=3.0)[0])


def test_flat_tails_give_no_probability_beyond():
    flat = np.tile(np.linspace(0, 10, len(LEVELS)), (1, 1))
    flat[0, -2:] = 10.0
    assert event_probability(flat, LEVELS, above=11.0)[0] < 1e-9


def test_platt_recovers_a_known_distortion():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.01, 0.5, 200_000)
    event = rng.uniform(size=truth.size) < truth
    z = np.log(truth / (1 - truth))
    distorted = 1 / (1 + np.exp(-(2.0 * z + 1.0)))  # too confident and too high
    a, b = platt(distorted, event)
    assert np.isclose(b, 0.5, atol=0.03) and np.isclose(a, -0.5, atol=0.05)


def test_recalibration_helps_and_does_not_look_ahead():
    rng = np.random.default_rng(1)
    truth = rng.uniform(0.0, 0.2, (300, 24))
    event = rng.uniform(size=truth.shape) < truth
    raw = np.clip(3 * truth, 0, 1)  # three times too high
    calibrated = recalibrate(raw, event)
    late = slice(100, None)
    assert brier(calibrated[late].ravel(), event[late].ravel()) < brier(raw[late].ravel(), event[late].ravel())
    changed = event.copy()
    changed[150:] = ~changed[150:]
    other = recalibrate(raw, changed)
    assert np.allclose(calibrated[:151], other[:151])


def test_climatology_uses_only_the_days_before():
    event = np.zeros((10, 24), bool)
    event[3, 5] = True
    clim = climatology(event, window=4)
    assert clim[3, 5] == 0 and np.isclose(clim[4, 5], 0.25) and np.isclose(clim[7, 5], 0.25) and clim[8, 5] == 0


def test_the_window_is_chosen_online():
    rng = np.random.default_rng(2)
    truth = np.r_[np.full(200, 0.02), np.full(200, 0.2)][:, None] * np.ones((1, 24))  # the frequency jumps
    event = rng.uniform(size=truth.shape) < truth
    raw = np.full(truth.shape, 0.05)
    every = recalibrate(raw, event, windows=(0,))
    chosen = recalibrate(raw, event, windows=(0, 30))
    late = slice(260, None)
    assert brier(chosen[late].ravel(), event[late].ravel()) < brier(every[late].ravel(), event[late].ravel())
    changed = event.copy()
    changed[300:] = ~changed[300:]
    assert np.allclose(chosen[:301], recalibrate(raw, changed, windows=(0, 30))[:301])


def test_isotonic_bends_only_the_top():
    """Probabilities right below 0.5 and too confident above: one Platt slope cannot fit both, the isotonic
    regression can, and the online choice of the method finds it."""
    rng = np.random.default_rng(5)
    days = 400
    p = rng.uniform(0.0, 1.0, size=(days, 24))
    truth = np.where(p > 0.5, 0.5 + 0.3 * (p - 0.5), p)   # above 0.5 the events are rarer than said
    event = rng.random((days, 24)) < truth
    platt_only = recalibrate(p, event, windows=(0,), methods=("platt",))
    isotonic = recalibrate(p, event, windows=(0,), methods=("isotonic",))
    chosen = recalibrate(p, event, windows=(0,), methods=("platt", "isotonic"))
    later = slice(200, None)
    top = p[later] > 0.7
    assert abs(isotonic[later][top].mean() - event[later][top].mean()) < 0.03
    assert abs(platt_only[later][top].mean() - event[later][top].mean()) > 0.03
    assert brier(isotonic[later].ravel(), event[later].ravel()) < brier(p[later].ravel(), event[later].ravel())
    assert brier(chosen[later].ravel(), event[later].ravel()) <= 1.01 * min(
        brier(platt_only[later].ravel(), event[later].ravel()), brier(isotonic[later].ravel(), event[later].ravel()))
