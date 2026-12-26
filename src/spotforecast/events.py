"""Probabilities of price events from quantile forecasts (phase 4, ROADMAP.md, section "Model v4", D3): a price above
SPIKE (250 EUR/MWh) or below NEGATIVE (0 EUR/MWh) in an hour of day D.

The quantiles q_1 <= ... <= q_L at the levels tau_1 < ... < tau_L give the distribution function F at L points,
F(q_l) = tau_l. Between them F is interpolated linearly. Beyond the outermost quantiles it gets an exponential tail
through the two outermost points: above q_L

    P(Y > x) = (1 - tau_L) * exp(-(x - q_L) / s),   s = (q_L - q_{L-1}) / log((1 - tau_{L-1}) / (1 - tau_L)),

and below q_1 the mirror image. So a threshold beyond the 99 % quantile still gets a probability below 1 % that falls
with its distance, instead of 0. The event probabilities are P(Y > SPIKE) = 1 - F(SPIKE) and P(Y < NEGATIVE) =
F(NEGATIVE).

Quantiles that are good on the CRPS can still give badly calibrated probabilities for a rare event, because the CRPS
weighs all levels and an event lies in one tail. So the probabilities are recalibrated for the event (Platt scaling):
p' = sigmoid(a + b * logit(p)), with a and b fitted by logistic regression on the hours of the days before day D (the
prices of D-1 are known at 12:00 on D-1), refitted every day; as long as those days hold fewer than `min_events`
events or non-events, p stays as it is. With b = 1 and a = 0 the recalibration changes nothing; b < 1 flattens
probabilities that are too confident, a shifts them all. The frequency of an event moves from year to year (2024 had
half again as many negative hours as 2023), so the fit can use only the last `window` days; several windows run side by
side and each day takes the one with the lowest Brier score on the days before, as the combination chooses its
settings (spotforecast.combination.online_choice).

One slope b flattens all probabilities alike; when only the high ones are too confident (D3: of the hours with a
spike probability above 0.8, about 60 % had a spike), it cannot bend the top alone. The isotonic regression of the
event on p (pool adjacent violators) can: it fits any increasing map from p to the frequency. With method
"isotonic" it is fitted like the Platt scaling on the days before; with several methods each day takes the method and
window with the lowest Brier score on the days before.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from spotforecast.combination import online_choice

TINY = 1e-12


def distribution(quantiles: np.ndarray, levels: list[float], x: float) -> np.ndarray:
    """F(x) for every row of quantiles (..., levels) sorted over the levels: linear between the quantiles, exponential
    tails beyond them (module docstring)."""
    q = np.asarray(quantiles, np.float64)
    tau = np.asarray(levels, np.float64)
    below = (q <= x).sum(axis=-1)  # how many quantiles lie at or below x
    inner = np.clip(below, 1, len(tau) - 1)
    lo = np.take_along_axis(q, inner[..., None] - 1, axis=-1)[..., 0]
    hi = np.take_along_axis(q, inner[..., None], axis=-1)[..., 0]
    fraction = np.clip((x - lo) / np.maximum(hi - lo, TINY), 0.0, 1.0)
    result = tau[inner - 1] + fraction * (tau[inner] - tau[inner - 1])
    # the tails
    upper_scale = (q[..., -1] - q[..., -2]) / np.log((1 - tau[-2]) / (1 - tau[-1]))
    # the exponents are at most 0 where the tails apply; elsewhere they are cut at 0 (np.where computes both)
    upper = 1 - (1 - tau[-1]) * np.exp(np.minimum(-(x - q[..., -1]) / np.maximum(upper_scale, TINY), 0.0))
    lower_scale = (q[..., 1] - q[..., 0]) / np.log(tau[1] / tau[0])
    lower = tau[0] * np.exp(np.minimum(-(q[..., 0] - x) / np.maximum(lower_scale, TINY), 0.0))
    result = np.where(below == len(tau), upper, result)
    return np.where(below == 0, lower, result)


def event_probability(quantiles: np.ndarray, levels: list[float], above: float=None, below: float=None
                      ) -> np.ndarray:
    """P(Y > above) or P(Y < below) for every row of quantiles."""
    if (above is None) == (below is None):
        raise ValueError("give either above or below")
    return 1.0 - distribution(quantiles, levels, above) if above is not None else distribution(quantiles, levels, below)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(p: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    """a and b of the logistic regression of the event on logit(p) (maximum likelihood, a tiny ridge on b - 1 so that
    the fit stays finite when the events are separated)."""
    z, e = logit(p), event.astype(np.float64)

    def loss(theta):
        eta = theta[0] + theta[1] * z
        value = np.mean(np.logaddexp(0.0, eta) - e * eta) + 1e-6 * (theta[1] - 1) ** 2
        s = 1.0 / (1.0 + np.exp(-eta)) - e
        return value, np.array([s.mean(), (s * z).mean() + 2e-6 * (theta[1] - 1)])

    return tuple(minimize(loss, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B").x)


def recalibrate_window(p: np.ndarray, event: np.ndarray, min_events: int=10, window: int=0,
                       method: str="platt") -> np.ndarray:
    """The probabilities p (days, hours) recalibrated online: those of day d by the Platt scaling (or the isotonic
    regression) fitted on the last `window` days before d (0: all days before d)."""
    if method not in ("platt", "isotonic"):
        raise ValueError(f"Unknown method {method}")
    p, event = np.asarray(p, np.float64), np.asarray(event, bool)
    result = p.copy()
    for d in range(1, len(p)):
        first = max(0, d - window) if window else 0
        seen = event[first:d].reshape(-1)
        if seen.sum() < min_events or (~seen).sum() < min_events:
            continue
        if method == "platt":
            a, b = platt(p[first:d].reshape(-1), seen)
            result[d] = 1.0 / (1.0 + np.exp(-(a + b * logit(p[d]))))
        else:
            model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            result[d] = model.fit(p[first:d].reshape(-1), seen.astype(np.float64)).predict(p[d])
    return result


def recalibrate(p: np.ndarray, event: np.ndarray, min_events: int=10, windows: tuple=(0,),
                methods: tuple=("platt",)) -> np.ndarray:
    """recalibrate_window for every method and window; day d takes the one with the lowest Brier score on the days
    before d."""
    candidates = np.stack([recalibrate_window(p, event, min_events, _w, _m) for _m in methods for _w in windows])
    if len(candidates) == 1:
        return candidates[0]
    losses = ((candidates - np.asarray(event, np.float64)[None]) ** 2).mean(axis=-1)
    return candidates[online_choice(losses), np.arange(len(p))]


def climatology(event: np.ndarray, window: int=365) -> np.ndarray:
    """The reference forecast: the frequency of the event in the same hour over the last `window` days before d
    (days, hours); 0 on the first day."""
    event = np.asarray(event, np.float64)
    cumulative = np.vstack([np.zeros((1, event.shape[1])), np.cumsum(event, axis=0)])
    days = np.arange(len(event))
    start = np.maximum(days - window, 0)
    count = np.maximum(days - start, 1)
    return (cumulative[days] - cumulative[start]) / count[:, None]
