"""Online combination of the forecasts of several models, the members (phase 4, ROADMAP.md, section "Model v4", D1).

Every member k gives for day d, hour h and quantile level tau a forecast X[d, h, tau, k]; a point forecast is the
level 0.5 alone. The combination is a convex combination per hour and level,

    Xtilde[d, h, tau] = sum_k w[d, h, tau, k] * X[d, h, tau, k],    w >= 0,  sum_k w = 1,

whose weights are learnt online: the weights of day d come from the prices of the days before d only. At 12:00 on
D-1 the prices of D-1 are known (they were auctioned on D-2), so the weights move after every day.

The weights come from Bernstein Online Aggregation (BOA, Wintenberger 2017) with the gradient trick, the algorithm of
CRPS learning (Berrisch and Ziel 2023). The loss at level tau is the pinball loss L_tau, which the gradient trick
replaces by its tangent at the combination: member k is scored by the linear loss g * X_k with

    g = dL_tau(x, y) / dx  at x = Xtilde,  which is  1{y < Xtilde} - tau,

and its instantaneous regret r_k = g * (Xtilde - X_k) is positive when a step towards member k would have lowered the
loss. With E_k the largest |r_k| so far, V_k the sum of r_k^2 and a learning rate per member

    eta_k = min(1 / (2 E_k), sqrt(log K / V_k)),

the regrets are summed with a penalty on their variance, R_k <- R_k + r_k - eta_k r_k^2, and

    w_k  proportional to  eta_k * exp(eta_k * R_k).

The penalty prefers a member that is better day after day to one that is better on average by large swings; the
learning rates adapt to the scale of the losses, so they need no tuning. Through the tangent the weights only see
whether the price lay above or below the combination, not by how much, which keeps one spike from moving them far.

The settings of `boa`:
- `levels`: "each" gives every level its own weights (CRPS learning: the tails can come from another member than the
  centre); "shared" one weight per member for the whole distribution, learnt on the CRPS, the tangent losses of the
  levels weighted by the share of [0, 1] they stand for (spotforecast.backtest.level_weights).
- `smoothing`: with weights per level, a Whittaker smoother over the levels with this penalty on the second
  differences of the weights, so that neighbouring quantiles do not jump (Berrisch and Ziel smooth with P-splines;
  with one basis function per level and the second differences that is the Whittaker smoother).
- `hours`: "each" gives every hour its own weights, "shared" one set for the day.
- `forget`: the regrets of the past fade by the factor 1 - forget a day (0.01: a memory of about 100 days), so the
  weights can follow a member that becomes better.

`combine` runs a grid of these settings side by side and takes for day d the one with the lowest loss on the days
before d, as Berrisch and Ziel choose the settings; so nothing is tuned on the days that are scored.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from spotforecast.backtest import level_weights

TINY = 1e-12  # a floor for E and V: a member equal to the combination has no regret


@dataclass
class Combination:
    forecast: np.ndarray  # (days, hours, levels), sorted over the levels so that the quantiles do not cross
    weights: np.ndarray   # (days, hours, levels, members): the weights each day was combined with
    choice: np.ndarray    # (days,): the index of the settings in the grid of combine (0 for boa)
    settings: list


def whittaker(n: int, penalty: float) -> np.ndarray:
    """The smoother matrix (I + penalty * D'D)^-1 with D the second differences of n values. Its rows sum to one
    (D maps constants to zero), so weights that sum to one over the members still do after smoothing."""
    if penalty <= 0 or n < 3:
        return np.eye(n)
    second = np.diff(np.eye(n), n=2, axis=0)
    return np.linalg.inv(np.eye(n) + penalty * second.T @ second)


def boa(X: np.ndarray, y: np.ndarray, levels: list[float], levels_mode: str="each", smoothing: float=0.0,
        hours: str="each", forget: float=0.0, keep_weights: bool=True) -> Combination:
    """The online combination of the members X (days, hours, levels, members) for the prices y (days, hours): BOA
    with the gradient trick, starting from equal weights (module docstring). Without keep_weights the weights of the
    days are not kept (weights is None), which saves memory on a grid."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    n_days, n_hours, n_levels, n_members = X.shape
    tau = np.asarray(levels, np.float64)
    if levels_mode not in ("each", "shared") or hours not in ("each", "shared"):
        raise ValueError(f"levels_mode and hours are 'each' or 'shared', not {levels_mode!r} and {hours!r}")
    shape = (n_hours if hours == "each" else 1, n_levels if levels_mode == "each" else 1, n_members)
    regret, variance, scale = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    w = np.full(shape, 1.0 / n_members)
    smoother = whittaker(n_levels, smoothing) if levels_mode == "each" else np.eye(1)
    share = 2 * level_weights(levels)  # the CRPS as a weighted sum of the pinball losses
    forecast = np.empty((n_days, n_hours, n_levels))
    weights = np.empty((n_days, n_hours, n_levels, n_members)) if keep_weights else None
    for d in range(n_days):
        today = np.broadcast_to(w, (n_hours, n_levels, n_members))
        if keep_weights:
            weights[d] = today
        combined = (today * X[d]).sum(axis=-1)
        forecast[d] = combined
        if n_members == 1 or np.isnan(y[d]).any():
            continue
        gradient = (y[d][:, None] < combined).astype(np.float64) - tau[None, :]
        r = gradient[..., None] * (combined[..., None] - X[d])  # (hours, levels, members)
        if levels_mode == "shared":
            r = (r * share[None, :, None]).sum(axis=1, keepdims=True)
        if hours == "shared":
            r = r.mean(axis=0, keepdims=True)
        regret *= 1.0 - forget
        variance *= 1.0 - forget
        variance += r ** 2
        scale = np.maximum(scale, np.abs(r))
        eta = np.minimum(1.0 / (2.0 * np.maximum(scale, TINY)), np.sqrt(np.log(n_members) / np.maximum(variance, TINY)))
        regret += r - eta * r ** 2
        log_w = np.log(eta) + eta * regret
        w = np.exp(log_w - log_w.max(axis=-1, keepdims=True))
        w /= w.sum(axis=-1, keepdims=True)
        if smoothing > 0 and levels_mode == "each":
            w = np.clip(np.einsum("ij,hjk->hik", smoother, w), 0.0, None)
            w /= w.sum(axis=-1, keepdims=True)
    return Combination(np.sort(forecast, axis=2), weights, np.zeros(n_days, dtype=int), [])


def daily_crps(forecast: np.ndarray, y: np.ndarray, levels: list[float]) -> np.ndarray:
    """The CRPS of every day (mean over the hours) of quantile forecasts (days, hours, levels); for the level 0.5
    alone it is the absolute error."""
    tau = np.asarray(levels, np.float64)
    diff = y[..., None] - forecast
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return 2 * (loss * level_weights(levels)).sum(axis=-1).mean(axis=-1)


def online_choice(losses: np.ndarray) -> np.ndarray:
    """For every day the index of the row of losses (settings, days) with the lowest sum over the days before it; on
    the first day the first row."""
    before = np.cumsum(losses, axis=1) - losses
    return np.argmin(before, axis=0)


def grid(spec: dict) -> list[dict]:
    """The settings of a grid spec {"levels_mode": [...], "smoothing": [...], "hours": [...], "forget": [...]}, every
    combination once (smoothing only with weights per level)."""
    keys = ["levels_mode", "smoothing", "hours", "forget"]
    defaults = {"levels_mode": ["each"], "smoothing": [0.0], "hours": ["each"], "forget": [0.0]}
    values = [spec.get(_k, defaults[_k]) for _k in keys]
    settings = [dict(zip(keys, _v)) for _v in product(*values)]
    settings = [_s for _s in settings if _s["levels_mode"] == "each" or _s["smoothing"] == values[1][0]]
    return list({tuple(_s.items()): _s for _s in settings}.values())


def combine(X: np.ndarray, y: np.ndarray, levels: list[float], settings: list[dict]) -> Combination:
    """BOA for every settings of the grid side by side; day d takes the forecast of the settings with the lowest CRPS
    (for a point forecast the MAE) on the days before d."""
    forecasts = np.stack([boa(X, y, levels, **_s, keep_weights=False).forecast for _s in settings])
    losses = np.stack([daily_crps(_f, y, levels) for _f in forecasts])
    choice = online_choice(np.where(np.isnan(losses), 0.0, losses))
    days = np.arange(len(y))
    weights = np.empty(X.shape)
    for index in np.unique(choice):  # the weights only of the settings that were chosen on some day
        chosen = choice == index
        weights[chosen] = boa(X, y, levels, **settings[index]).weights[chosen]
    return Combination(forecasts[choice, days], weights, choice, settings)


def equal(X: np.ndarray) -> np.ndarray:
    """Equal weights: the mean of the members per level (for quantiles the average of the quantile functions,
    Vincentization), which keeps the order of sorted quantiles."""
    return np.asarray(X, np.float64).mean(axis=-1)
