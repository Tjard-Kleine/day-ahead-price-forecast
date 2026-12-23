"""Quantile regression on the point forecasts of a model: a probabilistic forecast from a point forecast (phase 4,
ROADMAP.md, section "Model v4", C2). With one member it is quantile regression averaging (Nowotarski and Weron 2015)
with a single forecast: for every hour h of day D and level tau

    q_tau(D, h) = a_{tau,h} + b_{tau,h} * yhat(D, h),

with a and b minimizing the pinball loss on the last `window` days before D on which both the forecast and the price
are known; re-estimated every day. The spread of the quantiles grows with the forecast where the errors do.

With transform "asinh", price and forecast are first normalized by the median and 1.4826 times the median absolute
deviation of the prices of the window and transformed by asinh, the quantiles are transformed back. A quantile, unlike
a mean, is equivariant under an increasing map: q_tau(sinh(Z)) = sinh(q_tau(Z)), so the transformation gives heavier
tails at high forecasts without the bias of a mean (B2). A line in the transformed scale can reach values whose sinh
is absurd when it is extrapolated, so the transformed quantiles are kept within one unit beyond the transformed prices
of the window (for a window with prices up to 900 EUR/MWh about 2,300 EUR/MWh).
"""
import numpy as np
import pandas as pd

from spotforecast.models.lear import MAD_TO_STD


def quantile_regression(x: np.ndarray, y: np.ndarray, levels: list[float], iterations: int=80) -> np.ndarray:
    """Intercept and slope of the linear quantile regression of y on x for every level, shape (levels, 2). For a fixed
    slope b the best intercept is the tau-quantile of the residuals y - b x (the minimizer of the pinball loss of a
    constant), and the loss that remains is convex in b, because minimizing a jointly convex function over one argument
    keeps it convex; so a golden-section search over b, for all levels at once, finds the exact solution of the linear
    program up to the width of the last interval."""
    x, y, tau = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(levels, np.float64)
    n = len(y)
    rank = np.clip(np.ceil(tau * n).astype(int) - 1, 0, n - 1)  # the order statistic that is a tau-quantile

    def profile(b):
        residual = y[None, :] - b[:, None] * x[None, :]
        intercept = np.take_along_axis(np.sort(residual, axis=1), rank[:, None], axis=1)[:, 0]
        u = residual - intercept[:, None]
        return np.maximum(tau[:, None] * u, (tau[:, None] - 1.0) * u).sum(axis=1), intercept

    # a line through two points of the data has a slope of at most ptp(y) / (smallest gap of x); the optimum lies on
    # such a line, so this bracket is safe for any data that is not degenerate
    spread = np.ptp(x)
    if spread < 1e-12:
        return np.c_[np.quantile(y, tau, method="inverted_cdf"), np.zeros(len(tau))]
    gaps = np.diff(np.unique(x))
    bound = np.ptp(y) / max(gaps.min(), spread * 1e-6) + 1.0
    lo, hi = np.full(len(tau), -bound), np.full(len(tau), bound)
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fc, fd = profile(c)[0], profile(d)[0]
    for _ in range(iterations):
        left = fc <= fd  # the minimum lies in [lo, d]
        hi, lo = np.where(left, d, hi), np.where(left, lo, c)
        new_c, new_d = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        # one of the two points is reused: the old c becomes the new d on the left, the old d the new c on the right
        c, d = np.where(left, new_c, d), np.where(left, c, new_d)
        f_new = profile(np.where(left, c, d))[0]
        fc, fd = np.where(left, f_new, fd), np.where(left, fc, f_new)
    slope = (lo + hi) / 2
    return np.c_[profile(slope)[1], slope]


def _scale(prices: np.ndarray) -> tuple[float, float]:
    median = float(np.median(prices))
    mad = float(np.median(np.abs(prices - median))) * MAD_TO_STD
    return median, mad if mad > 1e-6 else (float(np.std(prices)) or 1.0)


def qra(table: pd.DataFrame, levels: list[float], window: int, transform: str="level", start=None) -> pd.DataFrame:
    """The quantile forecasts of the days from start on (all days with a full window if None), from a forecast table
    of spotforecast.backtest (day, hour, actual, naive, pred) that begins at least `window` days earlier. Returns
    the rows of these days with a column "q<level>" per level and "pred" the median (the point forecast of the
    quantiles); the quantiles are sorted per hour so that they do not cross."""
    days = np.array(sorted(table["day"].unique()))
    wide = lambda column: table.pivot(index="day", columns="hour", values=column).loc[days].to_numpy(np.float64)
    actual, pred = wide("actual"), wide("pred")
    first = window if start is None else int(np.searchsorted(days, np.datetime64(pd.Timestamp(start))))
    if first < window:
        raise ValueError(f"QRA needs {window} days of forecasts before {pd.Timestamp(days[first]):%Y-%m-%d}")
    quantiles = np.empty((len(days) - first, actual.shape[1], len(levels)))
    for d in range(first, len(days)):
        for h in range(actual.shape[1]):
            x, y = pred[d - window:d, h], actual[d - window:d, h]
            if transform == "asinh":
                median, scale = _scale(y)
                to_z = lambda values: np.arcsinh((values - median) / scale)
                z_y = to_z(y)
                coef = quantile_regression(to_z(x), z_y, levels)
                z = np.clip(coef[:, 0] + coef[:, 1] * to_z(pred[d, h]), z_y.min() - 1.0, z_y.max() + 1.0)
                quantiles[d - first, h] = np.sinh(z) * scale + median
            else:
                coef = quantile_regression(x, y, levels)
                quantiles[d - first, h] = coef[:, 0] + coef[:, 1] * pred[d, h]
    quantiles = np.sort(quantiles, axis=-1)
    kept = table[table["day"].isin(days[first:])].sort_values(["day", "hour"]).reset_index(drop=True)
    result = kept[["day", "hour", "actual", "naive"]].copy()
    for i, level in enumerate(levels):
        result[f"q{level:g}"] = quantiles[..., i].reshape(-1)
    result["pred"] = result[f"q{0.5:g}"] if 0.5 in levels else quantiles.mean(axis=-1).reshape(-1)
    return result
