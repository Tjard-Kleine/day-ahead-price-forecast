"""Temporal hierarchy forecasting, THieF (Athanasopoulos et al. 2017; for day-ahead prices Lipiecki, Bilinska,
Kourentzes and Weron 2025), stage D2 of model v4.

The 24 hourly prices of day D and the means of their non-overlapping blocks of k hours (k a divisor of 24: 2, 3, 4, 6,
8, 12 and 24, the daily mean) form a hierarchy: every block mean is a fixed linear function of the hours, p = S h,
with the summing matrix S, whose row of a block of k hours holds 1/k at its hours. Forecasts made separately for
every node (base forecasts p_hat) are in general not coherent: the forecast of a block mean is not the mean of the
forecasts of its hours. Reconciliation projects them onto the coherent forecasts,

    p_tilde = S G p_hat,   G = (S' W^-1 S)^-1 S' W^-1,

with W the covariance of the errors of the base forecasts (MinT, Wickramasuriya, Athanasopoulos and Hyndman 2019).
The hourly forecasts p_tilde_hours = G p_hat are then a combination of the forecasts of all levels, weighted by how
accurate and how correlated their errors were: a model of the daily mean sees the level of the day with less noise
than the 24 hourly forecasts, and the hourly ones keep the shape of the day.

W has 60 x 61 / 2 entries for the full hierarchy of 60 nodes, estimated from about a year of errors, so it is shrunk
(Schaefer and Strimmer 2005): the correlations towards zero by the estimated optimal intensity lambda, the variances
kept. Lipiecki et al. found that the shrinkage of the correlations matters: the diagonal W alone (variance scaling)
gained less and sometimes lost. Here W is estimated online from the out-of-sample errors of the days before D (the
prices of D-1 are known at 12:00 on D-1), as the trees fit their training days too closely for in-sample residuals.
"""
import numpy as np

HOURS = 24
ALL_LEVELS = (1, 2, 3, 4, 6, 8, 12, 24)


def summing_matrix(levels: tuple[int, ...]=ALL_LEVELS, hours: int=HOURS) -> np.ndarray:
    """S of shape (nodes, hours): the blocks of every length in levels (in that order), each row the mean of its
    hours; length 1 gives the hours themselves."""
    return np.vstack([np.kron(np.eye(hours // _k), np.full((1, _k), 1.0 / _k)) for _k in levels])


def shrunk_covariance(errors: np.ndarray) -> tuple[np.ndarray, float]:
    """The covariance of errors (days, nodes) with the correlations shrunk towards zero (Schaefer and Strimmer 2005,
    target D): lambda = sum Var(r_ij) / sum r_ij^2 over i != j, estimated from the standardized errors; returns the
    covariance and lambda."""
    n, m = errors.shape
    centred = errors - errors.mean(axis=0)
    sd = centred.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1e-12)
    z = centred / sd
    products = z[:, :, None] * z[:, None, :]
    correlation = products.sum(axis=0) / (n - 1)
    variance = n / (n - 1) ** 3 * ((products - products.mean(axis=0)) ** 2).sum(axis=0)
    off = ~np.eye(m, dtype=bool)
    denominator = (correlation[off] ** 2).sum()
    shrinkage = float(np.clip(variance[off].sum() / denominator, 0.0, 1.0)) if denominator > 0 else 1.0
    shrunk = correlation * (1.0 - shrinkage)
    np.fill_diagonal(shrunk, 1.0)
    return shrunk * np.outer(sd, sd), shrinkage


def reconciliation_matrix(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """G = (S' W^-1 S)^-1 S' W^-1 of shape (hours, nodes): the coherent hourly forecasts G p_hat."""
    A = np.linalg.solve(W, S).T  # S' W^-1, as W is symmetric
    return np.linalg.solve(A @ S, A)


def reconcile_online(base: np.ndarray, actual: np.ndarray, levels: tuple[int, ...], window: int, first: int,
                     covariance: str="shrunk") -> tuple[np.ndarray, np.ndarray]:
    """The reconciled hourly forecasts of the days from index first on: base (days, nodes) holds the base forecasts
    of the nodes of levels in the order of summing_matrix, actual (days, hours) the prices. Day d uses W from the
    errors of the window days before it (covariance "shrunk", "diagonal" or "identity", the last being OLS). Returns
    the forecasts (days - first, hours) and lambda of every day."""
    S = summing_matrix(levels)
    if base.shape[1] != S.shape[0]:
        raise ValueError(f"{base.shape[1]} base forecasts for {S.shape[0]} nodes")
    if first < window:
        raise ValueError(f"day {first} has fewer than {window} days of errors before it")
    errors = base - actual @ S.T
    result, shrinkage = np.empty((len(base) - first, S.shape[1])), np.empty(len(base) - first)
    for i, d in enumerate(range(first, len(base))):
        past = errors[d - window:d]
        if covariance == "shrunk":
            W, shrinkage[i] = shrunk_covariance(past)
        elif covariance == "diagonal":
            W, shrinkage[i] = np.diag(past.var(axis=0, ddof=1)), 1.0
        elif covariance == "identity":
            W, shrinkage[i] = np.eye(S.shape[0]), np.nan
        else:
            raise ValueError(f"Unknown covariance {covariance}")
        result[i] = reconciliation_matrix(S, W) @ base[d]
    return result, shrinkage
