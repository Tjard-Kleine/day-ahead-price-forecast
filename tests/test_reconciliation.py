"""Tests of the temporal hierarchy (stage D2): the summing matrix, the shrunk covariance, the reconciliation, the
block models."""
import numpy as np

from spotforecast.models.blocks import block_means, block_table, lightgbm_blocks
from spotforecast.reconciliation import (ALL_LEVELS, reconcile_online, reconciliation_matrix, shrunk_covariance,
                                         summing_matrix)
from spotforecast.studies.reconciliation import LENGTHS, block_columns


def test_summing_matrix():
    S = summing_matrix()
    assert S.shape == (60, 24)
    assert np.allclose(S.sum(axis=1), 1.0)                       # every node is a mean of its hours
    assert np.allclose(S[:24], np.eye(24))                       # level 1: the hours themselves
    assert np.allclose(S[-1], 1 / 24)                            # level 24: the daily mean
    assert np.allclose(S[24], [0.5, 0.5] + [0.0] * 22)           # the first block of 2 hours
    assert summing_matrix((1, 24)).shape == (25, 24)


def test_block_columns():
    assert block_columns((1, 24)) == [35]
    assert block_columns((1, 2)) == list(range(12))
    assert block_columns(ALL_LEVELS) == list(range(36))
    assert len(LENGTHS) == 7


def test_shrunk_covariance():
    rng = np.random.default_rng(0)
    independent = rng.normal(0, [1, 2, 3, 4], size=(300, 4))
    W, shrinkage = shrunk_covariance(independent)
    assert np.allclose(np.diag(W), independent.var(axis=0, ddof=1))   # the variances are kept
    assert shrinkage > 0.5                                             # noise correlations are shrunk strongly
    common = rng.normal(size=(300, 1))
    correlated = common + 0.1 * rng.normal(size=(300, 4))
    _, shrinkage = shrunk_covariance(correlated)
    assert 0.0 <= shrinkage < 0.05                                     # real correlations are kept
    W, _ = shrunk_covariance(rng.normal(size=(100, 60)))
    assert np.all(np.linalg.eigvalsh(W) > 0)                           # invertible with more nodes than days


def test_coherent_forecasts_stay_unchanged():
    S = summing_matrix()
    rng = np.random.default_rng(1)
    A = rng.normal(size=(60, 60))
    G = reconciliation_matrix(S, A @ A.T + np.eye(60))
    assert np.allclose(G @ S, np.eye(24))                              # G S = I
    hours = rng.normal(50, 20, 24)
    assert np.allclose(G @ (S @ hours), hours)


def synthetic(days: int=500, seed: int=2) -> tuple[np.ndarray, np.ndarray]:
    """Prices, and base forecasts of the full hierarchy whose hours share a daily error that the forecasts of the
    blocks do not have."""
    rng = np.random.default_rng(seed)
    S = summing_matrix()
    actual = 60 + 30 * rng.normal(size=(days, 1)) + 10 * rng.normal(size=(days, 24))
    hours = actual + 8 * rng.normal(size=(days, 1)) + 3 * rng.normal(size=(days, 24))
    base = actual @ S.T + 3 * rng.normal(size=(days, 60))
    base[:, :24] = hours
    return base, actual


def test_reconciliation_uses_the_better_blocks():
    base, actual = synthetic()
    reconciled, shrinkage = reconcile_online(base, actual, ALL_LEVELS, 200, 200)
    before = np.abs(base[200:, :24] - actual[200:]).mean()
    after = np.abs(reconciled - actual[200:]).mean()
    assert after < 0.6 * before
    assert np.all((shrinkage >= 0) & (shrinkage <= 1))
    ols, _ = reconcile_online(base, actual, ALL_LEVELS, 200, 200, covariance="identity")
    assert np.abs(ols - actual[200:]).mean() < before


def test_reconciliation_has_no_look_ahead():
    base, actual = synthetic()
    reconciled, _ = reconcile_online(base, actual, ALL_LEVELS, 200, 250)
    changed = actual.copy()
    changed[300:] += 100.0                                             # the prices from day 300 on
    again, _ = reconcile_online(base, changed, ALL_LEVELS, 200, 250)
    assert np.allclose(again[:50], reconciled[:50])                    # days 250 to 299 do not see them
    assert not np.allclose(again[51:], reconciled[51:])


def test_block_table():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 200, 3))
    Y = rng.normal(size=(5, 24, 3))
    table, target = block_table(X, Y, 6)
    assert table.shape[0] == 5 * 4 and np.allclose(target, block_means(Y, 6)[:, :, 0].reshape(-1))
    columns = 168 + 3 + 3 + 2                    # lags, last features, block index and the price on D-1 and D-7,
    assert table.shape[1] == columns             # then the block means of the 2 covariates of day D
    assert np.isclose(table[1, 168 + 3 + 1], X[0, -24 + 6:-24 + 12, 0].mean())   # D-1, the second block of day 0
    assert np.allclose(block_means(Y, 24)[:, 0], Y.mean(axis=1))


def test_lightgbm_blocks_forecast_every_block():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 200, 3))
    Y = rng.normal(size=(60, 24, 3))
    fit, predict = lightgbm_blocks({"n_estimators": 5}, 1, LENGTHS)
    pred = predict(fit(X[:50], Y[:50], None), X[50:], Y[50:])
    assert pred.shape == (10, 36)


def test_the_quantiles_follow_the_reconciliation():
    import pandas as pd
    from spotforecast.studies.reconciliation import shifted
    days = np.repeat(pd.date_range("2024-01-01", periods=2).to_numpy(), 24)
    hour = np.tile(np.arange(24), 2)
    hourly = pd.DataFrame({"day": days, "hour": hour, "actual": 50.0, "pred": 40.0})
    reconciled = hourly.assign(pred=np.linspace(35.0, 45.0, 48))
    quantiles = hourly.assign(**{"q0.1": 30.0, "q0.5": 40.0, "q0.9": 60.0})
    moved = shifted(quantiles, hourly, reconciled)
    assert np.allclose(moved["q0.5"], reconciled["pred"]) and np.allclose(moved["pred"], reconciled["pred"])
    assert np.allclose(moved["q0.9"] - moved["q0.1"], 30.0) and np.allclose(moved["actual"], 50.0)
    try:
        shifted(quantiles.iloc[:24], hourly, reconciled)
    except ValueError:
        pass
    else:
        raise AssertionError("tables of other hours must be refused")
