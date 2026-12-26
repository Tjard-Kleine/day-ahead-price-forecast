"""LightGBM for the means of blocks of hours (stage D2 of model v4, the base forecasts of a temporal hierarchy).

A block of k hours is one of the 24 / k consecutive, non-overlapping blocks of day D (k = 2 gives 00-02, 02-04, ...;
k = 24 the daily mean, the baseload). As for the hours (spotforecast.models.baselines.lgbm_table), one model learns
all blocks of one length: one row per day and block holds the prices of the last 168 hours and the last values of
the features (the same for every block of the day), the index of the block, the mean price of the same block on D-1
and D-7, and the block means of the forecasts of day D. The target is the block mean of the price.
"""
from typing import Callable, Optional

import lightgbm as lgb
import numpy as np

from spotforecast.models.baselines import LGBM_PARAMS


def block_means(values: np.ndarray, k: int) -> np.ndarray:
    """The means of the blocks of k hours along axis 1: (n, 24, ...) to (n, 24 / k, ...)."""
    n, hours = values.shape[:2]
    if hours % k:
        raise ValueError(f"{hours} hours do not split into blocks of {k}")
    return values.reshape(n, hours // k, k, *values.shape[2:]).mean(axis=2)


def block_table(X: np.ndarray, Y: np.ndarray, k: int, n_lags: int=168) -> tuple[np.ndarray, np.ndarray]:
    """The rows of the blocks of k hours and their targets, the block means of the price."""
    n, hours = Y.shape[:2]
    blocks = hours // k
    day_part = np.repeat(np.c_[X[:, -n_lags:, 0], X[:, -1, :]], blocks, axis=0)
    day_before = block_means(X[:, -hours:, 0], k)
    week_before = block_means(X[:, -168:-168 + hours, 0], k)
    block_part = np.c_[np.tile(np.arange(blocks), n), day_before.reshape(-1), week_before.reshape(-1)]
    future = block_means(Y, k)
    return np.c_[day_part, block_part, future[:, :, 1:].reshape(n * blocks, -1)], future[:, :, 0].reshape(-1)


def lightgbm_blocks(params: dict, seed: int, lengths: list[int]) -> tuple[Callable, Callable]:
    """fit and predict of one LightGBM per block length; predict returns (n, nodes): the forecasts of the blocks of
    every length in the order of lengths, e.g. 12 + 8 + ... + 1 = 36 for the lengths 2, 3, 4, 6, 8, 12, 24."""
    def fit(X: np.ndarray, Y: np.ndarray, w: Optional[np.ndarray]=None):
        models = []
        for k in lengths:
            table, target = block_table(X, Y, k)
            weights = None if w is None else np.repeat(w, Y.shape[1] // k)
            model = lgb.LGBMRegressor(**{**LGBM_PARAMS, **params}, random_state=seed, verbose=-1)
            models.append(model.fit(table, target, sample_weight=weights))
        return models

    def predict(models, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.concatenate([_m.predict(block_table(X, Y, _k)[0]).reshape(len(X), -1)
                               for _k, _m in zip(lengths, models)], axis=1)

    return fit, predict
