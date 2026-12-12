"""Final model: keep the clean, offset-free feature block (cols 266-560), then LightGBM.

Chosen in experiments/06_revised_data: 99.7% dev-eval, unchanged under injected
calibration offsets, because the calibration-offset and label-dependent-noise
columns (0-265) are never read.
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

CLEAN_START, CLEAN_STOP = 266, 561
SEED = 42


class ColumnSlice(BaseEstimator, TransformerMixin):
    def __init__(self, start: int = CLEAN_START, stop: int = CLEAN_STOP):
        self.start = start
        self.stop = stop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64)[:, self.start:self.stop]


def build_model() -> Pipeline:
    clf = LGBMClassifier(n_estimators=120, learning_rate=0.1, num_leaves=15, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.3, n_jobs=1,
                         random_state=SEED, verbose=-1)
    return Pipeline([("clean_cols", ColumnSlice()), ("lgbm", clf)])
