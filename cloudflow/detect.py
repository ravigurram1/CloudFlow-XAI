"""Anomaly detectors with built-in explanations.

Every detector exposes ``fit(X)``, ``score(X)`` (higher = more anomalous),
``predict(X)`` (bool) and ``explain(x)``, which returns a per-feature
attribution for one window: how much of its anomaly score each feature is
responsible for.

Explanations use *baseline substitution*: replace one feature at a time with
its typical (training median) value and measure how much the anomaly score
falls. This is model-agnostic, needs no extra dependency, and answers the
operator's real question: "which signal, if it were normal, would make this
alert go away?" If ``shap`` is installed, ``explain_shap`` gives SHAP values
for the Isolation Forest instead.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class BaseDetector:
    feature_names: List[str]

    def __init__(self, feature_names: Optional[Sequence[str]] = None, contamination: float = 0.02) -> None:
        self.feature_names = list(feature_names) if feature_names else []
        self.contamination = contamination
        self.threshold_: float = np.inf
        self.median_: Optional[np.ndarray] = None

    # subclasses implement _fit and _score
    def fit(self, X: np.ndarray) -> "BaseDetector":
        X = np.asarray(X, dtype=float)
        if not self.feature_names:
            self.feature_names = [f"f{i}" for i in range(X.shape[1])]
        self.median_ = np.median(X, axis=0)
        self._fit(X)
        self.threshold_ = float(np.quantile(self.score(X), 1 - self.contamination))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self._score(np.atleast_2d(np.asarray(X, dtype=float)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold_

    def explain(self, x: np.ndarray, top_k: int = 5) -> Dict[str, float]:
        x = np.asarray(x, dtype=float).ravel()
        base = self.score(x)[0]
        probes = np.repeat(x[None], x.size, axis=0)
        probes[np.arange(x.size), np.arange(x.size)] = self.median_
        drops = np.clip(base - self.score(probes), 0, None)
        total = drops.sum()
        contrib = drops / total if total > 0 else drops
        order = np.argsort(-contrib)[:top_k]
        return {self.feature_names[i]: float(contrib[i]) for i in order if contrib[i] > 0}

    def _fit(self, X: np.ndarray) -> None:
        raise NotImplementedError

    def _score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RobustZScoreDetector(BaseDetector):
    """Baseline: largest robust z-score (median / MAD) across features."""

    def _fit(self, X):
        self.mad_ = np.median(np.abs(X - self.median_), axis=0) * 1.4826 + 1e-9

    def _score(self, X):
        return np.sqrt(np.mean(((X - self.median_) / self.mad_) ** 2, axis=1))


class IsolationForestDetector(BaseDetector):
    """Isolation Forest on standardised window features (scikit-learn)."""

    def __init__(self, feature_names=None, contamination: float = 0.02, n_estimators: int = 200, seed: int = 0) -> None:
        super().__init__(feature_names, contamination)
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def _fit(self, X):
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.model.fit((X - self.mu_) / self.sd_)

    def _score(self, X):
        return -self.model.score_samples((X - self.mu_) / self.sd_)

    def explain_shap(self, x: np.ndarray, top_k: int = 5) -> Dict[str, float]:
        import shap  # optional
        explainer = shap.TreeExplainer(self.model)
        vals = -explainer.shap_values(((np.atleast_2d(x) - self.mu_) / self.sd_))[0]
        order = np.argsort(-vals)[:top_k]
        return {self.feature_names[i]: float(vals[i]) for i in order}
