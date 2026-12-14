"""Telemetry loading and windowed feature extraction.

Telemetry is a table of timestamped metric samples, one column per metric
(cpu, mem, latency_ms, error_rate, ...), from CSV, JSON lines or a pandas
DataFrame. Sliding windows are summarised into features the detectors use:
mean, std, max and slope (trend) of every metric.
"""
from __future__ import annotations

import json
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

STATS = ("mean", "std", "max", "slope")


def load_csv(path: str) -> Tuple[List[str], np.ndarray]:
    """Load a CSV whose first row is a header. A 'timestamp' column is dropped."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=float)
    data = np.atleast_2d(data)
    keep = [i for i, h in enumerate(header) if h.lower() not in ("timestamp", "time", "ts")]
    return [header[i] for i in keep], data[:, keep]


def load_jsonl(lines: Iterable[str], metrics: Sequence[str]) -> np.ndarray:
    rows = [json.loads(l) for l in lines if l.strip()]
    return np.array([[float(r.get(m, np.nan)) for m in metrics] for r in rows])


def feature_names(metrics: Sequence[str]) -> List[str]:
    return [f"{m}:{s}" for m in metrics for s in STATS]


def window_features(samples: np.ndarray, window: int = 30, step: int = 10) -> np.ndarray:
    """(T, M) samples -> (n_windows, M * 4) features. NaNs are forward-filled."""
    x = _ffill(np.asarray(samples, dtype=float))
    t, m = x.shape
    if t < window:
        raise ValueError(f"need at least {window} samples, got {t}")
    idx = np.arange(window)
    idx_c = idx - idx.mean()
    out = []
    for start in range(0, t - window + 1, step):
        w = x[start:start + window]
        slope = (idx_c @ (w - w.mean(0))) / (idx_c @ idx_c)
        feats = np.stack([w.mean(0), w.std(0), w.max(0), slope], axis=1)  # M, 4
        out.append(feats.ravel())
    return np.array(out)


def _ffill(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    for j in range(x.shape[1]):
        col = x[:, j]
        mask = np.isnan(col)
        if mask.all():
            col[:] = 0.0
            continue
        first = np.argmax(~mask)
        col[:first] = col[first]
        for i in range(first + 1, len(col)):
            if np.isnan(col[i]):
                col[i] = col[i - 1]
    return x


def summarize_metric_importance(attributions: Dict[str, float]) -> Dict[str, float]:
    """Collapse 'metric:stat' attributions to per-metric totals."""
    out: Dict[str, float] = {}
    for k, v in attributions.items():
        metric = k.split(":")[0]
        out[metric] = out.get(metric, 0.0) + v
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
