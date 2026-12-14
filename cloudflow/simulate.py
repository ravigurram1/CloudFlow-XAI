"""Synthetic hybrid-cloud telemetry with labelled, injected faults, for demos
and tests."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

METRICS = ["cpu", "mem", "latency_ms", "error_rate", "disk", "net_out"]

FAULTS = {
    "cpu_saturation": ("cpu", lambda base, r: base + r * 55),
    "memory_leak": ("mem", lambda base, r: base + r * 45),
    "latency_spike": ("latency_ms", lambda base, r: base * (1 + 6 * r)),
    "error_burst": ("error_rate", lambda base, r: base + r * 0.25),
}


def generate(n: int = 3000, seed: int = 0, n_faults: int = 6, fault_len: int = 60) -> Tuple[List[str], np.ndarray, list]:
    """Return (metric names, samples (n, M), list of (start, end, fault_name))."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    daily = np.sin(2 * np.pi * t / 1440)
    x = np.stack([
        35 + 10 * daily + rng.normal(0, 3, n),               # cpu %
        55 + 3 * daily + rng.normal(0, 1.5, n),              # mem %
        120 + 25 * daily + rng.gamma(2, 6, n),               # latency ms
        np.clip(0.01 + rng.normal(0, 0.004, n), 0, None),    # error rate
        60 + 0.002 * t + rng.normal(0, 0.5, n),              # disk %
        200 + 40 * daily + rng.normal(0, 15, n),             # net out Mbps
    ], axis=1)
    events = []
    names = list(FAULTS)
    starts = np.sort(rng.choice(np.arange(n // 3, n - fault_len), size=n_faults, replace=False))
    for s in starts:
        name = names[rng.integers(len(names))]
        metric, fn = FAULTS[name]
        j = METRICS.index(metric)
        ramp = np.minimum(1.0, np.arange(fault_len) / (fault_len / 3))
        x[s:s + fault_len, j] = fn(x[s:s + fault_len, j], ramp)
        events.append((int(s), int(s + fault_len), name))
    return list(METRICS), x, events
