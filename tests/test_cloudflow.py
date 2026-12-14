import numpy as np

from cloudflow import (AdaptiveCompressor, HashChainLedger, IsolationForestDetector, Monitor,
                       RobustZScoreDetector, feature_names, window_features)
from cloudflow.simulate import generate


def test_window_features_shape_and_slope():
    t = np.arange(100, dtype=float)
    x = np.stack([t, np.ones(100)], axis=1)
    f = window_features(x, window=20, step=10)
    assert f.shape == (9, 8)
    assert np.allclose(f[:, 3], 1.0)          # slope of the ramp
    assert np.allclose(f[:, 7], 0.0)          # slope of the constant


def test_explanation_points_at_faulty_metric():
    metrics, x, _ = generate(n=1500, seed=1, n_faults=0)
    for det in (IsolationForestDetector(feature_names(metrics)), RobustZScoreDetector(feature_names(metrics))):
        det.fit(window_features(x))
        w = x[:30].copy()
        w[:, metrics.index("mem")] += 40
        top = next(iter(det.explain(window_features(w, 30, 30)[0])))
        assert top.startswith("mem:"), (type(det).__name__, top)


def test_monitor_detects_injected_faults():
    metrics, normal, _ = generate(n=3000, seed=99, n_faults=0)
    _, x, events = generate(n=3000, seed=0)
    result = Monitor(metrics).fit(normal).process(x)
    assert result["ledger_ok"]
    fault_samples = set()
    for s, e, _ in events:
        fault_samples.update(range(s, e))
    false_alerts = [a for a in result["alerts"] if not fault_samples & set(range(*a["sample_range"]))]
    assert len(false_alerts) <= 0.05 * result["windows"], len(false_alerts)
    hit = 0
    for s, e, _ in events:
        if any(a["sample_range"][0] < e and a["sample_range"][1] > s for a in result["alerts"]):
            hit += 1
    assert hit >= len(events) - 1


def test_ledger_detects_tampering(tmp_path):
    led = HashChainLedger()
    for i in range(5):
        led.append({"i": i}, timestamp=float(i))
    assert led.verify()
    path = tmp_path / "l.jsonl"
    led.to_jsonl(str(path))
    assert HashChainLedger.from_jsonl(str(path)).verify()
    led.blocks[2].event["i"] = 99
    assert not led.verify()


def test_compression_roundtrip_and_ratio():
    metrics, x, _ = generate(n=600, seed=2, n_faults=0)
    comp = AdaptiveCompressor(metrics)
    packed, info = comp.compress(x, bandwidth_kbps=50, explanation_weight={"cpu": 1.0})
    assert info["tiers"]["cpu"] == "f32" and info["zlib_level"] == 9
    assert info["ratio"] > 1.5
    names, y = AdaptiveCompressor.decompress(packed)
    assert names == metrics and y.shape == x.shape
    j = metrics.index("cpu")
    assert np.allclose(y[:, j], x[:, j], atol=1e-3)            # full precision tier
    for k, name in enumerate(metrics):
        if info["tiers"][name] == "q8":
            assert np.max(np.abs(y[:, k] - x[:, k])) <= (x[:, k].max() - x[:, k].min()) / 255 + 1e-9
