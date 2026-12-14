"""End-to-end monitoring pipeline: telemetry -> windows -> detector ->
explanation -> healing (+ ledger) -> adaptive compression for shipping."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .compression import AdaptiveCompressor
from .detect import BaseDetector, IsolationForestDetector
from .healing import HealingEngine
from .telemetry import feature_names, summarize_metric_importance, window_features


@dataclass
class Monitor:
    metrics: Sequence[str]
    window: int = 30
    step: int = 10
    detector: Optional[BaseDetector] = None
    healer: HealingEngine = field(default_factory=HealingEngine)
    bandwidth_kbps: float = 500.0

    def __post_init__(self) -> None:
        self.detector = self.detector or IsolationForestDetector(feature_names(self.metrics))
        self.compressor = AdaptiveCompressor(self.metrics)
        self._recent_expl: Dict[str, float] = {}

    def fit(self, normal_samples: np.ndarray) -> "Monitor":
        self.detector.fit(window_features(normal_samples, self.window, self.step))
        return self

    def process(self, samples: np.ndarray, sample_offset: int = 0) -> Dict:
        """Analyse ``samples``. ``sample_offset`` is the position of samples[0] in
        the overall stream, so alerts and cooldowns use global positions."""
        feats = window_features(samples, self.window, self.step)
        scores = self.detector.score(feats)
        alerts: List[Dict] = []
        for i in np.where(scores > self.detector.threshold_)[0]:
            attributions = self.detector.explain(feats[i])
            start = sample_offset + int(i * self.step)
            span = [start, start + self.window]
            event = self.healer.handle(start // self.step, float(scores[i]), attributions, {"sample_range": span})
            if event:
                alerts.append(event)
                for m, v in summarize_metric_importance(attributions).items():
                    self._recent_expl[m] = 0.8 * self._recent_expl.get(m, 0.0) + v
        packed, info = self.compressor.compress(samples, self.bandwidth_kbps, self._recent_expl)
        return {"windows": len(feats), "alerts": alerts, "compression": info,
                "ledger_ok": self.healer.ledger.verify(), "ledger_head": self.healer.ledger.head_hash,
                "payload": packed}
