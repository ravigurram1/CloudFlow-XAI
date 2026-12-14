"""Explanation-driven self-healing.

When the detector raises an alert, the explanation says *which metric* is
responsible. A playbook maps the dominant metric to a remediation action, and
every decision (alert, explanation, action, outcome) is written to the
hash-chained ledger.

Actions are pluggable callables, so the same engine can drive
``kubectl``/``docker`` commands, a cloud SDK, or (by default) a dry run that
only records what it would do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .ledger import HashChainLedger
from .telemetry import summarize_metric_importance

Action = Callable[[str, Dict[str, float]], str]

DEFAULT_PLAYBOOK: Dict[str, str] = {
    "cpu": "scale_out",
    "mem": "restart_service",
    "memory": "restart_service",
    "latency_ms": "reroute_traffic",
    "error_rate": "rollback_release",
    "disk": "rotate_logs",
    "net_out": "throttle_egress",
}


def dry_run(action: str, context: Dict[str, float]) -> str:
    return f"DRY-RUN {action}"


@dataclass
class HealingEngine:
    playbook: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PLAYBOOK))
    actions: Dict[str, Action] = field(default_factory=dict)
    ledger: HashChainLedger = field(default_factory=HashChainLedger)
    cooldown_windows: int = 3
    _last_action_window: Dict[str, int] = field(default_factory=dict)

    def handle(self, window_idx: int, score: float, attributions: Dict[str, float],
               extra: Optional[Dict] = None) -> Optional[Dict]:
        per_metric = summarize_metric_importance(attributions)
        if not per_metric:
            return None
        culprit = next(iter(per_metric))
        action = self.playbook.get(culprit, "page_oncall")
        last = self._last_action_window.get(action)
        if last is not None and window_idx - last < self.cooldown_windows:
            outcome = "suppressed (cooldown)"
        else:
            outcome = self.actions.get(action, dry_run)(action, per_metric)
            self._last_action_window[action] = window_idx
        event = {"window": window_idx, "score": round(float(score), 4), "culprit": culprit,
                 "explanation": {k: round(v, 4) for k, v in per_metric.items()},
                 "action": action, "outcome": outcome, **(extra or {})}
        self.ledger.append(event)
        return dict(event)

    def history(self) -> List[Dict]:
        return [b.event for b in self.ledger.blocks]
