# CloudFlow-XAI

Autonomous infrastructure monitoring for hybrid cloud: **explainable** anomaly detection, **auditable** self-healing, and **attention-driven adaptive compression** of telemetry.

```
telemetry ──► windows ──► detector ──► explanation ──► healing action ──► hash-chained ledger
     │                                      │
     └──────────► adaptive compressor ◄─────┘  (metrics that drive alerts keep full precision)
```

## What it does

| Component | Module | Summary |
|---|---|---|
| Telemetry pipeline | `telemetry.py` | Loads CSV / JSON-lines metrics; summarises sliding windows into mean, std, max and trend per metric. |
| Anomaly detection | `detect.py` | Isolation Forest (default) and a robust z-score baseline, with thresholds set from a target contamination rate. |
| Explainability | `detect.py` | Every alert comes with per-feature attributions by **baseline substitution**: "if this signal were normal, how much would the anomaly score drop?" Optional SHAP for the Isolation Forest. |
| Self-healing | `healing.py` | Maps the dominant metric to a playbook action (scale out, restart, reroute, roll back…), with cooldowns. Actions are pluggable; default is dry run. |
| Audit ledger | `ledger.py` | Blockchain-style SHA-256 hash chain of every alert, explanation and action; `verify()` detects any tampering. |
| Adaptive compression | `compression.py` | Softmax "attention" over metrics (alert relevance + current variability) chooses float32 / 8-bit / downsampled per metric; zlib level follows available bandwidth. Lossless for the important metrics, bounded error for the rest. |

## Install and run

```bash
pip install -e .
python -m cloudflow --simulate
```

On the built-in simulator (6 injected faults: CPU saturation, memory leak, latency spikes, error bursts) the default pipeline catches all of them, and the explanation names the faulty metric for each one. Your own numbers will depend on your telemetry; the test suite checks detection and a false-alert rate of 5% or lower on the simulator.

On your own data:

```bash
python -m cloudflow --train normal_week.csv --watch today.csv --ledger ledger.jsonl
```

CSV format: a header row, an optional `timestamp` column, then one numeric column per metric.

## Python API

```python
from cloudflow import Monitor, HealingEngine

def scale_out(action, context):
    # call your orchestrator here
    return "scaled web tier to 6 replicas"

monitor = Monitor(metrics=["cpu", "mem", "latency_ms", "error_rate"],
                  healer=HealingEngine(actions={"scale_out": scale_out}))
monitor.fit(normal_samples)
result = monitor.process(live_samples)
for alert in result["alerts"]:
    print(alert["culprit"], alert["explanation"], alert["action"], alert["outcome"])
assert result["ledger_ok"]
```

## Local test bed (Docker)

```bash
docker compose -f deploy/docker-compose.yml up --build
```

Starts a telemetry simulator that streams metrics with random faults, and a monitor that analyses the stream every 10 seconds, prints explanations and dry-run healing actions, and keeps `ledger.jsonl` in a shared volume.

## Layout

```
cloudflow/      telemetry, detect, healing, ledger, compression, pipeline, simulate, CLI
deploy/         Dockerfile and docker-compose test bed
examples/       streaming simulator and live monitor used by docker-compose
tests/          pytest suite
```

## Related publications

This toolkit brings together ideas from the author's work on explainable AI for hybrid-cloud anomaly detection (Paper #7), AI and blockchain for fault detection and healing (Paper #8), and attention-driven adaptive compression (Paper #11). It is an independent implementation of the components described above, not a reproduction of the papers' exact methods or results. Paper citations will be added here.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

## License

MIT
