"""Command line entry point.

    python -m cloudflow --simulate                       # demo on synthetic telemetry
    python -m cloudflow --train normal.csv --watch live.csv --ledger ledger.jsonl
"""
import argparse
import json

from .pipeline import Monitor
from .simulate import generate
from .telemetry import load_csv


def main() -> None:
    ap = argparse.ArgumentParser(prog="cloudflow")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--train", help="CSV of normal telemetry for fitting")
    ap.add_argument("--watch", help="CSV of telemetry to analyse")
    ap.add_argument("--ledger", default="ledger.jsonl")
    ap.add_argument("--bandwidth-kbps", type=float, default=500.0)
    args = ap.parse_args()

    if args.simulate:
        metrics, normal, _ = generate(n=3000, seed=99, n_faults=0)   # fault-free history
        _, live, events = generate(n=3000, seed=0)
        print("injected faults:", events)
    elif args.train and args.watch:
        metrics, normal = load_csv(args.train)
        _, live = load_csv(args.watch)
    else:
        ap.error("use --simulate or --train/--watch")

    mon = Monitor(metrics, bandwidth_kbps=args.bandwidth_kbps).fit(normal)
    result = mon.process(live)
    for a in result["alerts"]:
        print(json.dumps({k: a[k] for k in ("sample_range", "score", "culprit", "action", "outcome")}))
    c = result["compression"]
    print(f"\n{len(result['alerts'])} alerts in {result['windows']} windows | ledger valid: {result['ledger_ok']}")
    print(f"compression: {c['raw_bytes']} -> {c['packed_bytes']} bytes (x{c['ratio']}), zlib level {c['zlib_level']}")
    print("tiers:", c["tiers"])
    mon.healer.ledger.to_jsonl(args.ledger)
    print(f"ledger written to {args.ledger}")


if __name__ == "__main__":
    main()
