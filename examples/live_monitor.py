"""Live monitor for the docker-compose test bed: re-reads the growing live.csv,
analyses only new windows, and appends healing decisions to the ledger."""
import argparse
import json
import os
import time

from cloudflow import Monitor, load_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--bandwidth-kbps", type=float, default=500.0)
    args = ap.parse_args()

    hist = os.path.join(args.data, "history.csv")
    while not os.path.exists(hist):
        time.sleep(1)
    time.sleep(1)
    metrics, normal = load_csv(hist)
    mon = Monitor(metrics, bandwidth_kbps=args.bandwidth_kbps).fit(normal)
    done = 0  # samples already analysed
    while True:
        try:
            _, live = load_csv(os.path.join(args.data, "live.csv"))
        except (OSError, ValueError):
            time.sleep(args.interval)
            continue
        # analyse only new data, starting one window back so no window is skipped
        offset = max(0, done - mon.window + mon.step)
        offset -= offset % mon.step
        if len(live) - offset >= mon.window:
            result = mon.process(live[offset:], sample_offset=offset)
            n_windows = (len(live) - offset - mon.window) // mon.step + 1
            done = offset + (n_windows - 1) * mon.step + mon.window
            for a in result["alerts"]:
                print(json.dumps({k: a[k] for k in ("sample_range", "culprit", "action", "outcome")}), flush=True)
            c = result["compression"]
            print(f"[{len(live)} samples] alerts={len(result['alerts'])} ledger_ok={result['ledger_ok']} "
                  f"compression x{c['ratio']} tiers={c['tiers']}", flush=True)
            mon.healer.ledger.to_jsonl(os.path.join(args.data, "ledger.jsonl"))
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
