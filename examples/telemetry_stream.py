"""Telemetry simulator for the docker-compose test bed: writes history.csv
(fault-free) once, then streams live.csv in chunks."""
import argparse
import os
import time

import numpy as np

from cloudflow.simulate import generate


def write_csv(path, metrics, rows, mode):
    with open(path, mode) as f:
        if mode == "w":
            f.write("timestamp," + ",".join(metrics) + "\n")
        for t, r in rows:
            f.write(f"{t}," + ",".join(f"{v:.5f}" for v in r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--chunk", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    metrics, history, _ = generate(n=3000, seed=99, n_faults=0)
    write_csv(os.path.join(args.out, "history.csv"), metrics, enumerate(history), "w")
    _, live, events = generate(n=6000, seed=int(time.time()) % 10_000, n_faults=12)
    print("faults scheduled at samples:", events, flush=True)
    live_path = os.path.join(args.out, "live.csv")
    write_csv(live_path, metrics, [], "w")
    for start in range(0, len(live), args.chunk):
        rows = [(i, live[i]) for i in range(start, min(start + args.chunk, len(live)))]
        write_csv(live_path, metrics, rows, "a")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
