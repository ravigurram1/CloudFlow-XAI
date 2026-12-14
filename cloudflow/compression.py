"""Attention-driven adaptive telemetry compression.

Shipping every metric at full precision from every node is wasteful when
bandwidth is tight. The compressor:

1. Scores each metric's importance ("attention"): a softmax over a blend of
   (a) how much the metric has recently driven anomaly explanations and
   (b) how much it is currently changing (normalised variance).
2. Splits the bandwidth budget: the most important metrics are sent as
   float32, mid-importance ones quantised to 8 bits, and the least important
   are downsampled (only every k-th sample).
3. Picks a zlib level from the available bandwidth (less bandwidth ->
   stronger compression), and packs everything with a small header so the
   receiver can reconstruct the series.
"""
from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def attention_scores(samples: np.ndarray, metrics: Sequence[str],
                     explanation_weight: Optional[Dict[str, float]] = None,
                     temperature: float = 0.5, mix: float = 0.5) -> np.ndarray:
    x = np.asarray(samples, dtype=float)
    var = x.std(0) / (np.abs(x.mean(0)) + 1e-9)
    var = var / (var.max() + 1e-12)
    expl = np.array([(explanation_weight or {}).get(m, 0.0) for m in metrics])
    if expl.max() > 0:
        expl = expl / expl.max()
    logits = (mix * expl + (1 - mix) * var) / temperature
    e = np.exp(logits - logits.max())
    return e / e.sum()


def zlib_level_for_bandwidth(kbps: float) -> int:
    if kbps >= 10_000:
        return 1
    if kbps >= 1_000:
        return 4
    if kbps >= 100:
        return 6
    return 9


@dataclass
class AdaptiveCompressor:
    metrics: Sequence[str]
    high_frac: float = 0.25
    low_frac: float = 0.25
    downsample: int = 4

    def plan(self, attn: np.ndarray) -> Dict[str, str]:
        order = np.argsort(-attn)
        m = len(self.metrics)
        n_high = max(1, int(round(self.high_frac * m)))
        n_low = int(round(self.low_frac * m))
        tiers = {}
        for rank, j in enumerate(order):
            if rank < n_high:
                tiers[self.metrics[j]] = "f32"
            elif rank >= m - n_low:
                tiers[self.metrics[j]] = "down"
            else:
                tiers[self.metrics[j]] = "q8"
        return tiers

    def compress(self, samples: np.ndarray, bandwidth_kbps: float,
                 explanation_weight: Optional[Dict[str, float]] = None) -> Tuple[bytes, Dict]:
        x = np.asarray(samples, dtype=np.float64)
        attn = attention_scores(x, self.metrics, explanation_weight)
        tiers = self.plan(attn)
        header = {"n": int(x.shape[0]), "down": self.downsample, "cols": []}
        body = bytearray()
        for j, name in enumerate(self.metrics):
            col, tier = x[:, j], tiers[name]
            if tier == "f32":
                buf = col.astype(np.float32).tobytes()
                header["cols"].append({"m": name, "t": tier})
            elif tier == "q8":
                lo, hi = float(col.min()), float(col.max())
                scale = (hi - lo) / 255 or 1.0
                buf = np.round((col - lo) / scale).astype(np.uint8).tobytes()
                header["cols"].append({"m": name, "t": tier, "lo": lo, "s": scale})
            else:
                buf = col[::self.downsample].astype(np.float32).tobytes()
                header["cols"].append({"m": name, "t": tier})
            body += buf
        level = zlib_level_for_bandwidth(bandwidth_kbps)
        h = json.dumps(header).encode()
        packed = struct.pack(">I", len(h)) + h + zlib.compress(bytes(body), level)
        info = {"tiers": tiers, "attention": dict(zip(self.metrics, np.round(attn, 4).tolist())),
                "zlib_level": level, "raw_bytes": x.astype(np.float32).nbytes, "packed_bytes": len(packed),
                "ratio": round(x.astype(np.float32).nbytes / len(packed), 2)}
        return packed, info

    @staticmethod
    def decompress(packed: bytes) -> Tuple[list, np.ndarray]:
        hlen = struct.unpack(">I", packed[:4])[0]
        header = json.loads(packed[4:4 + hlen])
        body = zlib.decompress(packed[4 + hlen:])
        n, down, offset = header["n"], header["down"], 0
        cols, names = [], []
        for c in header["cols"]:
            names.append(c["m"])
            if c["t"] == "f32":
                col = np.frombuffer(body, np.float32, n, offset).astype(float); offset += 4 * n
            elif c["t"] == "q8":
                q = np.frombuffer(body, np.uint8, n, offset).astype(float); offset += n
                col = c["lo"] + q * c["s"]
            else:
                k = (n + down - 1) // down
                short = np.frombuffer(body, np.float32, k, offset).astype(float); offset += 4 * k
                col = np.repeat(short, down)[:n]
            cols.append(col)
        return names, np.stack(cols, axis=1)
