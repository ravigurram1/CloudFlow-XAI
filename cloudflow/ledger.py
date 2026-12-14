"""Tamper-evident, hash-chained ledger for fault and healing events.

Each block stores an event, a timestamp, the previous block's hash and its
own SHA-256 hash, as in a blockchain. Changing or deleting any past record
breaks every hash after it, which ``verify()`` detects. This gives an
auditable record of what the self-healing system saw and did.

This is a single-writer ledger (no consensus). To anchor it externally,
periodically publish ``head_hash`` to a public chain or a write-once store.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Block:
    index: int
    timestamp: float
    event: Dict[str, Any]
    prev_hash: str
    hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps({"index": self.index, "timestamp": self.timestamp,
                              "event": self.event, "prev_hash": self.prev_hash}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()


class HashChainLedger:
    GENESIS = "0" * 64

    def __init__(self) -> None:
        self.blocks: List[Block] = []

    def append(self, event: Dict[str, Any], timestamp: Optional[float] = None) -> Block:
        prev = self.blocks[-1].hash if self.blocks else self.GENESIS
        b = Block(len(self.blocks), time.time() if timestamp is None else timestamp, event, prev)
        b.hash = b.compute_hash()
        self.blocks.append(b)
        return b

    @property
    def head_hash(self) -> str:
        return self.blocks[-1].hash if self.blocks else self.GENESIS

    def verify(self) -> bool:
        prev = self.GENESIS
        for i, b in enumerate(self.blocks):
            if b.index != i or b.prev_hash != prev or b.compute_hash() != b.hash:
                return False
            prev = b.hash
        return True

    def to_jsonl(self, path: str) -> None:
        with open(path, "w") as f:
            for b in self.blocks:
                f.write(json.dumps(asdict(b), default=str) + "\n")

    @classmethod
    def from_jsonl(cls, path: str) -> "HashChainLedger":
        ledger = cls()
        with open(path) as f:
            ledger.blocks = [Block(**json.loads(l)) for l in f if l.strip()]
        return ledger
