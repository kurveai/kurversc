"""Bounded reuse of read-only payloads within one validation source phase.

The owner creates a new cache for each fold. Seeds and learner candidates may
share prepared source frames, but fitted models and validation predictions are
never cached here. Capacity only changes execution cost, not the input values.
"""

from collections import OrderedDict

import pandas as pd


def payload_bytes(value):
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(index=True, deep=True).sum())
    if isinstance(value, pd.Series):
        return int(value.memory_usage(index=True, deep=True))
    if isinstance(value, (tuple, list)):
        return sum(payload_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(payload_bytes(item) for item in value.values())
    return 0


class CasePayloadCache:
    """A validation-fold-local LRU; oversized values take the unchanged path."""

    def __init__(self, *, max_bytes=128 * 1024**2):
        if max_bytes < 0:
            raise ValueError("Nonnegative payload-cache capacity required")
        self.max_bytes = int(max_bytes)
        self.entries = OrderedDict()
        self.resident_bytes = 0
        self.peak_bytes = 0
        self.hits = self.misses = self.bypassed = 0

    def get_or_compute(self, key, build):
        if key in self.entries:
            self.hits += 1
            value, size = self.entries.pop(key)
            self.entries[key] = value, size
            return value
        self.misses += 1
        value = build()  # Real failures remain failures, never cache misses.
        size = payload_bytes(value)
        if not self.max_bytes or size > self.max_bytes:
            self.bypassed += 1
            return value
        while self.entries and self.resident_bytes + size > self.max_bytes:
            _, (_, previous) = self.entries.popitem(last=False)
            self.resident_bytes -= previous
        self.entries[key] = value, size
        self.resident_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes)
        return value

    def stats(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            bypassed=self.bypassed,
            resident_bytes=self.resident_bytes,
            peak_bytes=self.peak_bytes,
            maximum_bytes=self.max_bytes,
        )
