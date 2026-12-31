"""Small helpers: a stage timer and config hashing for the cache."""

import hashlib
import json
import time
from collections import defaultdict
from contextlib import contextmanager


class StageTimer:
    """Accumulate wall-clock time per named stage.

    >>> t = StageTimer()
    >>> with t("fit"):
    ...     pass
    >>> sorted(t.totals)
    ['fit']
    """

    def __init__(self):
        self.totals = defaultdict(float)

    @contextmanager
    def __call__(self, stage):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.totals[stage] += time.perf_counter() - start

    def as_dict(self):
        return {k: round(v, 4) for k, v in self.totals.items()}


def config_hash(config, length=10):
    """Short, stable hash of a JSON-serializable config (used to name cache folders)."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:length]
