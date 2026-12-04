"""Per-identity token-bucket rate limiting.

Each identity gets a bucket that refills at ``rate_per_sec`` up to a ceiling of
``burst``. A request takes one token. When the bucket is empty the request is
refused with a 429 and a ``Retry-After`` telling the caller how long until one
token is available. This is a client-fairness control: it stops one tenant from
starving the others. Admission control (shed.py) is the separate, whole-service
control that protects the engine from overload.

The limiter is in-process. A multi-replica gateway that needs a global limit
would back this with Redis; the interface here is the same, so that swap is
local to this file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock
from typing import Dict


@dataclass
class _Bucket:
    tokens: float
    last: float


class RateLimiter:
    """A thread-safe collection of token buckets keyed by identity."""

    def __init__(self, rate_per_sec: float, burst: int, *, clock=time.monotonic) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        if burst <= 0:
            raise ValueError("burst must be positive")
        self.rate = float(rate_per_sec)
        self.burst = int(burst)
        self._clock = clock
        self._buckets: Dict[str, _Bucket] = {}
        self._lock = Lock()

    def _refill(self, bucket: _Bucket, now: float) -> None:
        elapsed = now - bucket.last
        if elapsed > 0:
            bucket.tokens = min(self.burst, bucket.tokens + elapsed * self.rate)
            bucket.last = now

    def check(self, identity: str) -> tuple[bool, float]:
        """Try to spend one token for ``identity``.

        Returns ``(allowed, retry_after_seconds)``. When allowed, ``retry_after``
        is 0. When refused, ``retry_after`` is the wait until the bucket holds one
        token again.
        """
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(identity)
            if bucket is None:
                bucket = _Bucket(tokens=float(self.burst), last=now)
                self._buckets[identity] = bucket
            self._refill(bucket, now)
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0
            deficit = 1.0 - bucket.tokens
            return False, deficit / self.rate
