"""Bounded retries with backoff, and the idempotency rule for streaming.

Retries help with a transient upstream failure: a pool that is briefly unreachable,
a connection reset before any work started. They hurt when they are unbounded or
when they replay work that already had an effect. Two rules keep them safe here.

First, retries are bounded and backed off. We try at most ``max_retries`` extra
times, waiting ``base_delay * 2**attempt`` (plus a little jitter) between tries, so
a struggling pool is not hammered by a retry storm the moment it wobbles.

Second, and this is the one that matters for streaming: once the first token has
been sent to the client, the request is no longer safe to retry. The client has
already seen part of an answer; starting over on another pool would splice two
different generations together. So the gateway may only fail over *before* the
first byte reaches the client. After that, a mid-stream upstream error is surfaced
as a truncated response, not silently retried. ``can_retry`` encodes exactly this.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay: float = 0.2
    max_delay: float = 5.0
    jitter: float = 0.1

    def backoff(self, attempt: int) -> float:
        """Delay before retry ``attempt`` (0-based), exponential with jitter."""
        delay = min(self.max_delay, self.base_delay * (2 ** attempt))
        return delay + random.uniform(0, self.jitter)


def can_retry(policy: RetryPolicy, attempt: int, bytes_streamed: int) -> bool:
    """Whether another attempt is allowed.

    A request is retryable only while nothing has been streamed to the client
    (``bytes_streamed == 0``) and we are still within the attempt budget. Once a
    single token has gone out, the response is committed and must not be replayed.
    """
    if bytes_streamed > 0:
        return False
    return attempt < policy.max_retries


# HTTP status codes from an upstream that are worth another attempt: the pool is
# temporarily unable to serve, not the request being malformed. A 400/401/422 is
# the caller's problem and is never retried.
RETRYABLE_STATUS = frozenset({502, 503, 504})


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUS
