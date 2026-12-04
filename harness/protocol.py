"""SSE stream state machine and outcome taxonomy (WP-04).

This file is being built in stages. The outcome taxonomy below is the shared contract between
the protocol parser, the metrics and the gateway; the state machine itself is added by the
protocol work.
"""

from __future__ import annotations

from enum import Enum


class Outcome(str, Enum):
    """What happened to one request. Exactly one per request (FACTS section 5)."""

    OK = "ok"
    LENGTH_TRUNCATED = "length_truncated"
    UPSTREAM_TRUNCATED = "upstream_truncated"
    EMPTY_VISIBLE_ANSWER = "empty_visible_answer"
    ERROR = "error"
    TIMEOUT = "timeout"
    SHED = "shed"
    RATE_LIMITED = "rate_limited"
