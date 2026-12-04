"""Inference gateway for GLM-5.2.

The gateway sits in front of one or more vLLM pools. It authenticates callers,
rate-limits per identity, admits or sheds under load, forwards with bounded
retries and cross-engine fallback, and streams the response back over SSE while
recording the latency metrics the load test grades against.

The engine does the model math. The gateway owns everything a company needs
around that math so the service degrades by shedding rather than by cascading.
"""

__all__ = ["config", "auth", "ratelimit", "shed", "retries", "fallback", "metrics"]
