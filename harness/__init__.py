"""The load-test harness.

A small, dependency-light way to produce the one metric this project is graded on:
goodput versus offered load, and the concurrency ceiling where goodput crosses the
SLO. It drives an OpenAI-compatible endpoint, measures TTFT / ITL / end-to-end
latency per request, and reports attainment against the SLO in ``loadtest/slo.yaml``.

Nothing in here prints a serving number for GLM-5.2. It measures whatever endpoint
you point it at, on your hardware, and writes the result to ``loadtest/report/``.
"""

__all__ = ["slo", "metrics", "load_client", "run_harness"]
