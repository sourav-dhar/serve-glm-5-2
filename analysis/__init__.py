"""Post-run analysis: read the harness report and render the study's artifacts.

Each module here reads ``loadtest/report/summary.json`` (produced by the harness) and
turns it into one deliverable: the goodput-vs-throughput figure, the printed
concurrency ceiling, or the cost-per-goodput comparison. None of them invents a
number; they read what a run measured.
"""

__all__ = ["goodput_curve", "ceiling", "cost_per_goodput"]
