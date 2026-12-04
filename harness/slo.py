"""Load the SLO the service is held to.

The SLO is a set of *targets*, chosen up front (FACTS §5.1), not a record of what the
service achieved. The harness reads these targets and reports attainment against
them. The distributional targets (p95 TTFT, p99 end-to-end latency) double as the
per-request bound the goodput definition uses: a request counts toward goodput only
if it succeeded and stayed under both bounds. That operational choice is documented
here and in ``metrics.py`` so a reader knows exactly how goodput was scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Slo:
    """The committed targets for a single request shape."""

    prompt_tokens: int
    output_tokens: int
    ttft_p95_ms: float
    e2e_p99_s: float
    success_rate: float
    goodput_fraction: float

    @property
    def ttft_bound_s(self) -> float:
        """The per-request TTFT bound used to score goodput, in seconds."""
        return self.ttft_p95_ms / 1000.0

    @property
    def e2e_bound_s(self) -> float:
        """The per-request end-to-end bound used to score goodput, in seconds."""
        return self.e2e_p99_s


def load_slo(path: str | Path) -> Slo:
    """Parse ``loadtest/slo.yaml`` into an :class:`Slo`."""
    data = yaml.safe_load(Path(path).read_text())
    request = data.get("request", {})
    targets = data.get("targets", {})
    return Slo(
        prompt_tokens=int(request.get("prompt_tokens", 512)),
        output_tokens=int(request.get("output_tokens", 256)),
        ttft_p95_ms=float(targets["ttft_p95_ms"]),
        e2e_p99_s=float(targets["e2e_p99_s"]),
        success_rate=float(targets["success_rate"]),
        goodput_fraction=float(targets["goodput_fraction"]),
    )
