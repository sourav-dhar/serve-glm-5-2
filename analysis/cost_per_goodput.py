#!/usr/bin/env python3
"""Self-hosted cost per 1M good output tokens, versus the hosted API price.

The comparison the project ends on: is serving GLM-5.2 yourself cheaper per useful
token than paying a hosted endpoint? "Useful" is the key word. We divide the node's
hourly cost by the *goodput* token rate, not the raw throughput, because tokens that
missed the SLO are not a product you can sell. Counting raw throughput would flatter
the self-hosted side exactly where it is failing its users.

The operating point is the **best-cost point**: the level, among those where every SLO term
passes, with the lowest cost per million SLO-compliant output tokens (``harness.metrics``).
It need not be contiguous with the full-SLO ceiling; ``analysis.ceiling`` prints both. The
output names its token basis: all generated tokens (visible plus reasoning, the primary
metric) or visible tokens only (``--token-basis visible``). Hosted prices are quoted per
output token as the provider defines it, so check the basis before comparing.

Two inputs, and the honesty rule around each:

- **The self-hosted side is a calculation (CALC) on a measurement (MEASURE).** The good-token rate
  is a MEASURE: it comes from a real harness run, and this script refuses to run without
  ``loadtest/report/summary.json``. The node's hourly cost is your cloud or hardware bill, passed
  in as ``NODE_USD_PER_HOUR``; there is no default, because a made-up cloud price is still a
  made-up number. Dollars per million tokens is the price divided by the measured rate: CALC.
  Levels are judged under the SLO the report was scored under (``analysis.report_slo``).
- **The hosted side is a REF.** The hosted output price is quoted from FACTS §1.2
  with its source, as a median and a cross-provider range. We did not set it.

Run it after a real load test:
    NODE_USD_PER_HOUR=32.77 python -m analysis.cost_per_goodput --report loadtest/report/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.report_slo import raw_warning, resolve_slo  # noqa: E402
from harness.metrics import best_cost_point  # noqa: E402

# Hosted GLM-5.2 output pricing, REF from FACTS §1.2.
# Source: https://artificialanalysis.ai/models/glm-5-2 and
#         https://openrouter.ai/z-ai/glm-5.2
HOSTED_OUTPUT_MEDIAN_USD_PER_1M = 4.40
HOSTED_OUTPUT_RANGE_USD_PER_1M = (2.42, 10.25)

BASIS_LABEL = {
    "all": "all generated tokens (visible plus reasoning)",
    "visible": "visible tokens only",
}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="loadtest/report/summary.json")
    p.add_argument(
        "--slo",
        default=None,
        help="an SLO file; must match the report's own SLO when the report records one "
        "(default: the report's, else loadtest/slo.yaml)",
    )
    p.add_argument("--token-basis", choices=sorted(BASIS_LABEL), default="all")
    args = p.parse_args(argv)

    report_path = Path(args.report)
    if not report_path.exists():
        raise SystemExit(f"no report at {report_path}; run `make loadtest` first")

    node_cost_env = os.environ.get("NODE_USD_PER_HOUR")
    if not node_cost_env:
        raise SystemExit(
            "set NODE_USD_PER_HOUR to your node's hourly cost. There is no default; "
            "a guessed cloud price is not a measurement."
        )
    node_usd_per_hour = float(node_cost_env)

    data = json.loads(report_path.read_text())
    slo, _ = resolve_slo(data, args.slo)
    warning = raw_warning(data["levels"])
    if warning:
        print(warning, file=sys.stderr)
    best = best_cost_point(data["levels"], slo, node_usd_per_hour, token_basis=args.token_basis)
    if best is None:
        raise SystemExit(
            "no level in the report passes every SLO term with a non-zero good-token rate, so "
            "there is no SLO-compliant cost to price. Widen the sweep or relax the SLO, then "
            "re-run."
        )

    good_rate = best["good_tokens_per_s"]
    self_hosted_usd_per_1m = best["cost_usd_per_million_tokens"]
    print("Cost per 1M SLO-compliant output tokens")
    print(f"  token basis:            {BASIS_LABEL[args.token_basis]}, of good requests")
    print(f"  operating point:        {best['offered_concurrency']} concurrent (best-cost point)")
    print(
        f"  good tokens (MEASURE):  {good_rate:.1f} tokens/s  "
        f"({good_rate * 3600 / 1e6:.2f} M tokens/hour)"
    )
    print(f"  node cost (input):      ${node_usd_per_hour:.2f} / hour  (your input)")
    print(f"  self-hosted (CALC):     ${self_hosted_usd_per_1m:.2f} / 1M SLO-compliant tokens")
    print(
        "  measured vs calculated: the good-token rate is measured (MEASURE, from "
        f"{report_path}); the cost is calculated (CALC) as node cost / good tokens."
    )
    print()
    print("Hosted GLM-5.2 output price (REF, FACTS §1.2):")
    print(f"  median:                 ${HOSTED_OUTPUT_MEDIAN_USD_PER_1M:.2f} / 1M")
    print(
        f"  across providers:       ${HOSTED_OUTPUT_RANGE_USD_PER_1M[0]:.2f} - "
        f"${HOSTED_OUTPUT_RANGE_USD_PER_1M[1]:.2f} / 1M"
    )
    print()
    cheaper = self_hosted_usd_per_1m < HOSTED_OUTPUT_MEDIAN_USD_PER_1M
    verb = "below" if cheaper else "above"
    ratio = self_hosted_usd_per_1m / HOSTED_OUTPUT_MEDIAN_USD_PER_1M
    print(
        f"Self-hosted is {verb} the hosted median ({ratio:.2f}x). "
        "This is one operating point on one run; sweep the node cost and load to see the curve."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
