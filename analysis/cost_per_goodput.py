#!/usr/bin/env python3
"""Self-hosted cost per 1M good output tokens, versus the hosted API price.

The comparison the project ends on: is serving GLM-5.2 yourself cheaper per useful
token than paying a hosted endpoint? "Useful" is the key word. We divide the node's
hourly cost by the *goodput* token rate, not the raw throughput, because tokens that
missed the SLO are not a product you can sell. Counting raw throughput would flatter
the self-hosted side exactly where it is failing its users.

Two inputs, and the honesty rule around each:

- **The self-hosted side is a MEASURE.** The goodput token rate comes from a real
  harness run; this script refuses to run without ``loadtest/report/summary.json``.
  The node's hourly cost is your cloud or hardware bill, passed in as
  ``NODE_USD_PER_HOUR``; there is no default, because a made-up cloud price is still
  a made-up number.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Hosted GLM-5.2 output pricing, REF from FACTS §1.2.
# Source: https://artificialanalysis.ai/models/glm-5-2 and
#         https://openrouter.ai/z-ai/glm-5.2
HOSTED_OUTPUT_MEDIAN_USD_PER_1M = 4.40
HOSTED_OUTPUT_RANGE_USD_PER_1M = (2.42, 10.25)


def sustainable_good_rate(levels: list) -> tuple[float, int]:
    """The good-token rate at the highest load that still met the SLO.

    Returns ``(good_output_tokens_per_s, concurrency)``. This is the operating
    point a team would actually run at: the most load that still keeps its promise.
    """
    met = [lv for lv in levels if lv.get("slo_met")]
    if not met:
        return 0.0, 0
    best = max(met, key=lambda lv: lv["good_output_tokens_per_s"])
    return best["good_output_tokens_per_s"], best["offered_concurrency"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="loadtest/report/summary.json")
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
    levels = data["levels"]
    good_rate, concurrency = sustainable_good_rate(levels)
    if good_rate <= 0:
        raise SystemExit(
            "no level in the report met the SLO, so there is no sustainable goodput "
            "to price. Widen the sweep or relax the SLO, then re-run."
        )

    good_tokens_per_hour = good_rate * 3600.0
    self_hosted_usd_per_1m = node_usd_per_hour / (good_tokens_per_hour / 1_000_000.0)

    print("Cost per 1M good output tokens")
    print(f"  operating point:        {concurrency} concurrent (highest SLO-met level)")
    print(
        f"  goodput:                {good_rate:.1f} tokens/s  ({good_tokens_per_hour / 1e6:.2f} M tokens/hour)"
    )
    print(f"  node cost:              ${node_usd_per_hour:.2f} / hour  (your input)")
    print(f"  self-hosted (MEASURE):  ${self_hosted_usd_per_1m:.2f} / 1M good output tokens")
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
