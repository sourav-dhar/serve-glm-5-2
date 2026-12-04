#!/usr/bin/env python3
"""Print the full-SLO ceiling and the best-cost point from a harness run.

Two different questions, answered side by side:

- The **contiguous full-SLO ceiling** is the highest offered level at which TTFT p95, e2e p99,
  success rate and goodput all meet the SLO, with every lower level passing too. A pass above
  a failing level does not count. It is the load the runbook operates below.
- The **best-cost point** is the passing level with the lowest cost per million SLO-compliant
  output tokens. It needs only its own level to pass, so it can sit above the first failing
  level. Pricing it needs the node's hourly cost (``--usd-per-hour`` or ``NODE_USD_PER_HOUR``).

This reads ``loadtest/report/summary.json`` and prints both with the level table, so each
value is tied to the run that produced it. When the two differ it says so and why. Levels are
judged under the SLO the report was scored under (``meta.slo``); see ``analysis.report_slo``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.report_slo import raw_warning, resolve_slo  # noqa: E402
from harness.metrics import best_cost_point, find_ceiling, level_passes  # noqa: E402

BASIS_LABEL = {
    "all": "all generated tokens (visible plus reasoning) of good requests",
    "visible": "visible tokens only, of good requests",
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
    p.add_argument(
        "--usd-per-hour",
        type=float,
        default=None,
        help="node cost per hour; falls back to NODE_USD_PER_HOUR",
    )
    p.add_argument("--token-basis", choices=sorted(BASIS_LABEL), default="all")
    args = p.parse_args(argv)

    report_path = Path(args.report)
    if not report_path.exists():
        raise SystemExit(f"no report at {report_path}; run `make loadtest` first")

    data = json.loads(report_path.read_text())
    slo, slo_source = resolve_slo(data, args.slo)
    levels = sorted(data["levels"], key=lambda x: x["offered_concurrency"])
    warning = raw_warning(levels)
    if warning:
        print(warning, file=sys.stderr)
    ceiling = find_ceiling(levels, slo)

    populations = sorted(
        {lv["percentile_population"] for lv in levels if "percentile_population" in lv}
    )
    print(f"goodput target: {slo.goodput_fraction:.0%}")
    print(f"scored under {slo_source}")
    if populations:
        print(f"percentile population: {', '.join(populations)}")
    print(
        f"{'concurrency':>12} {'goodput':>9} {'success':>9} {'ttft_p95_ms':>12} "
        f"{'e2e_p99_s':>10}  full SLO"
    )
    for lv in levels:
        passed, failed = level_passes(lv, slo)
        verdict = "PASS" if passed else "FAIL (" + ", ".join(failed) + ")"
        print(
            f"{lv['offered_concurrency']:>12} "
            f"{_pct(lv.get('goodput_fraction')):>9} "
            f"{_pct(lv.get('success_rate')):>9} "
            f"{_fmt(lv.get('ttft_p95_ms')):>12} "
            f"{_fmt(lv.get('e2e_p99_s')):>10}  {verdict}"
        )
    print()
    ceil_value = ceiling["ceiling"]
    print(f"contiguous full-SLO ceiling: {'none' if ceil_value is None else ceil_value}")
    print(ceiling["note"])

    usd_env = os.environ.get("NODE_USD_PER_HOUR")
    usd_per_hour = (
        args.usd_per_hour
        if args.usd_per_hour is not None
        else (float(usd_env) if usd_env else None)
    )
    print()
    if usd_per_hour is None:
        print(
            "best-cost point needs the node's hourly cost: pass --usd-per-hour or set "
            "NODE_USD_PER_HOUR (there is no default; a guessed price is not a measurement)."
        )
        return 0

    best = best_cost_point(levels, slo, usd_per_hour, token_basis=args.token_basis)
    basis = BASIS_LABEL[args.token_basis]
    if best is None:
        print(
            "best-cost point: none (no level passes every SLO term, or no level produced "
            "SLO-compliant tokens)"
        )
        return 0
    at = best["offered_concurrency"]
    print(
        f"best-cost point: {at} concurrent, ${best['cost_usd_per_million_tokens']:.2f} per 1M "
        f"SLO-compliant output tokens at ${usd_per_hour:.2f}/hour"
    )
    print(f"token basis: {basis} ({best['good_tokens_per_s']:.1f} tokens/s)")
    if at == ceil_value:
        print("The ceiling and the best-cost point are the same level.")
    else:
        print(
            "The ceiling and the best-cost point differ: the ceiling needs every level up to it "
            "to pass, while the best-cost point needs only its own level to pass and takes the "
            "cheapest per token. Report them separately; do not read one as the other."
        )
    return 0


def _fmt(v: Any) -> str:
    return "n/a" if v is None else f"{v}"


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{v:.1%}"


if __name__ == "__main__":
    raise SystemExit(main())
