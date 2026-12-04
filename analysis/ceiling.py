#!/usr/bin/env python3
"""Print the concurrency ceiling from a harness run.

The ceiling is the highest offered concurrency whose goodput stayed at or above the
SLO target. It is the number the runbook operates below and the number the deck's
one-takeaway slide names. This reads ``loadtest/report/summary.json`` and prints the
ceiling plus the level table, so the value is always tied to the run that produced
it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.metrics import find_ceiling                       # noqa: E402
from harness.slo import load_slo                               # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="loadtest/report/summary.json")
    p.add_argument("--slo", default="loadtest/slo.yaml")
    args = p.parse_args(argv)

    report_path = Path(args.report)
    if not report_path.exists():
        raise SystemExit(f"no report at {report_path}; run `make loadtest` first")

    data = json.loads(report_path.read_text())
    slo = load_slo(args.slo)
    levels = sorted(data["levels"], key=lambda x: x["offered_concurrency"])
    ceiling = find_ceiling(levels, slo)

    print(f"goodput target: {slo.goodput_fraction:.0%}")
    print(f"{'concurrency':>12} {'goodput':>9} {'success':>9} {'ttft_p95_ms':>12} {'e2e_p99_s':>10} {'slo':>5}")
    for lv in levels:
        print(
            f"{lv['offered_concurrency']:>12} "
            f"{lv['goodput_fraction']:>8.1%} "
            f"{lv['success_rate']:>8.1%} "
            f"{_fmt(lv['ttft_p95_ms']):>12} "
            f"{_fmt(lv['e2e_p99_s']):>10} "
            f"{'MET' if lv['slo_met'] else 'MISS':>5}"
        )
    print()
    print(f"ceiling: {ceiling.get('ceiling_concurrency')}")
    print(ceiling.get("note", ""))
    return 0


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v}"


if __name__ == "__main__":
    raise SystemExit(main())
