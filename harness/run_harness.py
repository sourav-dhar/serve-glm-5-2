#!/usr/bin/env python3
"""Run the load test and write the honest metric.

This is the harness entrypoint. It sweeps a set of concurrency levels against an
OpenAI-compatible endpoint, summarises each level against the SLO, finds the
concurrency ceiling where goodput crosses the target, and writes the result to a
report directory. It prints nothing about GLM-5.2 that it did not measure; every
number in the output came from requests it just sent.

Point ``--base-url`` at the gateway, not the raw engine, so the run exercises auth,
rate limits, and shedding the way real traffic would.

Usage::

    python -m harness.run_harness \\
        --base-url http://localhost:8080/v1 \\
        --api-key "$TARGET_API_KEY" \\
        --profile sweep \\
        --levels 1,2,4,8,16,32,64,128 \\
        --requests-per-level 200 \\
        --slo loadtest/slo.yaml \\
        --out loadtest/report

The secret is read from ``--api-key`` or the ``TARGET_API_KEY`` environment
variable; nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Allow running as a plain script (python harness/run_harness.py) as well as a
# module (python -m harness.run_harness) by putting the repo root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.load_client import RequestSpec, run_level  # noqa: E402
from harness.metrics import find_ceiling, summarize  # noqa: E402
from harness.slo import Slo, load_slo  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Load-test a GLM-5.2 endpoint and report goodput vs load."
    )
    p.add_argument(
        "--base-url", default=os.environ.get("TARGET_BASE_URL", "http://localhost:8080/v1")
    )
    p.add_argument("--api-key", default=os.environ.get("TARGET_API_KEY", ""))
    p.add_argument("--model", default=os.environ.get("MODEL_ID", "zai-org/GLM-5.2"))
    p.add_argument("--profile", choices=["sweep", "spike"], default="sweep")
    p.add_argument(
        "--levels",
        default="1,2,4,8,16,32,64,128",
        help="comma-separated concurrency levels for the sweep",
    )
    p.add_argument(
        "--base-concurrency",
        type=int,
        default=8,
        help="baseline concurrency for the spike profile (spike drives 3x this)",
    )
    p.add_argument("--requests-per-level", type=int, default=200)
    p.add_argument("--slo", default="loadtest/slo.yaml")
    p.add_argument("--out", default="loadtest/report")
    p.add_argument(
        "--prompt-tokens", type=int, default=None, help="override the SLO's prompt token count"
    )
    p.add_argument(
        "--output-tokens", type=int, default=None, help="override the SLO's output token count"
    )
    return p.parse_args(argv)


def _spec(args, slo: Slo) -> RequestSpec:
    return RequestSpec(
        base_url=args.base_url,
        api_key=args.api_key or None,
        model=args.model,
        prompt_tokens=args.prompt_tokens or slo.prompt_tokens,
        output_tokens=args.output_tokens or slo.output_tokens,
    )


async def _run_sweep(args, slo: Slo, out_dir: Path) -> dict:
    spec = _spec(args, slo)
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    results = []
    for concurrency in levels:
        print(
            f"level: {concurrency:>4} concurrent x {args.requests_per_level} requests ...",
            flush=True,
        )
        records, duration = await run_level(
            spec, concurrency=concurrency, num_requests=args.requests_per_level
        )
        summary = summarize(records, slo, duration)
        summary["offered_concurrency"] = concurrency
        results.append(summary)
        _write_records(out_dir, concurrency, records)
        _print_level(summary)
    ceiling = find_ceiling(results, slo)
    return {"profile": "sweep", "levels": results, "ceiling": ceiling}


async def _run_spike(args, slo: Slo, out_dir: Path) -> dict:
    """Baseline, then 3x. The service must queue and shed, not cascade."""
    spec = _spec(args, slo)
    base = args.base_concurrency
    phases = [("baseline", base), ("spike_3x", base * 3)]
    results = []
    for name, concurrency in phases:
        print(f"phase: {name:>9}  {concurrency:>4} concurrent ...", flush=True)
        records, duration = await run_level(
            spec, concurrency=concurrency, num_requests=args.requests_per_level
        )
        summary = summarize(records, slo, duration)
        summary["offered_concurrency"] = concurrency
        summary["phase"] = name
        results.append(summary)
        _write_records(out_dir, concurrency, records)
        _print_level(summary)
    return {"profile": "spike", "levels": results, "ceiling": find_ceiling(results, slo)}


def _write_records(out_dir: Path, concurrency: int, records) -> None:
    path = out_dir / f"records-c{concurrency}.jsonl"
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_json()) + "\n")


def _print_level(s: dict) -> None:
    print(
        "  "
        f"good={s['goodput_fraction']:.1%}  "
        f"success={s['success_rate']:.1%}  "
        f"shed={s['shed']}  "
        f"ttft_p95={_fmt(s['ttft_p95_ms'])}ms  "
        f"e2e_p99={_fmt(s['e2e_p99_s'])}s  "
        f"tok/s={s['output_tokens_per_s']}  "
        f"{'MET' if s['slo_met'] else 'MISS'}",
        flush=True,
    )


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v}"


def main(argv=None) -> int:
    args = parse_args(argv)
    slo = load_slo(args.slo)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = _run_spike if args.profile == "spike" else _run_sweep
    started = time.time()
    result = asyncio.run(runner(args, slo, out_dir))
    result["meta"] = {
        "base_url": args.base_url,
        "model": args.model,
        "requests_per_level": args.requests_per_level,
        "started_epoch": started,
        "slo": {
            "ttft_p95_ms": slo.ttft_p95_ms,
            "e2e_p99_s": slo.e2e_p99_s,
            "success_rate": slo.success_rate,
            "goodput_fraction": slo.goodput_fraction,
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2))
    print()
    ceiling = result["ceiling"]
    print(f"ceiling: {ceiling.get('ceiling_concurrency')}  ({ceiling.get('note')})")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
