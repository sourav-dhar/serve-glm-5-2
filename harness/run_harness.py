#!/usr/bin/env python3
"""Run the load test and write the honest metric.

This is the harness entrypoint. It sweeps a set of concurrency levels against an
OpenAI-compatible endpoint, summarises each level against the SLO, finds the full-SLO
concurrency ceiling (the highest contiguous pass), optionally prices the cheapest passing
level, and writes the result to a report directory. It prints nothing it did not measure;
every number in the output came from requests it just sent.

Point ``--base-url`` at the gateway, not the raw engine, so the run exercises auth,
rate limits, and shedding the way real traffic would.

Measurement rules the flags control:

- ``--warmup-requests N``: the first N requests of each level, in send order, are warm-up.
  They stay in ``records-c<N>.jsonl`` (marked ``"warmup": true``) but are excluded from the
  statistics through the measurement window, which opens at the send time of the first
  measured request. A request sent inside the window that finishes later still counts, so no
  slow request is dropped as drain. Throughput divides by the time from the window start to
  the end of the level. The default is 0 (nothing excluded, as the starter did); a real run
  should pass enough to cover the engine's warm-up, for example twice the concurrency.
- ``--deadline-s``: the whole-request deadline, send to last byte. Timeouts are censored at
  this value in the percentiles. It must exceed the SLO's end-to-end bound (FACTS section 5).
- ``--expect-length-stop``: for fixed-length workloads, ``finish_reason=length`` at the
  requested token count is the intended finish and counts as ``ok``. Without it a length stop
  is ``length_truncated`` and does not count toward goodput.
- ``--levels``: concurrency levels, each at least 1 and each once (a repeat would overwrite its
  ``records-c<N>.jsonl``). Bad values exit with status 2 before any request is sent.
- ``--usd-per-hour``: also report the best-cost point, the passing level with the lowest cost
  per million SLO-compliant output tokens. It need not be contiguous with the ceiling.

Usage::

    python -m harness.run_harness \\
        --base-url http://localhost:8080/v1 \\
        --api-key "$TARGET_API_KEY" \\
        --profile sweep \\
        --levels 1,2,4,8,16,32,64,128 \\
        --requests-per-level 200 \\
        --warmup-requests 16 \\
        --slo loadtest/slo.yaml \\
        --out loadtest/report

The secret is read from ``--api-key`` or the ``TARGET_API_KEY`` environment
variable; nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Allow running as a plain script (python harness/run_harness.py) as well as a
# module (python -m harness.run_harness) by putting the repo root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.load_client import RequestSpec, run_level  # noqa: E402
from harness.metrics import (  # noqa: E402
    POPULATION_DEFAULT,
    RequestRecord,
    best_cost_point,
    find_ceiling,
    summarize,
)
from harness.slo import Slo, load_slo  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Load-test an OpenAI-compatible endpoint and report goodput vs load."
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
    p.add_argument(
        "--warmup-requests",
        type=int,
        default=0,
        help="first N requests of each level (by send order) are kept in the raw output "
        "but excluded from the statistics (default 0)",
    )
    p.add_argument(
        "--deadline-s",
        type=float,
        default=RequestSpec.deadline_s,
        help="whole-request deadline in seconds; timeouts are censored at it "
        "(must exceed the SLO's e2e bound; default %(default)s)",
    )
    p.add_argument(
        "--expect-length-stop",
        action="store_true",
        help="finish_reason=length at the requested token count is the intended finish "
        "(fixed-length workloads)",
    )
    p.add_argument(
        "--usd-per-hour",
        type=float,
        default=None,
        help="serving cost per hour; also reports the best-cost point",
    )
    p.add_argument("--slo", default="loadtest/slo.yaml")
    p.add_argument("--out", default="loadtest/report")
    p.add_argument(
        "--prompt-tokens", type=int, default=None, help="override the SLO's prompt token count"
    )
    p.add_argument(
        "--output-tokens", type=int, default=None, help="override the SLO's output token count"
    )
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _parse_levels(raw: str) -> list[int] | str:
    """The concurrency levels in ``raw``, or a message saying why they are refused.

    Blank entries (a trailing comma, stray spaces) are skipped. Every level must be an integer
    of at least 1 and appear once: ``records-c<N>.jsonl`` is named by the level, so a repeat would
    overwrite the first measurement, and the summary refuses two levels at one load.
    """
    levels: list[int] = []
    for part in (x.strip() for x in raw.split(",")):
        if not part:
            continue
        try:
            levels.append(int(part))
        except ValueError:
            return f"--levels must be comma-separated integers; got {part!r}"
    if not levels:
        return "--levels needs at least one concurrency level"
    bad = [c for c in levels if c < 1]
    if bad:
        return f"--levels must all be positive (at least 1); got {bad[0]}"
    repeated = sorted({c for c in levels if levels.count(c) > 1})
    if repeated:
        return (
            f"--levels has a duplicate value ({', '.join(map(str, repeated))}): each level may "
            "appear once, or its records file would be overwritten"
        )
    return levels


def _validate(args: argparse.Namespace, slo: Slo) -> None:
    """Refuse settings that would make the run's numbers meaningless (exit status 2).

    Everything is checked before the first request is sent, so a bad flag cannot cost a
    measurement.
    """
    parser = build_parser()
    if args.profile == "sweep":
        parsed = _parse_levels(args.levels)
        if isinstance(parsed, str):
            parser.error(parsed)
    elif args.base_concurrency < 1:
        parser.error(f"--base-concurrency must be at least 1; got {args.base_concurrency}")
    if args.warmup_requests < 0 or args.warmup_requests >= args.requests_per_level:
        parser.error(
            f"--warmup-requests must be at least 0 and below --requests-per-level "
            f"({args.requests_per_level}); got {args.warmup_requests}, which leaves nothing "
            "to measure"
        )
    if args.deadline_s <= slo.e2e_bound_s:
        parser.error(
            f"--deadline-s ({args.deadline_s}) must exceed the SLO's end-to-end bound "
            f"({slo.e2e_bound_s} s), or timeouts would be censored below a latency they are "
            "scored against"
        )


def _request_shape(args: argparse.Namespace, slo: Slo) -> tuple[int, int]:
    """(prompt tokens, output tokens) the run sends: the overrides, else the SLO file's."""
    return (args.prompt_tokens or slo.prompt_tokens, args.output_tokens or slo.output_tokens)


def _spec(args: argparse.Namespace, slo: Slo) -> RequestSpec:
    prompt_tokens, output_tokens = _request_shape(args, slo)
    return RequestSpec(
        base_url=args.base_url,
        api_key=args.api_key or None,
        model=args.model,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        deadline_s=args.deadline_s,
        expect_length_stop=args.expect_length_stop,
    )


def _measurement_window(
    records: Sequence[RequestRecord], warmup: int
) -> tuple[float, float] | None:
    """The window that excludes the first ``warmup`` requests by send order, or None.

    It opens halfway between the last warm-up send and the first measured send, so it is
    unaffected by clock resolution except for an exact tie between those two sends.
    ``records`` must be in send order, as ``run_level`` returns them.
    """
    if warmup <= 0:
        return None
    last_warm = records[warmup - 1].sent_at or 0.0
    first_measured = records[warmup].sent_at or 0.0
    return ((last_warm + first_measured) / 2.0, math.inf)


async def _measure_level(
    args: argparse.Namespace, spec: RequestSpec, slo: Slo, out_dir: Path, concurrency: int
) -> dict[str, Any]:
    records, duration = await run_level(
        spec, concurrency=concurrency, num_requests=args.requests_per_level
    )
    window = _measurement_window(records, args.warmup_requests)
    measured_s = duration - window[0] if window else duration
    summary = summarize(
        records,
        slo,
        measured_s,
        timeout_s=spec.deadline_s,
        window=window,
        population=POPULATION_DEFAULT,
    )
    summary["offered_concurrency"] = concurrency
    summary["warmup_requests"] = args.warmup_requests
    _write_records(out_dir, concurrency, records, args.warmup_requests)
    _print_level(summary)
    return summary


async def _run_sweep(args: argparse.Namespace, slo: Slo, out_dir: Path) -> dict[str, Any]:
    spec = _spec(args, slo)
    levels = _parse_levels(args.levels)
    assert isinstance(levels, list)  # _validate has already refused anything else
    results: list[dict[str, Any]] = []
    for concurrency in levels:
        print(
            f"level: {concurrency:>4} concurrent x {args.requests_per_level} requests ...",
            flush=True,
        )
        results.append(await _measure_level(args, spec, slo, out_dir, concurrency))
    return _finish("sweep", results, slo, args)


async def _run_spike(args: argparse.Namespace, slo: Slo, out_dir: Path) -> dict[str, Any]:
    """Baseline, then 3x. The service must queue and shed, not cascade."""
    spec = _spec(args, slo)
    base = args.base_concurrency
    results: list[dict[str, Any]] = []
    for name, concurrency in [("baseline", base), ("spike_3x", base * 3)]:
        print(f"phase: {name:>9}  {concurrency:>4} concurrent ...", flush=True)
        summary = await _measure_level(args, spec, slo, out_dir, concurrency)
        summary["phase"] = name
        results.append(summary)
    return _finish("spike", results, slo, args)


def _finish(
    profile: str, results: list[dict[str, Any]], slo: Slo, args: argparse.Namespace
) -> dict[str, Any]:
    best = (
        best_cost_point(results, slo, args.usd_per_hour) if args.usd_per_hour is not None else None
    )
    return {
        "profile": profile,
        "levels": results,
        "ceiling": find_ceiling(results, slo),
        "best_cost": best,
    }


def _write_records(
    out_dir: Path, concurrency: int, records: Sequence[RequestRecord], warmup: int
) -> None:
    """One JSON object per line, in send order. Warm-up lines carry ``"warmup": true``."""
    path = out_dir / f"records-c{concurrency}.jsonl"
    with path.open("w") as fh:
        for i, rec in enumerate(records):
            row = rec.to_json()
            if i < warmup:
                row["warmup"] = True
            fh.write(json.dumps(row) + "\n")


def _print_level(s: dict[str, Any]) -> None:
    truncated = s["n_upstream_truncated"] + s["n_length_truncated"]
    print(
        "  "
        f"good={s['goodput_fraction']:.1%}  "
        f"success={s['success_rate']:.1%}  "
        f"shed={s['shed']}  "
        f"err={s['n_error']}  "
        f"trunc={truncated}  "
        f"timeout={s['n_timeout']}  "
        f"ttft_p95={_fmt(s['ttft_p95_ms'])}ms  "
        f"e2e_p99={_fmt(s['e2e_p99_s'])}s  "
        f"tok/s={s['output_tokens_per_s']}  "
        f"{'MET' if s['slo_met'] else 'MISS'}",
        flush=True,
    )


def _fmt(v: object) -> str:
    return "n/a" if v is None else f"{v}"


def _print_verdict(result: dict[str, Any], usd_per_hour: float | None) -> None:
    ceiling = result["ceiling"]
    print(f"ceiling: {ceiling.get('ceiling_concurrency')}  ({ceiling.get('note')})")
    if usd_per_hour is None:
        return
    best = result["best_cost"]
    if best is None:
        print("best-cost point: none (no level met the full SLO, or none produced good tokens)")
        return
    where = best["offered_concurrency"]
    note = "" if where == ceiling.get("ceiling_concurrency") else "  (differs from the ceiling)"
    print(
        f"best-cost point: concurrency={where}  "
        f"${best['cost_usd_per_million_tokens']:.4f} per million SLO-compliant output tokens "
        f"(token basis: {best['token_basis']}, at ${usd_per_hour}/h){note}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    slo = load_slo(args.slo)
    _validate(args, slo)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_tokens, output_tokens = _request_shape(args, slo)
    runner = _run_spike if args.profile == "spike" else _run_sweep
    started = time.time()
    result = asyncio.run(runner(args, slo, out_dir))
    result["meta"] = {
        "base_url": args.base_url,
        "model": args.model,
        "requests_per_level": args.requests_per_level,
        "started_epoch": started,
        "percentile_population": POPULATION_DEFAULT,
        "deadline_s": args.deadline_s,
        "warmup_requests": args.warmup_requests,
        "expect_length_stop": args.expect_length_stop,
        "usd_per_hour": args.usd_per_hour,
        "slo": {
            # The request shape the run actually used (the overrides when given), not the file's.
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "ttft_p95_ms": slo.ttft_p95_ms,
            "e2e_p99_s": slo.e2e_p99_s,
            "success_rate": slo.success_rate,
            "goodput_fraction": slo.goodput_fraction,
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2))
    print()
    _print_verdict(result, args.usd_per_hour)
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
