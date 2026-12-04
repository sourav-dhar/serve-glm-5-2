#!/usr/bin/env python3
"""Render the goodput-versus-throughput figure from a harness run.

This is the central picture of the study. It plots two curves against offered
concurrency: raw output throughput (tokens per second the cluster completes) and
goodput throughput (tokens per second from requests that met the SLO). The point the
figure makes is that the two separate: past some load, throughput keeps climbing
while goodput falls, because the extra work misses its deadline. The concurrency
ceiling where goodput crosses the SLO target is marked with a vertical line.

It reads ``loadtest/report/summary.json`` and writes a PNG. It plots only what the
run measured; with no report it refuses rather than drawing a placeholder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                               # noqa: E402

matplotlib.use("Agg")  # headless: render to a file, never open a window
import matplotlib.pyplot as plt                                # noqa: E402

from analysis.report_slo import resolve_slo                    # noqa: E402
from harness.metrics import find_ceiling                       # noqa: E402


def render(summary_path: Path, out_path: Path, slo_path: Path | None = None) -> Path:
    data = json.loads(summary_path.read_text())
    levels = sorted(data["levels"], key=lambda x: x["offered_concurrency"])
    if not levels:
        raise SystemExit("no levels in the report; run the harness first")

    x = [lv["offered_concurrency"] for lv in levels]
    throughput = [lv["output_tokens_per_s"] for lv in levels]
    goodput = [lv["good_output_tokens_per_s"] for lv in levels]

    slo, _scored_under = resolve_slo(data, str(slo_path) if slo_path else None)
    ceiling = find_ceiling(levels, slo)
    ceiling_c = ceiling.get("ceiling_concurrency")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, throughput, marker="o", label="raw throughput (tokens/s)", color="#8a8a8a")
    ax.plot(x, goodput, marker="o", label="goodput (tokens/s within SLO)", color="#0f8f68")
    ax.fill_between(x, goodput, throughput, color="#d94b4b", alpha=0.12,
                    label="throughput the SLO does not count")

    if ceiling_c is not None and ceiling.get("first_failing_concurrency") is not None:
        ax.axvline(ceiling_c, color="#d98a00", linestyle="--", linewidth=1.5)
        ax.text(ceiling_c, ax.get_ylim()[1] * 0.95, f"  ceiling ~ {ceiling_c} concurrent",
                color="#d98a00", va="top", fontsize=9)

    ax.set_xscale("log", base=2)
    ax.set_xlabel("offered concurrency")
    ax.set_ylabel("output tokens / second")
    ax.set_title("Goodput vs throughput")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)

    caption = (
        f"Measured on {data.get('meta', {}).get('base_url', 'the target endpoint')}. "
        f"{ceiling.get('note', '')}"
    )
    fig.text(0.5, -0.02, caption, ha="center", fontsize=8, color="#555555", wrap=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="loadtest/report/summary.json")
    p.add_argument("--slo", default=None,
                   help="SLO file; default is the SLO the report was scored under (meta.slo)")
    p.add_argument("--out", default="loadtest/report/goodput_curve.png")
    args = p.parse_args(argv)

    summary_path = Path(args.report)
    if not summary_path.exists():
        raise SystemExit(f"no report at {summary_path}; run `make loadtest` first")
    out = render(summary_path, Path(args.out), Path(args.slo) if args.slo else None)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
