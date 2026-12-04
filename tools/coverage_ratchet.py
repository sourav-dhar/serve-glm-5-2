"""Per-package coverage floors.

Reads a coverage JSON report (`coverage json`, default `coverage.json`), computes
coverage per top-level package (gateway, harness, analysis, tools) and compares it with
`.coverage-floors.json`. A package below its floor fails. Floors only go up:
`--update` raises each floor to the current value rounded down to 0.1 and never
lowers one.

Usage:
    uv run python -m pytest -q --cov=gateway --cov=harness --cov=analysis --cov=tools --cov-report=json
    uv run python tools/coverage_ratchet.py [--coverage PATH] [--floors PATH] [--update]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FLOORS = ROOT / ".coverage-floors.json"
DEFAULT_COVERAGE = ROOT / "coverage.json"
PACKAGES = ("gateway", "harness", "analysis", "tools")
TOLERANCE = 0.01  # percentage points; absorbs rounding in hand-edited or rounded floors

Floors = dict[str, float]


def _package_of(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.split("/", 1)[0]


def package_coverage(report: dict[str, Any], packages: Sequence[str] = PACKAGES) -> Floors:
    """Percent covered per package, counting statements (and branches when measured).

    A package with no file in the report is absent from the result. A package whose
    files have no statements at all counts as 100 %.
    """
    covered: dict[str, int] = {}
    total: dict[str, int] = {}
    for path, data in report.get("files", {}).items():
        pkg = _package_of(path)
        if pkg not in packages:
            continue
        s = data["summary"]
        covered[pkg] = covered.get(pkg, 0) + s["covered_lines"] + s.get("covered_branches", 0)
        total[pkg] = total.get(pkg, 0) + s["num_statements"] + s.get("num_branches", 0)
    return {p: (100.0 if total[p] == 0 else 100.0 * covered[p] / total[p]) for p in total}


def check(floors: Floors, current: Floors) -> list[str]:
    problems: list[str] = []
    for pkg in sorted(floors):
        if pkg not in current:
            problems.append(f"{pkg}: no coverage data (floor {floors[pkg]}%)")
        elif current[pkg] + TOLERANCE < floors[pkg]:
            problems.append(
                f"{pkg}: coverage {current[pkg]:.2f}% is below the floor {floors[pkg]}%"
            )
    return problems


def _round_down(value: float) -> float:
    return math.floor(value * 10 + 1e-9) / 10


def new_floors(floors: Floors, current: Floors) -> Floors:
    """Each floor raised to the current value rounded down to 0.1; never lowered."""
    out = dict(floors)
    for pkg, pct in current.items():
        out[pkg] = max(out.get(pkg, 0.0), _round_down(pct))
    return dict(sorted(out.items()))


def read_floors(path: Path) -> Floors:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
        for k, v in data.items()
    ):
        raise ValueError(f"{path} must be a JSON object mapping package names to percentages")
    return {str(k): float(v) for k, v in data.items()}


def write_floors(path: Path, floors: Floors) -> None:
    path.write_text(json.dumps(dict(sorted(floors.items())), indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Per-package coverage floors.")
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--floors", type=Path, default=DEFAULT_FLOORS)
    parser.add_argument("--update", action="store_true", help="raise floors to current values")
    args = parser.parse_args(argv)

    try:
        report = json.loads(args.coverage.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"cannot read coverage report {args.coverage}: {exc}")
        return 1
    floors = read_floors(args.floors) if args.floors.exists() else {}
    current = package_coverage(report, tuple({*PACKAGES, *floors}))

    problems = check(floors, current)
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        return 1
    if args.update:
        raised = new_floors(floors, current)
        write_floors(args.floors, raised)
        print("floors updated: " + ", ".join(f"{k} {v}%" for k, v in raised.items()))
        return 0
    print("coverage ratchet ok: " + ", ".join(f"{k} {v:.1f}%" for k, v in sorted(current.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
