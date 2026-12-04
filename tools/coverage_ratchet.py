"""Per-package coverage floors.

Reads a coverage JSON report (`coverage json`, default `coverage.json`), computes
coverage per top-level package and compares it with
`.coverage-floors.json`. A package below its floor fails. Floors only go up:
`--update` raises each floor to the current value rounded down to 0.1 and never
lowers one.

The packages are the single source of truth in `[tool.coverage.run] source` of
pyproject.toml; tests and CI use a plain `--cov`.

`--against <ref>` is a separate check of the floors *file*: a PR must not loosen it. It
reads the same file at the git ref (`git show <ref>:<path>`) and fails if any floor is lower
than the ref's or was dropped. It needs no coverage report. If the file does not exist at the
ref (the PR that introduces it) the check is skipped.

Usage:
    uv run python -m pytest -q --cov --cov-report=json
    uv run python tools/coverage_ratchet.py [--coverage PATH] [--floors PATH] [--update]
    uv run python tools/coverage_ratchet.py --against origin/main
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from base_ref import show_at_ref

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: the dev extra installs tomli
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FLOORS = ROOT / ".coverage-floors.json"
DEFAULT_COVERAGE = ROOT / "coverage.json"
TOLERANCE = 0.01  # percentage points; absorbs rounding in hand-edited or rounded floors

Floors = dict[str, float]


def coverage_sources(pyproject: Path) -> tuple[str, ...]:
    """The measured packages: `[tool.coverage.run] source` in a pyproject.toml."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    source = data.get("tool", {}).get("coverage", {}).get("run", {}).get("source")
    if not isinstance(source, list) or not source or not all(isinstance(s, str) for s in source):
        raise ValueError(f"{pyproject} needs a non-empty [tool.coverage.run] source list")
    return tuple(source)


PACKAGES = coverage_sources(ROOT / "pyproject.toml")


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


def compare_to_base(base: Floors, head: Floors) -> list[str]:
    """Ways the head floors file is looser than the base one (empty list: not looser)."""
    problems: list[str] = []
    for pkg in sorted(base):
        if pkg not in head:
            problems.append(f"{pkg}: floor {base[pkg]}% was removed")
        elif head[pkg] + TOLERANCE < base[pkg]:
            problems.append(f"{pkg}: floor lowered from {base[pkg]}% to {head[pkg]}%")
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
    return parse_floors(path.read_text(encoding="utf-8"), str(path))


def parse_floors(text: str, name: str) -> Floors:
    data = json.loads(text)
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
        for k, v in data.items()
    ):
        raise ValueError(f"{name} must be a JSON object mapping package names to percentages")
    return {str(k): float(v) for k, v in data.items()}


def write_floors(path: Path, floors: Floors) -> None:
    path.write_text(json.dumps(dict(sorted(floors.items())), indent=2) + "\n", encoding="utf-8")


def check_against(path: Path, ref: str) -> int:
    """Fail if the floors file at `path` is looser than the same file at git ref `ref`."""
    try:
        text = show_at_ref(ref, path)
        if text is None:
            print(f"no base file, skipped: {path.name} does not exist at {ref}")
            return 0
        base = parse_floors(text, f"{path.name} at {ref}")
        head = read_floors(path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"cannot compare the floors with {ref}: {exc}")
        return 1
    problems = compare_to_base(base, head)
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        print(f"{path.name} may only get stricter than at {ref}; add tests instead.")
        return 1
    print(f"{path.name} is not looser than at {ref}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Per-package coverage floors.")
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--floors", type=Path, default=DEFAULT_FLOORS)
    parser.add_argument("--update", action="store_true", help="raise floors to current values")
    parser.add_argument(
        "--against",
        metavar="REF",
        help="only check that the floors file is not looser than at this git ref",
    )
    args = parser.parse_args(argv)

    if args.against:
        return check_against(args.floors, args.against)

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
