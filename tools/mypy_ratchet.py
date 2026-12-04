"""Per-module mypy error ratchet.

Runs mypy with the repository's own configuration (pyproject.toml), counts errors
per file and compares them with `.mypy-baseline.json`:

* a module whose count rises fails;
* a module that is not in the baseline and has any error fails (new code is strict);
* counts may fall; `--update` records the lower counts.

Usage:
    uv run python tools/mypy_ratchet.py [--baseline PATH] [--update [--force]]

`--update` rewrites the baseline but refuses to raise a count or to add a module
with errors, unless `--force` is given.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = ROOT / ".mypy-baseline.json"

# "path.py:12: error: ...", "path.py:12:5: error: ..." or the line-less "path.py: error: ..."; the path is the shortest prefix
# ending in .py/.pyi, so a later "x.py:9: error:" inside a message cannot confuse it.
_ERROR = re.compile(r"^(?P<path>.+?\.pyi?)(?::\d+(?::\d+)?)?: error:")

Baseline = dict[str, int]
RunMypy = Callable[[Path], tuple[str, int]]


def _norm_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def parse_mypy_output(text: str) -> Baseline:
    """Error count per file from mypy output (notes and the summary line are ignored)."""
    counts: Baseline = {}
    for line in text.splitlines():
        m = _ERROR.match(line)
        if m:
            key = _norm_path(m.group("path"))
            counts[key] = counts.get(key, 0) + 1
    return counts


def compare(baseline: Baseline, current: Baseline) -> list[str]:
    """Problems that must fail the check: a rising count, or errors in an unknown module."""
    problems: list[str] = []
    for module in sorted(current):
        now = current[module]
        if now <= 0:
            continue
        if module not in baseline:
            problems.append(
                f"{module}: {now} mypy error(s) in a module that is not in the baseline "
                "(new modules must be clean)"
            )
        elif now > baseline[module]:
            problems.append(f"{module}: mypy errors rose from {baseline[module]} to {now}")
    return problems


def improvements(baseline: Baseline, current: Baseline) -> list[str]:
    """Modules whose count fell (including to zero), as 'module: old -> new'."""
    return [
        f"{m}: {old} -> {current.get(m, 0)}"
        for m, old in sorted(baseline.items())
        if current.get(m, 0) < old
    ]


def updated_baseline(
    baseline: Baseline, current: Baseline, force: bool
) -> tuple[Baseline, list[str]]:
    """New baseline and the reasons for refusing, if any (the old baseline is kept then)."""
    problems = [] if force else compare(baseline, current)
    if problems:
        return dict(baseline), [
            *problems,
            "refusing to raise the baseline (use --force to override)",
        ]
    return {m: n for m, n in sorted(current.items()) if n > 0}, []


def read_baseline(path: Path) -> Baseline:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
        for k, v in data.items()
    ):
        raise ValueError(f"{path} must be a JSON object mapping file paths to error counts")
    return {str(k): int(v) for k, v in data.items()}


def write_baseline(path: Path, baseline: Baseline) -> None:
    ordered = dict(sorted(baseline.items()))
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


def run_mypy(root: Path) -> tuple[str, int]:
    """Run mypy from the repository root with its pyproject configuration."""
    proc = subprocess.run(
        [sys.executable, "-m", "mypy"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout + proc.stderr, proc.returncode


def main(
    argv: Sequence[str] | None = None,
    run_mypy: RunMypy = run_mypy,
    root: Path = ROOT,
) -> int:
    parser = argparse.ArgumentParser(description="Per-module mypy error ratchet.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--update", action="store_true", help="record lower counts")
    parser.add_argument("--force", action="store_true", help="with --update: allow raising")
    args = parser.parse_args(argv)

    output, code = run_mypy(root)
    current = parse_mypy_output(output)
    if code not in (0, 1) or (code == 1 and not current):
        print(f"mypy did not run cleanly (exit {code}); output follows.")
        print(output)
        return 1

    baseline = read_baseline(args.baseline)

    if args.update:
        new, problems = updated_baseline(baseline, current, args.force)
        for p in problems:
            print(p)
        if problems:
            return 1
        write_baseline(args.baseline, new)
        print(f"baseline updated: {len(new)} module(s), {sum(new.values())} error(s)")
        return 0

    problems = compare(baseline, current)
    for p in problems:
        print(f"FAIL {p}")
    for line in improvements(baseline, current):
        print(f"improved {line}  (run with --update to lock it in)")
    if problems:
        failing = {p.split(":")[0] for p in problems}
        shown = "\n".join(
            ln
            for ln in output.splitlines()
            if (m := _ERROR.match(ln)) and _norm_path(m["path"]) in failing
        )
        print("\nmypy errors in the failing modules:\n" + shown)
        return 1
    print(f"mypy ratchet ok: {sum(current.values())} error(s) in {len(current)} module(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
