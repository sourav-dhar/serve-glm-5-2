"""Run the commands of a cookbook recipe, so a recipe is executed, not just written.

A recipe is a Markdown file under ``docs/cookbook/``. A fenced ``bash`` block whose previous line
is ``<!-- ci:run -->`` is run: each non-blank, non-``#`` line is one command, split with ``shlex``
and run with ``shell=False`` from the repo root. Only commands that start with ``uv run python``,
``python`` or ``make`` are allowed. A fenced ``text`` block whose previous line is
``<!-- ci:expect -->`` and that follows a run block lists output lines: each must appear as a line
of the block's combined stdout, so the documented output cannot drift from the real one.

Usage: ``uv run python tools/run_cookbook.py docs/cookbook/01-score-a-stream.md``
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 120
ALLOWED_PREFIXES = (("uv", "run", "python"), ("python",), ("make",))

_FENCE = re.compile(r"^```(\w+)\s*$")


@dataclass
class Block:
    """One marked ``bash`` block and the output lines the recipe documents for it."""

    line: int
    commands: list[str]
    expect: list[str] = field(default_factory=list)


def extract_blocks(text: str) -> list[Block]:
    """The ``ci:run`` blocks of a recipe, each with the lines of its ``ci:expect`` block."""
    lines = text.splitlines()
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        marker = lines[i].strip()
        fence = _FENCE.match(lines[i + 1]) if i + 1 < len(lines) else None
        if fence and marker in ("<!-- ci:run -->", "<!-- ci:expect -->"):
            end = next((j for j in range(i + 2, len(lines)) if lines[j].strip() == "```"), None)
            if end is None:
                raise ValueError(f"line {i + 2}: fenced block is not closed")
            body = lines[i + 2 : end]
            if marker == "<!-- ci:run -->" and fence.group(1) == "bash":
                cmds = [c.strip() for c in body if c.strip() and not c.strip().startswith("#")]
                blocks.append(Block(line=i + 1, commands=cmds))
            elif marker == "<!-- ci:expect -->" and fence.group(1) == "text":
                if not blocks:
                    raise ValueError(f"line {i + 1}: ci:expect before any ci:run block")
                blocks[-1].expect = [b.rstrip() for b in body if b.strip()]
            else:
                raise ValueError(f"line {i + 1}: {marker} on a {fence.group(1)} block")
            i = end
        i += 1
    return blocks


def check_command(command: str) -> list[str]:
    """The argv of an allowed command; raises ValueError for anything else."""
    argv = shlex.split(command)
    if not any(tuple(argv[: len(p)]) == p for p in ALLOWED_PREFIXES):
        raise ValueError(f"command not allowed (need uv run python, python or make): {command}")
    if argv[0] == "python":
        argv[0] = sys.executable
    return argv


def run_block(block: Block, cwd: Path = ROOT) -> list[str]:
    """Run a block; return its problems (non-zero exit, missing documented output lines)."""
    problems: list[str] = []
    out_lines: set[str] = set()
    for command in block.commands:
        argv = check_command(command)
        done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S)
        if done.returncode != 0:
            problems.append(f"line {block.line}: exit {done.returncode}: {command}")
        out_lines.update(s.rstrip() for s in done.stdout.splitlines())
    problems += [
        f"line {block.line}: output lacks: {e}" for e in block.expect if e not in out_lines
    ]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    paths = list(sys.argv[1:] if argv is None else argv)
    problems: list[str] = []
    for name in paths:
        blocks = extract_blocks(Path(name).read_text(encoding="utf-8"))
        if not blocks:
            problems.append(f"{name}: no ci:run block")
        for b in blocks:
            problems += [f"{name}: {p}" for p in run_block(b)]
    print("\n".join(problems) if problems else "cookbook ok")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
