"""Check that a major PR carries a filled "Independent review" section.

Reads the PR's label names (comma separated) from `PR_LABELS`. The PR body comes from the
event payload file (`$GITHUB_EVENT_PATH`) in CI, because the runner prints `env:` values into
the job log; `PR_BODY` is the local and test fallback and wins when set. Neither is ever taken
from the command line (PR text is attacker-controlled).

* PR labelled `major`: the body needs a markdown heading "Independent review" (any
  level, case-insensitive, optional trailing colon) whose section holds real text.
  Real text means, after removing HTML comments and placeholders (TODO, TBD, N/A,
  "..."), at least 40 characters that are not whitespace or markdown decoration, not an
  opening "not required", and it names the reviewer model (the word "Opus") and effort
  ("xhigh" or "extra-high"), as CLAUDE.md requires. A "pending, will update" note fails.
* Parsing follows GitHub's rendering: headings inside code fences do not count (a fence closes
  only on the same character, at least as long as the opener), and an unclosed `<!--` hides the
  rest of the body.
* Any other PR: always accepted (the section may be missing or say "not required").

Usage:
    [PR_BODY=...] PR_LABELS=major,tier:T1 uv run python tools/check_review_record.py

Exit status: 0 accepted, 1 the major PR's review record is missing or empty, 2 the PR text
could not be read.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping, Sequence

from pr_event import pr_text

MIN_CHARS = 40
HEADING_TEXT = "independent review"

# An unclosed "<!--" hides the rest of the body, as it does on GitHub.
_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
_MODEL = re.compile(r"\bopus\b", re.IGNORECASE)
_EFFORT = re.compile(r"\b(?:xhigh|extra[- ]high)\b", re.IGNORECASE)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
# A trailing tool-attribution line is not review text; it must not pad a placeholder section.
_FOOTER = re.compile(r"^.*Generated with \[Claude Code\].*$", re.IGNORECASE | re.MULTILINE)
_PLACEHOLDER = re.compile(r"\b(?:TODO|TBD|N/?A)\b|\.{3,}|…", re.IGNORECASE)
_NOT_REQUIRED = re.compile(r"^\W*not\s+required\b", re.IGNORECASE)
_DECORATION = re.compile(r"[\s#*_>|`~=.\-]")


def parse_labels(raw: str) -> list[str]:
    return [label.strip() for label in raw.split(",") if label.strip()]


def _is_review_heading(title: str) -> bool:
    words = title.strip().rstrip(":").strip()
    return " ".join(words.lower().split()) == HEADING_TEXT


def _fenced_lines(lines: list[str]) -> list[bool]:
    """True for every line inside (or opening/closing) a ``` or ~~~ code fence.

    A fence closes only on a line of the same character, at least as long as the opener and
    with nothing after it but whitespace. A backtick fence cannot open on a line whose
    info string contains a backtick (that is inline code).
    """
    flags: list[bool] = []
    fence = ""
    for line in lines:
        if fence:
            flags.append(True)
            closer = _FENCE_CLOSE.match(line)
            if closer and closer.group(1)[0] == fence[0] and len(closer.group(1)) >= len(fence):
                fence = ""
            continue
        opener = _FENCE_OPEN.match(line)
        if opener and not (opener.group(1)[0] == "`" and "`" in opener.group(2)):
            fence = opener.group(1)
            flags.append(True)
        else:
            flags.append(False)
    return flags


def sections(body: str) -> list[str]:
    """Text of every "Independent review" section, with HTML comments already removed."""
    lines = _COMMENT.sub("", body.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
    fenced = _fenced_lines(lines)
    found: list[str] = []
    i = 0
    while i < len(lines):
        m = None if fenced[i] else _HEADING.match(lines[i])
        if not (m and _is_review_heading(m.group(2))):
            i += 1
            continue
        level = len(m.group(1))
        j = i + 1
        while j < len(lines):
            nxt = None if fenced[j] else _HEADING.match(lines[j])
            if nxt and len(nxt.group(1)) <= level:
                break
            j += 1
        found.append("\n".join(lines[i + 1 : j]))
        i = j
    return found


def _problem_with(section: str) -> str | None:
    """Why this section is not a real review record, or None if it is."""
    text = _PLACEHOLDER.sub(" ", _FOOTER.sub(" ", section)).strip()
    if _NOT_REQUIRED.match(text):
        return '"not required" is not acceptable on a major PR'
    if len(_DECORATION.sub("", text)) < MIN_CHARS:
        return f"the section is empty, a placeholder, or shorter than {MIN_CHARS} characters"
    missing = [
        label
        for label, pattern in (
            ('the reviewer model (the word "Opus")', _MODEL),
            ('the reviewer effort ("xhigh" or "extra-high")', _EFFORT),
        )
        if not pattern.search(text)
    ]
    if missing:
        return "the record does not name " + " and ".join(missing)
    return None


def check(body: str, labels: Sequence[str]) -> list[str]:
    """Problems with the PR's review record (empty list means accepted)."""
    if "major" not in {label.strip().lower() for label in labels}:
        return []
    found = sections(body)
    if not found:
        return [
            'major PR: the body has no "Independent review" section '
            "(add a heading with that name and record the review)"
        ]
    reasons = [_problem_with(s) for s in found]
    if any(r is None for r in reasons):
        return []
    return [f'major PR: "Independent review" is not filled in: {reasons[0]}']


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    if argv:
        print("usage: PR_BODY=... PR_LABELS=... check_review_record.py (no arguments)")
        raise SystemExit(2)
    env = os.environ if environ is None else environ
    try:
        pr_body = pr_text(env, "PR_BODY", "body")
    except ValueError as exc:
        print(f"cannot read the PR body: {exc}")
        return 2
    problems = check(pr_body, parse_labels(env.get("PR_LABELS", "")))
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        print(
            "Record the reviewer model (Opus) and effort (xhigh or extra-high), the findings and "
            'how each was resolved under "Independent review", or remove the major label if it '
            'does not apply. A "pending" note does not pass.'
        )
        return 1
    print("review record ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
