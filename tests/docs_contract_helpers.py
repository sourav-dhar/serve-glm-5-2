"""Pure text checkers behind tests/test_docs_contract.py.

Every function here takes text (or parsed values) and returns a list of error messages or a
value. Nothing reads the repository, so each checker can be unit-tested on a small string and
"meta-tested" by applying a mutation to the real document text in memory.

Conventions (see also the test module):

* Markdown tables and headings inside fenced code blocks are ignored by the parser. That is why
  ``numeric_tables_in_fences`` exists: a numeric table inside a fence could hide an unlabelled
  number.
* A "section" is a heading plus everything below it up to the next heading of the same or a
  higher level, so sub-headings belong to their parent section.

Run ``python tests/docs_contract_helpers.py write-ast-fixture`` to regenerate
``tests/fixtures/docstring_stripped_ast.json`` (see ``ast_fixture_hashes``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABELS = ("REF", "MEASURE", "CALC", "MODEL", "PROXY")

# A run ID is ``run-`` followed by at least six characters from [0-9a-z-], one of them a digit.
# So ``run-day`` and the placeholder ``run-<id>`` are not run IDs.
RUN_ID = re.compile(r"\brun-(?=[0-9a-z-]*\d)[0-9a-z-]{6,}")
PENDING_START = re.compile(r"pending\b", re.IGNORECASE)
PROXY_MODEL = re.compile(r"GLM-4\.7-Flash|Qwen3\.6")

# Arithmetic in a CALC row: an operator between digits (or parentheses), an equals sign next to
# a digit, an explicit spaced minus, or the word "sum". The hyphen is accepted only when spaced,
# so dates and model names such as 2026-12-04 or glm-5-3 do not count.
ARITHMETIC = re.compile(r"[\d)]\s*[+×*/÷−]\s*[\d(]|\d\s+-\s+\d|\d\s*=|=\s*\d|\bsum\b")
URL = re.compile(r"https?://\S+")


# ---------------------------------------------------------------------------------------------
# Text and Markdown structure
# ---------------------------------------------------------------------------------------------


def collapse(text: str) -> str:
    """All whitespace runs replaced by one space, ends stripped."""
    return re.sub(r"\s+", " ", text).strip()


def plain(text: str) -> str:
    """Comment, emphasis, code and quote markers removed, then whitespace collapsed."""
    return collapse(re.sub(r"[#*`>]", "", text))


FENCE = re.compile(r"^\s*(```|~~~)")


def fence_free_lines(text: str) -> list[tuple[int, str]]:
    """(line number, line) for every line outside a fenced code block."""
    out: list[tuple[int, str]] = []
    in_fence = False
    for no, line in enumerate(text.splitlines()):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((no, line))
    return out


def fenced_lines(text: str) -> list[tuple[int, str]]:
    """(line number, line) for every line inside a fenced code block (fence lines excluded)."""
    out: list[tuple[int, str]] = []
    in_fence = False
    for no, line in enumerate(text.splitlines()):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            out.append((no, line))
    return out


@dataclass(frozen=True)
class Heading:
    """A Markdown ATX heading and the line ranges of its text."""

    level: int
    title: str
    line: int
    own_end: int  # first line of the next heading of any level
    full_end: int  # first line of the next heading of the same or a higher level


def headings(text: str) -> list[Heading]:
    """All headings outside code fences, in order."""
    raw = [
        (no, len(m.group(1)), m.group(2).strip())
        for no, line in fence_free_lines(text)
        if (m := re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line))
    ]
    total = len(text.splitlines())
    result: list[Heading] = []
    for i, (no, level, title) in enumerate(raw):
        own_end = raw[i + 1][0] if i + 1 < len(raw) else total
        full_end = next((n for n, lv, _ in raw[i + 1 :] if lv <= level), total)
        result.append(Heading(level, title, no, own_end, full_end))
    return result


def lines_of(text: str, start: int, end: int) -> str:
    return "\n".join(text.splitlines()[start:end])


def section(text: str, pick: Callable[[Heading], bool], children: bool = True) -> str | None:
    """Text of the first heading accepted by ``pick`` (with its sub-sections by default)."""
    for h in headings(text):
        if pick(h):
            return lines_of(text, h.line, h.full_end if children else h.own_end)
    return None


def section_with(text: str, fragment: str) -> str | None:
    """Section whose heading title contains ``fragment`` (case-insensitive)."""
    return section(text, lambda h: fragment.lower() in h.title.lower())


def numbered_section(text: str, number: str) -> str | None:
    """Section whose heading starts with ``number`` as a whole (``5`` or ``5.`` but not ``5.1``)."""
    pattern = re.compile(rf"^(§\s*)?{re.escape(number)}\.?(\s|$)")
    return section(text, lambda h: pattern.match(h.title) is not None)


def slug(title: str) -> str:
    """GitHub-style anchor of a heading title."""
    s = re.sub(r"[^a-z0-9 \-]", "", title.lower())
    return s.strip().replace(" ", "-")


def top_level_bullets(text: str) -> list[str]:
    """Top-level ``- `` bullets (with their indented continuation lines), one string each."""
    bullets: list[list[str]] = []
    for line in text.splitlines():
        if re.match(r"^[-*]\s", line):
            bullets.append([line])
        elif bullets and line.startswith((" ", "\t")):
            bullets[-1].append(line)
        elif not line.strip():
            continue
        else:
            bullets.append([])  # any other block ends the current bullet
    return ["\n".join(b) for b in bullets if b]


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    """A Markdown table: header cells and data rows (cells stripped)."""

    header: list[str]
    rows: list[list[str]]
    line: int


def split_cells(line: str) -> list[str]:
    """Cells of one table line; ``\\|`` is a literal pipe."""
    body = line.strip().replace("\\|", "\x00")
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.replace("\x00", "|").strip() for c in body.split("|")]


SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def is_separator(line: str) -> bool:
    """A table separator row. It must contain a pipe, so a bare ``---`` rule is not one."""
    return "|" in line and SEPARATOR.match(line) is not None


def tables(text: str) -> list[Table]:
    """Every table outside code fences. The separator row is dropped.

    A table is a header line that contains a pipe, a separator row directly below it, and the
    non-blank lines that contain a pipe after that. A missing leading pipe does not end the
    table (GitHub renders such rows too); ``table_format_errors`` reports it.
    """
    lines = fence_free_lines(text)
    found: list[Table] = []
    i = 0
    while i < len(lines) - 1:
        no, line = lines[i]
        nxt_no, nxt = lines[i + 1]
        if "|" in line and nxt_no == no + 1 and is_separator(nxt):
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j][1].strip() and "|" in lines[j][1]:
                rows.append(split_cells(lines[j][1]))
                j += 1
            found.append(Table(split_cells(line), rows, no + 1))
            i = j
        else:
            i += 1
    return found


def table_format_errors(text: str, where: str = "the document") -> list[str]:
    """Table lines that lack the leading pipe, a form GitHub renders but a parser can miss.

    Reports a header row without a leading pipe and any later row of the same table (up to the
    first blank line) that contains a pipe but does not start with one.
    """
    lines = fence_free_lines(text)
    errors: list[str] = []
    i = 0
    while i < len(lines) - 1:
        no, line = lines[i]
        nxt_no, nxt = lines[i + 1]
        if "|" in line and nxt_no == no + 1 and is_separator(nxt):
            if not line.lstrip().startswith("|"):
                errors.append(f"{where}:{no + 1}: table header row has no leading pipe")
            j = i + 2
            while j < len(lines) and lines[j][1].strip() and "|" in lines[j][1]:
                if not lines[j][1].lstrip().startswith("|"):
                    errors.append(
                        f"{where}:{lines[j][0] + 1}: table row has no leading pipe "
                        f"('{lines[j][1].strip()[:40]}')"
                    )
                j += 1
            i = j
        else:
            i += 1
    return errors


def numeric_tables_in_fences(text: str, where: str = "the document") -> list[str]:
    """Markdown table rows with a digit inside a fenced block.

    The table parser ignores fenced blocks, so a numeric table inside one would escape every
    label check.
    """
    return [
        f"{where}:{no + 1}: table row with a number inside a code fence ('{line.strip()[:40]}')"
        for no, line in fenced_lines(text)
        if line.lstrip().startswith("|") and line.count("|") >= 2 and re.search(r"\d", line)
    ]


def empty_cell_errors(text: str, heading_fragment: str, where: str) -> list[str]:
    """Empty or missing cells in every data row of the tables in one section."""
    sec = section_with(text, heading_fragment)
    if sec is None:
        return [f"{where} needs a heading containing '{heading_fragment}'"]
    found = tables(sec)
    if not found:
        return [f"{where}: the '{heading_fragment}' section has no table"]
    errors: list[str] = []
    for t in found:
        for row in t.rows:
            name = row[0][:40] if row else "(empty row)"
            if len(row) != len(t.header):
                errors.append(
                    f"{where}: row '{name}' has {len(row)} cells, the header has {len(t.header)}"
                )
            errors += [
                f"{where}: row '{name}', column '{t.header[k] if k < len(t.header) else k}' is empty"
                for k, cell in enumerate(row)
                if not cell.strip()
            ]
    return errors


# ---------------------------------------------------------------------------------------------
# FACTS label rules
# ---------------------------------------------------------------------------------------------

# Rows of these tables are exempt from the label rules: the section 0 legend.
LEGEND_HEADER = ("Label", "Meaning")


def label_rows(text: str) -> list[tuple[Table, list[str], list[str]]]:
    """(table, row, label cells) for each data row of each non-legend table."""
    out = []
    for t in tables(text):
        if all(name in t.header for name in LEGEND_HEADER):
            continue
        for row in t.rows:
            out.append((t, row, [c for c in row if c in LABELS]))
    return out


def row_name(t: Table, row: list[str], where: str = "FACTS.md") -> str:
    return f"table at {where} line {t.line}, row starting '{row[0][:40]}'"


def value_cell(t: Table, row: list[str], label: str) -> str | None:
    """The cell that holds the row's value: the 'Value' or 'Version' column when the table has
    one, otherwise the cell just left of the label cell. None when the label is the first cell
    (a rules table such as section 6), where the whole row is judged instead.
    """
    for name in ("Value", "Version"):
        if name in t.header and t.header.index(name) < len(row):
            return row[t.header.index(name)]
    k = row.index(label)
    return row[k - 1] if k > 0 else None


def value_has_run_id_or_pending(cell: str) -> bool:
    return PENDING_START.match(cell.strip()) is not None or RUN_ID.search(cell) is not None


def label_count_errors(text: str, where: str = "FACTS.md") -> list[str]:
    return [row_name(t, row, where) for t, row, found in label_rows(text) if len(found) != 1]


def label_errors(text: str, label: str, where: str = "FACTS.md") -> list[str]:
    """Messages for the rows labelled ``label`` that break that label's rule."""
    errors: list[str] = []
    for t, row, found in label_rows(text):
        if found != [label]:
            continue
        whole = " ".join(row)
        name = row_name(t, row, where)
        if label == "REF" and not re.search(r"https?://", whole):
            errors.append(f"{name}: a REF row needs a source URL (https://...)")
        elif label in ("MEASURE", "PROXY"):
            cell = value_cell(t, row, label)
            target = cell if cell is not None else whole
            if cell is None:
                ok = bool(RUN_ID.search(whole) or re.search(r"\bpending\b", whole))
            else:
                ok = value_has_run_id_or_pending(cell)
            if not ok:
                errors.append(
                    f"{name}: the value cell '{target[:40]}' of a {label} row must be `pending` "
                    "or carry a run ID (run- plus at least six characters from [0-9a-z-], one "
                    "a digit); a typed number is not allowed"
                )
            if label == "PROXY" and not PROXY_MODEL.search(whole):
                errors.append(f"{name}: a PROXY row must name GLM-4.7-Flash or Qwen3.6")
        elif label == "MODEL" and not re.search(r"validation|\bpending\b", whole, re.IGNORECASE):
            errors.append(f"{name}: a MODEL row needs 'validation' (the error) or 'pending'")
        elif (
            label == "CALC"
            and value_cell(t, row, label) is not None  # a rules row (label first) has no value
            and not has_arithmetic(whole)
        ):
            errors.append(
                f"{name}: a CALC row must show its arithmetic (an operator between numbers, "
                "an '=' or the word 'sum')"
            )
    return errors


def has_arithmetic(row_text: str) -> bool:
    """True when the row text shows arithmetic, ignoring URLs and code-span backticks."""
    return ARITHMETIC.search(URL.sub(" ", row_text).replace("`", "")) is not None


# ---------------------------------------------------------------------------------------------
# Phrases, SLO targets and definitions
# ---------------------------------------------------------------------------------------------


def phrase_regex(phrase: str) -> str:
    """Regex matching ``phrase`` with any whitespace between its words."""
    return r"\s+".join(re.escape(w) for w in phrase.split())


def remove_phrase(text: str, phrase: str) -> str:
    """``text`` without ``phrase`` (case-insensitive, any whitespace between words)."""
    return re.sub(phrase_regex(phrase), "", text, flags=re.IGNORECASE)


def slo_phrases(slo: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(slo.yaml key, bullet keyword, text FACTS 5.1 must show) for every SLO number.

    The formats are the ones section 5.1 uses: ``2,000 ms``, ``20 s``, ``99%``, ``95%`` and
    ``512-in / 256-out``. An SLO key this function does not know is itself an error
    (``slo_mismatches`` reports it), so a new target cannot be added silently.
    """
    targets = slo["targets"]
    request = slo["request"]
    shapes = {
        "ttft_p95_ms": ("TTFT", f"{targets['ttft_p95_ms']:,} ms"),
        "e2e_p99_s": ("end-to-end", f"{targets['e2e_p99_s']:g} s"),
        "success_rate": ("Success rate", f"{round(targets['success_rate'] * 100):g}%"),
        "goodput_fraction": ("Goodput", f"{round(targets['goodput_fraction'] * 100):g}%"),
    }
    out = [(key, kw, shown) for key, (kw, shown) in shapes.items() if key in targets]
    out.append(
        ("request", "512-in", f"{request['prompt_tokens']}-in / {request['output_tokens']}-out")
    )
    return out


def slo_mismatches(slo: dict[str, Any], facts_slo_section: str) -> list[str]:
    """Differences between loadtest/slo.yaml and the targets listed in FACTS section 5.1."""
    errors = [
        f"slo.yaml target '{k}' has no formatter in slo_phrases(); add one with the format "
        "FACTS 5.1 uses"
        for k in slo["targets"]
        if k not in {key for key, _, _ in slo_phrases(slo)}
    ]
    lines = facts_slo_section.splitlines()
    for key, keyword, shown in slo_phrases(slo):
        if key == "request":
            hits = [ln for ln in lines if shown in ln]
        else:
            hits = [
                ln
                for ln in lines
                if ln.lstrip().startswith("-")
                and keyword.lower() in ln.lower()
                and re.search(rf"(?<![\d,.]){re.escape(shown)}", ln)
            ]
        if not hits:
            errors.append(
                f"FACTS 5.1 must state {key} as '{shown}' (the value in loadtest/slo.yaml) on a "
                f"bullet or line that mentions '{keyword}'"
            )
    return errors


# Top-level bullets of FACTS section 5 and the terms each must keep. Each requirement is a regex
# matched against the lower-cased, whitespace-collapsed bullet without Markdown emphasis.
# (lead regex that finds the bullet, bullet label for messages, [(regex, what it is)])
DEFINITIONS: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        r"^ttft, three variants",
        "TTFT variants",
        [
            (r"ttft \(first-token\):", "the TTFT (first-token) definition"),
            (r"ttft-reasoning:", "the TTFT-reasoning definition"),
            (r"ttft-visible:", "the TTFT-visible definition"),
        ],
    ),
    (
        r"^inter-chunk latency versus inter-token",
        "inter-chunk versus inter-token latency",
        [(r"inter-chunk", "inter-chunk latency"), (r"inter-token", "inter-token latency")],
    ),
    (
        r"^full-slo ceiling",
        "full-SLO ceiling",
        [(r"contiguous", "the word 'contiguous'")],
    ),
    (
        r"^best-cost point",
        "best-cost point",
        [
            (r"best_cost_point", "the name `best_cost_point`"),
            (r"every slo term (passes|passing)\b", "'every SLO term passes'"),
        ],
    ),
    (
        r"^burst success criteria",
        "burst success criteria",
        [
            (r"admitted-request p99", "the admitted-request p99 criterion"),
            (r"429 fraction", "the 429 fraction criterion"),
            (r"time to recover", "the time-to-recover criterion"),
            (r"no 5xx", "the no-5xx criterion"),
        ],
    ),
]


def definition_errors(section_text: str) -> list[str]:
    """Missing metric definitions in FACTS section 5 (and its sub-sections)."""
    bullets = [plain(b).lower() for b in top_level_bullets(section_text)]
    # plain() drops the bold markers, so a lead such as "**Best-cost point.**" starts the bullet
    # after the "- " marker.
    bullets = [re.sub(r"^[-*]\s+", "", b) for b in bullets]
    errors: list[str] = []
    for lead, label, needs in DEFINITIONS:
        bullet = next((b for b in bullets if re.match(lead, b)), None)
        if bullet is None:
            errors.append(f"FACTS section 5 lost its '{label}' bullet (starting /{lead}/)")
            continue
        errors += [
            f"FACTS section 5, '{label}' bullet: missing {what} (/{rx}/)"
            for rx, what in needs
            if not re.search(rx, bullet)
        ]
    return errors


def claim_type_errors(section_text: str) -> list[str]:
    """FACTS section 6 must keep the two PROXY sentences, whatever the markup around them."""
    low = plain(section_text).lower()
    errors = []
    if "never presented as glm-5.3" not in low:
        errors.append("FACTS section 6 must say PROXY results are 'never presented as GLM-5.3'")
    if not re.search(r"proxy number is (never|not) printed without a run id", low):
        errors.append("FACTS section 6 must say a PROXY number is never printed without a run ID")
    return errors


# ---------------------------------------------------------------------------------------------
# SPEC target and wording
# ---------------------------------------------------------------------------------------------

GLM_5_2_OK = re.compile(r"\bREF\b|lineage|superseded|https?://", re.IGNORECASE)


def glm_5_2_errors(text: str, where: str) -> list[str]:
    """Lines that name GLM-5.2 without REF, lineage, superseded or a URL on the same line."""
    return [
        f"{where}:{no + 1}: GLM-5.2 appears without REF, lineage, superseded or a URL"
        for no, line in enumerate(text.splitlines())
        if "GLM-5.2" in line and not GLM_5_2_OK.search(line)
    ]


def _word(*fragments: str) -> str:
    return "".join(fragments)


# The words are assembled from fragments so no file of the repository, this one included,
# contains them and the sweep can run over every Python file.
BANNED_WORDS = re.compile(
    rf"\b({_word('cap', 'stone')}|{_word('stud', 'ents?')}|{_word('grad', 'ed')})\b",
    re.IGNORECASE,
)


def banned_word_lines(text: str) -> list[int]:
    """1-based numbers of the lines that contain a banned whole word."""
    return [no for no, line in enumerate(text.splitlines(), 1) if BANNED_WORDS.search(line)]


# ---------------------------------------------------------------------------------------------
# Table shape, first cells, pinned phrases
# ---------------------------------------------------------------------------------------------


def cell_count_errors(text: str, where: str) -> list[str]:
    """Data rows whose number of cells differs from the header's (outside code fences)."""
    return [
        f"{where}: table at line {t.line}: row '{row[0][:40] if row else ''}' has {len(row)} "
        f"cells, the header has {len(t.header)}"
        for t in tables(text)
        for row in t.rows
        if len(row) != len(t.header)
    ]


def first_cells_missing(sec: str, ids: Iterable[str]) -> list[str]:
    """Ids (``WP-15``) that are not the start of the FIRST cell of some table row in ``sec``.

    Naming an id in another row (a comparator, a note) does not count.
    """
    firsts = [row[0] for t in tables(sec) for row in t.rows if row]
    return [
        i for i in ids if not any(re.match(rf"{re.escape(i)}(?![0-9a-z])", cell) for cell in firsts)
    ]


def missing_phrases(text: str, phrases: Iterable[str]) -> list[str]:
    """Phrases absent from ``text``. Both sides go through ``plain`` and are lower-cased, so
    emphasis, code ticks, wrapping and case do not matter."""
    haystack = plain(text).lower()
    return [p for p in phrases if plain(p).lower() not in haystack]


def forbidden_matches(text: str, patterns: Iterable[str], where: str) -> list[str]:
    """Messages for every regex in ``patterns`` that matches the plain text (case-insensitive)."""
    flat = collapse(re.sub(r"[#*`]", "", text))  # unlike ``plain`` this keeps ">" in ">= 0.29"
    return [
        f"{where}: matches forbidden /{rx}/"
        for rx in patterns
        if re.search(rx, flat, re.IGNORECASE)
    ]


# ---------------------------------------------------------------------------------------------
# Hosted prices: row and column agreement with FACTS 1.2
# ---------------------------------------------------------------------------------------------

PRICE_BASE_KEYS = ("usd_per_million_input", "usd_per_million_output")


def money_prefix(cell: str) -> float | None:
    """The dollar amount a cell starts with (``$1.40``, ``$0.26 per million``), else None."""
    m = re.match(r"\s*\$?(\d+(?:\.\d+)?)", cell.replace(",", ""))
    return float(m.group(1)) if m else None


def price_errors(data: dict[str, Any], sec: str) -> list[str]:
    """Differences between data/hosted_prices.json and the FACTS section 1.2 tables.

    * Each entry needs one row of the table with Input and Output columns that carries the
      entry's source URL and whose Input cell equals ``usd_per_million_input`` and whose Output
      cell equals ``usd_per_million_output`` (so a swap of the two columns is detected).
    * Each other ``usd_per_million_<thing>`` needs a REF row, in a table with Value and Label
      columns, whose first cell starts with the thing's name (``cache_read`` -> ``Cache-read``),
      that carries the source URL, and whose Value cell starts with that amount.
    """
    found = tables(sec)
    price_tables = [t for t in found if "Input" in t.header and "Output" in t.header]
    value_tables = [t for t in found if "Value" in t.header and "Label" in t.header]
    errors: list[str] = []
    if not price_tables:
        errors.append("FACTS 1.2 has no table with Input and Output columns")
    for p in data["prices"]:
        url = p["source"].rstrip("/")
        want_in, want_out = float(p["usd_per_million_input"]), float(p["usd_per_million_output"])
        ok = False
        for t in price_tables:
            i, o = t.header.index("Input"), t.header.index("Output")
            for row in t.rows:
                if len(row) != len(t.header) or url not in " ".join(row):
                    continue
                got_in, got_out = money_prefix(row[i]), money_prefix(row[o])
                ok = ok or (
                    got_in is not None
                    and got_out is not None
                    and abs(got_in - want_in) < 1e-9
                    and abs(got_out - want_out) < 1e-9
                )
        if not ok:
            errors.append(
                f"{p['provider']}: no row with its source URL has Input {want_in} and Output "
                f"{want_out} in those columns"
            )
        for key, value in p.items():
            if not key.startswith("usd_per_million_") or key in PRICE_BASE_KEYS:
                continue
            thing = key.removeprefix("usd_per_million_")
            name = re.compile(r"[ -]".join(map(re.escape, thing.split("_"))), re.IGNORECASE)
            stated = [
                money_prefix(row[t.header.index("Value")])
                for t in value_tables
                for row in t.rows
                if len(row) == len(t.header)
                and name.match(row[0])
                and row[t.header.index("Label")] == "REF"
                and url in " ".join(row)
            ]
            if not any(s is not None and abs(s - float(value)) < 1e-9 for s in stated):
                errors.append(
                    f"{p['provider']}: no REF row named '{thing}' with its source URL states "
                    f"{key}={value} in the Value column (it states {stated})"
                )
    return errors


# ---------------------------------------------------------------------------------------------
# CALC recomputation
# ---------------------------------------------------------------------------------------------

_EQUATION = re.compile(r"([\d,.\s×*+−/()]+)=\s*(\d[\d,]*(?:\.\d+)?)")
_SAFE_EXPR = re.compile(r"^[\d.+\-*/() ]+$")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def equation_results(text: str) -> list[tuple[str, str, float | None]]:
    """(left side, stated result, recomputed left side) for each ``expression = number`` found.

    The left side is the run of digits, operators (``× * + − /``) and parentheses just before an
    equals sign. A left side that is not a plain arithmetic expression (unbalanced parentheses,
    a chained equality) gives ``None`` and is skipped by the caller.
    """
    out: list[tuple[str, str, float | None]] = []
    for line in URL.sub(" ", text).splitlines():
        for m in _EQUATION.finditer(line):
            left = m.group(1).strip().lstrip(",.)").strip()
            if not re.search(r"\d", left):
                continue
            expr = left.replace("×", "*").replace("−", "-").replace(",", "")
            value: float | None = None
            if _SAFE_EXPR.match(expr) and re.search(r"[+\-*/]", expr):
                try:
                    value = float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307
                except (SyntaxError, ZeroDivisionError, TypeError):
                    value = None
            out.append((left, m.group(2), value))
    return out


def equation_errors(text: str, where: str) -> list[str]:
    """Stated results that differ from the recomputed left side beyond the rounding of the
    stated number's last decimal."""
    errors = []
    for left, stated, value in equation_results(text):
        if value is None:
            continue
        tolerance = 0.5 * 10 ** -_decimals(stated) * (1 + 1e-9)
        if abs(value - _number(stated)) > tolerance:
            errors.append(f"{where}: '{left} = {stated}' recomputes to {value:g}")
    return errors


_GIB = re.compile(r"([\d,]{9,}) B(?: = [\d.]+ TB)?\s*(?:=|\()\s*([\d,]+\.\d+) GiB")


def gib_errors(text: str, where: str) -> list[str]:
    """``<bytes> B = <x> GiB`` and ``<bytes> B (<x> GiB)`` pairs that disagree (GiB = 2**30)."""
    errors = []
    for m in _GIB.finditer(text):
        got = _number(m.group(1)) / 2**30
        if abs(got - _number(m.group(2))) > 0.5 * 10 ** -_decimals(m.group(2)) * (1 + 1e-9):
            errors.append(f"{where}: {m.group(1)} B is {got:.2f} GiB, not {m.group(2)}")
    return errors


def _rows(text: str, header_has: str) -> list[tuple[Table, list[str]]]:
    return [
        (t, row)
        for t in tables(text)
        if header_has in t.header
        for row in t.rows
        if len(row) == len(t.header)
    ]


def _dollar(cell: str) -> float | None:
    m = re.search(r"\$(\d+(?:\.\d+)?)", cell.replace(",", ""))
    return float(m.group(1)) if m else None


def modal_rate_errors(text: str) -> list[str]:
    """Per-second rate x 3,600 must give the per-hour rate, and the 1 x and 8 x node rows must be
    the per-GPU hourly rate times the count (all read from the text)."""
    errors: list[str] = []
    hourly: dict[str, float] = {}
    for t, row in _rows(text, "Per hour"):
        rate = re.search(r"\$(0\.\d+) per GPU-second", row[1])
        per_hour = _dollar(row[t.header.index("Per hour")])
        if rate and per_hour is not None:
            hourly[row[0]] = per_hour
            if round(float(rate.group(1)) * 3600, 2) != per_hour:
                errors.append(
                    f"{row[0]}: {rate.group(1)} x 3,600 = {float(rate.group(1)) * 3600:.4f}, "
                    f"not {per_hour}"
                )
    for _, row in _rows(text, "Value"):
        m = re.match(r"(\d+) × (\w+) node rate", row[0])
        if not m or m.group(2) not in hourly:
            continue
        want = round(int(m.group(1)) * hourly[m.group(2)], 2)
        got = _dollar(row[1])
        if got != want:
            errors.append(f"{row[0]}: states {got}, {m.group(1)} x {hourly[m.group(2)]} = {want}")
    for gpu in ("H200", "B200"):
        if gpu not in hourly:
            errors.append(f"no {gpu} per-GPU hourly rate found in the Modal rates table")
    return errors


def hosted_cost_errors(text: str, prompt_tokens: int, output_tokens: int) -> list[str]:
    """The blended price and the cost per million output tokens, recomputed from the Z.ai list
    price row of FACTS 1.2 and the reference request shape (512-in / 256-out)."""
    price_row = next(
        (
            (t, row)
            for t, row in _rows(text, "Input")
            if "Output" in t.header and row[0].startswith("Z.ai first-party list price, GLM-5.3")
        ),
        None,
    )
    if price_row is None:
        return ["FACTS 1.2 has no Z.ai first-party list price row for GLM-5.3"]
    t, row = price_row
    p_in, p_out = _dollar(row[t.header.index("Input")]), _dollar(row[t.header.index("Output")])
    assert p_in is not None and p_out is not None
    blended = (prompt_tokens * p_in + output_tokens * p_out) / (prompt_tokens + output_tokens)
    per_output = prompt_tokens / output_tokens * p_in + p_out
    wanted = {
        "Blended price at the reference mix": blended,
        "Hosted cost per million OUTPUT tokens": per_output,
    }
    errors = []
    for prefix, expected in wanted.items():
        found = [r for _, r in _rows(text, "Value") if r[0].startswith(prefix)]
        if not found:
            errors.append(f"FACTS 1.2 has no row starting '{prefix}'")
        for r in found:
            if _dollar(r[1]) != round(expected, 2):
                errors.append(f"'{prefix}': states {_dollar(r[1])}, recomputes to {expected:.4f}")
    return errors


def weight_errors(text: str) -> list[str]:
    """The weight-size rows of FACTS 3: census sum, reconciliation, 4-bit, BF16 and GLM-4.7-Flash
    arithmetic, recomputed from the numbers each row shows."""
    rows = {r[0]: r for _, r in _rows(text, "Arithmetic and source")}
    errors: list[str] = []

    def row(prefix: str) -> list[str] | None:
        found = next((r for k, r in rows.items() if k.startswith(prefix)), None)
        if found is None:
            errors.append(f"FACTS 3 has no weight row starting '{prefix}'")
        return found

    def bytes_of(cell: str) -> float:
        return _number(cell.split(" B")[0])

    if r := row("The same, from the Hub's tensor census"):
        m = re.match(r"([\d,]+) × 1 \+ ([\d,]+) × 2 \+ ([\d,]+) × 4", r[3])
        if not m:
            errors.append("census row: cannot find 'a × 1 + b × 2 + c × 4'")
        else:
            a, b, c = (_number(x) for x in m.groups())
            if a + 2 * b + 4 * c != bytes_of(r[1]):
                errors.append(f"census row: sum is {a + 2 * b + 4 * c:,.0f}, not {r[1]}")
    if r := row("Reconciling the census"):
        m = re.match(r"([\d,]+) − ([\d,]+) = ([\d,]+) = ([\d,]+) \([^)]*\) \+ ([\d,]+)", r[3])
        if not m:
            errors.append("reconciliation row: cannot find 'A − B = C = D (...) + E'")
        else:
            a, b, c, d, e = (_number(x) for x in m.groups())
            if a - b != c or d + e != c or bytes_of(r[1]) != c:
                errors.append(
                    f"reconciliation row: {a:,.0f} − {b:,.0f} = {c:,.0f} = {d:,.0f} + {e:,.0f}?"
                )
    if r := row("Naive 4-bit arithmetic"):
        m = re.match(r"([\d,]+) × 0\.5 byte", r[3])
        gb = re.match(r"([\d.]+) GB = ([\d.]+) GiB", r[1])
        if not (m and gb):
            errors.append("4-bit row: cannot find 'N × 0.5 byte' and 'X GB = Y GiB'")
        else:
            size = _number(m.group(1)) * 0.5
            if round(size / 1e9, 1) != float(gb.group(1)) or round(size / 2**30, 1) != float(
                gb.group(2)
            ):
                errors.append(
                    f"4-bit row: {size:,.0f} B is {size / 1e9:.1f} GB, {size / 2**30:.1f} GiB"
                )
    if r := row("GLM-5.3 BF16"):
        m = re.match(r"([\d,]+) × 2 bytes", r[3])
        if not m or _number(m.group(1)) * 2 != bytes_of(r[1]):
            errors.append(f"BF16 row: parameters × 2 bytes does not give {r[1][:20]}")
        tb = re.search(r"= ([\d.]+) TB", r[1])
        if tb and abs(float(tb.group(1)) - bytes_of(r[1]) / 1e12) > 0.0005 + 1e-9:
            errors.append(f"BF16 row: {bytes_of(r[1]):,.0f} B is {bytes_of(r[1]) / 1e12:.3f} TB")
    if r := row("GLM-4.7-Flash BF16"):
        m = re.match(r"([\d,]+) BF16 parameters × 2 bytes = ([\d,]+) B", r[3])
        if not m or _number(m.group(1)) * 2 != _number(m.group(2)):
            errors.append("GLM-4.7-Flash row: parameters × 2 bytes does not give the stated bytes")
    return errors


def kv_errors(text: str) -> list[str]:
    """Latent, indexer and total KV bytes per token, recomputed from the layer counts they cite."""
    rows = {r[0]: r for _, r in _rows(text, "Arithmetic")}
    errors: list[str] = []

    def row(prefix: str) -> list[str] | None:
        found = next((r for k, r in rows.items() if k.startswith(prefix)), None)
        if found is None:
            errors.append(f"FACTS 3 has no KV row starting '{prefix}'")
        return found

    latent = indexer = None
    r = row("Latent KV values per token")
    if r:
        m = re.search(
            r"`kv_lora_rank`\s*(\d+)\s*\+\s*`qk_rope_head_dim`\s*(\d+)\)\s*=\s*(\d+) per layer"
            r"\s*×\s*(\d+) layers",
            r[3],
        )
        if not m:
            errors.append("Latent KV row: cannot find 'rank + rope = N per layer × L layers'")
        else:
            a, b, per_layer, layers = (int(x) for x in m.groups())
            latent = per_layer * layers
            if a + b != per_layer:
                errors.append(f"Latent KV row: {a} + {b} is {a + b}, not {per_layer}")
            if _number(r[1]) != latent:
                errors.append(f"Latent KV row: {per_layer} × {layers} = {latent}, not {r[1]}")
    r = row("Indexer key values per token")
    if r:
        m = re.search(r"`index_head_dim`\s*(\d+)\s*×\s*(\d+) layers", r[3])
        if not m:
            errors.append("Indexer row: cannot find 'index_head_dim N × L layers'")
        else:
            indexer = int(m.group(1)) * int(m.group(2))
            if _number(r[1]) != indexer:
                errors.append(f"Indexer row: states {r[1]}, recomputes to {indexer}")
    if latent is None or indexer is None:
        return errors
    for prefix, base in (
        ("Latent KV bytes per token", latent),
        ("Indexer bytes per token", indexer),
        ("Total KV bytes per token", latent + indexer),
    ):
        r = row(prefix)
        if not r:
            continue
        pairs = re.findall(r"([\d,]+) B(?: \(([\d.]+) KiB\))?", r[1])
        if len(pairs) != 2:
            errors.append(f"{prefix}: expected a BF16 and an FP8 value, found {pairs}")
            continue
        for (stated, kib), width in zip(pairs, (2, 1), strict=True):
            if _number(stated) != base * width:
                errors.append(f"{prefix}: {base} × {width} = {base * width}, not {stated}")
            elif kib and abs(float(kib) - base * width / 1024) > 0.5 * 10 ** -_decimals(kib) + 1e-9:
                errors.append(f"{prefix}: {stated} B is {base * width / 1024:.2f} KiB, not {kib}")
    return errors


# ---------------------------------------------------------------------------------------------
# ROADMAP and lab-coverage consistency
# ---------------------------------------------------------------------------------------------

COVERAGE_STATUSES = ("todo", "in-progress", "done", "proxy-done", "parked", "blocked")
COVERAGE_PARTS = {"L": "L (private plan)", "D": "D (starter defects)", "X": "X (beyond plan)"}


def coverage_count_errors(text: str) -> list[str]:
    """The Counts table of docs/lab-coverage.md against the counts recomputed from its rows."""
    counts: dict[str, dict[str, int]] = {p: dict.fromkeys(COVERAGE_STATUSES, 0) for p in "LDX"}
    seen: set[str] = set()
    errors: list[str] = []
    for t in tables(text):
        if t.header[:1] != ["ID"]:
            continue
        for row in t.rows:
            m = re.fullmatch(r"([LDX])-\d+", row[0])
            if not m:
                continue
            if row[0] in seen:
                errors.append(f"{row[0]} appears twice")
            seen.add(row[0])
            status = row[-1].strip()
            if status not in COVERAGE_STATUSES:
                errors.append(f"{row[0]}: unknown status '{status}'")
            else:
                counts[m.group(1)][status] += 1
    table = next((t for t in tables(text) if t.header[:2] == ["Part", "Rows"]), None)
    if table is None:
        return [*errors, "lab-coverage.md has no Counts table (Part | Rows | ...)"]
    shown = {r[0]: [int(x) for x in r[1:]] for r in table.rows}
    total = [0] * (1 + len(COVERAGE_STATUSES))
    for part, label in COVERAGE_PARTS.items():
        expected = [sum(counts[part].values()), *(counts[part][s] for s in COVERAGE_STATUSES)]
        total = [a + b for a, b in zip(total, expected, strict=True)]
        if shown.get(label) != expected:
            errors.append(f"Counts row '{label}' shows {shown.get(label)}, rows give {expected}")
    if shown.get("Total") != total:
        errors.append(f"Counts row 'Total' shows {shown.get('Total')}, rows give {total}")
    return errors


def roadmap_status_errors(text: str, session_note_exists: Callable[[str], bool]) -> list[str]:
    """ROADMAP status table: a WP-03 row exists, statuses are known, and every ``done`` row names
    a session note (a ``docs/sessions/*.md`` path) that exists."""
    table = next((t for t in tables(text) if t.header[:1] == ["WP"] and "Status" in t.header), None)
    if table is None:
        return ["ROADMAP has no status table (header starts with 'WP')"]
    s, n = table.header.index("Status"), table.header.index("Session note")
    errors: list[str] = []
    ids = [row[0] for row in table.rows]
    if "WP-03" not in ids:
        errors.append("the ROADMAP status table has no WP-03 row")
    for row in table.rows:
        status = row[s]
        if status not in ("todo", "in-progress", "done", "blocked", "parked"):
            errors.append(f"{row[0]}: unknown status '{status}'")
        if status == "done":
            paths = re.findall(r"docs/sessions/[\w.\-]+\.md", row[n])
            if not paths:
                errors.append(f"{row[0]} is done but names no docs/sessions/*.md note")
            errors += [
                f"{row[0]} is done but {p} does not exist"
                for p in paths
                if not session_note_exists(p)
            ]
    return errors


# ---------------------------------------------------------------------------------------------
# AST fingerprints: the pinned files change in docstrings only (most entries date from WP-03;
# analysis/goodput_curve.py pins WP-04 code; harness/metrics.py left the list in WP-04, which
# rewrote it on purpose)
# ---------------------------------------------------------------------------------------------

AST_FIXTURE = "tests/fixtures/docstring_stripped_ast.json"
AST_FILES = (
    "harness/__init__.py",
    "harness/mock_engine.py",
    "analysis/__init__.py",
    "analysis/goodput_curve.py",
)
_DOC_HOLDERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove the first string-constant statement of every module, class and function body."""
    for node in ast.walk(tree):
        if isinstance(node, _DOC_HOLDERS) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = node.body[1:]
    return tree


def _canonical(node: object) -> object:
    """A Python-version-independent form of an AST: fields that are None or empty are left out
    (their presence differs between Python 3.10, 3.12 and 3.13), positions are not included.
    """
    if isinstance(node, ast.AST):
        fields = [
            (name, _canonical(value))
            for name, value in ast.iter_fields(node)
            if name != "type_params" and value is not None and value != []
        ]
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_canonical(v) for v in node]
    return repr(node)


def docstring_stripped_hash(source: str) -> str:
    """SHA-256 of the AST of ``source`` with docstrings removed (formatting does not matter)."""
    tree = strip_docstrings(ast.parse(source))
    blob = json.dumps(_canonical(tree), separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def ast_fixture_hashes(root: Path, files: Iterable[str] = AST_FILES) -> dict[str, str]:
    return {rel: docstring_stripped_hash((root / rel).read_text(encoding="utf-8")) for rel in files}


def main(argv: list[str]) -> int:
    if argv == ["write-ast-fixture"]:
        root = Path(__file__).resolve().parent.parent
        data = {
            "algorithm": "sha256 of the canonical AST with docstrings removed "
            "(tests/docs_contract_helpers.py: docstring_stripped_hash)",
            "files": ast_fixture_hashes(root),
        }
        (root / AST_FIXTURE).parent.mkdir(parents=True, exist_ok=True)
        (root / AST_FIXTURE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {AST_FIXTURE}")
        return 0
    print("usage: python tests/docs_contract_helpers.py write-ast-fixture", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
