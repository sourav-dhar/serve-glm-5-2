"""Contract tests for the WP-03 documents.

These tests state what FACTS.md, SPEC.md, docs/research-plan.md, docs/prereg/TEMPLATE.md,
docs/innovations.md, loadtest/slo.yaml, harness/metrics.py and data/hosted_prices.json must look
like. They are written before the documents, so each assertion message says what to add.

The 429 rule is one sentence kept in three places (FACTS.md, loadtest/slo.yaml and the module
docstring of harness/metrics.py). All three must contain RULE_429 exactly. Before comparing, the
characters ``#``, ``*``, a backtick and ``>`` are removed and all whitespace is collapsed, so
YAML comment prefixes, Markdown emphasis and line wrapping do not matter.

Conventions the document writers rely on (details at each test):

* Markdown tables and headings inside fenced code blocks are ignored.
* A "section" is a heading plus everything below it up to the next heading of the same or a
  higher level, so sub-headings belong to their parent section.
"""

from __future__ import annotations

import ast
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from docs_contract_helpers import (
    AST_FILES,
    AST_FIXTURE,
    LABELS,
    RUN_ID,
    Table,
    ast_fixture_hashes,
    banned_word_lines,
    claim_type_errors,
    collapse,
    definition_errors,
    docstring_stripped_hash,
    empty_cell_errors,
    glm_5_2_errors,
    has_arithmetic,
    headings,
    label_count_errors,
    label_errors,
    label_rows,
    lines_of,
    numbered_section,
    numeric_tables_in_fences,
    plain,
    remove_phrase,
    section,
    section_with,
    slo_mismatches,
    slug,
    table_format_errors,
    tables,
    value_cell,
)

ROOT = Path(__file__).resolve().parent.parent

RULE_429 = (
    "A 429 response (shed or rate-limited) counts in the offered denominator as a failed "
    "request; success among admitted requests is reported alongside it."
)
OLD_429_PHRASES = ("is not counted as a failure", "not a failure")

# Files whose wording is rewritten by a later WP. Listed by path so the allow-list cannot go stale.
OWNED_BY_LATER_WP = {"README.md": "WP-26", "website/index.html": "WP-29"}
SWEEP_EXCLUDED_DOCS = {"lab-coverage.md", "ROADMAP.md", "ci.md"}
SWEEP_PY_DIRS = ("harness", "gateway", "analysis", "engine", "tools", "tests")
# Work-package briefs that name the banned words because they describe the sweep itself. Every
# other brief must be clean. test_sweep_allow_list_is_not_stale drops an entry once it is clean.
SWEEP_ALLOWED_BRIEFS = {
    "docs/wp/WP-01.md": "says the old framing is left for WP-03 and WP-29 to remove",
    "docs/wp/WP-03.md": "specifies this sweep (steps 3 and 9) and the words it searches for",
}

PREREG_HEADINGS = (
    "Hypothesis",
    "Control",
    "Factor levels",
    "Workload",
    "SLO file",
    "Percentile population",
    "Arrival process and seeds",
    "Replicate plan",
    "Stopping rule",
    "Primary and secondary outcomes",
    "Quality check",
    "Stop conditions",
    "Cost cap and tier",
    "Decision rule",
    "Analysis command",
    "Freeze",
)

STUDY_WPS = (
    "WP-14",
    "WP-15",
    "WP-16",
    "WP-17",
    "WP-18",
    "WP-19",
    "WP-20",
    "WP-21",
    "WP-22",
    "WP-23a",
    "WP-23b",
    "WP-23c",
    "WP-23d",
    "WP-23e",
)

INNOVATION_KEYS = (
    "SLO-aware admission",
    "contiguous full-SLO",
    "censored",
    "preregistration hash",
    "adaptive stopping",
    "simulator",
    "SSE fixtures",
)

EVIDENCE_PREFIXES = ("manifest", "fixture", "CALC", "REF", "MODEL", "PROXY")
BOOK_STUDY_TITLES = ("MTP crossover", "Ablations", "cost accounting", "proxy transfer")


# ---------------------------------------------------------------------------------------------
# Reading the repository (the pure checkers live in docs_contract_helpers.py)
# ---------------------------------------------------------------------------------------------


def read(rel: str) -> str:
    """Text of a repo-relative file; fail with a clear message when it does not exist yet."""
    path = ROOT / rel
    if not path.is_file():
        pytest.fail(f"{rel} does not exist yet; this WP must create it")
    return path.read_text(encoding="utf-8")


def roadmap_wp_ids() -> set[str]:
    """Ids (``04``, ``23a``) of the rows ``| WP-<id> |`` in the ROADMAP status table."""
    ids = re.findall(r"^\|\s*WP-(\d{2}[a-e]?)\s*\|", read("docs/ROADMAP.md"), re.MULTILINE)
    return set(ids)


def line_index(text: str, prefix: str) -> int:
    """Index of the first line that starts with ``prefix``; fail loudly when there is none."""
    for i, line in enumerate(text.splitlines()):
        if line.startswith(prefix):
            return i
    raise AssertionError(f"meta-test setup: no line starts with {prefix!r}")


def replace_line(text: str, prefix: str, new: str) -> str:
    """``text`` with the first line that starts with ``prefix`` replaced by ``new``."""
    lines = text.splitlines()
    lines[line_index(text, prefix)] = new
    return "\n".join(lines) + "\n"


def replace_once(text: str, old: str, new: str) -> str:
    """``text`` with the first ``old`` replaced; fail when ``old`` is absent (stale mutation)."""
    assert old in text, f"meta-test setup: {old!r} is not in the text any more"
    return text.replace(old, new, 1)


def wrap_table_in_fence(text: str, header_prefix: str) -> str:
    """``text`` with the table whose header line starts with ``header_prefix`` put in a fence."""
    lines = text.splitlines()
    start = line_index(text, header_prefix)
    end = start
    while end < len(lines) and lines[end].strip():
        end += 1
    return "\n".join([*lines[:start], "```", *lines[start:end], "```", *lines[end:]]) + "\n"


# ---------------------------------------------------------------------------------------------
# 1. FACTS.md labels
#    Every data row of every table has exactly one cell that is exactly REF, MEASURE, CALC, MODEL
#    or PROXY (any column; name it "Label" or "Kind"). Exempt: the section 0 legend table, whose
#    header row has the cells "Label" and "Meaning". Every table line must start with a pipe
#    (table_format_errors), and no fenced block may hold a numeric table row.
#      REF     -> the row contains a URL (https://...)
#      MEASURE -> the VALUE cell (the "Value" or "Version" column, else the cell left of the
#                 label) is `pending` or carries a run id: run- plus at least six characters of
#                 [0-9a-z-], one a digit. A typed number plus "pending" elsewhere in the row fails.
#      PROXY   -> the same value rule, and the row names GLM-4.7-Flash or Qwen3.6
#      MODEL   -> the row contains "validation" (the validation error) or "pending"
#      CALC    -> the row shows arithmetic: an operator between numbers, an "=" or the word "sum"
#    Rows of a rules table whose label is the first cell (section 6) have no value cell; for
#    them the whole row is judged.
#    Each checker is a pure function in docs_contract_helpers.py; the meta-tests below apply one
#    mutation to the real FACTS.md text in memory and assert the checker reports it.
# ---------------------------------------------------------------------------------------------

# CALC rows that legitimately show no arithmetic, by exact first-cell text, with the reason.
CALC_NO_ARITHMETIC_OK: dict[str, str] = {}


def facts() -> str:
    return read("FACTS.md")


def calc_errors(text: str) -> list[str]:
    errors = label_errors(text, "CALC")
    return [
        e for e in errors if not any(f"row starting '{k[:40]}'" in e for k in CALC_NO_ARITHMETIC_OK)
    ]


def table_text(header: list[str], *rows: list[str]) -> str:
    """A small Markdown table (with the blank line that ends it) for checker unit tests."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n\n"


def test_facts_has_tables() -> None:
    assert label_rows(facts()), "FACTS.md has no labelled table rows"


def test_every_facts_row_has_exactly_one_label() -> None:
    bad = label_count_errors(facts())
    assert not bad, (
        "each data row needs exactly one cell that is exactly one of "
        f"{', '.join(LABELS)} (add a Label or Kind column); missing or ambiguous in: {bad}"
    )


@pytest.mark.parametrize("rel", ["FACTS.md", "SPEC.md", "docs/research-plan.md"])
def test_every_table_line_starts_with_a_pipe(rel: str) -> None:
    errors = table_format_errors(read(rel), rel)
    assert not errors, "start every table header and row with '|': " + "; ".join(errors)


def test_facts_fenced_blocks_hide_no_numeric_table() -> None:
    errors = numeric_tables_in_fences(facts(), "FACTS.md")
    assert not errors, (
        "the table parser ignores fenced blocks, so a table row with a number there escapes the "
        "label rules; take it out of the fence or label it: " + "; ".join(errors)
    )


def test_facts_ref_rows_carry_a_url() -> None:
    bad = label_errors(facts(), "REF")
    assert not bad, f"every REF row needs a source URL (https://...): {bad}"


def test_facts_measure_rows_carry_a_run_id_or_pending() -> None:
    bad = label_errors(facts(), "MEASURE")
    assert not bad, f"MEASURE value cells need a run id (run-xxxxxx1) or 'pending': {bad}"


def test_facts_model_rows_state_their_validation_error() -> None:
    bad = label_errors(facts(), "MODEL")
    assert not bad, (
        f"MODEL rows need the word 'validation' (the validation error) or 'pending': {bad}"
    )


def test_facts_proxy_rows_carry_a_run_id_and_name_the_proxy_model() -> None:
    bad = label_errors(facts(), "PROXY")
    assert not bad, f"PROXY rows need a run id or 'pending' and the proxy model name: {bad}"


def test_facts_calc_rows_show_their_arithmetic() -> None:
    bad = calc_errors(facts())
    assert not bad, f"CALC rows must show arithmetic (add the sum or product): {bad}"


def test_calc_allow_list_names_real_rows() -> None:
    names = {row[0] for _, row, _ in label_rows(facts())}
    stale = [k for k in CALC_NO_ARITHMETIC_OK if k not in names]
    assert not stale, f"CALC_NO_ARITHMETIC_OK lists rows that no longer exist: {stale}"


# --- run-ID and value-cell rules on small tables ------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("run-20261204-ab12", True),
        ("run-a1b2c3", True),
        ("run-day", False),
        ("run-0a1b", False),  # four characters: too short to be an id
        ("run-abcdefg", False),  # long enough but no digit
        ("run-<id>", False),
        ("running 3 times", False),
    ],
)
def test_run_id_pattern(text: str, expected: bool) -> None:
    assert bool(RUN_ID.search(text)) is expected


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("pending", True),
        ("pending (pinned in WP-08)", True),
        ("run-20261204-ab12", True),
        ("1,234 ms", False),
        ("1,234 ms, see run-day", False),
        ("1,234 ms (pending review)", False),
        ("", False),
    ],
)
@pytest.mark.parametrize("label", ["MEASURE", "PROXY"])
def test_measure_and_proxy_value_cells(label: str, value: str, ok: bool) -> None:
    text = table_text(
        ["Quantity", "Value", "Label", "Note"],
        ["p95 TTFT", value, label, "GLM-4.7-Flash, pending"],  # 'pending' elsewhere is no excuse
    )
    assert (label_errors(text, label) == []) is ok


def test_value_cell_prefers_the_value_or_version_column() -> None:
    t = Table(["Component", "Role", "Version", "Label", "Source"], [], 1)
    assert value_cell(t, ["vLLM", "engine", "v0.34", "MEASURE", "x"], "MEASURE") == "v0.34"
    t2 = Table(["Quantity", "Label", "Detail"], [], 1)
    assert value_cell(t2, ["x", "CALC", "y"], "CALC") == "x"
    t3 = Table(["Label", "Rule"], [], 1)
    assert value_cell(t3, ["MEASURE", "y"], "MEASURE") is None


def test_proxy_row_must_name_the_proxy_model() -> None:
    text = table_text(["Quantity", "Value", "Label"], ["tokens per second", "pending", "PROXY"])
    assert any("GLM-4.7-Flash or Qwen3.6" in e for e in label_errors(text, "PROXY"))
    named = table_text(
        ["Quantity", "Value", "Label"], ["tokens per second on Qwen3.6", "pending", "PROXY"]
    )
    assert label_errors(named, "PROXY") == []


@pytest.mark.parametrize(
    ("note", "ok"),
    [
        ("(512 × 1.40 + 256 × 4.40) / 768 = 2.40", True),
        ("0.001386 × 3,600 = 4.9896, rounded", True),
        ("751,226,191,872 × 1 + 2,103,729,152 × 2", True),
        ("755,632,050,320 − 755,433,728,000", True),
        ("328.34 / 141 = 2.33", True),
        ("8 × 4.99", True),
        ("the sum of the shard sizes", True),
        ("11 - 3", True),
        ("see https://example.org/a-1/2-3 for details", False),
        ("measured on 2026-12-04, trust me", False),
        ("about right", False),
        ("", False),
    ],
)
def test_calc_arithmetic_detector(note: str, ok: bool) -> None:
    assert has_arithmetic(note) is ok
    text = table_text(["Quantity", "Value", "Label", "Arithmetic"], ["x", "7", "CALC", note])
    assert (label_errors(text, "CALC") == []) is ok


# --- meta-tests: one mutation of the real FACTS.md text each, in memory only -------------------


def test_meta_row_without_leading_pipe_is_reported() -> None:
    """Mutation 1: a row without its leading pipe still renders on GitHub; the parser must not
    silently stop there."""
    text = facts()
    assert table_format_errors(text) == []
    mutated = replace_once(text, "\n| Experts | 256 routed", "\nExperts | 256 routed")
    assert any("no leading pipe" in e for e in table_format_errors(mutated))
    # the rows below it are still parsed, not skipped
    assert len(label_rows(mutated)) == len(label_rows(text))


def test_meta_header_without_leading_pipe_is_reported() -> None:
    text = facts()
    header = "| Label | May a value be printed? | Rule |"
    mutated = replace_once(text, header, header[2:])
    assert any("header row has no leading pipe" in e for e in table_format_errors(mutated))
    # the table is still found (rows are labelled), not silently dropped
    assert len(label_rows(mutated)) == len(label_rows(text))


def test_meta_measure_typed_number_is_reported() -> None:
    """Mutation 2: a typed number in the value cell, with 'pending' elsewhere in the row."""
    text = facts()
    assert label_errors(text, "MEASURE") == []
    prefix = "| KV bytes per token as logged by the serving engine | pending | MEASURE |"
    typed = replace_once(text, prefix, prefix.replace("| pending |", "| 95,232 B |"))
    assert any("typed number" in e for e in label_errors(typed, "MEASURE"))
    elsewhere = replace_once(
        text, prefix, prefix.replace("| pending |", "| 95,232 B (not pending) |")
    )
    assert label_errors(elsewhere, "MEASURE") != []
    fake_id = replace_once(text, prefix, prefix.replace("| pending |", "| run-day |"))
    assert label_errors(fake_id, "MEASURE") != []


def test_meta_measure_value_cell_in_version_column_is_checked() -> None:
    text = facts()
    mutated = replace_once(
        text, "| pending (pinned in WP-08 and WP-24) | MEASURE |", "| v0.34.0 | MEASURE |"
    )
    assert label_errors(mutated, "MEASURE") != []


def test_meta_proxy_row_without_run_id_is_reported() -> None:
    """Mutation 3: FACTS has no PROXY row yet, so one is appended to the real text."""
    header = ["Quantity", "Value", "Label", "Note"]
    good = table_text(
        header, ["Capacity on GLM-4.7-Flash", "pending", "PROXY", "reproduce: make x"]
    )
    bad = table_text(header, ["Capacity on GLM-4.7-Flash", "812 tok/s", "PROXY", "pending"])
    assert label_errors(facts() + "\n" + good, "PROXY") == []
    assert any("typed number" in e for e in label_errors(facts() + "\n" + bad, "PROXY"))


def test_meta_calc_row_without_arithmetic_is_reported() -> None:
    """Mutation 4: a CALC row with a wrong value and no arithmetic."""
    text = facts()
    assert calc_errors(text) == []
    row = "| Latent KV values per token | 44,929 | CALC | trust me |"
    mutated = replace_line(text, "| Latent KV values per token |", row)
    assert any("Latent KV values per token" in e for e in calc_errors(mutated))


def test_meta_numeric_table_inside_a_fence_is_reported() -> None:
    """Mutation 5: a numeric table hidden in a code fence, and a real table moved into one."""
    text = facts()
    assert numeric_tables_in_fences(text) == []
    hidden = text + "\n```\n| Quantity | Value |\n|---|---|\n| p95 TTFT | 812 ms |\n```\n"
    assert numeric_tables_in_fences(hidden) != []
    wrapped = wrap_table_in_fence(text, "| Property | Value | Label | Source |")
    assert numeric_tables_in_fences(wrapped) != []
    assert len(label_rows(wrapped)) < len(label_rows(text)), "the fence hides rows from the parser"


# ---------------------------------------------------------------------------------------------
# 2. FACTS section 0 (heading starts with "0.", e.g. "## 0. The honesty rule")
# ---------------------------------------------------------------------------------------------


def facts_section_zero() -> str:
    sec = section(read("FACTS.md"), lambda h: re.match(r"^(§\s*)?0(\.|\s|$)", h.title) is not None)
    assert sec is not None, "FACTS.md needs a section whose heading starts with '0.' (honesty rule)"
    return sec


@pytest.mark.parametrize("label", LABELS)
def test_facts_section_zero_defines_each_label(label: str) -> None:
    assert re.search(rf"\b{label}\b", facts_section_zero()), f"FACTS section 0 must define {label}"


def test_facts_section_zero_states_the_measure_and_proxy_rules() -> None:
    text = plain(facts_section_zero())
    assert "MEASURE means carries a run ID" in text, (
        "FACTS section 0 must say 'MEASURE means carries a run ID'"
    )
    assert "never presented as GLM-5.3" in text, (
        "FACTS section 0 must say PROXY results are 'never presented as GLM-5.3'"
    )


# ---------------------------------------------------------------------------------------------
# 3. SPEC book chapter map
#    A heading containing "Book chapter map"; below it a table with the header cells
#    Chapter | Title | WP | Evidence and exactly 28 rows. Chapter is 1..28 in order. WP is a
#    comma-separated list of bare ids such as "04, 11, 23a" (no "WP-" prefix, never empty); each
#    must be a row "| WP-<id> |" of the ROADMAP status table. Evidence starts with one of
#    manifest, fixture, CALC, REF, MODEL, PROXY.
# ---------------------------------------------------------------------------------------------


def book_map() -> Table:
    sec = section_with(read("SPEC.md"), "Book chapter map")
    assert sec is not None, "SPEC.md needs a heading containing 'Book chapter map'"
    for t in tables(sec):
        if t.header == ["Chapter", "Title", "WP", "Evidence"]:
            return t
    pytest.fail(
        "the book chapter map needs a table with header cells: Chapter | Title | WP | Evidence"
    )


def test_book_map_has_28_chapters_in_order() -> None:
    chapters = [r[0] for r in book_map().rows]
    assert chapters == [str(n) for n in range(1, 29)], (
        f"Chapter column must be 1..28 in order (exactly 28 data rows); got {chapters}"
    )


def test_book_map_wp_ids_exist_in_the_roadmap() -> None:
    known = roadmap_wp_ids()
    bad = []
    for r in book_map().rows:
        ids = [x.strip() for x in r[2].split(",")]
        if not all(re.fullmatch(r"\d{2}[a-e]?", i) for i in ids):
            bad.append(
                f"chapter {r[0]}: WP cell '{r[2]}' is not a comma-separated list like '04, 23a'"
            )
        else:
            bad += [
                f"chapter {r[0]}: WP-{i} is not in the ROADMAP status table"
                for i in ids
                if i not in known
            ]
    assert not bad, "; ".join(bad)


def test_book_map_evidence_is_typed() -> None:
    bad = [
        f"chapter {r[0]}: '{r[3]}'"
        for r in book_map().rows
        if not r[3].startswith(EVIDENCE_PREFIXES)
    ]
    assert not bad, f"Evidence must start with one of {EVIDENCE_PREFIXES}: {bad}"


@pytest.mark.parametrize("key", BOOK_STUDY_TITLES)
def test_book_map_has_the_study_chapter(key: str) -> None:
    titles = [r[1].lower() for r in book_map().rows]
    assert any(key.lower() in t for t in titles), f"no chapter title contains '{key}'"


# ---------------------------------------------------------------------------------------------
# 4. Preregistration template
#    docs/prereg/TEMPLATE.md has one heading (any level) whose text contains each phrase of
#    PREREG_HEADINGS, case-insensitive. The "Freeze" section mentions SHA-256, manifest,
#    amendment and run plan.
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PREREG_HEADINGS)
def test_prereg_template_has_heading(name: str) -> None:
    titles = [h.title.lower() for h in headings(read("docs/prereg/TEMPLATE.md"))]
    assert any(name.lower() in t for t in titles), (
        f"TEMPLATE.md needs a heading containing '{name}'"
    )


def test_prereg_freeze_block_states_the_rules() -> None:
    freeze = section_with(read("docs/prereg/TEMPLATE.md"), "Freeze")
    assert freeze is not None, "TEMPLATE.md needs a Freeze heading"
    low = freeze.lower()
    assert "SHA-256" in freeze, "Freeze must say the file's SHA-256 is recorded"
    for word in ("manifest", "amendment", "run plan"):
        assert word in low, f"Freeze must mention '{word}'"


# ---------------------------------------------------------------------------------------------
# 5. The 429 rule, word for word, in FACTS.md, loadtest/slo.yaml and harness/metrics.py
# ---------------------------------------------------------------------------------------------


def metrics_docstring() -> str:
    tree = ast.parse(read("harness/metrics.py"))
    doc = ast.get_docstring(tree)
    assert doc, "harness/metrics.py has no module docstring"
    return doc


def rule_sources() -> dict[str, str]:
    return {
        "FACTS.md": read("FACTS.md"),
        "loadtest/slo.yaml": read("loadtest/slo.yaml"),
        "harness/metrics.py docstring": metrics_docstring(),
    }


@pytest.mark.parametrize("name", ["FACTS.md", "loadtest/slo.yaml", "harness/metrics.py docstring"])
def test_429_rule_is_stated_verbatim(name: str) -> None:
    assert RULE_429 in plain(rule_sources()[name]), f"{name} must contain exactly: {RULE_429}"


@pytest.mark.parametrize("name", ["FACTS.md", "loadtest/slo.yaml", "harness/metrics.py docstring"])
def test_old_429_wording_is_gone(name: str) -> None:
    text = plain(rule_sources()[name]).lower()
    present = [p for p in OLD_429_PHRASES if p in text]
    assert not present, (
        f"{name} still says {present}; a 429 is a failed request in the offered denominator"
    )


def facts_section(number: str) -> str:
    sec = numbered_section(facts(), number)
    assert sec is not None, f"FACTS.md needs a section whose heading starts with '{number}'"
    return sec


def test_429_rule_is_inside_facts_section_5() -> None:
    """The rule belongs to the metric definitions (section 5), not merely somewhere in the file."""
    assert RULE_429 in plain(facts_section("5")), (
        f"FACTS section 5 (the section whose heading starts '5') must contain exactly: {RULE_429}"
    )


def test_meta_429_rule_moved_out_of_section_5_is_reported() -> None:
    """Mutation 10: the sentence still in the file, but moved out of section 5."""
    text = facts()
    assert RULE_429 in plain(numbered_section(text, "5") or "")
    moved = remove_phrase(text, RULE_429) + "\n" + RULE_429 + "\n"
    assert RULE_429 in plain(moved), "the whole-file check alone would still pass"
    assert RULE_429 not in plain(numbered_section(moved, "5") or ""), (
        "the in-section check must fail"
    )


# ---------------------------------------------------------------------------------------------
# 5a. Metric definitions in FACTS section 5 (WP-04 implements them, so they must not vanish)
# ---------------------------------------------------------------------------------------------


def delete_block(text: str, pattern: str) -> str:
    """``text`` without the one block that matches ``pattern`` (DOTALL off); it must match once."""
    out, n = re.subn(pattern, "", text, flags=re.DOTALL)
    assert n == 1, f"meta-test setup: pattern {pattern!r} matched {n} times, not once"
    return out


def test_facts_section_5_keeps_its_definitions() -> None:
    errors = definition_errors(facts_section("5"))
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    ("what", "pattern", "expected"),
    [
        (
            "the TTFT-visible definition",
            r"\n  - \*TTFT-visible\*:[^\n]*(?:\n    [^\n]*)*",
            "ttft-visible",
        ),
        (
            "the TTFT-reasoning definition",
            r"\n  - \*TTFT-reasoning\*:[^\n]*(?:\n    [^\n]*)*",
            "ttft-reasoning",
        ),
        (
            "the best-cost point bullet",
            r"\n- \*\*Best-cost point\.\*\*[^\n]*(?:\n  [^\n]*)*",
            "best-cost point",
        ),
        ("the no-5xx burst criterion", r"\n  4\. no 5xx[^\n]*", "no 5xx"),
        ("the 429-fraction burst criterion", r"\n  2\. the 429 fraction[^\n]*", "429 fraction"),
        (
            "the contiguous full-SLO ceiling bullet",
            r"\n- \*\*Full-SLO ceiling \(contiguous\)\.\*\*[^\n]*(?:\n  [^\n]*)*",
            "full-slo ceiling",
        ),
    ],
)
def test_meta_deleted_definition_is_reported(what: str, pattern: str, expected: str) -> None:
    """Mutation 12: delete one definition from FACTS and the check must name what is missing."""
    text = facts()
    assert definition_errors(numbered_section(text, "5") or "") == []
    mutated = delete_block(text, pattern)
    errors = definition_errors(numbered_section(mutated, "5") or "")
    assert errors, f"deleting {what} was not detected"
    assert any(expected in e.lower() for e in errors), (errors, expected)


def test_meta_best_cost_without_passes_is_reported() -> None:
    text = facts()
    sec = facts_section("5")
    bullet = next(b for b in re.split(r"\n(?=- )", sec) if b.startswith("- **Best-cost point."))
    weaker = bullet.replace("every SLO term passes", "every SLO term holds")
    assert weaker != bullet
    mutated = replace_once(text, bullet, weaker)
    assert definition_errors(numbered_section(mutated, "5") or "") != []


# ---------------------------------------------------------------------------------------------
# 5b. FACTS section 5.1 states the same SLO numbers as loadtest/slo.yaml
# ---------------------------------------------------------------------------------------------


def slo_yaml() -> dict[str, Any]:
    data = yaml.safe_load(read("loadtest/slo.yaml"))
    assert isinstance(data, dict), "loadtest/slo.yaml must be a mapping"
    return data


def facts_slo_section() -> str:
    sec = numbered_section(facts(), "5.1")
    assert sec is not None, "FACTS.md needs a section 5.1 (the SLO targets)"
    return sec


def test_facts_5_1_states_the_numbers_of_slo_yaml() -> None:
    errors = slo_mismatches(slo_yaml(), facts_slo_section())
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("2,000 ms", "2,500 ms"),
        ("20 s", "30 s"),
        ("at least 99%", "at least 98%"),
        ("at least 95%", "at least 90%"),
        ("512-in", "1024-in"),
        ("256-out", "512-out"),
    ],
)
def test_meta_changed_slo_number_in_facts_is_reported(old: str, new: str) -> None:
    """Mutation 9: change one number in the FACTS text and the check must fail."""
    sec = facts_slo_section()
    assert slo_mismatches(slo_yaml(), sec) == []
    assert slo_mismatches(slo_yaml(), replace_once(sec, old, new)) != []


@pytest.mark.parametrize(
    ("section_name", "key", "value"),
    [
        ("targets", "ttft_p95_ms", 2500),
        ("targets", "e2e_p99_s", 25),
        ("targets", "success_rate", 0.995),
        ("targets", "goodput_fraction", 0.9),
        ("request", "prompt_tokens", 1024),
        ("request", "output_tokens", 128),
    ],
)
def test_meta_changed_slo_yaml_value_is_reported(section_name: str, key: str, value: float) -> None:
    slo = json.loads(json.dumps(slo_yaml()))
    slo[section_name][key] = value
    assert slo_mismatches(slo, facts_slo_section()) != []


def test_new_slo_target_without_a_formatter_is_reported() -> None:
    slo = json.loads(json.dumps(slo_yaml()))
    slo["targets"]["queue_wait_ms"] = 100
    assert any("queue_wait_ms" in e for e in slo_mismatches(slo, facts_slo_section()))


# ---------------------------------------------------------------------------------------------
# 5c. docstring-only edits: WP-03 changed the wording of five Python files and nothing else
#     The fixture holds the SHA-256 of each file's AST with docstrings removed, generated from the
#     files as of WP-03 (verified AST-identical to main apart from docstrings). Formatting changes
#     do not move it. WP-04 rewrites harness/metrics.py on purpose and deletes this check for that
#     file; update the fixture in the same PR (python tests/docs_contract_helpers.py
#     write-ast-fixture).
# ---------------------------------------------------------------------------------------------


def ast_fixture() -> dict[str, str]:
    data = json.loads(read(AST_FIXTURE))
    files = data["files"]
    assert isinstance(files, dict), f"{AST_FIXTURE} needs a 'files' object"
    return {str(k): str(v) for k, v in files.items()}


def test_ast_fixture_covers_the_agreed_files() -> None:
    assert sorted(ast_fixture()) == sorted(AST_FILES)


@pytest.mark.parametrize("rel", AST_FILES)
def test_wp03_changed_only_docstrings_in(rel: str) -> None:
    """WP-04 rewrites harness/metrics.py on purpose and deletes this check for that file; update
    the fixture in the same PR."""
    got = docstring_stripped_hash(read(rel))
    assert got == ast_fixture()[rel], (
        f"{rel}: code changed (the AST without docstrings differs from {AST_FIXTURE}). WP-03 is "
        "wording only. If the change is intended and belongs to a later WP, regenerate the "
        "fixture in the same PR: python tests/docs_contract_helpers.py write-ast-fixture"
    )


def test_ast_fixture_matches_a_fresh_computation() -> None:
    assert ast_fixture_hashes(ROOT) == ast_fixture()


def test_meta_docstring_edit_keeps_the_hash() -> None:
    """Mutation 13a: a changed docstring or a blank-line change is invisible to the check."""
    for rel in AST_FILES:
        source = read(rel)
        base = docstring_stripped_hash(source)
        doc = ast.get_docstring(ast.parse(source), clean=False)
        assert doc, f"{rel} has no module docstring to rewrite"
        rewritten = source.replace(doc, "A different docstring.", 1)
        assert rewritten != source, f"{rel}: could not rewrite the docstring in the source text"
        assert docstring_stripped_hash(rewritten) == base, rel
        assert docstring_stripped_hash(source.replace("\n\n\n", "\n\n")) == base, rel


@pytest.mark.parametrize("rel", AST_FILES)
def test_meta_appending_a_code_token_changes_the_hash(rel: str) -> None:
    """Mutation 13b: any code change moves the hash."""
    source = read(rel)
    assert docstring_stripped_hash(source + "\nEXTRA_TOKEN = 1\n") != docstring_stripped_hash(
        source
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ttft_s <= slo", "ttft_s < slo"),
        ("e2e_s <= slo", "e2e_s < slo"),
        ("is not None and", "is None and"),
    ],
)
def test_meta_changing_one_token_in_metrics_changes_the_hash(old: str, new: str) -> None:
    source = read("harness/metrics.py")
    mutated = replace_once(source, old, new)
    assert docstring_stripped_hash(mutated) != docstring_stripped_hash(source)


# ---------------------------------------------------------------------------------------------
# 5d. FACTS section 6 (what the surfaces may state, by label) keeps the PROXY rules
# ---------------------------------------------------------------------------------------------


def test_facts_section_6_keeps_the_proxy_rules() -> None:
    errors = claim_type_errors(facts_section("6"))
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    "phrase",
    ["Never presented as GLM-5.3", "A PROXY number is never printed without a run ID."],
)
def test_meta_deleted_proxy_phrase_in_section_6_is_reported(phrase: str) -> None:
    """Mutation 11: delete the phrase from section 6 only (section 0 keeps its own copy)."""
    text = facts()
    sec = facts_section("6")
    assert claim_type_errors(sec) == []
    mutated_sec = remove_phrase(sec, phrase)
    assert mutated_sec != sec, "meta-test setup: the phrase is not in section 6 any more"
    mutated = replace_once(text, sec, mutated_sec)
    assert claim_type_errors(numbered_section(mutated, "6") or "") != []


# ---------------------------------------------------------------------------------------------
# 6. Wording sweep
#    The words "cap-stone", "stud-ent(s)" and "grad-ed" (spelled out in docs_contract_helpers.py
#    from fragments, so no file contains them) are banned as whole words, case-insensitive (so
#    "degraded" is fine), in: docs/*.md (top level, except lab-coverage, ROADMAP, ci),
#    docs/prereg/*.md, docs/wp/*.md (except the briefs in SWEEP_ALLOWED_BRIEFS, which describe the
#    sweep itself), FACTS.md, SPEC.md, and every .py under harness/ gateway/ analysis/ engine/
#    tools/ tests/. No Python file is exempt, this one included, because the words are built from
#    fragments. README.md and website/index.html are owned by later WPs (OWNED_BY_LATER_WP) and
#    only checked to exist.
# ---------------------------------------------------------------------------------------------


def swept_files() -> list[Path]:
    files = [p for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in SWEEP_EXCLUDED_DOCS]
    files += sorted((ROOT / "docs" / "prereg").glob("*.md"))
    files += [
        p
        for p in sorted((ROOT / "docs" / "wp").glob("*.md"))
        if p.relative_to(ROOT).as_posix() not in SWEEP_ALLOWED_BRIEFS
    ]
    files += [ROOT / "FACTS.md", ROOT / "SPEC.md"]
    for d in SWEEP_PY_DIRS:
        files += sorted((ROOT / d).rglob("*.py"))
    return [p for p in files if p.is_file()]


def test_swept_file_list_is_not_empty() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in swept_files()}
    assert {"FACTS.md", "SPEC.md", "docs/research-plan.md", "harness/metrics.py"} <= names


def test_sweep_covers_the_wp_briefs_tools_and_tests() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in swept_files()}
    assert "docs/wp/WP-04.md" in names, "docs/wp/*.md must be swept"
    assert "tools/guard_names.py" in names, "tools/*.py must be swept"
    assert "tests/test_docs_contract.py" in names, "tests/*.py must be swept, this file included"
    assert "tests/docs_contract_helpers.py" in names
    assert not names & set(SWEEP_ALLOWED_BRIEFS), "allow-listed briefs must not be swept"


@pytest.mark.parametrize("rel", sorted(OWNED_BY_LATER_WP))
def test_allow_listed_files_still_exist(rel: str) -> None:
    assert (ROOT / rel).is_file(), (
        f"{rel} (owned by {OWNED_BY_LATER_WP[rel]}) is gone; drop it from OWNED_BY_LATER_WP"
    )


@pytest.mark.parametrize("rel", sorted(SWEEP_ALLOWED_BRIEFS))
def test_sweep_allow_list_is_not_stale(rel: str) -> None:
    """An allow-listed brief must still need the exception; otherwise sweep it like the rest."""
    assert banned_word_lines(read(rel)), (
        f"{rel} no longer contains a banned word; drop it from SWEEP_ALLOWED_BRIEFS"
    )


def test_no_banned_wording_in_the_swept_files() -> None:
    hits = [
        f"{p.relative_to(ROOT).as_posix()}:{no}"
        for p in swept_files()
        for no in banned_word_lines(p.read_text(encoding="utf-8"))
    ]
    assert not hits, f"remove the banned framing words (see BANNED_WORDS) at: {hits}"


# the banned words, built here from fragments for the meta-tests
_WORDS = ["cap" + "stone", "stud" + "ent", "stud" + "ents", "grad" + "ed", "Cap" + "stone"]


@pytest.mark.parametrize("word", _WORDS)
def test_banned_word_detector(word: str) -> None:
    assert banned_word_lines(f"a line\nabout a {word} project\n") == [2]
    assert banned_word_lines(f"un{word}s are not whole words") == []


def test_banned_word_detector_ignores_degraded() -> None:
    assert banned_word_lines("the service is de" + "grad" + "ed under load") == []


@pytest.mark.parametrize(
    "rel", ["docs/wp/WP-04.md", "docs/wp/WP-02.md", "tools/guard_names.py", "tests/test_shed.py"]
)
@pytest.mark.parametrize("word", _WORDS[:2] + _WORDS[3:4])
def test_meta_banned_word_in_a_brief_tool_or_test_is_reported(rel: str, word: str) -> None:
    """Mutation 7: the word appended to a real brief, tool or test file (in memory only)."""
    text = read(rel)
    assert banned_word_lines(text) == []
    assert banned_word_lines(text + f"\nThis is for a {word} project.\n") != []


@pytest.mark.parametrize("rel", ["FACTS.md", "docs/research-plan.md", "SPEC.md"])
def test_documents_are_about_glm_5_3(rel: str) -> None:
    assert "GLM-5.3" in read(rel), f"{rel} must name GLM-5.3"


def test_spec_names_glm_5_2_only_as_a_reference() -> None:
    """SPEC.md must not name GLM-5.2 as the target: only on a line with REF, lineage, superseded
    or a URL."""
    errors = glm_5_2_errors(read("SPEC.md"), "SPEC.md")
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        ("The target model is GLM-5.2.", False),
        ("Serve GLM-5.2 on 8×H200", False),
        ("GLM-5.2 (REF) is the previous generation", True),
        ("GLM-5.2 5.2 REF", True),
        ("lineage: GLM-5.2 then GLM-5.3", True),
        ("GLM-5.2 is superseded", True),
        ("see https://huggingface.co/zai-org/GLM-5.2", True),
        ("GLM-5.3 is the target", True),
    ],
)
def test_glm_5_2_line_rule(line: str, ok: bool) -> None:
    assert (glm_5_2_errors(line, "x") == []) is ok


def test_meta_spec_retargeted_to_glm_5_2_is_reported() -> None:
    """Mutation 8: SPEC.md names GLM-5.2 as the target."""
    text = read("SPEC.md")
    assert glm_5_2_errors(text, "SPEC.md") == []
    assert glm_5_2_errors(text.replace("GLM-5.3", "GLM-5.2"), "SPEC.md") != []
    assert glm_5_2_errors(text + "\nTarget model: GLM-5.2\n", "SPEC.md") != []


def test_research_plan_does_not_mention_glm_5_2() -> None:
    assert "GLM-5.2" not in read("docs/research-plan.md")


def test_facts_mentions_glm_5_2_only_as_a_labelled_reference() -> None:
    """A FACTS line that says GLM-5.2 must also carry a REF label or a source URL."""
    bad = [
        f"FACTS.md:{no + 1}"
        for no, line in enumerate(read("FACTS.md").splitlines())
        if "GLM-5.2" in line and not re.search(r"\bREF\b|https?://", line)
    ]
    assert not bad, f"GLM-5.2 appears without a REF label or URL on the same line at: {bad}"


# ---------------------------------------------------------------------------------------------
# 7. Hosted prices file: data/hosted_prices.json
#    {"retrieved_at": "YYYY-MM-DD",
#     "mix": {"input_share": f, "output_share": f, "basis": "..."},   # shares sum to 1
#     "prices": [{"model", "provider", "usd_per_million_input", "usd_per_million_output",
#                 "source": "https://...", "retrieved_at": "YYYY-MM-DD"}, ...]}
#    A row may add other keys named usd_per_million_<thing> (for example _cache_read). Every such
#    value must appear as a decimal in FACTS section 1.2, and every source URL must appear in FACTS.
# ---------------------------------------------------------------------------------------------

PRICE_FILE = "data/hosted_prices.json"
PRICE_FIELDS = (
    "model",
    "provider",
    "usd_per_million_input",
    "usd_per_million_output",
    "source",
    "retrieved_at",
)


def load_prices() -> dict[str, Any]:
    data = json.loads(read(PRICE_FILE))
    assert isinstance(data, dict), f"{PRICE_FILE} must be a JSON object"
    return data


def is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_iso_date(x: object) -> bool:
    try:
        date.fromisoformat(str(x))
    except ValueError:
        return False
    return isinstance(x, str)


def test_hosted_prices_file_has_the_agreed_shape() -> None:
    data = load_prices()
    assert is_iso_date(data.get("retrieved_at")), "retrieved_at must be an ISO date (YYYY-MM-DD)"
    mix = data.get("mix")
    assert isinstance(mix, dict), "mix must be an object"
    assert is_number(mix.get("input_share")) and is_number(mix.get("output_share")), (
        "mix needs numeric input_share and output_share"
    )
    assert abs(mix["input_share"] + mix["output_share"] - 1.0) <= 1e-9, (
        "input_share + output_share must be 1.0"
    )
    assert isinstance(mix.get("basis"), str) and mix["basis"].strip(), (
        "mix.basis must say where the mix comes from"
    )
    prices = data.get("prices")
    assert isinstance(prices, list) and prices, "prices must be a non-empty list"
    for i, p in enumerate(prices):
        where = f"prices[{i}]"
        assert isinstance(p, dict), f"{where} must be an object"
        missing = [k for k in PRICE_FIELDS if k not in p]
        assert not missing, f"{where} is missing {missing}"
        assert all(isinstance(p[k], str) and p[k] for k in ("model", "provider")), (
            f"{where}: model and provider are non-empty strings"
        )
        for k in p:
            if k.startswith("usd_per_million_"):
                assert is_number(p[k]) and p[k] >= 0, f"{where}.{k} must be a non-negative number"
        assert re.match(r"https?://", str(p["source"])), f"{where}.source must be a URL"
        assert is_iso_date(p["retrieved_at"]), f"{where}.retrieved_at must be an ISO date"


def prices_without_a_matching_facts_row(data: dict[str, Any], sec: str) -> list[str]:
    """Price entries with no table row in the section that agrees with them.

    A row agrees when it contains the entry's source URL and has one cell equal to the input
    price and another equal to the output price (a leading ``$`` is ignored), so swapping two
    prices, or changing one to a number that happens to appear elsewhere, is detected.
    """
    rows = [line for line in sec.splitlines() if line.lstrip().startswith("|")]

    def cell_values(row: str) -> set[float]:
        values: set[float] = set()
        for cell in row.strip().strip("|").split("|"):
            m = re.fullmatch(r"\s*\$?(\d+(?:\.\d+)?)\s*", cell.replace(",", ""))
            if m:
                values.add(float(m.group(1)))
        return values

    missing = []
    for p in data["prices"]:
        want_in, want_out = float(p["usd_per_million_input"]), float(p["usd_per_million_output"])
        ok = any(
            p["source"].rstrip("/") in row
            and any(abs(v - want_in) < 1e-9 for v in cell_values(row))
            and any(abs(v - want_out) < 1e-9 for v in cell_values(row))
            for row in rows
        )
        if not ok:
            missing.append(f"{p['provider']} (in {want_in}, out {want_out})")
    return missing


def facts_section_1_2() -> str:
    sec = section(read("FACTS.md"), lambda h: re.search(r"\b1\.2\b", h.title) is not None)
    assert sec is not None, "FACTS.md needs a heading containing '1.2' (hosted prices)"
    return sec


def test_hosted_prices_agree_with_facts_section_1_2() -> None:
    data = load_prices()
    bad = prices_without_a_matching_facts_row(data, facts_section_1_2())
    assert not bad, f"no FACTS 1.2 table row agrees (input, output and source URL) with: {bad}"
    shown = {float(x) for x in re.findall(r"\d+\.\d+", facts_section_1_2().replace(",", ""))}
    for p in data["prices"]:
        for k, v in p.items():
            if k.startswith("usd_per_million_") and not any(abs(v - s) < 1e-9 for s in shown):
                raise AssertionError(f"{p['provider']} {k}={v} is not written in FACTS 1.2")
    facts = read("FACTS.md")
    urls = {p["source"] for p in data["prices"]}
    absent = sorted(u for u in urls if u.rstrip("/") not in facts)
    assert not absent, f"these source URLs are not in FACTS.md: {absent}"


def test_price_agreement_check_detects_a_swapped_price() -> None:
    """Meta-test (code review): swapping two outputs must be reported, not tolerated."""
    data = load_prices()
    sec = facts_section_1_2()
    assert prices_without_a_matching_facts_row(data, sec) == []
    swapped = json.loads(json.dumps(data))
    outs = [p for p in swapped["prices"] if "OpenRouter" in p["provider"]]
    assert len(outs) >= 2, "the file needs at least two OpenRouter rows for this meta-test"
    outs[0]["usd_per_million_output"], outs[1]["usd_per_million_output"] = (
        outs[1]["usd_per_million_output"],
        outs[0]["usd_per_million_output"],
    )
    assert len(prices_without_a_matching_facts_row(swapped, sec)) >= 2


# ---------------------------------------------------------------------------------------------
# 8. docs/research-plan.md and the ROADMAP tier link
#    Headings: one whose anchor is exactly "tiers" (a heading titled "Tiers"), one containing
#    "Replication unit", "Transfer domain", "Matched control", and "Paid run" (hyphen or space).
# ---------------------------------------------------------------------------------------------


def plan() -> str:
    return read("docs/research-plan.md")


@pytest.mark.parametrize("rq", ["RQ-1", "RQ-2"])
def test_research_plan_states_the_research_questions(rq: str) -> None:
    assert rq in plan(), f"research-plan.md must state {rq}"


def test_research_plan_defines_the_tiers_once() -> None:
    sec = section(plan(), lambda h: slug(h.title) == "tiers")
    assert sec is not None, (
        "research-plan.md needs a heading titled exactly 'Tiers' (anchor #tiers)"
    )
    missing = [t for t in ("T0", "T1", "T2", "T3") if not re.search(rf"\b{t}\b", sec)]
    assert not missing, f"the Tiers section must define {missing}"


def test_research_plan_replication_unit_sentence() -> None:
    sec = section_with(plan(), "Replication unit")
    assert sec is not None, "research-plan.md needs a 'Replication unit' heading"
    assert "Repeats within one boot are not replicates" in plain(sec)


def test_research_plan_has_the_transfer_domain_section() -> None:
    assert section_with(plan(), "Transfer domain") is not None, (
        "needs a heading containing 'Transfer domain'"
    )


@pytest.mark.parametrize("wp", STUDY_WPS)
def test_matched_control_table_covers_each_study(wp: str) -> None:
    sec = section_with(plan(), "Matched control")
    assert sec is not None, "research-plan.md needs a heading containing 'Matched control'"
    assert re.search(rf"{wp}(?![0-9a-z])", sec), f"the Matched control section must name {wp}"


def test_matched_control_table_has_no_empty_cells() -> None:
    errors = empty_cell_errors(plan(), "Matched control", "docs/research-plan.md")
    assert not errors, "fill every cell of the Matched control table: " + "; ".join(errors)


@pytest.mark.parametrize(
    ("row_prefix", "column"),
    [("| WP-17 ", 2), ("| WP-17 ", 4), ("| WP-14 ", 1), ("| WP-23e ", 3), ("| WP-23b ", 4)],
)
def test_meta_emptied_matched_control_cell_is_reported(row_prefix: str, column: int) -> None:
    """Mutation 6: empty one cell of a Matched control row."""
    text = plan()
    assert empty_cell_errors(text, "Matched control", "plan") == []
    line = text.splitlines()[line_index(text, row_prefix)]
    cells = line.strip().strip("|").split("|")
    cells[column] = "  "
    mutated = replace_line(text, row_prefix, "|" + "|".join(cells) + "|")
    errors = empty_cell_errors(mutated, "Matched control", "plan")
    assert errors and "is empty" in errors[0], errors


def test_meta_matched_control_row_with_a_missing_cell_is_reported() -> None:
    text = plan()
    line = text.splitlines()[line_index(text, "| WP-17 ")]
    mutated = replace_line(text, "| WP-17 ", line.rsplit("|", 2)[0] + "|")
    assert any("cells" in e for e in empty_cell_errors(mutated, "Matched control", "plan"))


def test_empty_cell_checker_on_a_small_table() -> None:
    ok = "## Matched control\n\n" + table_text(["A", "B"], ["1", "2"])
    assert empty_cell_errors(ok, "Matched control", "x") == []
    bad = "## Matched control\n\n" + table_text(["A", "B"], ["1", ""])
    assert empty_cell_errors(bad, "Matched control", "x") != []
    assert empty_cell_errors("## Other\n\ntext", "Matched control", "x") != []
    assert empty_cell_errors("## Matched control\n\ntext", "Matched control", "x") != []


@pytest.mark.parametrize("needle", ["frozen run plan", "docs/parked.md", "inconclusive"])
def test_research_plan_mentions(needle: str) -> None:
    assert needle in plan().lower(), f"research-plan.md must mention '{needle}'"


def test_research_plan_lists_the_five_paid_run_conditions() -> None:
    sec = section(plan(), lambda h: "paid run" in h.title.lower().replace("-", " "))
    assert sec is not None, "research-plan.md needs a heading containing 'Paid runs'"
    low = sec.lower()
    for word in ("preflight", "rehearsed", "preregistration", "independent review"):
        assert word in low, f"the Paid runs section must mention '{word}'"
    assert re.search(r"\bgo\b", low), "the Paid runs section must mention the user's 'go'"


def test_roadmap_links_the_tier_definition_instead_of_repeating_it() -> None:
    text = read("docs/ROADMAP.md")
    assert "research-plan.md#tiers" in text, "ROADMAP must link to docs/research-plan.md#tiers"
    dup = [
        n + 1 for n, ln in enumerate(text.splitlines()) if "T0" in ln and "no GPU (CPU only)" in ln
    ]
    assert not dup, (
        f"ROADMAP still defines the tiers on line(s) {dup}; keep the definition in research-plan.md"
    )


# ---------------------------------------------------------------------------------------------
# 9. docs/innovations.md
#    Within the first 15 lines: "ROADMAP" and "only SLO-aware admission". Each level-2 or level-3
#    heading is an entry (put any other text above the first one). An entry's own text has
#    "Owning WP", "Status" and "Evidence"; at least 7 entries; INNOVATION_KEYS appear in entry
#    headings.
# ---------------------------------------------------------------------------------------------


def innovation_entries() -> list[tuple[str, str]]:
    text = read("docs/innovations.md")
    return [
        (h.title, lines_of(text, h.line, h.own_end)) for h in headings(text) if h.level in (2, 3)
    ]


def test_innovations_opens_with_the_provenance_note() -> None:
    head = collapse("\n".join(read("docs/innovations.md").splitlines()[:15]))
    assert "ROADMAP" in head and "only SLO-aware admission" in head, (
        "the first 15 lines must say the ROADMAP names only SLO-aware admission as an innovation"
    )


def test_innovations_has_enough_entries() -> None:
    assert len(innovation_entries()) >= 7, "need at least 7 entries (level-2 or level-3 headings)"


@pytest.mark.parametrize("key", INNOVATION_KEYS)
def test_innovations_has_the_entry(key: str) -> None:
    assert any(key.lower() in title.lower() for title, _ in innovation_entries()), (
        f"no entry heading contains '{key}'"
    )


def test_every_innovation_entry_has_owner_status_and_evidence() -> None:
    bad = [
        f"'{title}' lacks {[w for w in ('Owning WP', 'Status', 'Evidence') if w not in body]}"
        for title, body in innovation_entries()
        if not all(w in body for w in ("Owning WP", "Status", "Evidence"))
    ]
    assert not bad, "; ".join(bad)


# ---------------------------------------------------------------------------------------------
# 10. ROADMAP citations
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", ["2.6", "2.7"])
def test_roadmap_citations_of_spec_subsections_resolve(n: str) -> None:
    """Either cite 'SPEC §2, item N', or give SPEC.md a real heading numbered 2.N."""
    cited = f"§{n}" in read("docs/ROADMAP.md")
    has_heading = any(re.match(rf"^{re.escape(n)}\b", h.title) for h in headings(read("SPEC.md")))
    assert not cited or has_heading, (
        f"ROADMAP cites §{n} but SPEC.md has no heading numbered {n}; "
        f"write 'SPEC §2, item {n[-1]}' instead (or add the heading)"
    )


def test_roadmap_points_at_facts_section_1_not_1_1() -> None:
    text = plain(read("docs/ROADMAP.md"))
    assert not re.search(r"§1/§1\.1\W*GLM-5\.3 facts", text), (
        "write '§1' (not '§1/§1.1') for the GLM-5.3 facts"
    )


# ---------------------------------------------------------------------------------------------
# 11. No result numbers in the innovations list or the prereg template
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rel", ["docs/innovations.md", "docs/prereg/TEMPLATE.md"])
def test_no_result_numbers(rel: str) -> None:
    hits = re.findall(r"\d+(?:\.\d+)?\s*(?:tok/s|tokens/s|ms|req/s)", read(rel))
    assert not hits, f"{rel} must not carry result numbers: {hits}"
