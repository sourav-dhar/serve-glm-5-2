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
    cell_count_errors,
    claim_type_errors,
    collapse,
    coverage_count_errors,
    definition_errors,
    docstring_stripped_hash,
    empty_cell_errors,
    equation_errors,
    equation_results,
    first_cells_missing,
    forbidden_matches,
    gib_errors,
    glm_5_2_errors,
    has_arithmetic,
    headings,
    hosted_cost_errors,
    kv_errors,
    label_count_errors,
    label_errors,
    label_rows,
    lines_of,
    missing_phrases,
    modal_rate_errors,
    numbered_section,
    numeric_tables_in_fences,
    plain,
    price_errors,
    remove_phrase,
    roadmap_status_errors,
    section,
    section_with,
    slo_mismatches,
    slug,
    table_format_errors,
    tables,
    value_cell,
    weight_errors,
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


def delete_line(text: str, prefix: str) -> str:
    """``text`` without the first line that starts with ``prefix``."""
    lines = text.splitlines()
    del lines[line_index(text, prefix)]
    return "\n".join(lines) + "\n"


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


def test_calc_allow_list_entries_carry_a_reason() -> None:
    """The allow-list is empty today. An entry is a promise that a CALC row needs no arithmetic,
    so it must say why (a bare entry is a way to silence the check)."""
    weak = [k for k, why in CALC_NO_ARITHMETIC_OK.items() if len(why.split()) < 5]
    assert not weak, f"give each CALC_NO_ARITHMETIC_OK entry a reason of five words or more: {weak}"
    assert CALC_NO_ARITHMETIC_OK == {}, (
        "CALC_NO_ARITHMETIC_OK is empty by design; if an entry is really needed, say so in the "
        "review record and update this test with the entry and its reason"
    )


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
# 5c. AST fingerprints: the pinned Python files change in docstrings and formatting only
#     The fixture holds the SHA-256 of each file's AST with docstrings removed. Most entries were
#     generated in WP-03 (verified AST-identical to main apart from docstrings); the entry for
#     analysis/goodput_curve.py pins the code as WP-04 left it. Formatting changes do not move a
#     hash. WP-04 rewrote harness/metrics.py on purpose and removed it from this check (its tests
#     are in tests/test_metrics_full_slo.py). To change a pinned file's code intentionally,
#     regenerate the fixture in the same PR (python tests/docs_contract_helpers.py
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
def test_pinned_files_changed_only_in_docstrings_since_the_fixture(rel: str) -> None:
    """The code of these files matches the fixture; only docstrings and formatting may differ.

    The entries date from WP-03 (docstring-only), except analysis/goodput_curve.py, whose entry
    pins WP-04 code. harness/metrics.py was removed from the list when WP-04 rewrote it."""
    got = docstring_stripped_hash(read(rel))
    assert got == ast_fixture()[rel], (
        f"{rel}: code changed (the AST without docstrings differs from {AST_FIXTURE}). Only "
        "docstrings and formatting may change under this check. If the code change is intended, "
        "regenerate the fixture in the same PR: python tests/docs_contract_helpers.py "
        "write-ast-fixture"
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


META_SOURCE = """
def is_good(record, slo):
    if not record.success or record.ttft_s is None:
        return False
    return record.ttft_s <= slo.ttft_bound_s and record.e2e_s <= slo.e2e_bound_s
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ttft_s <= slo", "ttft_s < slo"),
        ("e2e_s <= slo", "e2e_s < slo"),
        ("not record.success or", "record.success or"),
        ("is None:", "is not None:"),
    ],
)
def test_meta_changing_one_token_changes_the_hash(old: str, new: str) -> None:
    """A one-token code change moves the hash (checked on a fixed snippet, not on a repo file)."""
    mutated = replace_once(META_SOURCE, old, new)
    assert docstring_stripped_hash(mutated) != docstring_stripped_hash(META_SOURCE)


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


def facts_section_1_2() -> str:
    sec = section(read("FACTS.md"), lambda h: re.search(r"\b1\.2\b", h.title) is not None)
    assert sec is not None, "FACTS.md needs a heading containing '1.2' (hosted prices)"
    return sec


def test_hosted_prices_agree_with_facts_section_1_2() -> None:
    data = load_prices()
    bad = price_errors(data, facts_section_1_2())
    assert not bad, f"FACTS 1.2 disagrees with {PRICE_FILE} by row and column: {bad}"
    facts = read("FACTS.md")
    urls = {p["source"] for p in data["prices"]}
    absent = sorted(u for u in urls if u.rstrip("/") not in facts)
    assert not absent, f"these source URLs are not in FACTS.md: {absent}"


def test_price_agreement_check_detects_a_swapped_price() -> None:
    """Meta-test (code review): swapping two outputs must be reported, not tolerated."""
    data = load_prices()
    sec = facts_section_1_2()
    assert price_errors(data, sec) == []
    swapped = json.loads(json.dumps(data))
    outs = [p for p in swapped["prices"] if "OpenRouter" in p["provider"]]
    assert len(outs) >= 2, "the file needs at least two OpenRouter rows for this meta-test"
    outs[0]["usd_per_million_output"], outs[1]["usd_per_million_output"] = (
        outs[1]["usd_per_million_output"],
        outs[0]["usd_per_million_output"],
    )
    assert len(price_errors(swapped, sec)) >= 2


def test_meta_input_and_output_swapped_inside_a_facts_row_is_reported() -> None:
    """Mutation (second review): Input and Output exchanged within one FACTS row. The values are
    still in the row, so only a per-column check sees it."""
    sec = facts_section_1_2()
    row = "| Z.ai first-party list price, GLM-5.3 | $1.40 | $4.40 |"
    swapped = replace_once(sec, row, "| Z.ai first-party list price, GLM-5.3 | $4.40 | $1.40 |")
    assert price_errors(load_prices(), swapped) != []


def test_meta_cache_read_price_mismatch_is_reported_both_ways() -> None:
    """Mutation (second review): the cache-read price differs between FACTS and the JSON. The
    other number ($0.27, the CALC row) is written in the section, so only a per-row check sees
    it."""
    data = load_prices()
    sec = facts_section_1_2()
    assert any("usd_per_million_cache_read" in p for p in data["prices"]), "needs a cache entry"
    facts_27 = replace_once(
        sec, "| $0.26 per million input tokens | REF |", "| $0.27 per million input tokens | REF |"
    )
    assert any("cache_read" in e for e in price_errors(data, facts_27))
    json_27 = json.loads(json.dumps(data))
    for p in json_27["prices"]:
        if "usd_per_million_cache_read" in p:
            p["usd_per_million_cache_read"] = 0.27
    assert any("cache_read" in e for e in price_errors(json_27, sec))


def test_meta_changed_hosted_input_price_in_the_json_is_reported() -> None:
    data = json.loads(json.dumps(load_prices()))
    data["prices"][0]["usd_per_million_input"] = 1.5
    assert price_errors(data, facts_section_1_2()) != []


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
    assert first_cells_missing(sec, [wp]) == [], (
        f"the Matched control table needs its own row, with {wp} at the start of the first "
        "cell (naming it in another row does not count)"
    )


@pytest.mark.parametrize("wp", ["WP-15", "WP-23c", "WP-14", "WP-23e"])
def test_meta_deleted_matched_control_row_is_reported(wp: str) -> None:
    """Deleting one study's row must fail even where another row (WP-22 names WP-15 and WP-23c)
    still mentions it."""
    text = plan()
    sec = section_with(text, "Matched control") or ""
    assert first_cells_missing(sec, STUDY_WPS) == []
    mutated = delete_line(text, f"| {wp} ")
    mutated_sec = section_with(mutated, "Matched control") or ""
    if wp in ("WP-15", "WP-23c"):  # the WP-22 row still names these two
        assert re.search(rf"{wp}(?![0-9a-z])", mutated_sec), "meta-test setup: no longer named"
    assert first_cells_missing(mutated_sec, [wp]) == [wp]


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
    hits = result_number_hits(read(rel))
    assert not hits, f"{rel} must not carry result numbers: {hits}"


def result_number_hits(text: str) -> list[str]:
    """Numbers with a unit (rates, milliseconds, seconds, percentages) or a dollar amount, outside
    ``<placeholders>``."""
    bare = re.sub(r"<[^<>\n]*>", "", text)
    return [
        m.group(0)
        for m in re.finditer(r"\d+(?:\.\d+)?\s*(?:tok/s|tokens/s|ms|req/s|s|%)(?![\w/])|\$\d", bare)
    ]


@pytest.mark.parametrize(
    ("text", "hits"),
    [
        ("p99 was 18 s", 1),
        ("goodput of 96%", 1),
        ("cost $4", 1),
        ("812 tok/s and 2000 ms", 2),
        ("a bound `<seconds, for example 20 s>`", 0),
        ("three replicates; 5 samples; 1,000 completed observations", 0),
    ],
)
def test_result_number_detector(text: str, hits: int) -> None:
    assert len(result_number_hits(text)) == hits


@pytest.mark.parametrize("rel", ["docs/innovations.md", "docs/prereg/TEMPLATE.md"])
def test_meta_added_result_number_is_reported(rel: str) -> None:
    text = read(rel)
    assert result_number_hits(text) == []
    for extra in ("p99 was 18 s", "goodput reached 96%", "it cost $4"):
        assert result_number_hits(text + f"\n{extra}\n") != [], extra


# ---------------------------------------------------------------------------------------------
# 12. Second independent review: table shape, pinned wording, recomputed CALC values, bookkeeping
#     Each checker is a pure function in docs_contract_helpers.py. Each meta-test mutates the real
#     document text in memory (never on disk) and asserts the checker reports it.
#     Left uncaught on purpose: an arbitrary edit of a Modal rate that keeps its per-second and
#     per-hour figures consistent (the rate is a REF; `make preflight` checks the live price),
#     and a different but internally consistent hosted price pair (the JSON and FACTS would both
#     have to change, and each is a cited REF).
# ---------------------------------------------------------------------------------------------

TABLE_FILES = (
    "FACTS.md",
    "SPEC.md",
    "docs/research-plan.md",
    "docs/ROADMAP.md",
    "docs/lab-coverage.md",
    "docs/innovations.md",
    "docs/prereg/TEMPLATE.md",
)


@pytest.mark.parametrize("rel", TABLE_FILES)
def test_every_table_row_has_as_many_cells_as_its_header(rel: str) -> None:
    errors = cell_count_errors(read(rel), rel)
    assert not errors, "give every row exactly one cell per header column: " + "; ".join(errors)


def test_meta_row_with_a_missing_cell_is_reported() -> None:
    """The slip the second review found: a FACTS row one cell short of its header."""
    text = facts()
    assert cell_count_errors(text, "FACTS.md") == []
    mutated = replace_once(text, "| 0.29.0 (history only) | REF |", "| REF |")
    assert any("earlier version history" in e for e in cell_count_errors(mutated, "FACTS.md"))


def test_meta_row_with_an_extra_cell_is_reported() -> None:
    text = read("SPEC.md")
    assert cell_count_errors(text, "SPEC.md") == []
    mutated = replace_once(text, "| 04, 09, 17, 24, 25 |", "| 04 | 09, 17, 24, 25 |")
    assert cell_count_errors(mutated, "SPEC.md") != []


# --- pinned wording: each phrase must be in the named file or section ---------------------------

FACTS_5_PHRASES = (
    "The SLO term ttft_p95_ms (section 5.1, loadtest/slo.yaml) binds to TTFT (first-token)",
    "every lower level in the sweep also passes",
    "they are judged separately",
    "admitted-request p99 latency stays within the SLO",
    "the 429 fraction stays at or under the preregistered bound",
    "time to recover to baseline SLO attainment after the burst ends stays within the "
    "preregistered bound",
    "no 5xx responses",
    "completed (ok) requests plus timeouts censored at the timeout value",
    "excluded from the latency percentiles",
    "is a whole-request deadline that WP-04 enforces",
    "per-operation timeout",
)
PLAN_PHRASES = (
    "hard floor of 1,000 completed observations",
    "at least 299 completed observations",
    "three independent paired replicates",
)
PINNED: list[tuple[str, str | None, tuple[str, ...]]] = [
    ("FACTS.md", "5", FACTS_5_PHRASES),
    ("docs/research-plan.md", None, PLAN_PHRASES),
    ("docs/ROADMAP.md", None, ("hard floor of 1,000 completed observations",)),
    (
        "docs/wp/WP-04.md",
        None,
        (
            "completed (ok) requests plus timeouts censored at the timeout value",
            "whole-request deadline",
        ),
    ),
    ("FACTS.md", None, ("v0.34.0 or later (first release containing PR #62424)",)),
    ("docs/research-plan.md", None, ("v0.34.0",)),
    ("CLAUDE.md", None, ("v0.34.0",)),
    ("docs/ROADMAP.md", None, ("v0.34.0",)),
]


def pinned_text(rel: str, number: str | None) -> str:
    text = read(rel)
    if number is None:
        return text
    sec = numbered_section(text, number)
    assert sec is not None, f"{rel} needs a section numbered {number}"
    return sec


@pytest.mark.parametrize(("rel", "number", "phrases"), PINNED)
def test_pinned_phrases_are_present(rel: str, number: str | None, phrases: tuple[str, ...]) -> None:
    where = rel if number is None else f"{rel} section {number}"
    absent = missing_phrases(pinned_text(rel, number), phrases)
    assert not absent, f"{where} lost wording the study depends on: {absent}"


@pytest.mark.parametrize(
    ("rel", "number", "old", "new", "phrase"),
    [
        (
            "FACTS.md",
            "5",
            "binds to **TTFT (first-token)**",
            "binds to **TTFT-visible**",
            FACTS_5_PHRASES[0],
        ),
        (
            "FACTS.md",
            "5",
            "every lower level in the sweep also passes",
            "every lower level also passes",
            FACTS_5_PHRASES[1],
        ),
        (
            "FACTS.md",
            "5",
            "admitted-request p99 latency stays within the SLO",
            "admitted-request p99 latency stays near the SLO",
            FACTS_5_PHRASES[3],
        ),
        (
            "FACTS.md",
            "5",
            "the 429 fraction stays at or under the preregistered bound",
            "the 429 fraction is reported",
            FACTS_5_PHRASES[4],
        ),
        (
            "FACTS.md",
            "5",
            "stays within the preregistered bound;\n  4.",
            "is reported;\n  4.",
            FACTS_5_PHRASES[5],
        ),
        ("FACTS.md", "5", "4. no 5xx responses", "4. few 5xx responses", FACTS_5_PHRASES[6]),
        (
            "FACTS.md",
            "5",
            "over **completed (`ok`) requests plus timeouts censored at the timeout value**",
            "over **all admitted requests**",
            FACTS_5_PHRASES[7],
        ),
        (
            "FACTS.md",
            "5",
            "is a **whole-request deadline** that WP-04 enforces",
            "is a per-read deadline that WP-04 enforces",
            FACTS_5_PHRASES[9],
        ),
        (
            "docs/research-plan.md",
            None,
            "**Hard floor of 1,000 completed observations**",
            "**Floor of 1,000 completed observations**",
            PLAN_PHRASES[0],
        ),
        (
            "docs/research-plan.md",
            None,
            "at least 299 completed observations",
            "at least 99 completed observations",
            PLAN_PHRASES[1],
        ),
        (
            "docs/research-plan.md",
            None,
            "three independent paired replicates",
            "one independent paired replicate",
            PLAN_PHRASES[2],
        ),
        (
            "docs/ROADMAP.md",
            None,
            "hard floor of 1,000 completed observations",
            "floor of 1,000 observations",
            "hard floor of 1,000 completed observations",
        ),
        ("docs/ROADMAP.md", None, "v0.34.0", "v0.29.0", "v0.34.0"),
        ("CLAUDE.md", None, "v0.34.0", "v0.29.0", "v0.34.0"),
        ("docs/research-plan.md", None, "v0.34.0", "v0.29.0", "v0.34.0"),
        (
            "FACTS.md",
            None,
            "v0.34.0 or later (first release containing PR #62424)",
            "v0.29.0 or later (first release containing PR #62424)",
            "v0.34.0 or later (first release containing PR #62424)",
        ),
        (
            "docs/wp/WP-04.md",
            None,
            "whole-request deadline",
            "per-operation deadline",
            "whole-request deadline",
        ),
    ],
)
def test_meta_weakened_pinned_wording_is_reported(
    rel: str, number: str | None, old: str, new: str, phrase: str
) -> None:
    text = pinned_text(rel, number)
    assert missing_phrases(text, [phrase]) == []
    assert missing_phrases(replace_once(text, old, new), [phrase]) == [phrase]


FLOOR_PATTERNS = (
    r"v?0\.29(\.0)? (or|and) (later|newer|above)",
    r">= ?v?0\.29",
    r"at least v?0\.29",
    r"minimum (version )?(of )?v?0\.29",
)


@pytest.mark.parametrize(
    "rel", ["CLAUDE.md", "docs/ROADMAP.md", "docs/research-plan.md", "SPEC.md", "FACTS.md"]
)
def test_vllm_0_29_is_not_stated_as_the_floor(rel: str) -> None:
    text = read(rel)
    if rel == "FACTS.md":  # the history row quotes the recipe's generic floor on purpose
        text = "\n".join(ln for ln in text.splitlines() if "earlier version history" not in ln)
    errors = forbidden_matches(text, FLOOR_PATTERNS, rel)
    assert not errors, f"the floor is v0.34.0 (first release with PR #62424): {errors}"
    stray = [
        no + 1
        for no, ln in enumerate(text.splitlines())
        if "0.29" in ln and not re.search(r"history|vllm-openai-rocm", ln)
    ]
    assert not stray, f"{rel}: 0.29 is mentioned outside history or the ROCm run at lines {stray}"


def test_meta_a_0_29_floor_is_reported() -> None:
    text = read("CLAUDE.md")
    assert forbidden_matches(text, FLOOR_PATTERNS, "CLAUDE.md") == []
    for phrase in ("an image of v0.29 or later", "vLLM >= 0.29.0", "at least v0.29.0"):
        assert forbidden_matches(text + f"\n{phrase}\n", FLOOR_PATTERNS, "x") != [], phrase


# --- CALC values recomputed from the numbers the documents state -------------------------------


def slo_request() -> tuple[int, int]:
    request = slo_yaml()["request"]
    return int(request["prompt_tokens"]), int(request["output_tokens"])


def test_facts_equations_recompute() -> None:
    """Every ``expression = number`` in FACTS equals its left side, to the stated decimals."""
    errors = equation_errors(facts(), "FACTS.md")
    assert not errors, "; ".join(errors)
    checked = [r for r in equation_results(facts()) if r[2] is not None]
    assert len(checked) >= 8, f"only {len(checked)} equations were checked; the parser is blind"


def test_facts_byte_counts_match_their_gib() -> None:
    assert gib_errors(facts(), "FACTS.md") == []
    assert len(re.findall(r"\d B(?: = [\d.]+ TB)?\s*(?:=|\()\s*[\d,]+\.\d+ GiB", facts())) >= 8


def test_facts_modal_node_rates_follow_the_per_gpu_rates() -> None:
    errors = modal_rate_errors(facts())
    assert not errors, "; ".join(errors)


def test_facts_hosted_cost_recomputes_from_the_list_price() -> None:
    errors = hosted_cost_errors(facts(), *slo_request())
    assert not errors, "; ".join(errors)


def test_hosted_prices_mix_matches_the_reference_request() -> None:
    prompt, output = slo_request()
    mix = load_prices()["mix"]
    assert abs(mix["input_share"] - prompt / (prompt + output)) < 1e-9
    assert abs(mix["output_share"] - output / (prompt + output)) < 1e-9


def test_facts_kv_bytes_per_token_recompute() -> None:
    errors = kv_errors(facts())
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("2 × 1.40 + 4.40 = 7.20", "2 × 1.40 + 4.40 = 7.30"),
        ("(512 × 1.40 + 256 × 4.40) / 768 = 2.40", "(512 × 1.40 + 256 × 4.40) / 768 = 2.50"),
        ("0.001386 × 3,600 = 4.9896", "0.001386 × 3,600 = 5.9896"),
        ("328.34 / 141 = 2.33", "328.34 / 141 = 2.93"),
    ],
)
def test_meta_wrong_stated_result_is_reported(old: str, new: str) -> None:
    assert equation_errors(facts(), "FACTS.md") == []
    assert equation_errors(replace_once(facts(), old, new), "FACTS.md") != []


def test_facts_weight_arithmetic_recomputes() -> None:
    errors = weight_errors(facts())
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("751,226,191,872 × 1 + 2,103,729,152 × 2", "751,226,191,872 × 1 + 2,103,729,152 × 3"),
        ("= 198,322,320 = 183,412,416", "= 198,322,320 = 183,412,417"),
        ("753,329,940,480 × 0.5 byte", "753,329,940,480 × 0.6 byte"),
        ("| 376.7 GB = 350.8 GiB |", "| 376.7 GB = 351.8 GiB |"),
        ("753,329,940,480 × 2 bytes. The", "753,329,940,481 × 2 bytes. The"),
        ("31,221,485,568 BF16 parameters", "31,221,485,569 BF16 parameters"),
    ],
)
def test_meta_wrong_weight_arithmetic_is_reported(old: str, new: str) -> None:
    assert weight_errors(facts()) == []
    assert weight_errors(replace_once(facts(), old, new)) != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("703.74 GiB (~704 GiB)", "713.74 GiB (~704 GiB)"),
        ("62,444,175,504 B (58.16 GiB)", "62,444,175,504 B (59.16 GiB)"),
    ],
)
def test_meta_wrong_gib_is_reported(old: str, new: str) -> None:
    assert gib_errors(replace_once(facts(), old, new), "FACTS.md") != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("about $39.92 per hour", "about $40.92 per hour"),
        ("about $59.92 per hour", "about $58.92 per hour"),
        (
            "| H200 | $0.001386 per GPU-second | $4.99 |",
            "| H200 | $0.001386 per GPU-second | $5.99 |",
        ),
        (
            "| B200 | $0.002081 per GPU-second | $7.49 |",
            "| B200 | $0.002081 per GPU-second | $7.89 |",
        ),
        ("| 1 × H200 node rate | $4.99 per hour |", "| 1 × H200 node rate | $5.99 per hour |"),
    ],
)
def test_meta_wrong_modal_rate_is_reported(old: str, new: str) -> None:
    assert modal_rate_errors(replace_once(facts(), old, new)) != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("$7.20 per million output tokens |", "$7.30 per million output tokens |"),
        (
            "| $2.40 per million TOTAL tokens (input plus output) |",
            "| $2.50 per million TOTAL tokens (input plus output) |",
        ),
        (
            "GLM-5.3 | $1.40 | $4.40 | REF | [artificialanalysis.ai/models/glm-5-3]",
            "GLM-5.3 | $1.40 | $5.40 | REF | [artificialanalysis.ai/models/glm-5-3]",
        ),
    ],
)
def test_meta_wrong_hosted_cost_is_reported(old: str, new: str) -> None:
    assert hosted_cost_errors(facts(), 512, 256) == []
    assert hosted_cost_errors(replace_once(facts(), old, new), 512, 256) != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("= 576 per layer × 78 layers", "= 576 per layer × 79 layers"),
        ("`qk_rope_head_dim` 64) = 576", "`qk_rope_head_dim` 64) = 577"),
        ("| Latent KV values per token | 44,928 |", "| Latent KV values per token | 44,929 |"),
        ("`index_head_dim` 128 × 21 layers", "`index_head_dim` 128 × 22 layers"),
        (
            "| 89,856 B (87.75 KiB) / 44,928 B (43.9 KiB) |",
            "| 89,856 B (87.75 KiB) / 44,928 B (44.9 KiB) |",
        ),
        ("| 95,232 B (93.0 KiB) /", "| 95,233 B (93.0 KiB) /"),
        ("| 5,376 B / 2,688 B |", "| 5,376 B / 2,689 B |"),
    ],
)
def test_meta_wrong_kv_value_is_reported(old: str, new: str) -> None:
    assert kv_errors(facts()) == []
    assert kv_errors(replace_once(facts(), old, new)) != []


# --- ROADMAP and lab-coverage bookkeeping ------------------------------------------------------


def session_note_exists(rel: str) -> bool:
    return (ROOT / rel).is_file()


def test_lab_coverage_counts_match_the_rows() -> None:
    errors = coverage_count_errors(read("docs/lab-coverage.md"))
    assert not errors, "recompute the Counts table from the rows: " + "; ".join(errors)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "| 03, 23c | Done on proxy; GLM BF16 parked | in-progress |",
            "| 03, 23c | Done on proxy; GLM BF16 parked | todo |",
        ),
        ("| 01 | Done | done |", "| 01 | Done | todo |"),
        ("| L (private plan) | 112 |", "| L (private plan) | 113 |"),
        ("| Total | 145 |", "| Total | 146 |"),
    ],
)
def test_meta_stale_lab_coverage_counts_are_reported(old: str, new: str) -> None:
    text = read("docs/lab-coverage.md")
    assert coverage_count_errors(text) == []
    assert coverage_count_errors(replace_once(text, old, new)) != []


def test_meta_deleted_lab_coverage_row_is_reported() -> None:
    text = read("docs/lab-coverage.md")
    assert coverage_count_errors(delete_line(text, "| L-93 ")) != []


def test_roadmap_done_rows_name_an_existing_session_note() -> None:
    errors = roadmap_status_errors(read("docs/ROADMAP.md"), session_note_exists)
    assert not errors, "; ".join(errors)


def test_roadmap_has_a_done_wp_03_row_with_its_session_note() -> None:
    text = read("docs/ROADMAP.md")
    row = next((ln for ln in text.splitlines() if ln.startswith("| WP-03 ")), None)
    assert row is not None, "the ROADMAP status table needs a WP-03 row"
    if " done " in row:
        assert list((ROOT / "docs" / "sessions").glob("*-WP-03.md")), (
            "WP-03 is marked done but docs/sessions/*-WP-03.md does not exist"
        )


def test_meta_done_row_without_its_session_note_is_reported() -> None:
    text = read("docs/ROADMAP.md")
    assert roadmap_status_errors(text, session_note_exists) == []
    moved = replace_once(text, "2026-12-04-WP-03.md", "2026-12-05-WP-03.md")
    assert any("WP-03" in e for e in roadmap_status_errors(moved, session_note_exists))
    unnamed = replace_once(
        text, "| #10 / PR #59 | `docs/sessions/2026-12-04-WP-03.md` |", "| #10 / PR #59 | |"
    )
    assert any("names no" in e for e in roadmap_status_errors(unnamed, session_note_exists))
    assert any(
        "no WP-03 row" in e
        for e in roadmap_status_errors(delete_line(text, "| WP-03 "), session_note_exists)
    )
    odd = replace_once(text, "| $0 | done | #10 /", "| $0 | finished | #10 /")
    assert any("unknown status" in e for e in roadmap_status_errors(odd, session_note_exists))
