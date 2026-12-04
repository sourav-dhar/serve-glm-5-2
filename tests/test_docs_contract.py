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
import importlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent

LABELS = ("REF", "MEASURE", "CALC", "MODEL", "PROXY")

RULE_429 = (
    "A 429 response (shed or rate-limited) counts in the offered denominator as a failed "
    "request; success among admitted requests is reported alongside it."
)
OLD_429_PHRASES = ("is not counted as a failure", "not a failure")

# Files whose wording is rewritten by a later WP. Listed by path so the allow-list cannot go stale.
OWNED_BY_LATER_WP = {"README.md": "WP-26", "website/index.html": "WP-29"}
BANNED_WORDS = re.compile(r"\b(capstone|students?|graded)\b", re.IGNORECASE)
SWEEP_EXCLUDED_DOCS = {"lab-coverage.md", "ROADMAP.md", "ci.md"}
SWEEP_PY_DIRS = ("harness", "gateway", "analysis", "engine")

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
# Helpers
# ---------------------------------------------------------------------------------------------


def read(rel: str) -> str:
    """Text of a repo-relative file; fail with a clear message when it does not exist yet."""
    path = ROOT / rel
    if not path.is_file():
        pytest.fail(f"{rel} does not exist yet; this WP must create it")
    return path.read_text(encoding="utf-8")


def collapse(text: str) -> str:
    """All whitespace runs replaced by one space, ends stripped."""
    return re.sub(r"\s+", " ", text).strip()


def plain(text: str) -> str:
    """Comment, emphasis, code and quote markers removed, then whitespace collapsed."""
    return collapse(re.sub(r"[#*`>]", "", text))


def fence_free_lines(text: str) -> list[tuple[int, str]]:
    """(line number, line) for every line outside a fenced code block."""
    out: list[tuple[int, str]] = []
    in_fence = False
    for no, line in enumerate(text.splitlines()):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            continue
        if not in_fence:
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


def slug(title: str) -> str:
    """GitHub-style anchor of a heading title."""
    s = re.sub(r"[^a-z0-9 \-]", "", title.lower())
    return s.strip().replace(" ", "-")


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


def tables(text: str) -> list[Table]:
    """Every table outside code fences. The separator row is dropped."""
    lines = fence_free_lines(text)
    found: list[Table] = []
    i = 0
    while i < len(lines) - 1:
        no, line = lines[i]
        nxt_no, nxt = lines[i + 1]
        if line.lstrip().startswith("|") and nxt_no == no + 1 and SEPARATOR.match(nxt):
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j][1].lstrip().startswith("|"):
                rows.append(split_cells(lines[j][1]))
                j += 1
            found.append(Table(split_cells(line), rows, no + 1))
            i = j
        else:
            i += 1
    return found


def roadmap_wp_ids() -> set[str]:
    """Ids (``04``, ``23a``) of the rows ``| WP-<id> |`` in the ROADMAP status table."""
    ids = re.findall(r"^\|\s*WP-(\d{2}[a-e]?)\s*\|", read("docs/ROADMAP.md"), re.MULTILINE)
    return set(ids)


# ---------------------------------------------------------------------------------------------
# 1. FACTS.md labels
#    Every data row of every table has exactly one cell that is exactly REF, MEASURE, CALC, MODEL
#    or PROXY (any column; name it "Label" or "Kind"). Exempt: the section 0 legend table, whose
#    header row has the cells "Label" and "Meaning".
#      REF     -> the row contains a URL (https://...)
#      MEASURE -> the row contains a run id (run-<alnum>, e.g. run-0a1b) or the word "pending"
#      MODEL   -> the row contains "validation" (the validation error) or "pending"
#      PROXY   -> the row names GLM-4.7-Flash or Qwen3.6
# ---------------------------------------------------------------------------------------------


def facts_label_rows() -> list[tuple[Table, list[str], list[str]]]:
    """(table, row, label cells) for each data row of each non-legend table in FACTS.md."""
    out = []
    for t in tables(read("FACTS.md")):
        if "Label" in t.header and "Meaning" in t.header:
            continue
        for row in t.rows:
            out.append((t, row, [c for c in row if c in LABELS]))
    return out


def rows_labelled(label: str) -> list[tuple[Table, list[str]]]:
    return [(t, row) for t, row, found in facts_label_rows() if found == [label]]


def row_name(t: Table, row: list[str]) -> str:
    return f"table at FACTS.md line {t.line}, row starting '{row[0][:40]}'"


def test_facts_has_tables() -> None:
    assert facts_label_rows(), "FACTS.md has no labelled table rows"


def test_every_facts_row_has_exactly_one_label() -> None:
    bad = [row_name(t, row) for t, row, found in facts_label_rows() if len(found) != 1]
    assert not bad, (
        "each data row needs exactly one cell that is exactly one of "
        f"{', '.join(LABELS)} (add a Label or Kind column); missing or ambiguous in: {bad}"
    )


def test_facts_ref_rows_carry_a_url() -> None:
    bad = [
        row_name(t, r) for t, r in rows_labelled("REF") if not re.search(r"https?://", " ".join(r))
    ]
    assert not bad, f"every REF row needs a source URL (https://...): {bad}"


def test_facts_measure_rows_carry_a_run_id_or_pending() -> None:
    bad = [
        row_name(t, r)
        for t, r in rows_labelled("MEASURE")
        if not re.search(r"\brun-[0-9a-z]+|\bpending\b", " ".join(r))
    ]
    assert not bad, f"MEASURE rows need a run id (run-xxxx) or the word 'pending': {bad}"


def test_facts_model_rows_state_their_validation_error() -> None:
    bad = [
        row_name(t, r)
        for t, r in rows_labelled("MODEL")
        if not re.search(r"validation|\bpending\b", " ".join(r), re.IGNORECASE)
    ]
    assert not bad, (
        f"MODEL rows need the word 'validation' (the validation error) or 'pending': {bad}"
    )


def test_facts_proxy_rows_name_the_proxy_model() -> None:
    bad = [
        row_name(t, r)
        for t, r in rows_labelled("PROXY")
        if not re.search(r"GLM-4\.7-Flash|Qwen3\.6", " ".join(r))
    ]
    assert not bad, f"PROXY rows must name the proxy model (GLM-4.7-Flash or Qwen3.6): {bad}"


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


def test_metrics_behaviour_surface_is_unchanged() -> None:
    """Smoke test: WP-03 is wording only; WP-04 changes behaviour."""
    metrics = importlib.import_module("harness.metrics")
    assert callable(metrics.summarize)
    assert callable(metrics.find_ceiling)


# ---------------------------------------------------------------------------------------------
# 6. Wording sweep
#    No "capstone", "student(s)" or "graded" as a whole word (case-insensitive, so "degraded" is
#    fine) in: docs/*.md (top level, except lab-coverage, ROADMAP, ci), docs/prereg/*.md, FACTS.md,
#    SPEC.md, and every .py under harness/ gateway/ analysis/ engine/. README.md and
#    website/index.html are owned by later WPs (OWNED_BY_LATER_WP) and only checked to exist.
# ---------------------------------------------------------------------------------------------


def swept_files() -> list[Path]:
    files = [p for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in SWEEP_EXCLUDED_DOCS]
    files += sorted((ROOT / "docs" / "prereg").glob("*.md"))
    files += [ROOT / "FACTS.md", ROOT / "SPEC.md"]
    for d in SWEEP_PY_DIRS:
        files += sorted((ROOT / d).rglob("*.py"))
    return [p for p in files if p.is_file()]


def test_swept_file_list_is_not_empty() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in swept_files()}
    assert {"FACTS.md", "SPEC.md", "docs/research-plan.md", "harness/metrics.py"} <= names


@pytest.mark.parametrize("rel", sorted(OWNED_BY_LATER_WP))
def test_allow_listed_files_still_exist(rel: str) -> None:
    assert (ROOT / rel).is_file(), (
        f"{rel} (owned by {OWNED_BY_LATER_WP[rel]}) is gone; drop it from OWNED_BY_LATER_WP"
    )


def test_no_capstone_student_or_graded_wording() -> None:
    hits = []
    for p in swept_files():
        for no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if BANNED_WORDS.search(line):
                hits.append(f"{p.relative_to(ROOT).as_posix()}:{no}")
    assert not hits, f"remove 'capstone', 'student' and 'graded' at: {hits}"


@pytest.mark.parametrize("rel", ["FACTS.md", "docs/research-plan.md", "SPEC.md"])
def test_documents_are_about_glm_5_3(rel: str) -> None:
    assert "GLM-5.3" in read(rel), f"{rel} must name GLM-5.3"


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
