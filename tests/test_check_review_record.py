"""Unit tests for tools/check_review_record.py (the Independent review gate)."""

from __future__ import annotations

import check_review_record as crr
import pytest

FILLED = (
    "Reviewer: fresh Opus subagent at xhigh effort. Findings: two, both fixed in 3f9a1c2; "
    "one declined with reason (out of scope, issue opened)."
)
TEMPLATE_COMMENT = """<!--
Record the reviewer model and effort, each finding and how it was resolved.
For a PR that is not major, write: not required (not a major PR).
-->"""
MAJOR = ["major"]


def body(section: str, heading: str = "## Independent review") -> str:
    return f"## Linked issue\n\n#2\n\n## Limitations\n\nnone\n\n{heading}\n\n{section}\n"


def test_filled_section_passes_on_a_major_pr() -> None:
    assert crr.check(body(FILLED), MAJOR) == []


def test_empty_section_fails_on_a_major_pr() -> None:
    problems = crr.check(body(""), MAJOR)
    assert len(problems) == 1 and "Independent review" in problems[0]


def test_template_comment_only_fails() -> None:
    assert len(crr.check(body(TEMPLATE_COMMENT), MAJOR)) == 1


def test_a_comment_hiding_filled_looking_text_does_not_count() -> None:
    assert len(crr.check(body(f"<!-- {FILLED} -->"), MAJOR)) == 1


@pytest.mark.parametrize("text", ["TODO", "todo", "TBD", "...", "N/A", "n/a", "TODO: TBD ...", "-"])
def test_placeholders_fail(text: str) -> None:
    assert len(crr.check(body(text), MAJOR)) == 1


def test_placeholders_do_not_pad_the_character_count() -> None:
    padded = "TODO TBD N/A ... TODO TBD N/A ... TODO TBD N/A ... TODO TBD N/A ..."
    assert len(crr.check(body(padded), MAJOR)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "not required",
        "Not required (not a major PR)",
        "not required: " + "x" * 60,
    ],
)
def test_not_required_is_not_acceptable_on_a_major_pr(text: str) -> None:
    problems = crr.check(body(text), MAJOR)
    assert len(problems) == 1 and "not required" in problems[0].lower()


def test_too_short_text_fails() -> None:
    assert len(crr.check(body("Opus xhigh reviewed; ok."), MAJOR)) == 1


def test_exactly_forty_characters_passes_and_thirty_nine_fails() -> None:
    assert crr.check(body("a" * 40), MAJOR) == []
    assert len(crr.check(body("a" * 39), MAJOR)) == 1


def test_whitespace_does_not_count() -> None:
    assert len(crr.check(body("a \n  \t " * 30), MAJOR)) == 1


def test_missing_heading_fails_on_a_major_pr() -> None:
    problems = crr.check("## Linked issue\n\n#2\n\n## Limitations\n\nnone\n", MAJOR)
    assert len(problems) == 1 and "Independent review" in problems[0]


def test_empty_body_fails_on_a_major_pr() -> None:
    assert len(crr.check("", MAJOR)) == 1


@pytest.mark.parametrize("labels", [[], ["tier:T0"], ["majority"], ["minor", "cost:0"]])
def test_non_major_accepts_anything(labels: list[str]) -> None:
    assert crr.check("", labels) == []
    assert crr.check(body(""), labels) == []
    assert crr.check(body("not required (not a major PR)"), labels) == []
    assert crr.check(body(FILLED), labels) == []


@pytest.mark.parametrize(
    "heading",
    [
        "# Independent review",
        "## Independent review",
        "### Independent review",
        "#### Independent review",
        "## Independent review:",
        "## independent REVIEW",
        "##   Independent   review  ",
        "## Independent review ##",
        "  ## Independent review",
    ],
)
def test_heading_variants_are_found(heading: str) -> None:
    assert crr.check(body(FILLED, heading), MAJOR) == []
    assert len(crr.check(body("", heading), MAJOR)) == 1


@pytest.mark.parametrize(
    "heading",
    [
        "## Independent reviewer",
        "Independent review",
        "## Independent review notes",
        "#Independent",
    ],
)
def test_other_headings_do_not_count(heading: str) -> None:
    assert len(crr.check(body(FILLED, heading), MAJOR)) == 1


def test_heading_inside_an_html_comment_does_not_count() -> None:
    text = f"<!--\n## Independent review\n\n{FILLED}\n-->\n"
    assert len(crr.check(text, MAJOR)) == 1


def test_section_ends_at_the_next_heading_of_the_same_or_higher_level() -> None:
    text = f"## Independent review\n\n## Next\n\n{FILLED}\n"
    assert len(crr.check(text, MAJOR)) == 1


def test_deeper_headings_belong_to_the_section() -> None:
    text = f"## Independent review\n\n### Findings\n\n{FILLED}\n\n## Next\n"
    assert crr.check(text, MAJOR) == []


def test_section_at_the_end_without_trailing_newline() -> None:
    assert crr.check(f"## Independent review\n{FILLED}", MAJOR) == []


def test_crlf_bodies_are_handled() -> None:
    filled = body(FILLED).replace("\n", "\r\n")
    empty = body(TEMPLATE_COMMENT).replace("\n", "\r\n")
    assert crr.check(filled, MAJOR) == []
    assert len(crr.check(empty, MAJOR)) == 1


def test_label_matching_ignores_case_and_spaces() -> None:
    assert len(crr.check("", [" Major "])) == 1


def test_parse_labels_splits_a_comma_separated_string() -> None:
    assert crr.parse_labels("major, tier:T1 ,,cost:0") == ["major", "tier:T1", "cost:0"]
    assert crr.parse_labels("") == []


def test_main_reads_body_and_labels_from_the_environment(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = {"PR_BODY": body(""), "PR_LABELS": "tier:T0,major"}
    assert crr.main([], environ=env) == 1
    assert "Independent review" in capsys.readouterr().out
    env = {"PR_BODY": body(FILLED), "PR_LABELS": "major"}
    assert crr.main([], environ=env) == 0
    assert crr.main([], environ={"PR_BODY": "", "PR_LABELS": "tier:T0"}) == 0
    assert crr.main([], environ={}) == 0


def test_body_cannot_be_passed_on_the_command_line() -> None:
    with pytest.raises(SystemExit):
        crr.main(["--body", "x"], environ={})


def test_attribution_footer_does_not_pad_a_placeholder_section() -> None:
    """Regression (found on PR #55): a trailing tool-attribution line counted as review text."""
    footer = "🤖 Generated with [Claude Code](https://claude.com/claude-code)"
    problems = crr.check(body(f"Pending: not yet run.\n\n{footer}"), MAJOR)
    assert problems


def test_attribution_footer_is_ignored_when_the_record_is_real() -> None:
    footer = "🤖 Generated with [Claude Code](https://claude.com/claude-code)"
    assert crr.check(body(f"{FILLED}\n\n{footer}"), MAJOR) == []


def test_heading_inside_a_code_fence_is_not_a_section() -> None:
    """Regression (code review): a fenced '# Independent review' line satisfied the check."""
    fake = f"```\n# Independent review\n{FILLED}\n```"
    real_but_empty = "## Independent review\n\n"
    assert crr.check(f"## Intro\n\n{fake}\n\n{real_but_empty}", MAJOR)


def test_a_real_section_after_a_fence_still_counts() -> None:
    text = f"```\n# not a heading\n```\n\n## Independent review\n\n{FILLED}\n"
    assert crr.check(text, MAJOR) == []
