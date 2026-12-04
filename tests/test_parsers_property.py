"""Property tests (hypothesis) for the text parsers behind the CI gates."""

from __future__ import annotations

import check_review_record as crr
import mypy_ratchet as mr
from hypothesis import given, settings
from hypothesis import strategies as st

TEXT = st.text(max_size=400)
LABELS = st.lists(st.text(max_size=12), max_size=5)


@given(TEXT)
def test_parse_mypy_output_never_raises_and_counts_are_positive(text: str) -> None:
    counts = mr.parse_mypy_output(text)
    assert all(isinstance(k, str) and isinstance(v, int) and v >= 1 for k, v in counts.items())


@given(st.lists(st.sampled_from(["a.py", "b/c.py", "d.pyi"]), max_size=20), st.booleans())
def test_every_error_line_is_counted_once(paths: list[str], with_line_number: bool) -> None:
    lines = [
        f"{p}:{n}: error: boom" if with_line_number else f"{p}: error: boom"
        for n, p in enumerate(paths, 1)
    ]
    counts = mr.parse_mypy_output("\n".join(lines))
    assert sum(counts.values()) == len(paths)


@given(TEXT, LABELS)
def test_review_check_never_raises(body: str, labels: list[str]) -> None:
    assert isinstance(crr.check(body, labels), list)


@given(TEXT)
def test_non_major_pr_always_passes(body: str) -> None:
    assert crr.check(body, ["tier:T0"]) == []


@given(TEXT)
@settings(max_examples=100)
def test_a_review_record_inside_a_code_fence_never_satisfies_a_major_pr(text: str) -> None:
    prose = (
        "Reviewer: fresh Opus agent at xhigh effort. Findings: two, both fixed in commit abc123."
    )
    body = f"```\n## Independent review\n{prose}\n{text.replace('```', '')}\n```\n"
    assert crr.check(body, ["major"])
