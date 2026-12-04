"""Tests for ``harness.protocol``: the SSE stream state machine and outcome taxonomy (WP-04).

Fixture cases are SYNTHETIC (hand-built, not engine output); see ``tests/fixtures/sse/README.md``.
Each fixture's expectations live in its ``.expected.json`` and were written by hand.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from sse_fixtures import SseCase, load_cases, real_cases, run_case, synthetic_cases

from harness import protocol
from harness.protocol import Outcome, StreamParser, StreamResult

CASES = synthetic_cases()


def _frame(delta: dict[str, Any] | None = None, finish: str | None = None, **extra: Any) -> bytes:
    obj: dict[str, Any] = {
        "choices": [
            {"index": 0, "delta": delta if delta is not None else {}, "finish_reason": finish}
        ]
    }
    obj.update(extra)
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def _stream(*frames: bytes) -> bytes:
    return b"".join(frames)


DONE = b"data: [DONE]\n\n"


def _score(data: bytes, **kw: Any) -> StreamResult:
    p = StreamParser(started_at=0.0, **kw)
    p.feed(data, 1.0)
    return p.finish(1.0)


# --------------------------------------------------------------------------------------------
# fixtures


def test_fixture_inventory_covers_the_brief() -> None:
    names = {c.name for c in CASES}
    required = {
        "normal_answer",
        "reasoning_then_answer",
        "reasoning_only_stop",
        "mtp_grouped_continuous_usage",
        "finish_length",
        "finish_tool_calls",
        "cut_after_content",
        "cut_before_content",
        "error_event_midstream",
        "gateway_upstream_truncated",
        "http_429_shed",
        "http_429_rate_limited",
        "http_503_gateway_saturated",
        "timeout_trickle",
        "timeout_stall",
        "no_space_after_colon",
        "crlf_endings",
        "keepalive_comments",
        "blank_line_noise",
        "malformed_json_frame",
        "split_across_chunks",
        "usage_only_empty_choices",
    }
    assert required <= names


def test_every_outcome_is_exercised_by_a_fixture() -> None:
    seen = {c.expected["outcome"] for c in CASES}
    assert seen == {o.value for o in Outcome}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_fixture_matches_expectation(case: SseCase) -> None:
    result = run_case(case)
    actual = result.to_dict()
    assert case.expected, "a fixture needs at least one expectation"
    for key, want in case.expected.items():
        got = actual[key]
        if isinstance(want, list):
            assert list(got) == pytest.approx(want, abs=1e-9), key
        elif isinstance(want, float):
            assert got == pytest.approx(want, abs=1e-9), key
        else:
            assert got == want, key


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_fixture_bytes_are_labelled_synthetic(case: SseCase) -> None:
    assert case.source == "synthetic"
    assert case.image_digest is None


@pytest.mark.parametrize(
    "variant", ["no_space_after_colon", "crlf_endings", "cr_only_endings", "blank_line_noise"]
)
def test_format_variants_score_like_the_normal_answer(variant: str) -> None:
    by_name = {c.name: c for c in CASES}
    assert run_case(by_name[variant]) == run_case(by_name["normal_answer"])


# --------------------------------------------------------------------------------------------
# the fixture loader


def _write_case(directory: Path, name: str, expected: dict[str, Any], body: bytes = b"") -> None:
    (directory / f"{name}.sse").write_bytes(body)
    (directory / f"{name}.expected.json").write_text(json.dumps(expected))


def test_real_directory_is_optional() -> None:
    assert load_cases(Path("/nonexistent/real"), source="real") == []
    assert isinstance(real_cases(), list)


def test_real_case_requires_image_digest_stamp(tmp_path: Path) -> None:
    _write_case(tmp_path, "unstamped", {"expected": {"outcome": "ok"}})
    with pytest.raises(ValueError, match="image_digest"):
        load_cases(tmp_path, source="real")
    _write_case(tmp_path, "unstamped", {"image_digest": "sha256:abc", "expected": {}})
    with pytest.raises(ValueError, match="image_digest"):
        load_cases(tmp_path, source="real")


def test_real_case_with_stamp_loads(tmp_path: Path) -> None:
    digest = "sha256:" + "ab" * 32
    fr_body = _stream(_frame({"content": "a"}))
    _write_case(
        tmp_path,
        "stamped",
        {"image_digest": digest, "expected": {"outcome": "upstream_truncated"}},
        fr_body,
    )
    (case,) = load_cases(tmp_path, source="real")
    assert case.source == "real"
    assert case.image_digest == digest
    assert case.raw == fr_body
    assert run_case(case).outcome is Outcome.UPSTREAM_TRUNCATED


def test_synthetic_case_must_be_marked_and_unstamped(tmp_path: Path) -> None:
    _write_case(tmp_path, "plain", {"expected": {"outcome": "ok"}})
    with pytest.raises(ValueError, match="synthetic"):
        load_cases(tmp_path, source="synthetic")


def test_case_needs_exactly_one_body_file(tmp_path: Path) -> None:
    (tmp_path / "x.expected.json").write_text(json.dumps({"synthetic": True, "expected": {}}))
    with pytest.raises(ValueError, match="exactly one"):
        load_cases(tmp_path, source="synthetic")
    _write_case(tmp_path, "x", {"synthetic": True, "expected": {}})
    (tmp_path / "x.http").write_bytes(b"HTTP/1.1 500 x\r\n\r\n")
    with pytest.raises(ValueError, match="exactly one"):
        load_cases(tmp_path, source="synthetic")


def test_loader_rejects_unknown_source_and_non_object_json(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source"):
        load_cases(tmp_path, source="other")
    (tmp_path / "x.sse").write_bytes(b"")
    (tmp_path / "x.expected.json").write_text("[1]")
    with pytest.raises(ValueError, match="JSON object"):
        load_cases(tmp_path, source="synthetic")


# --------------------------------------------------------------------------------------------
# the taxonomy and the result type


def test_outcome_names_and_values_are_the_shared_contract() -> None:
    assert {o.name: o.value for o in Outcome} == {
        "OK": "ok",
        "LENGTH_TRUNCATED": "length_truncated",
        "UPSTREAM_TRUNCATED": "upstream_truncated",
        "EMPTY_VISIBLE_ANSWER": "empty_visible_answer",
        "ERROR": "error",
        "TIMEOUT": "timeout",
        "SHED": "shed",
        "RATE_LIMITED": "rate_limited",
    }
    assert Outcome("ok") is Outcome.OK
    assert isinstance(Outcome.OK, str)


def test_stream_result_is_frozen_and_serialises() -> None:
    r = StreamResult(outcome=Outcome.OK)
    with pytest.raises(AttributeError):
        r.outcome = Outcome.ERROR  # type: ignore[misc]
    d = r.to_dict()
    assert d["outcome"] == "ok"
    assert json.loads(json.dumps(d))["http_status"] == 200


# --------------------------------------------------------------------------------------------
# frame parsing


def test_role_only_and_empty_content_frames_are_not_tokens() -> None:
    r = _score(
        _stream(
            _frame({"role": "assistant", "content": ""}),
            _frame({"content": ""}),
            _frame({}, "stop"),
            DONE,
        )
    )
    assert r.client_tokens == 0
    assert r.ttft_first_s is None
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER


def test_reasoning_and_reasoning_content_keys_both_count() -> None:
    r = _score(
        _stream(
            _frame({"reasoning_content": "a"}),
            _frame({"reasoning": "b"}),
            _frame({"content": "c"}),
            _frame({}, "stop"),
            DONE,
        )
    )
    assert (r.reasoning_tokens, r.visible_tokens, r.client_tokens) == (2, 1, 3)


def test_completions_style_text_field_counts_as_visible() -> None:
    body = b'data: {"choices":[{"index":0,"text":"hi","finish_reason":null}]}\n\n'
    r = _score(body + _frame({}, "stop") + DONE)
    assert r.visible_tokens == 1


def test_boundary_chunk_with_both_kinds_counts_as_visible() -> None:
    r = _score(
        _stream(_frame({"reasoning_content": "a", "content": "b"}), _frame({}, "stop"), DONE)
    )
    assert (r.reasoning_tokens, r.visible_tokens) == (0, 1)
    assert r.ttft_reasoning_s is not None
    assert r.ttft_visible_s is not None


def test_only_choice_index_zero_is_scored() -> None:
    frame = (
        b'data: {"choices":[{"index":1,"delta":{"content":"x"}},'
        b'{"index":0,"delta":{"content":"y"}}]}\n\n'
    )
    only_other = b'data: {"choices":[{"index":1,"delta":{"content":"x"}}]}\n\n'
    r = _score(frame + only_other + _frame({}, "stop") + DONE)
    assert r.client_tokens == 1


def test_choice_without_index_is_positional() -> None:
    body = b'data: {"choices":[{"delta":{"content":"y"}},{"delta":{"content":"z"}}]}\n\n'
    assert _score(body).client_tokens == 1


def test_non_dict_choices_and_deltas_are_tolerated() -> None:
    odd = [
        b'data: {"choices":"nope"}\n\n',
        b'data: {"choices":[1,null]}\n\n',
        b'data: {"choices":[{"index":0,"delta":"x"}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{"content":5,"tool_calls":[]}}]}\n\n',
        b'data: {"choices":[{"index":0,"finish_reason":5}]}\n\n',
        b'data: {"usage":"x"}\n\n',
        b'data: {"usage":{"completion_tokens":true}}\n\n',
    ]
    r = _score(b"".join(odd))
    assert r.client_tokens == 0
    assert r.n_malformed_frames == 0
    assert r.usage_missing
    assert r.finish_reason is None


def test_data_after_done_is_ignored() -> None:
    r = _score(
        _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE, _frame({"content": "z"}))
    )
    assert r.client_tokens == 1
    assert r.saw_done


def test_feed_after_finish_is_ignored_and_finish_is_idempotent() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE), 0.1)
    first = p.finish(0.2)
    p.feed(_frame({"content": "b"}), 0.3)
    assert p.finish(5.0) is first


def test_invalid_utf8_and_deep_nesting_never_raise() -> None:
    r = _score(b'data: {"x":"\xff\xfe"}\n\n' + b"data: " + b"[" * 100000 + b"\n\n")
    assert r.n_malformed_frames >= 1
    assert r.outcome is Outcome.UPSTREAM_TRUNCATED


def test_non_field_lines_are_malformed_but_whitespace_is_not() -> None:
    r = _score(b"   \n\t\n\n: comment\nevent: x\nid: 1\nretry: 5\ndata\ndata:\n{}\n")
    assert r.n_malformed_frames == 1  # only the bare `{}` line


def test_trailing_partial_done_line_counts_at_finish() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_stream(_frame({"content": "a"}), _frame({}, "stop")) + b"data: [DONE]", 0.1)
    assert p.finish(0.2).outcome is Outcome.OK


def test_crlf_split_between_chunks_is_one_line_ending() -> None:
    a = StreamParser(started_at=0.0)
    for piece in (b"data: [DONE]\r", b"\n"):
        a.feed(piece, 0.1)
    assert a.finish(0.2).saw_done
    b = StreamParser(started_at=0.0)
    b.feed(b"data: [DONE]\r", 0.1)
    assert b.finish(0.2).saw_done


def test_a_frame_counts_when_its_terminator_arrives_even_if_it_is_a_lone_cr() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}', 1.0)
    p.feed(b"\r", 2.0)
    p.feed(b"\n", 3.0)
    assert p.finish(4.0).ttft_first_s == 2.0


def test_clock_going_backwards_is_clamped() -> None:
    p = StreamParser(started_at=10.0)
    p.feed(_frame({"content": "a"}), 11.0)
    p.feed(_frame({"content": "b"}), 10.5)
    r = p.finish(12.0)
    assert r.ttft_first_s == pytest.approx(1.0)
    assert r.inter_chunk_s == (0.0,)
    q = StreamParser(started_at=10.0)
    q.feed(_frame({"content": "a"}), 5.0)  # before the send time
    assert q.finish(12.0).ttft_first_s == 0.0


# --------------------------------------------------------------------------------------------
# token attribution and the ITL estimator


def test_continuous_usage_attributes_tokens_from_the_usage_delta() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}, usage={"completion_tokens": 4}), 1.0)
    p.feed(_frame({"content": "b"}, usage={"completion_tokens": 6}), 1.2)
    p.feed(_frame({"content": "c"}, usage={"completion_tokens": 10}), 1.6)
    p.feed(_frame({}, "stop") + DONE, 1.7)
    r = p.finish(1.7)
    assert r.continuous_usage
    assert r.chunk_tokens == (4, 2, 4)
    assert r.client_tokens == 10
    assert r.usage_completion_tokens == 10
    assert r.token_discrepancy == 0
    # ITL: each chunk's gap divided by its token count, repeated once per token.
    assert r.itl_samples_s == pytest.approx((0.1, 0.1, 0.1, 0.1, 0.1, 0.1), abs=1e-9)
    assert len(r.itl_samples_s) == r.client_tokens - r.chunk_tokens[0]
    assert r.inter_chunk_s == pytest.approx((0.2, 0.4), abs=1e-9)


def test_leftover_usage_between_chunks_joins_the_next_chunk() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}, usage={"completion_tokens": 2}), 1.0)
    p.feed(_frame({}, usage={"completion_tokens": 5}), 1.1)  # tokens whose text was held back
    p.feed(_frame({"content": "b"}, usage={"completion_tokens": 6}), 1.2)
    r = p.finish(1.3)
    assert r.chunk_tokens == (2, 4)


def test_non_increasing_usage_still_counts_at_least_one_token() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}, usage={"completion_tokens": 3}), 1.0)
    p.feed(_frame({"content": "b"}, usage={"completion_tokens": 3}), 1.1)
    assert p.finish(1.2).chunk_tokens == (3, 1)


def test_partial_usage_falls_back_to_frame_counting() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}), 1.0)
    p.feed(_frame({"content": "b"}, usage={"completion_tokens": 9}), 1.1)
    r = p.finish(1.2)
    assert not r.continuous_usage
    assert r.chunk_tokens == (1, 1)
    assert r.itl_samples_s == ()
    assert r.usage_completion_tokens == 9
    assert r.token_discrepancy == 7


def test_frame_counting_estimate_is_reconciled_with_final_usage() -> None:
    body = _stream(
        _frame({"content": "a"}),
        _frame({"content": "bcd"}),  # three tokens in one delta, invisible without usage deltas
        _frame({}, "stop"),
        b'data: {"choices":[],"usage":{"completion_tokens":4,'
        b'"completion_tokens_details":{"reasoning_tokens":0}}}\n\n',
        DONE,
    )
    r = _score(body)
    assert r.client_tokens == 2
    assert r.usage_completion_tokens == 4
    assert r.usage_reasoning_tokens == 0
    assert r.token_discrepancy == 2
    assert not r.usage_missing


def test_usage_missing_is_flagged() -> None:
    r = _score(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE))
    assert r.usage_missing
    assert r.usage_completion_tokens is None
    assert r.token_discrepancy is None
    assert r.outcome is Outcome.OK


def test_ttft_variants_and_e2e() -> None:
    p = StreamParser(started_at=100.0)
    p.feed(_frame({"role": "assistant"}), 100.1)
    p.feed(_frame({"reasoning_content": "x"}), 100.5)
    p.feed(_frame({"content": "y"}), 101.5)
    p.feed(_frame({"content": "z"}), 102.0)
    p.feed(_frame({}, "stop") + DONE, 102.5)
    r = p.finish(102.5)
    assert r.ttft_first_s == pytest.approx(0.5)
    assert r.ttft_reasoning_s == pytest.approx(0.5)
    assert r.ttft_visible_s == pytest.approx(1.5)
    assert r.e2e_s == pytest.approx(2.0)
    assert r.elapsed_s == pytest.approx(2.5)
    assert r.chunk_times_s == pytest.approx((0.5, 1.5, 2.0))
    assert r.inter_chunk_s == pytest.approx((1.0, 0.5))


# --------------------------------------------------------------------------------------------
# classification


def test_ok_requires_done_even_after_a_finish_reason() -> None:
    r = _score(_stream(_frame({"content": "a"}), _frame({}, "stop")))
    assert r.finish_reason == "stop"
    assert r.outcome is Outcome.UPSTREAM_TRUNCATED


def test_done_without_finish_reason_is_truncated() -> None:
    assert _score(_stream(_frame({"content": "a"}), DONE)).outcome is Outcome.UPSTREAM_TRUNCATED


def test_unknown_finish_reason_is_an_error() -> None:
    r = _score(_stream(_frame({"content": "a"}), _frame({}, "content_filter"), DONE))
    assert r.outcome is Outcome.ERROR
    assert r.error_type == "finish_content_filter"


def test_stop_with_no_content_is_empty_even_under_the_fixed_length_flag() -> None:
    # FACTS section 5: the no-visible-answer exception is for finish length at the requested
    # count only. A zero-token stop is empty with or without the flag, whether or not the
    # requested count is known (this used to be ok under the flag: review finding B2).
    body = _stream(_frame({"role": "assistant"}), _frame({}, "stop"), DONE)
    assert _score(body).outcome is Outcome.EMPTY_VISIBLE_ANSWER
    assert _score(body, expect_length_stop=True).outcome is Outcome.EMPTY_VISIBLE_ANSWER
    r = _score(body, expect_length_stop=True, requested_max_tokens=3)
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER


def test_tool_calls_finish_without_tool_deltas_is_empty() -> None:
    assert _score(_stream(_frame({}, "tool_calls"), DONE)).outcome is Outcome.EMPTY_VISIBLE_ANSWER


def test_length_is_ok_only_when_a_length_stop_is_expected() -> None:
    body = _stream(
        _frame({"content": "a"}),
        _frame({}, "length"),
        b'data: {"choices":[],"usage":{"completion_tokens":4}}\n\n',
        DONE,
    )
    assert _score(body).outcome is Outcome.LENGTH_TRUNCATED
    assert _score(body, expect_length_stop=True).outcome is Outcome.OK
    assert _score(body, expect_length_stop=True, requested_max_tokens=4).outcome is Outcome.OK
    assert _score(body, expect_length_stop=True, requested_max_tokens=5).outcome is (
        Outcome.LENGTH_TRUNCATED
    )


def test_length_without_usage_falls_back_to_the_client_token_count() -> None:
    # No usage frame: the client's one-per-delta count (an estimate) stands in for it.
    body = _stream(_frame({"content": "a"}), _frame({}, "length"), DONE)
    short = _score(body, expect_length_stop=True, requested_max_tokens=99)
    assert short.usage_missing
    assert short.outcome is Outcome.LENGTH_TRUNCATED
    assert _score(body, expect_length_stop=True, requested_max_tokens=1).outcome is Outcome.OK
    assert _score(body, expect_length_stop=True).outcome is Outcome.OK  # requested unknown


def test_error_frame_beats_a_clean_looking_finish() -> None:
    body = _stream(
        _frame({"content": "a"}),
        _frame({}, "stop"),
        b'data: {"error":{"type":"oops","message":"m"}}\n\n',
        DONE,
    )
    r = _score(body)
    assert r.outcome is Outcome.ERROR
    assert r.error_type == "oops"


def test_error_frame_shapes() -> None:
    assert _score(b'data: {"error":"boom"}\n\n').error_type == "error"
    assert _score(b'data: {"error":{"message":"m"}}\n\n').error_type == "error"
    assert _score(b'data: {"error":null}\n\n').outcome is Outcome.UPSTREAM_TRUNCATED


def test_first_error_wins() -> None:
    body = b'data: {"error":{"type":"a"}}\n\ndata: {"error":{"type":"b"}}\n\n'
    assert _score(body).error_type == "a"


def test_transport_failure_classification() -> None:
    p = StreamParser(started_at=0.0)
    p.finish(0.5, eof=False)
    q = StreamParser(started_at=0.0)
    assert q.finish(0.5, eof=False).outcome is Outcome.ERROR
    assert q.finish(0.5, eof=False).error_type == "transport_error"
    # bytes had started to arrive: the stream was cut, not refused
    r = StreamParser(started_at=0.0)
    r.feed(_frame({"content": "a"}), 0.1)
    assert r.finish(0.5, eof=False).outcome is Outcome.UPSTREAM_TRUNCATED
    # a clean close with zero bytes is a (very) truncated stream
    s = StreamParser(started_at=0.0)
    assert s.finish(0.5, eof=True).outcome is Outcome.UPSTREAM_TRUNCATED


# --------------------------------------------------------------------------------------------
# timeouts: whole-request deadline, injected clock


def test_trickling_stream_times_out_against_the_whole_request_deadline() -> None:
    p = StreamParser(started_at=0.0, deadline_s=3.0)
    for i in range(1, 10):  # one token per second, each well inside any per-read timeout
        p.feed(_frame({"content": str(i)}), float(i))
    r = p.finish(10.0)
    assert r.outcome is Outcome.TIMEOUT
    assert r.client_tokens == 3  # the frames at t=1,2,3; t=4 is past the deadline
    assert r.e2e_s == pytest.approx(3.0)


def test_deadline_is_strictly_greater_than() -> None:
    p = StreamParser(started_at=0.0, deadline_s=3.0)
    p.feed(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE), 3.0)
    assert p.finish(3.0).outcome is Outcome.OK


def test_stalled_stream_times_out_at_finish() -> None:
    p = StreamParser(started_at=0.0, deadline_s=30.0)
    p.feed(_frame({"content": "a"}), 1.0)
    r = p.finish(30.5, eof=False)
    assert r.outcome is Outcome.TIMEOUT
    assert r.client_tokens == 1


def test_completed_stream_is_not_a_timeout_when_finish_is_called_late() -> None:
    p = StreamParser(started_at=0.0, deadline_s=5.0)
    p.feed(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE), 1.0)
    assert p.finish(99.0).outcome is Outcome.OK


def test_timeout_discards_late_data_even_if_it_carries_done() -> None:
    p = StreamParser(started_at=0.0, deadline_s=5.0)
    p.feed(_frame({"content": "a"}), 1.0)
    p.feed(_stream(_frame({}, "stop"), DONE), 6.0)
    r = p.finish(6.0)
    assert r.outcome is Outcome.TIMEOUT
    assert not r.saw_done
    p.feed(b"more", 7.0)  # latched: ignored
    assert p.finish(7.0) is r


def test_no_deadline_means_no_timeout() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}), 1e9)
    assert p.finish(1e9).outcome is Outcome.UPSTREAM_TRUNCATED


# --------------------------------------------------------------------------------------------
# HTTP errors


def _err(status: int, body: bytes) -> StreamResult:
    return protocol.classify_http_error(status, body, started_at=1.0, now=1.25)


def test_429_service_overloaded_is_shed() -> None:
    r = _err(429, b'{"error":{"type":"service_overloaded","message":"x"}}')
    assert r.outcome is Outcome.SHED
    assert r.http_status == 429
    assert r.error_type == "service_overloaded"
    assert r.elapsed_s == pytest.approx(0.25)
    assert r.e2e_s is None
    assert r.usage_missing


def test_429_rate_limit_exceeded_is_rate_limited() -> None:
    r = _err(429, b'{"error":{"type":"rate_limit_exceeded"}}')
    assert r.outcome is Outcome.RATE_LIMITED


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"[1]",
        b'{"error":"x"}',
        b'{"detail":"slow down"}',
        b'{"error":{"type":"x"}}',
    ],
)
def test_other_or_unparseable_429_is_shed_because_it_counts_against_the_service(
    body: bytes,
) -> None:
    assert _err(429, body).outcome is Outcome.SHED


def test_top_level_type_is_read_when_error_object_is_absent() -> None:
    assert _err(429, b'{"type":"rate_limit_exceeded"}').outcome is Outcome.RATE_LIMITED


@pytest.mark.parametrize("status", [400, 401, 404, 500, 502, 503, 504, 200, 302])
def test_other_statuses_are_errors(status: int) -> None:
    r = _err(status, b"")
    assert r.outcome is Outcome.ERROR
    assert r.http_status == status
    assert r.error_type == f"http_{status}"


def test_error_status_keeps_the_body_error_type() -> None:
    assert _err(503, b'{"error":{"type":"gateway_saturated"}}').error_type == "gateway_saturated"


def test_negative_elapsed_is_clamped() -> None:
    r = protocol.classify_http_error(500, b"", started_at=5.0, now=1.0)
    assert r.elapsed_s == 0.0


def test_parse_http_response() -> None:
    raw = b'HTTP/1.1 429 Too Many Requests\r\nx: y\r\n\r\n{"a":1}'
    assert protocol.parse_http_response(raw) == (429, b'{"a":1}')
    assert protocol.parse_http_response(b"HTTP/1.1 503\n\nbody\n\nmore") == (503, b"body\n\nmore")
    assert protocol.parse_http_response(b"HTTP/1.1 500 oops") == (500, b"")
    for bad in (b"", b"garbage\r\n\r\n", b"HTTP/1.1 abc\r\n\r\n"):
        with pytest.raises(ValueError, match="HTTP"):
            protocol.parse_http_response(bad)


# --------------------------------------------------------------------------------------------
# parse_stream and replay


def test_parse_stream_replays_timestamped_chunks() -> None:
    chunks = [
        (1.0, _frame({"content": "a"})),
        (2.0, _frame({"content": "b"})),
        (2.5, _stream(_frame({}, "stop"), DONE)),
    ]
    r = protocol.parse_stream(chunks, started_at=0.0)
    assert r.outcome is Outcome.OK
    assert r.elapsed_s == pytest.approx(2.5)
    assert r.inter_chunk_s == (1.0,)


def test_parse_stream_end_time_and_eof_override() -> None:
    chunks = [(1.0, _frame({"content": "a"}))]
    r = protocol.parse_stream(chunks, started_at=0.0, deadline_s=5.0, end_s=9.0, eof=False)
    assert r.outcome is Outcome.TIMEOUT
    q = protocol.parse_stream([], started_at=2.0)
    assert q.outcome is Outcome.UPSTREAM_TRUNCATED
    assert q.elapsed_s == 0.0


def test_parse_stream_passes_length_arguments_through() -> None:
    chunks = [(1.0, _stream(_frame({"content": "a"}), _frame({}, "length"), DONE))]
    assert protocol.parse_stream(chunks, started_at=0.0).outcome is Outcome.LENGTH_TRUNCATED
    r = protocol.parse_stream(chunks, started_at=0.0, expect_length_stop=True)
    assert r.outcome is Outcome.OK


def test_build_replay_defaults_to_ten_millisecond_events() -> None:
    body = b"data: a\n\ndata: b\r\n\r\n\n: c\r\r"
    sched = protocol.build_replay(body)
    assert [t for t, _ in sched.chunks] == pytest.approx([0.01, 0.02, 0.03])
    assert b"".join(c for _, c in sched.chunks) == body
    assert sched.finish_t is None
    assert sched.eof is True


def test_build_replay_leading_blank_lines_join_the_first_event() -> None:
    sched = protocol.build_replay(b"\n\ndata: a\n\ndata: b\n\n")
    assert len(sched.chunks) == 2
    assert sched.chunks[0][1].startswith(b"\n\n")


def test_build_replay_explicit_times_chunks_and_finish() -> None:
    body = b"data: a\n\ndata: b\n\n"
    sched = protocol.build_replay(body, {"times": [1.0, 2.0], "finish_t": 9.0, "eof": False})
    assert sched.chunks[1][0] == 2.0
    assert sched.finish_t == 9.0
    assert sched.eof is False
    cut = protocol.build_replay(body, {"chunks": [{"end": 3, "t": 0.5}, {"end": 5, "t": 0.6}]})
    assert [c for _, c in cut.chunks] == [body[:3], body[3:5], body[5:]]
    assert [t for t, _ in cut.chunks] == [0.5, 0.6, 0.6]  # remainder arrives with the last cut


def test_build_replay_rejects_inconsistent_timing() -> None:
    body = b"data: a\n\n"
    with pytest.raises(ValueError, match="times"):
        protocol.build_replay(body, {"times": [1.0, 2.0]})
    with pytest.raises(ValueError, match="increasing"):
        protocol.build_replay(body, {"chunks": [{"end": 5, "t": 1.0}, {"end": 4, "t": 2.0}]})
    with pytest.raises(ValueError, match="past the end"):
        protocol.build_replay(body, {"chunks": [{"end": 99, "t": 1.0}]})


def test_replay_helper_offsets_by_started_at() -> None:
    body = _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE)
    r = protocol.replay(body, {"times": [1.0, 2.0, 3.0]}, started_at=50.0)
    assert r.ttft_first_s == pytest.approx(1.0)


# --------------------------------------------------------------------------------------------
# the replay command line (used by docs/cookbook/01-score-a-stream.md)

SYN = Path(__file__).parent / "fixtures" / "sse" / "synthetic"


def test_cli_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert protocol.main(["--replay", str(SYN / "reasoning_then_answer.sse")]) == 0
    out = capsys.readouterr().out
    assert "outcome: ok" in out
    assert "finish_reason: stop" in out
    assert "ttft_first_s: 0.0200" in out
    assert "ttft_visible_s: 0.0400" in out
    assert "tokens: client=4 reasoning=2 visible=2" in out
    assert "inter_chunk_s: n=3" in out


def test_cli_json_output_and_sidecar_params(capsys: pytest.CaptureFixture[str]) -> None:
    assert protocol.main(["--replay", str(SYN / "timeout_trickle.sse"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["outcome"] == "timeout"  # the deadline came from the expected.json params


def test_cli_flags_override_params(capsys: pytest.CaptureFixture[str]) -> None:
    path = str(SYN / "finish_length_short.sse")
    assert protocol.main(["--replay", path, "--json", "--max-tokens", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ok"
    assert protocol.main(["--replay", path, "--json", "--no-expect-length-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "length_truncated"
    assert (
        protocol.main(["--replay", str(SYN / "timeout_trickle.sse"), "--json", "--deadline", "60"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["outcome"] != "timeout"


def test_cli_http_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    assert protocol.main(["--replay", str(SYN / "http_429_shed.http")]) == 0
    out = capsys.readouterr().out
    assert "outcome: shed" in out
    assert "http_status: 429" in out
    assert "ttft_first_s: none" in out


def test_cli_bare_file_without_sidecars(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE))
    assert protocol.main(["--replay", str(f)]) == 0
    assert "outcome: ok" in capsys.readouterr().out


def test_cli_reports_a_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert protocol.main(["--replay", "/nonexistent/none.sse"]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_cli_reports_bad_timing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(b"data: [DONE]\n\n")
    (tmp_path / "x.timing.json").write_text(json.dumps({"times": [1, 2, 3]}))
    assert protocol.main(["--replay", str(f)]) == 2
    assert "times" in capsys.readouterr().err


def test_cli_reports_a_non_object_sidecar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(b"data: [DONE]\n\n")
    (tmp_path / "x.expected.json").write_text("[1]")
    assert protocol.main(["--replay", str(f)]) == 2
    assert "JSON object" in capsys.readouterr().err


def test_module_entry_point_runs_as_a_command() -> None:
    import subprocess
    import sys

    root = Path(__file__).parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "harness.protocol", "--replay", str(SYN / "normal_answer.sse")],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "outcome: ok" in proc.stdout


# --------------------------------------------------------------------------------------------
# mutation-killing tests (WP-04 step 13; see docs/mutation/protocol.md)
#
# Each test pins behaviour that the spec in the module docstring states and that an earlier
# mutmut run showed was not yet pinned. Expected values are worked out from the spec by hand.


def _raw_frame(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def test_to_dict_has_the_field_names_and_a_plain_string_outcome() -> None:
    import dataclasses

    d = StreamResult(outcome=Outcome.OK).to_dict()
    assert set(d) == {f.name for f in dataclasses.fields(StreamResult)}
    assert type(d["outcome"]) is str
    assert d["outcome"] == "ok"


def test_a_non_dict_choice_is_skipped_not_the_end_of_the_search() -> None:
    body = _raw_frame(
        {"choices": ["junk", {"index": 0, "delta": {"content": "a"}, "finish_reason": None}]}
    )
    assert _score(body).client_tokens == 1


@pytest.mark.parametrize("delta", ["junk", None, 7])
def test_text_is_only_read_when_the_choice_has_no_delta_key(delta: Any) -> None:
    body = _raw_frame({"choices": [{"index": 0, "delta": delta, "text": "hello"}]})
    assert _score(body).client_tokens == 0
    assert _score(_raw_frame({"choices": [{"index": 0, "text": "hello"}]})).client_tokens == 1


@pytest.mark.parametrize(
    ("err", "want"),
    [
        ({"type": 5}, "error"),
        ({"type": ["x"]}, "error"),
        ({"type": ""}, "error"),
        ({"message": "no type"}, "error"),
        ("just a string", "error"),
        ({"type": "boom"}, "boom"),
    ],
)
def test_error_type_must_be_a_non_empty_string(err: Any, want: str) -> None:
    r = _score(_stream(_raw_frame({"error": err}), DONE))
    assert r.outcome is Outcome.ERROR
    assert r.error_type == want


def test_data_after_done_does_not_move_the_clock() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_stream(_frame({"content": "a"}, "stop"), DONE), 1.0)
    p.feed(b"data: late\n\n", 5.0)  # ignored whole, including its arrival time
    assert p.finish(2.0).elapsed_s == 2.0


def test_empty_feeds_add_no_bytes_but_do_not_erase_earlier_ones() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(b"x", 1.0)
    p.feed(b"", 2.0)
    r = p.finish(3.0, eof=False)
    assert r.outcome is Outcome.UPSTREAM_TRUNCATED  # some bytes arrived, so it is a cut stream
    q = StreamParser(started_at=0.0)
    q.feed(b"", 1.0)
    assert q.finish(2.0, eof=False).error_type == "transport_error"


def test_unterminated_last_line_counts_at_the_finish_time_from_the_send_time() -> None:
    p = StreamParser(started_at=0.5)
    p.feed(b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}', 1.0)
    r = p.finish(2.0)
    assert r.ttft_first_s == 1.5  # finish time minus send time, not the feed time


def test_deadline_is_measured_from_the_send_time() -> None:
    p = StreamParser(started_at=100.0, deadline_s=5.0)
    p.feed(_frame({"content": "a"}), 103.0)
    p.feed(_stream(_frame({}, "stop"), DONE), 104.0)
    r = p.finish(104.0)
    assert r.outcome is Outcome.OK
    assert r.e2e_s == 3.0


def test_invalid_utf8_in_a_json_string_is_replaced_not_dropped() -> None:
    raw = b'data: {"choices":[{"index":0,"delta":{"content":"a\xffb"}}]}\n\n'
    r = _score(raw)
    assert r.client_tokens == 1
    assert r.n_malformed_frames == 0


def test_every_invalid_json_frame_is_counted() -> None:
    assert _score(b"data: {oops\n\ndata: {oops2\n\n").n_malformed_frames == 2


def test_http_error_body_with_invalid_utf8_still_yields_its_error_type() -> None:
    body = b'{"error":{"type":"rate_limit_exceeded","message":"\xff"}}'
    r = protocol.classify_http_error(429, body, started_at=0.0, now=1.0)
    assert r.outcome is Outcome.RATE_LIMITED
    assert r.error_type == "rate_limit_exceeded"


def test_parse_stream_passes_eof_through() -> None:
    r = protocol.parse_stream([], started_at=0.0, eof=False)
    assert r.outcome is Outcome.ERROR
    assert r.error_type == "transport_error"


def test_iter_lines_gives_start_end_and_next_start() -> None:
    assert list(protocol._iter_lines(b"ab\ncd")) == [(0, 2, 3), (3, 5, 5)]
    assert list(protocol._iter_lines(b"ab\n")) == [(0, 2, 3)]
    assert list(protocol._iter_lines(b"a\r\nb\rc")) == [(0, 1, 3), (3, 4, 5), (5, 6, 6)]
    assert list(protocol._iter_lines(b"")) == []


def test_split_events_cuts_only_after_blank_lines_that_follow_content() -> None:
    assert protocol._split_events(b"") == []
    two = b"data: 1\n\nevent: x\ndata: 2\ndata: 3\n\n"
    assert protocol._split_events(two) == [b"data: 1\n\n", b"event: x\ndata: 2\ndata: 3\n\n"]


def test_build_replay_with_no_cuts_sends_the_whole_body_at_the_gap() -> None:
    sched = protocol.build_replay(b"data: a\n\n", {"chunks": []}, gap_s=0.05)
    assert sched.chunks == ((0.05, b"data: a\n\n"),)


def test_build_replay_cuts_must_advance_and_may_end_exactly_at_the_body_end() -> None:
    body = b"data: a\n\n"
    for cuts in (
        [{"end": 3, "t": 0.1}, {"end": 3, "t": 0.2}],
        [{"end": 0, "t": 0.1}],
    ):
        with pytest.raises(ValueError, match=r"^chunk offsets must be increasing$"):
            protocol.build_replay(body, {"chunks": cuts})
    with pytest.raises(ValueError, match=r"^chunk offset past the end of the body$"):
        protocol.build_replay(body, {"chunks": [{"end": len(body) + 1, "t": 0.1}]})
    whole = protocol.build_replay(body, {"chunks": [{"end": len(body), "t": 0.5}]})
    assert whole.chunks == ((0.5, body),)  # no empty remainder chunk


def test_replay_defaults_are_exact() -> None:
    body = _stream(_frame({"content": "a"}), _frame({"content": "b"}), _frame({}, "stop"), DONE)
    r = protocol.replay(body)
    assert r.ttft_first_s == 0.01  # exact: the send time defaults to 0.0
    assert r.e2e_s == 0.02
    assert protocol.replay(body, gap_s=0.05).ttft_first_s == 0.05


def test_replay_passes_eof_from_the_timing() -> None:
    r = protocol.replay(b"", {"eof": False})
    assert r.outcome is Outcome.ERROR
    assert r.error_type == "transport_error"


def test_parse_http_response_edges() -> None:
    raw = b"HTTP/1.1 200 OK\r\n\r\nA\r\n\r\nB"
    assert protocol.parse_http_response(raw) == (200, b"A\r\n\r\nB")  # first separator wins
    # the status must be on the first line, not assembled from later header lines
    with pytest.raises(ValueError, match="HTTP"):
        protocol.parse_http_response(b"HTTP/1.1\n429\nx: y\n\nbody")
    with pytest.raises(ValueError, match="HTTP"):
        protocol.parse_http_response(b"HTTP/1.1\n429 Too Many\n\nbody")
    with pytest.raises(
        ValueError,
        match=r"^not an HTTP response: expected a status line like 'HTTP/1\.1 429 \.\.\.'$",
    ):
        protocol.parse_http_response(b"nope")


def test_format_result_exact_text() -> None:
    r = StreamResult(
        outcome=Outcome.OK,
        finish_reason="stop",
        ttft_first_s=0.1,
        ttft_reasoning_s=0.1,
        ttft_visible_s=0.25,
        e2e_s=0.5,
        inter_chunk_s=(0.1, 0.3),
        itl_samples_s=(0.1, 0.15, 0.15),
        client_tokens=4,
        reasoning_tokens=1,
        visible_tokens=3,
        usage_completion_tokens=4,
        usage_reasoning_tokens=1,
        token_discrepancy=0,
        usage_missing=False,
        saw_done=True,
        n_chunks=6,
        n_malformed_frames=1,
        continuous_usage=True,
        chunk_tokens=(1, 1, 2),
    )
    assert protocol.format_result(r) == "\n".join(
        [
            "outcome: ok",
            "finish_reason: stop",
            "http_status: 200",
            "error_type: None",
            "ttft_first_s: 0.1000",
            "ttft_reasoning_s: 0.1000",
            "ttft_visible_s: 0.2500",
            "e2e_s: 0.5000",
            "tokens: client=4 reasoning=1 visible=3 usage=4 usage_reasoning=1 discrepancy=0",
            "usage_missing: False",
            "chunks: n=6 token_chunks=3 malformed=1 saw_done=True continuous_usage=True",
            "inter_chunk_s: n=2 mean=0.2000 p50=0.2000 max=0.3000",
            "itl_samples_s: n=3 mean=0.1333 p50=0.1500 max=0.1500",
        ]
    )
    empty = protocol.format_result(StreamResult(outcome=Outcome.SHED, http_status=429))
    assert empty.splitlines()[-2:] == ["inter_chunk_s: n=0", "itl_samples_s: n=0"]


def test_cli_help_text(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as stop:
        protocol.main(["--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: python -m harness.protocol ")
    desc = "Score a saved SSE body (or HTTP error) and print the outcome and latencies."
    assert f"\n\n{desc}\n\n" in out
    for text in (
        "a .sse stream body or .http response",
        "print the StreamResult as JSON",
        "whole-request deadline in seconds",
        "finish_reason=length is the intended finish (fixed-length workloads)",
        "the max_tokens the request asked for",
    ):
        assert f" {text}\n" in out


def test_cli_requires_replay(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        protocol.main([])
    assert stop.value.code == 2
    assert "--replay" in capsys.readouterr().err


def test_cli_http_json_is_indented_and_measures_ten_milliseconds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert protocol.main(["--replay", str(SYN / "http_429_shed.http"), "--json"]) == 0
    out = capsys.readouterr().out
    assert out.startswith('{\n  "outcome": "shed",\n  "finish_reason": null,\n')
    assert json.loads(out)["elapsed_s"] == 0.01
    assert protocol.main(["--replay", str(SYN / "http_429_shed.http")]) == 0
    assert "inter_chunk_s: n=0" in capsys.readouterr().out


def test_cli_looks_for_the_two_lowercase_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(DONE)
    asked: list[str] = []

    def spy(path: Path, suffix: str) -> None:
        assert path == f
        asked.append(suffix)

    monkeypatch.setattr(protocol, "_sidecar", spy)
    assert protocol.main(["--replay", str(f)]) == 0
    assert sorted(asked) == [".expected.json", ".timing.json"]


def test_cli_uses_the_sidecar_params_when_no_flag_is_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # finish_length_short.expected.json asks for 8 tokens, expects a length stop, got 3
    assert protocol.main(["--replay", str(SYN / "finish_length_short.sse"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "length_truncated"


def test_cli_length_flag_and_default_on_a_bare_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(_stream(_frame({"content": "a"}), _frame({}, "length"), DONE))
    assert protocol.main(["--replay", str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "length_truncated"
    assert protocol.main(["--replay", str(f), "--json", "--expect-length-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ok"


def test_cli_reads_sidecars_as_utf8_whatever_the_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "x.sse"
    f.write_bytes(DONE)
    (tmp_path / "x.expected.json").write_text(
        json.dumps({"description": "caf\u00e9"}, ensure_ascii=False), encoding="utf-8"
    )
    original = Path.read_text
    encodings: list[str | None] = []

    def spy(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        encodings.append(encoding)
        return original(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", spy)
    assert protocol.main(["--replay", str(f)]) == 0
    assert encodings == ["utf-8"]  # the one sidecar that exists, read as UTF-8 on every platform


# --------------------------------------------------------------------------------------------
# review fixes: fixed-length stops (B2), error-frame shapes, the line-length cap


def _usage(n: int) -> bytes:
    return b'data: {"choices":[],"usage":{"completion_tokens":%d}}\n\n' % n


@pytest.mark.parametrize("finish", ["stop", "tool_calls", "function_call"])
def test_fixed_length_normal_finish_short_of_the_requested_count_is_length_truncated(
    finish: str,
) -> None:
    body = _stream(_frame({"reasoning_content": "a"}), _frame({}, finish), _usage(2), DONE)
    r = _score(body, expect_length_stop=True, requested_max_tokens=5)
    assert r.outcome is Outcome.LENGTH_TRUNCATED  # the label is reused: stopped short of the length
    assert r.error_type is None


def test_fixed_length_stop_counts_client_tokens_when_usage_is_missing() -> None:
    body = _stream(_frame({"content": "a"}), _frame({"content": "b"}), _frame({}, "stop"), DONE)
    assert _score(body, expect_length_stop=True, requested_max_tokens=2).outcome is Outcome.OK
    assert (
        _score(body, expect_length_stop=True, requested_max_tokens=3).outcome
        is Outcome.LENGTH_TRUNCATED
    )


def test_fixed_length_stop_prefers_the_usage_count_over_the_client_count() -> None:
    # Under MTP the client undercounts: 1 delta, 4 tokens by usage. Usage decides.
    body = _stream(_frame({"content": "abcd"}), _frame({}, "stop"), _usage(4), DONE)
    assert _score(body, expect_length_stop=True, requested_max_tokens=4).outcome is Outcome.OK


def test_fixed_length_stop_at_or_above_the_requested_count_needs_a_visible_answer() -> None:
    body = _stream(_frame({"reasoning_content": "ab"}), _frame({}, "stop"), _usage(3), DONE)
    r = _score(body, expect_length_stop=True, requested_max_tokens=3)
    assert r.visible_tokens == 0
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER  # the exception is for finish length only
    visible = _stream(_frame({"content": "ab"}), _frame({}, "stop"), _usage(3), DONE)
    assert _score(visible, expect_length_stop=True, requested_max_tokens=2).outcome is Outcome.OK


def test_fixed_length_stop_with_zero_usage_tokens_is_empty_not_short() -> None:
    body = _stream(_frame({}, "stop"), _usage(0), DONE)
    r = _score(body, expect_length_stop=True, requested_max_tokens=3)
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER


def test_fixed_length_stop_with_unknown_requested_needs_visible_tokens() -> None:
    reasoning_only = _stream(_frame({"reasoning_content": "a"}), _frame({}, "stop"), DONE)
    r = _score(reasoning_only, expect_length_stop=True)
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER
    visible = _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE)
    assert _score(visible, expect_length_stop=True).outcome is Outcome.OK


def test_without_the_flag_requested_tokens_do_not_change_a_stop() -> None:
    body = _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE)
    assert _score(body, requested_max_tokens=99).outcome is Outcome.OK


@pytest.mark.parametrize("value", [False, "", None, {}, 0, []])
def test_falsy_error_values_are_not_errors(value: Any) -> None:
    body = _stream(
        b"data: " + json.dumps({"error": value}).encode() + b"\n\n",
        _frame({"content": "a"}),
        _frame({}, "stop"),
        DONE,
    )
    r = _score(body)
    assert r.outcome is Outcome.OK
    assert r.error_type is None


@pytest.mark.parametrize(
    ("value", "want"),
    [("boom", "error"), ({"message": "m"}, "error"), ({"type": "oops"}, "oops"), (True, "error")],
)
def test_non_empty_error_values_are_errors(value: Any, want: str) -> None:
    r = _score(b"data: " + json.dumps({"error": value}).encode() + b"\n\n" + DONE)
    assert r.outcome is Outcome.ERROR
    assert r.error_type == want


def test_unwrapped_vllm_error_object_is_an_error_with_its_type() -> None:
    frame = b'data: {"object":"error","message":"m","type":"InternalServerError","code":500}\n\n'
    r = _score(_stream(_frame({"content": "a"}), frame))
    assert r.outcome is Outcome.ERROR
    assert r.error_type == "InternalServerError"


def test_unwrapped_error_object_without_a_type_is_a_generic_error() -> None:
    r = _score(b'data: {"object":"error","message":"m"}\n\n')
    assert (r.outcome, r.error_type) == (Outcome.ERROR, "error")


def test_a_wrapped_error_takes_precedence_over_the_unwrapped_type() -> None:
    r = _score(b'data: {"object":"error","type":"outer","error":{"type":"inner"}}\n\n')
    assert r.error_type == "inner"


def test_object_error_is_matched_exactly() -> None:
    r = _score(_stream(b'data: {"object":"chat.completion.chunk","type":"x"}\n\n', DONE))
    assert r.outcome is Outcome.UPSTREAM_TRUNCATED  # no finish reason, and no error


# -- the pending-line cap and the scan offset


def _feed_all(
    data: bytes, *, chunk: int, cap: int, **kw: Any
) -> tuple[StreamResult, int, StreamParser]:
    p = StreamParser(started_at=0.0, max_line_bytes=cap, **kw)
    biggest = 0
    for i in range(0, len(data), chunk):
        p.feed(data[i : i + chunk], 0.5)
        biggest = max(biggest, len(p._buf))
    return p.finish(1.0), biggest, p


def test_a_newline_free_body_is_bounded_and_counted_once() -> None:
    cap = 1 << 20
    chunk = 1024
    body = b"x" * (5 << 20)
    start = time.perf_counter()
    r, biggest, _ = _feed_all(body, chunk=chunk, cap=cap)
    elapsed = time.perf_counter() - start
    assert biggest <= cap  # after each feed's drain, the pending line is never above the cap
    assert r.n_malformed_frames == 1
    assert r.outcome is Outcome.UPSTREAM_TRUNCATED
    assert elapsed < 5.0  # linear: re-scanning from offset 0 on every feed would not be


def test_the_default_cap_is_one_mebibyte() -> None:
    assert protocol.MAX_LINE_BYTES == 1 << 20
    p = StreamParser(started_at=0.0)
    p.feed(b"x" * ((1 << 20) + 1), 0.1)
    assert len(p._buf) == 0
    assert p.finish(0.2).n_malformed_frames == 1
    q = StreamParser(started_at=0.0)
    q.feed(b"x" * (1 << 20), 0.1)  # exactly the cap is still pending, not yet malformed
    assert len(q._buf) == 1 << 20
    assert q.finish(0.2).n_malformed_frames == 1  # an unterminated junk line, scored at the end


def test_after_an_over_long_line_the_parser_resynchronises_at_the_next_terminator() -> None:
    cap = 200
    junk = b"data: " + b"y" * 500
    good = _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE)
    for chunk in (1, 7, 50, 10_000):
        r, biggest, _ = _feed_all(junk + b"\n" + good, chunk=chunk, cap=cap)
        assert r.n_malformed_frames == 1, chunk
        assert r.outcome is Outcome.OK, chunk
        assert r.client_tokens == 1, chunk
        assert biggest <= cap, chunk


def test_over_long_line_independent_of_chunking_for_terminated_and_final_lines() -> None:
    cap = 32
    over = b"z" * 40
    for body in (over + b"\n", over, b"data: [DONE]\n" + over, over + b"\r\n" + over):
        whole = _feed_all(body, chunk=len(body), cap=cap)[0]
        for chunk in (1, 3, 31, 33):
            assert _feed_all(body, chunk=chunk, cap=cap)[0] == whole, (body, chunk)


def test_a_line_exactly_at_the_cap_is_parsed() -> None:
    line = b"data: " + b"1" * 10  # 16 bytes, valid JSON number: counts as non-object -> malformed
    r, _, _ = _feed_all(line + b"\n", chunk=4, cap=len(line))
    assert r.n_malformed_frames == 1  # malformed as JSON, not as over-long: nothing is skipped
    ok = _frame({"content": "a"}).rstrip(b"\n")
    r2, _, _ = _feed_all(ok + b"\n" + DONE, chunk=5, cap=len(ok))
    assert r2.client_tokens == 1
    assert r2.n_malformed_frames == 0
    r3, _, _ = _feed_all(ok + b"\n" + DONE, chunk=5, cap=len(ok) - 1)
    assert r3.client_tokens == 0
    assert r3.n_malformed_frames == 1


def test_scan_offset_is_carried_across_feeds() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(b"data: {", 0.1)
    p.feed(b'"choices":', 0.2)
    assert p._scan == len(p._buf)  # the pending line is not re-scanned from offset 0
    p.feed(b'[{"index":0,"delta":{"content":"a"}}]}\n', 0.3)
    assert p._scan == 0 and len(p._buf) == 0
    assert p.finish(0.4).client_tokens == 1


def test_a_cr_lf_pair_split_across_chunks_is_one_boundary() -> None:
    a = _frame({"content": "a"}).rstrip(b"\n")
    for cut in range(1, len(a) + 3):
        data = a + b"\r\n\r\n" + DONE
        p = StreamParser(started_at=0.0)
        p.feed(data[:cut], 0.1)
        p.feed(data[cut:], 0.2)
        r = p.finish(0.3)
        assert r.client_tokens == 1 and r.n_malformed_frames == 0, cut


def test_data_after_done_is_dropped_without_buffering() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(DONE + b"junk-without-newline", 0.1)
    assert len(p._buf) == 0
    p.feed(b"more", 0.2)
    assert len(p._buf) == 0


def test_finish_can_declare_a_timeout_the_deadline_did_not_see() -> None:
    # A read stall: the transport gave up before any whole-request deadline. The elapsed time is
    # the real one, and what arrived before the stall is kept.
    p = StreamParser(started_at=1.0, deadline_s=60.0)
    p.feed(_frame({"content": "a"}), 1.5)
    r = p.finish(3.0, timed_out=True)
    assert r.outcome is Outcome.TIMEOUT
    assert r.elapsed_s == pytest.approx(2.0)
    assert r.ttft_first_s == pytest.approx(0.5)
    assert r.client_tokens == 1
    assert p.finish(9.0) is r  # idempotent


def test_a_declared_timeout_does_not_drain_a_pending_partial_line() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_frame({"content": "a"}).rstrip(b"\n"), 0.1)  # unterminated: not yet a frame
    r = p.finish(0.5, timed_out=True)
    assert r.outcome is Outcome.TIMEOUT
    assert r.client_tokens == 0


def test_a_declared_timeout_after_done_is_ignored() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(_stream(_frame({"content": "a"}), _frame({}, "stop"), DONE), 0.1)
    assert p.finish(0.2, timed_out=True).outcome is Outcome.OK


def test_a_stream_may_start_with_a_blank_line() -> None:
    body = b"\n" + _stream(_frame({"content": "a"}), _frame({}, "stop"), DONE)
    r = _score(body)
    assert r.n_malformed_frames == 0
    assert r.client_tokens == 1
    assert r.outcome is Outcome.OK


def test_a_one_byte_unterminated_last_line_is_counted() -> None:
    p = StreamParser(started_at=0.0)
    p.feed(b"x", 0.1)
    assert p.finish(0.2).n_malformed_frames == 1
    q = StreamParser(started_at=0.0)
    assert q.finish(0.2).n_malformed_frames == 0  # nothing fed, nothing counted


def test_the_buffer_is_emptied_once_an_over_long_line_is_being_skipped() -> None:
    p = StreamParser(started_at=0.0, max_line_bytes=8)
    p.feed(b"y" * 20, 0.1)
    assert len(p._buf) == 0 and p._scan == 0
    p.feed(b"y" * 20, 0.2)  # still the same line: dropped, not counted again
    assert len(p._buf) == 0
    assert p._skipping is True
    p.feed(b"\n", 0.3)
    assert p._skipping is False
    assert p.finish(0.4).n_malformed_frames == 1


# --------------------------------------------------------------------------------------------
# second review: the full fixed-length classification table, derived from FACTS section 5
#
# Written from the wording of FACTS section 5 (the WP-04 "Truncation" implementation note), not
# from the parser. The rules, for a fixed-length workload (``expect_length_stop``):
#   - finish ``length``: ``ok`` when the token count (usage if present, else the client count)
#     reaches the requested count, or when the requested count is unknown; otherwise
#     ``length_truncated``. Visible content is never required.
#   - finish ``stop`` / ``tool_calls`` / ``function_call``: no tokens at all is
#     ``empty_visible_answer``; fewer than requested is ``length_truncated``; at or above the
#     requested count it is ``ok`` only with a visible answer (a tool call is visible), else
#     ``empty_visible_answer``: "the no-visible-answer exception never extends to a non-length
#     finish". With the requested count unknown the plain rule applies: visible tokens needed.

REQUESTED = 5


def _expected_fixed_length(
    finish: str, tokens: int, visible: int, requested: int | None
) -> Outcome:
    if finish == "length":
        if requested is not None and tokens < requested:
            return Outcome.LENGTH_TRUNCATED
        return Outcome.OK
    if requested is None:
        return Outcome.OK if visible > 0 else Outcome.EMPTY_VISIBLE_ANSWER
    if tokens == 0:
        return Outcome.EMPTY_VISIBLE_ANSWER
    if tokens < requested:
        return Outcome.LENGTH_TRUNCATED
    return Outcome.OK if visible > 0 else Outcome.EMPTY_VISIBLE_ANSWER


def _fixed_length_body(finish: str, tokens: int, visible: int, usage: bool) -> bytes:
    kind = "tool_calls" if finish == "tool_calls" else "content"
    visible_delta: dict[str, Any] = (
        {"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}
        if kind == "tool_calls"
        else {"content": "x"}
    )
    frames = [_frame({"reasoning_content": "r"}) for _ in range(tokens - visible)]
    frames += [_frame(visible_delta) for _ in range(visible)]
    frames.append(_frame({}, finish))
    if usage:
        frames.append(_usage(tokens))
    frames.append(DONE)
    return _stream(*frames)


_FIXED_LENGTH_SHAPES = [
    (0, 0),  # nothing generated
    (3, 0),  # short of the requested count, all reasoning
    (3, 2),  # short, with a visible part
    (5, 0),  # exactly the requested count, all reasoning
    (5, 3),  # exactly the requested count, with a visible part
    (7, 0),  # over the requested count, all reasoning
    (7, 7),  # over, all visible
]


@pytest.mark.parametrize(
    "requested", [REQUESTED, None], ids=["requested-known", "requested-unknown"]
)
@pytest.mark.parametrize("usage", [True, False], ids=["usage", "no-usage"])
@pytest.mark.parametrize(("tokens", "visible"), _FIXED_LENGTH_SHAPES)
@pytest.mark.parametrize("finish", ["stop", "tool_calls", "function_call", "length"])
def test_fixed_length_classification_table(
    finish: str, tokens: int, visible: int, usage: bool, requested: int | None
) -> None:
    body = _fixed_length_body(finish, tokens, visible, usage)
    r = _score(body, expect_length_stop=True, requested_max_tokens=requested)
    assert (r.client_tokens, r.visible_tokens) == (tokens, visible)  # the fixture is what it says
    want = _expected_fixed_length(finish, tokens, visible, requested)
    assert r.outcome is want, (finish, tokens, visible, usage, requested)


def test_fixed_length_table_names_the_cell_the_review_found() -> None:
    # stop finish, at the requested count, every token a reasoning token: not ok.
    body = _fixed_length_body("stop", REQUESTED, 0, usage=True)
    r = _score(body, expect_length_stop=True, requested_max_tokens=REQUESTED)
    assert r.outcome is Outcome.EMPTY_VISIBLE_ANSWER
    # the same tokens with a finish of length stay ok: that is the one exception.
    ok = _fixed_length_body("length", REQUESTED, 0, usage=True)
    assert _score(ok, expect_length_stop=True, requested_max_tokens=REQUESTED).outcome is Outcome.OK


def test_an_over_long_line_completed_within_one_feed_adds_to_the_malformed_count() -> None:
    # Two malformed lines, then a line over the cap that ends inside the same feed: 1 + 1 + 1.
    # (Kills the mutant that assigns ``= 1`` instead of adding; a hypothesis test only caught it
    # by luck.)
    cap = 32
    body = b"bad\nbad\n" + b"z" * 40 + b"\n"
    p = StreamParser(started_at=0.0, max_line_bytes=cap)
    p.feed(body, 0.1)
    assert p.finish(0.2).n_malformed_frames == 3
    # and the same bytes split anywhere give the same count
    assert _feed_all(body, chunk=5, cap=cap)[0].n_malformed_frames == 3
