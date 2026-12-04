"""Property tests (hypothesis) for ``harness.protocol``: the parser must never raise, must not depend
on how the bytes were cut into network chunks, and must keep its accounting identities."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from harness.protocol import Outcome, StreamParser, StreamResult

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

DONE = b"data: [DONE]\n\n"


def frame(delta: dict[str, Any] | None = None, finish: str | None = None, **extra: Any) -> bytes:
    obj: dict[str, Any] = {
        "choices": [
            {"index": 0, "delta": delta if delta is not None else {}, "finish_reason": finish}
        ]
    }
    obj.update(extra)
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


words = st.text(alphabet="abc xyz\n\ré中", min_size=1, max_size=6)

token_frames = st.one_of(
    words.map(lambda w: frame({"content": w})),
    words.map(lambda w: frame({"reasoning_content": w})),
    words.map(lambda w: frame({"reasoning": w})),
    st.just(frame({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]})),
)
other_frames = st.sampled_from(
    [
        frame({"role": "assistant", "content": ""}),
        frame({}, "stop"),
        frame({}, "length"),
        frame({}, "tool_calls"),
        b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\n',
        b": keep-alive\n\n",
        b"\n\n",
        b"data:{bad json\n\n",
        b"data: [1,2]\n\n",
        b"event: ping\n\n",
        b'data: {"error":{"type":"boom"}}\n\n',
    ]
)
structured = st.lists(st.one_of(token_frames, other_frames), max_size=15)


def stream_bytes(frames: list[bytes], with_done: bool) -> bytes:
    return b"".join(frames) + (DONE if with_done else b"")


structured_streams = st.builds(stream_bytes, structured, st.booleans())
sse_alphabet = st.text(alphabet='data: {}[]"\r\n,:choices[DONE]', max_size=200).map(
    lambda t: t.encode()
)
byte_streams = st.one_of(st.binary(max_size=300), sse_alphabet, structured_streams)


def run(
    data: bytes,
    *,
    cuts: list[int] | None = None,
    deadline_s: float | None = None,
    eof: bool = True,
    now: float = 1.0,
) -> StreamResult:
    p = StreamParser(started_at=0.0, deadline_s=deadline_s)
    pieces = split(data, cuts or [])
    for piece in pieces:
        p.feed(piece, now)
    return p.finish(now, eof=eof)


def split(data: bytes, cuts: list[int]) -> list[bytes]:
    points = sorted({min(max(c, 0), len(data)) for c in cuts})
    edges = [0, *points, len(data)]
    return [data[a:b] for a, b in zip(edges, edges[1:], strict=False)]


@SETTINGS
@given(data=byte_streams, deadline=st.one_of(st.none(), st.floats(0, 5)), eof=st.booleans())
def test_any_bytes_yield_exactly_one_outcome_and_never_raise(
    data: bytes, deadline: float | None, eof: bool
) -> None:
    r = run(data, deadline_s=deadline, eof=eof, now=2.0)
    assert isinstance(r.outcome, Outcome)
    assert r.client_tokens == r.reasoning_tokens + r.visible_tokens
    assert r.client_tokens == sum(r.chunk_tokens)
    assert all(g >= 0 for g in r.inter_chunk_s)
    assert all(g >= 0 for g in r.itl_samples_s)
    if r.outcome is Outcome.OK:
        assert r.saw_done
        assert r.finish_reason in ("stop", "tool_calls", "length")


@SETTINGS
@given(data=byte_streams, cuts=st.lists(st.integers(0, 400), max_size=12))
def test_any_chunk_split_gives_an_identical_result(data: bytes, cuts: list[int]) -> None:
    assert run(data, cuts=cuts) == run(data)


@SETTINGS
@given(data=byte_streams, cuts=st.lists(st.integers(0, 400), max_size=12))
def test_split_across_time_changes_only_timing(data: bytes, cuts: list[int]) -> None:
    whole = run(data)
    p = StreamParser(started_at=0.0)
    for i, piece in enumerate(split(data, cuts)):
        p.feed(piece, 1.0 + i * 0.01)
    timed = p.finish(5.0)
    blank: dict[str, Any] = {
        "ttft_first_s": None,
        "ttft_reasoning_s": None,
        "ttft_visible_s": None,
        "e2e_s": None,
        "inter_chunk_s": (),
        "itl_samples_s": (),
        "chunk_times_s": (),
        "elapsed_s": 0.0,
    }
    assert replace(timed, **blank) == replace(whole, **blank)


@SETTINGS
@given(frames=structured, with_done=st.booleans(), cuts=st.lists(st.integers(0, 400), max_size=6))
def test_crlf_and_lf_agree(frames: list[bytes], with_done: bool, cuts: list[int]) -> None:
    lf = stream_bytes(frames, with_done)
    crlf = lf.replace(b"\n", b"\r\n")
    assert run(crlf, cuts=cuts) == run(lf)
    assert run(lf.replace(b"\n", b"\r")) == run(lf)


@SETTINGS
@given(data=byte_streams, eof=st.booleans())
def test_a_stream_without_done_is_never_ok(data: bytes, eof: bool) -> None:
    if b"[DONE]" in data:
        data = data.replace(b"[DONE]", b"[DONT]")
    assert run(data, eof=eof).outcome is not Outcome.OK


@SETTINGS
@given(
    counts=st.lists(st.integers(1, 8), min_size=1, max_size=12),
    cuts=st.lists(st.integers(0, 600), max_size=6),
    prompt=st.integers(0, 100),
)
def test_with_continuous_usage_chunk_tokens_sum_to_the_final_usage(
    counts: list[int], cuts: list[int], prompt: int
) -> None:
    frames = [frame({"role": "assistant", "content": ""}, usage={"completion_tokens": 0})]
    total = 0
    for i, c in enumerate(counts):
        total += c
        frames.append(
            frame({"content": f"w{i}"}, usage={"prompt_tokens": prompt, "completion_tokens": total})
        )
    frames.append(frame({}, "stop", usage={"completion_tokens": total}))
    frames.append(b'data: {"choices":[],"usage":{"completion_tokens":%d}}\n\n' % total)
    data = stream_bytes(frames, True)

    p = StreamParser(started_at=0.0)
    for i, piece in enumerate(split(data, cuts)):
        p.feed(piece, 1.0 + i)
    r = p.finish(100.0)

    assert r.continuous_usage
    assert r.chunk_tokens == tuple(counts)
    assert sum(r.chunk_tokens) == total == r.usage_completion_tokens == r.client_tokens
    assert r.token_discrepancy == 0
    assert len(r.itl_samples_s) == total - counts[0]
    assert r.outcome is Outcome.OK


@SETTINGS
@given(
    items=st.lists(st.tuples(st.one_of(token_frames, other_frames), st.floats(0, 3)), max_size=20),
)
def test_first_token_ttft_never_exceeds_the_other_variants(
    items: list[tuple[bytes, float]],
) -> None:
    p = StreamParser(started_at=0.0)
    t = 0.0
    for data, gap in items:
        t += gap
        p.feed(data, t)
    r = p.finish(t)
    if r.ttft_visible_s is not None:
        assert r.ttft_first_s is not None
        assert r.ttft_first_s <= r.ttft_visible_s
    if r.ttft_reasoning_s is not None:
        assert r.ttft_first_s is not None
        assert r.ttft_first_s <= r.ttft_reasoning_s
    if r.e2e_s is not None:
        assert r.ttft_first_s is not None
        assert r.ttft_first_s <= r.e2e_s
    assert (r.ttft_first_s is None) == (r.e2e_s is None) == (r.client_tokens == 0)


@SETTINGS
@given(
    gaps=st.lists(st.floats(0.001, 2.0), min_size=1, max_size=15),
    deadline=st.floats(0.5, 10.0),
)
def test_a_stream_still_trickling_past_the_deadline_times_out(
    gaps: list[float], deadline: float
) -> None:
    p = StreamParser(started_at=0.0, deadline_s=deadline)
    t = 0.0
    for i, gap in enumerate(gaps):
        t += gap
        p.feed(frame({"content": str(i)}), t)
    p.feed(frame({}, "stop") + DONE, t + 0.001)
    r = p.finish(t + 0.001)
    if t + 0.001 > deadline:
        assert r.outcome is Outcome.TIMEOUT
        assert r.e2e_s is None or r.e2e_s <= deadline
    else:
        assert r.outcome is Outcome.OK


@SETTINGS
@given(
    data=byte_streams,
    cuts=st.lists(st.integers(0, 400), max_size=12),
    cap=st.integers(1, 80),
)
def test_chunk_independence_holds_with_a_small_line_cap(
    data: bytes, cuts: list[int], cap: int
) -> None:
    def go(pieces: list[bytes]) -> tuple[StreamResult, int]:
        p = StreamParser(started_at=0.0, max_line_bytes=cap)
        biggest = 0
        for piece in pieces:
            p.feed(piece, 1.0)
            biggest = max(biggest, len(p._buf))
        return p.finish(1.0), biggest

    whole, _ = go([data])
    chunked, biggest = go(split(data, cuts))
    assert chunked == whole
    assert biggest <= cap
