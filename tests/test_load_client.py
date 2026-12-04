"""The streaming load client (WP-04 step 8), driven through httpx.MockTransport.

Nothing here touches a network. Streams are built from async generators so chunk arrival
times are real: a test that needs a slow stream sleeps for a few milliseconds between chunks.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx
import pytest

from harness.load_client import RequestSpec, client_limits, make_prompt, one_request, run_level
from harness.metrics import RequestRecord


def frame(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def token(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    cum: int | None = None,
    finish: str | None = None,
) -> bytes:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    obj: dict[str, Any] = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if cum is not None:
        obj["usage"] = {"prompt_tokens": 5, "completion_tokens": cum, "total_tokens": 5 + cum}
    return frame(obj)


DONE = b"data: [DONE]\n\n"


class Stream(httpx.AsyncByteStream):
    """A response body made of (delay_before_s, bytes) items, or an exception to raise."""

    def __init__(self, items: list[tuple[float, bytes | Exception]]) -> None:
        self._items = items

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay, item in self._items:
            if delay:
                await asyncio.sleep(delay)
            if isinstance(item, Exception):
                raise item
            yield item


def sse(*chunks: bytes, gap: float = 0.0) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=Stream([(gap, c) for c in chunks]),
    )


def spec_for(**kw: Any) -> RequestSpec:
    base: dict[str, Any] = {
        "base_url": "http://engine.test/v1",
        "api_key": None,
        "model": "m",
        "prompt_tokens": 16,
        "output_tokens": 4,
    }
    base.update(kw)
    return RequestSpec(**base)


async def send(
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
    spec: RequestSpec | None = None,
    **kw: Any,
) -> RequestRecord:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await one_request(client, spec or spec_for(), **kw)


def good_stream() -> httpx.Response:
    return sse(
        token(content="", cum=None),
        token(content="a", cum=1),
        token(content="b c", cum=3),
        token(finish="stop", cum=3),
        DONE,
    )


# ---- the starter defect: a stream cut before [DONE] was scored as a success ----------------


async def test_truncated_stream_is_not_a_success() -> None:
    """Starter bug (WP-04 D-09): no [DONE] after some content used to be success=True."""
    rec = await send(lambda req: sse(token(content="a"), token(content="b")))
    assert rec.success is False
    assert rec.outcome == "upstream_truncated"


# ---- the new behaviour ---------------------------------------------------------------------


async def test_normal_stream_is_ok_with_ttft_and_usage_tokens() -> None:
    rec = await send(lambda req: good_stream(), run_start=time.perf_counter())
    assert rec.outcome == "ok"
    assert rec.success is True
    assert rec.status == 200
    assert rec.ttft_s is not None and 0 <= rec.ttft_s <= (rec.e2e_s or 0)
    assert rec.usage_completion_tokens == 3
    assert rec.output_tokens == 3  # one chunk carried 2 tokens: counted from usage, not frames
    assert rec.usage_missing is False
    assert rec.sent_at is not None and rec.sent_at >= 0


async def test_run_start_is_optional_and_leaves_sent_at_unset() -> None:
    rec = await send(lambda req: good_stream())
    assert rec.sent_at is None
    assert rec.outcome == "ok"


async def test_sent_at_is_seconds_on_the_run_clock() -> None:
    run_start = time.perf_counter() - 100.0
    rec = await send(lambda req: good_stream(), run_start=run_start)
    assert rec.sent_at is not None and 99.9 < rec.sent_at < 101.0


async def test_reasoning_then_answer_gives_three_ttfts() -> None:
    rec = await send(
        lambda req: sse(
            token(reasoning="think", cum=1),
            token(reasoning="more", cum=2),
            token(content="answer", cum=3),
            token(finish="stop", cum=3),
            DONE,
            gap=0.02,
        )
    )
    assert rec.outcome == "ok"
    assert rec.ttft_s is not None
    assert rec.ttft_reasoning_s is not None
    assert rec.ttft_visible_s is not None
    assert rec.ttft_s == pytest.approx(rec.ttft_reasoning_s)
    assert rec.ttft_visible_s - rec.ttft_reasoning_s > 0.03  # two more 20 ms gaps
    assert rec.reasoning_tokens == 2 and rec.visible_tokens == 1
    assert len(rec.inter_chunk_s) >= 2
    assert rec.itl_samples  # per-chunk counts exist, so ITL samples exist


async def test_stream_without_usage_falls_back_to_the_client_count() -> None:
    rec = await send(
        lambda req: sse(token(content="a"), token(content="b"), token(finish="stop"), DONE)
    )
    assert rec.outcome == "ok"
    assert rec.usage_completion_tokens is None
    assert rec.usage_missing is True
    assert rec.output_tokens == 2


async def test_shed_429_and_rate_limited_429_are_told_apart() -> None:
    shed = await send(
        lambda req: httpx.Response(429, json={"error": {"type": "service_overloaded"}})
    )
    limited = await send(
        lambda req: httpx.Response(429, json={"error": {"type": "rate_limit_exceeded"}})
    )
    bare = await send(lambda req: httpx.Response(429, content=b"slow down"))
    assert (shed.outcome, shed.status, shed.shed) == ("shed", 429, True)
    assert (limited.outcome, limited.status, limited.shed) == ("rate_limited", 429, False)
    assert bare.outcome == "shed"  # an unlabelled 429 must not hide as a tenant quota
    for rec in (shed, limited, bare):
        assert rec.success is False and rec.ttft_s is None


@pytest.mark.parametrize("status", [400, 401, 500, 503])
async def test_other_http_errors_are_errors(status: int) -> None:
    rec = await send(lambda req: httpx.Response(status, json={"error": {"type": "boom"}}))
    assert rec.outcome == "error"
    assert rec.status == status
    assert rec.success is False


async def test_whole_request_deadline_beats_a_stream_that_keeps_trickling() -> None:
    """Each read is fast (50 ms) so no per-operation timeout fires; the deadline must."""
    items: list[tuple[float, bytes | Exception]] = [
        (0.05, token(content=f"t{i}", cum=i + 1)) for i in range(40)
    ]
    items.append((0.0, DONE))

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Stream(items))

    spec = spec_for(deadline_s=0.2, timeout_s=5.0)
    t0 = time.perf_counter()
    rec = await send(handler, spec)
    wall = time.perf_counter() - t0
    assert rec.outcome == "timeout"
    assert rec.success is False
    assert wall < 1.0  # cut at about 0.2 s, not after the 2 s the stream would take


async def test_deadline_also_covers_waiting_for_response_headers() -> None:
    async def handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return good_stream()

    rec = await send(handler, spec_for(deadline_s=0.1))
    assert rec.outcome == "timeout"


async def test_deadline_also_covers_reading_an_error_body() -> None:
    items: list[tuple[float, bytes | Exception]] = [(5.0, b'{"error": {}}')]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, stream=Stream(items))

    rec = await send(handler, spec_for(deadline_s=0.1))
    assert rec.outcome == "timeout"
    assert rec.status == 500


async def test_a_stream_that_finishes_inside_the_deadline_is_not_a_timeout() -> None:
    rec = await send(lambda req: good_stream(), spec_for(deadline_s=5.0))
    assert rec.outcome == "ok"


def test_request_spec_defaults_make_the_deadline_exceed_the_e2e_bound() -> None:
    spec = spec_for()
    assert spec.deadline_s == 60.0  # FACTS 5: must exceed the 20 s e2e bound it censors against
    assert spec.deadline_s > 20.0
    assert spec.timeout_s == 120.0  # per-operation httpx timeout, a separate knob
    assert spec.expect_length_stop is False
    assert spec.continuous_usage_stats is True
    assert spec.requested_max_tokens == spec.output_tokens == 4


async def test_request_body_asks_for_continuous_usage_stats() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return good_stream()

    await send(handler)
    body = seen[0]
    assert body["stream"] is True
    assert body["max_tokens"] == 4
    assert body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
    assert body["model"] == "m"


async def test_continuous_usage_stats_can_be_switched_off() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return good_stream()

    await send(handler, spec_for(continuous_usage_stats=False))
    assert seen[0]["stream_options"] == {"include_usage": True, "continuous_usage_stats": False}


async def test_api_key_becomes_a_bearer_header() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return good_stream()

    await send(handler, spec_for(api_key="sekrit"))
    await send(handler, spec_for(api_key=None))
    assert seen[0].headers["authorization"] == "Bearer sekrit"
    assert "authorization" not in seen[1].headers
    assert seen[0].headers["accept"] == "text/event-stream"


async def test_connection_error_is_an_error_with_status_zero() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    rec = await send(handler)
    assert rec.outcome == "error"
    assert rec.status == 0
    assert rec.success is False


async def test_connection_cut_after_some_bytes_is_a_truncated_stream() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=Stream(
                [(0.0, token(content="a", cum=1)), (0.0, httpx.ReadError("reset", request=req))]
            ),
        )

    rec = await send(handler)
    assert rec.outcome == "upstream_truncated"
    assert rec.success is False
    assert rec.ttft_s is not None


async def test_an_httpx_per_operation_timeout_is_a_timeout() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no bytes for a while", request=req)

    rec = await send(handler)
    assert rec.outcome == "timeout"


async def test_client_side_pool_exhaustion_is_an_error_not_a_service_timeout() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.PoolTimeout("no free connection", request=req)

    rec = await send(handler)
    assert rec.outcome == "error"
    assert rec.status == 0


async def test_pool_exhaustion_is_the_load_generators_own_error_type() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.PoolTimeout("no free connection", request=req)

    rec = await send(handler)
    assert (rec.outcome, rec.error_type, rec.status) == ("error", "pool_timeout", 0)


@pytest.mark.parametrize(
    ("exc", "error_type"),
    [
        (httpx.ConnectTimeout, "connect_timeout"),
        (httpx.WriteTimeout, "write_timeout"),
    ],
)
async def test_connect_and_write_timeouts_are_errors_not_whole_request_timeouts(
    exc: type[httpx.TimeoutException], error_type: str
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise exc("took too long", request=req)

    rec = await send(handler)
    assert (rec.outcome, rec.error_type) == ("error", error_type)
    assert rec.success is False and rec.status == 0


async def test_a_connection_refusal_is_a_connect_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    rec = await send(handler)
    assert (rec.outcome, rec.error_type) == ("error", "connect_error")


async def test_a_read_stall_is_a_timeout_with_the_real_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []
    real = RequestRecord.from_stream_result.__func__  # type: ignore[attr-defined]

    def spy(cls: Any, result: Any, *, sent_at: float) -> RequestRecord:
        seen.append(result)
        return real(cls, result, sent_at=sent_at)  # type: ignore[no-any-return]

    monkeypatch.setattr(RequestRecord, "from_stream_result", classmethod(spy))

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no bytes for a while", request=req)

    rec = await send(handler, spec_for(deadline_s=60.0))
    assert (rec.outcome, rec.error_type) == ("timeout", "read_timeout")
    assert seen[0].elapsed_s < 5.0  # the real time, not the 60 s deadline


async def test_the_whole_request_deadline_still_reports_the_deadline_as_elapsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []
    real = RequestRecord.from_stream_result.__func__  # type: ignore[attr-defined]

    def spy(cls: Any, result: Any, *, sent_at: float) -> RequestRecord:
        seen.append(result)
        return real(cls, result, sent_at=sent_at)  # type: ignore[no-any-return]

    monkeypatch.setattr(RequestRecord, "from_stream_result", classmethod(spy))

    async def handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return good_stream()

    rec = await send(handler, spec_for(deadline_s=0.1))
    assert rec.outcome == "timeout" and rec.error_type is None
    assert seen[0].elapsed_s >= 0.1


async def test_a_stream_cut_by_a_transport_error_says_so() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=Stream(
                [(0.0, token(content="a", cum=1)), (0.0, httpx.ReadError("reset", request=req))]
            ),
        )

    rec = await send(handler)
    assert (rec.outcome, rec.error_type) == ("upstream_truncated", "transport_error")


async def test_the_httpx_pool_wait_is_short_and_the_other_timeouts_follow_the_spec() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(req.extensions["timeout"])
        return good_stream()

    await send(handler, spec_for(timeout_s=120.0))
    assert seen["pool"] == 10.0  # a pool wait is the load generator's own limit: fail fast
    assert (seen["connect"], seen["read"], seen["write"]) == (120.0, 120.0, 120.0)
    await send(handler, spec_for(timeout_s=3.0))
    assert seen["pool"] == 3.0  # never longer than the per-operation timeout


async def test_the_record_keeps_what_explains_the_outcome() -> None:
    good = await send(lambda req: good_stream())
    assert (good.finish_reason, good.saw_done, good.continuous_usage) == ("stop", True, True)
    cut = await send(lambda req: sse(token(content="a", cum=1), token(content="b", cum=2)))
    assert cut.outcome == "upstream_truncated"
    assert (cut.finish_reason, cut.saw_done, cut.continuous_usage) == (None, False, True)
    assert cut.usage_completion_tokens == 2
    errored = await send(lambda req: httpx.Response(503, json={"error": {"type": "boom"}}))
    assert errored.error_type == "boom"
    length = await send(
        lambda req: sse(token(content="a", cum=1), token(finish="length", cum=1), DONE)
    )
    assert (length.outcome, length.finish_reason) == ("length_truncated", "length")
    # and it survives the JSONL round trip
    assert RequestRecord.from_json(length.to_json()) == length


async def test_expect_length_stop_flows_to_the_parser() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return sse(
            token(content="a", cum=1),
            token(content="b", cum=2),
            token(content="c", cum=3),
            token(content="d", cum=4),
            token(finish="length", cum=4),
            DONE,
        )

    strict = await send(handler)
    fixed = await send(handler, spec_for(expect_length_stop=True))
    assert strict.outcome == "length_truncated"
    assert fixed.outcome == "ok"
    short = await send(handler, spec_for(expect_length_stop=True, output_tokens=9))
    assert short.outcome == "length_truncated"  # capped at 4 when 9 were requested


# ---- pool limits and run_level -------------------------------------------------------------


@pytest.mark.parametrize("concurrency", [1, 8, 99, 100, 101, 512, 4096])
def test_client_limits_cover_the_concurrency(concurrency: int) -> None:
    limits = client_limits(concurrency)
    assert limits.max_connections is not None
    assert limits.max_connections >= concurrency
    assert limits.max_connections >= 100  # never below httpx's own default
    assert limits.max_keepalive_connections is not None
    assert limits.max_keepalive_connections >= concurrency


def test_client_limits_rejects_a_nonsense_concurrency() -> None:
    with pytest.raises(ValueError):
        client_limits(0)


async def test_run_level_returns_records_in_send_order_and_wall_time() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return good_stream()

    records, duration = await run_level(
        spec_for(),
        concurrency=2,
        num_requests=6,
        transport=httpx.MockTransport(handler),
    )
    assert len(records) == 6
    stamps = [r.sent_at for r in records]
    assert all(s is not None and s >= 0 for s in stamps)
    assert stamps == sorted(stamps)  # type: ignore[type-var]
    assert duration > 0
    assert all(r.outcome == "ok" for r in records)


async def test_run_level_holds_the_requested_concurrency() -> None:
    inflight = 0
    peak = 0

    async def handler(req: httpx.Request) -> httpx.Response:
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        await asyncio.sleep(0.02)
        inflight -= 1
        return good_stream()

    await run_level(
        spec_for(), concurrency=3, num_requests=9, transport=httpx.MockTransport(handler)
    )
    assert peak == 3


async def test_run_level_builds_its_client_with_limits_above_the_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    real = httpx.AsyncClient

    class Spy(real):  # type: ignore[valid-type, misc]
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            kwargs["transport"] = httpx.MockTransport(lambda req: good_stream())
            super().__init__(**kwargs)

    monkeypatch.setattr("harness.load_client.httpx.AsyncClient", Spy)
    await run_level(spec_for(timeout_s=7.0), concurrency=250, num_requests=2)
    limits = captured["limits"]
    assert limits.max_connections >= 250
    assert isinstance(captured["timeout"], httpx.Timeout)
    assert captured["timeout"].read == 7.0
    assert captured["timeout"].pool == 7.0  # the pool wait is capped by the per-operation timeout


async def test_run_level_turns_an_unexpected_exception_into_an_error_record() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("a bug in the transport")
        return good_stream()

    records, _ = await run_level(
        spec_for(),
        concurrency=1,
        num_requests=3,
        transport=httpx.MockTransport(handler),
    )
    assert [r.outcome for r in records] == ["ok", "error", "ok"]  # the level survives
    bad = records[1]
    assert bad.error_type == "ValueError"
    assert bad.status == 0 and bad.success is False
    assert bad.sent_at is not None and bad.sent_at >= 0


async def test_run_level_does_not_swallow_cancellation() -> None:
    async def handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return good_stream()

    task = asyncio.ensure_future(
        run_level(
            spec_for(deadline_s=30.0),
            concurrency=2,
            num_requests=2,
            transport=httpx.MockTransport(handler),
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_make_prompt_is_roughly_the_requested_length() -> None:
    assert len(make_prompt(512).split()) == int(512 * 0.75)
    assert len(make_prompt(1).split()) == 4
