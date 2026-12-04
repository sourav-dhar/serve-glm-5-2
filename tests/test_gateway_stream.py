"""Streaming correctness in the gateway (WP-04 step 11).

Covers: the relay's ``[DONE]`` tracking (a stream that closes without it is
``truncated``, never ``ok``), client disconnects, the configurable httpx pool limits,
and ``PoolTimeout`` handling (local saturation: 503 ``gateway_saturated``, no failover,
no retry, no upstream-health impact).

``gateway_requests_total`` lives in prometheus_client's process-global registry, so every
assertion reads a delta around the request rather than an absolute value.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import gateway.app as gateway_app
from gateway import fallback
from gateway.app import build_limits, create_app
from gateway.config import Config, load_config
from gateway.fallback import PoolExhausted, Upstream, UpstreamError
from gateway.retries import RetryPolicy

IDENTITY = "tester"
HEADERS = {"Authorization": "Bearer sk-test"}
BODY = {
    "model": "zai-org/GLM-5.2",
    "messages": [{"role": "user", "content": "hi"}],
    "stream": True,
}

ROLE = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
HELLO = b'data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
WORLD = b'data: {"choices":[{"index":0,"delta":{"content":" world"}}]}\n\n'
DONE = b"data: [DONE]\n\n"
TRUNC_FRAME = (
    b'data: {"error": {"type": "upstream_truncated", "message": "stream ended early"}}\n\n'
)


def _config(**overrides: Any) -> Config:
    base: dict[str, Any] = {
        "api_keys": {"sk-test": IDENTITY},
        "primary_pool": "http://engine:8000",
        "max_inflight": 64,
        "max_queue": 16,
        "rate_per_sec": 1000.0,
        "rate_burst": 1000,
    }
    base.update(overrides)
    return Config(**base)


def _count(outcome: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "gateway_requests_total", {"identity": IDENTITY, "outcome": outcome}
        )
        or 0.0
    )


def _fallbacks() -> float:
    return sum(
        s.value
        for m in REGISTRY.collect()
        if m.name == "gateway_fallbacks"
        for s in m.samples
        if s.name == "gateway_fallbacks_total"
    )


def _retries() -> float:
    return sum(
        s.value
        for m in REGISTRY.collect()
        if m.name == "gateway_retries"
        for s in m.samples
        if s.name == "gateway_retries_total"
    )


def _serving(
    chunks: list[bytes], *, then_raise: Exception | None = None
) -> Callable[..., AsyncIterator[bytes]]:
    """Build a stand-in for ``fallback.stream_chat`` that yields ``chunks``."""

    async def fake(
        body: Any, *, upstreams: Any, policy: Any, timeout: Any, client: Any
    ) -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk
        if then_raise is not None:
            raise then_raise

    return fake


def _post_stream(
    monkeypatch: pytest.MonkeyPatch, chunks: list[bytes], *, then_raise: Exception | None = None
) -> tuple[httpx.Response, dict[str, float]]:
    """POST one streaming request against a fake upstream; return (response, deltas)."""
    monkeypatch.setattr(fallback, "stream_chat", _serving(chunks, then_raise=then_raise))
    before = {o: _count(o) for o in ("ok", "truncated", "error")}
    with TestClient(create_app(_config())) as client:
        resp = client.post("/v1/chat/completions", json=BODY, headers=HEADERS)
    deltas = {o: _count(o) - before[o] for o in before}
    return resp, deltas


# --- relay: [DONE] tracking ---------------------------------------------------------


def test_stream_with_done_records_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, WORLD, DONE])
    assert resp.status_code == 200
    assert d == {"ok": 1, "truncated": 0, "error": 0}
    assert "upstream_truncated" not in resp.text


def test_stream_closed_without_done_records_truncated_and_sends_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, WORLD])
    assert resp.status_code == 200
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content.endswith(TRUNC_FRAME)
    # The client got the tokens that did arrive, then the explicit error frame.
    assert b"Hello" in resp.content and b"[DONE]" not in resp.content


def test_empty_upstream_stream_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, d = _post_stream(monkeypatch, [])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == TRUNC_FRAME


@pytest.mark.parametrize("split", range(1, len(DONE)))
def test_done_split_across_two_chunks_still_ok(monkeypatch: pytest.MonkeyPatch, split: int) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, DONE[:split], DONE[split:]])
    assert d == {"ok": 1, "truncated": 0, "error": 0}
    assert b"upstream_truncated" not in resp.content


@pytest.mark.parametrize(
    "marker",
    [
        b"data: [DONE]\r\n\r\n",  # CRLF line endings
        b"data:[DONE]\n\n",  # no space after the colon
        b"data: [DONE]\n",  # single newline
        b"data: [DONE]",  # closed straight after the marker, no terminator
    ],
)
def test_done_variants_are_tolerated(monkeypatch: pytest.MonkeyPatch, marker: bytes) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, marker])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_done_marker_inside_a_content_delta_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model quoting ``data: [DONE]`` in its answer is not the end-of-stream marker."""
    quoted = b'data: {"choices":[{"delta":{"content":"data: [DONE]\\n"}}]}\n\n'
    resp, d = _post_stream(monkeypatch, [ROLE, quoted])
    assert d == {"ok": 0, "truncated": 1, "error": 0}


def test_mid_stream_upstream_error_records_truncated_not_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed stream that was cut is truncated; ``error`` is for pre-commit failures."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO], then_raise=UpstreamError("cut", status=503))
    assert resp.status_code == 200
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content.endswith(TRUNC_FRAME)


def test_upstream_error_after_done_is_still_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """[DONE] already crossed, so the answer is complete; a late close error loses nothing."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, DONE], then_raise=UpstreamError("late"))
    assert d == {"ok": 1, "truncated": 0, "error": 0}
    assert b"upstream_truncated" not in resp.content


def test_pre_first_token_upstream_error_is_still_a_clean_502(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, d = _post_stream(monkeypatch, [], then_raise=UpstreamError("down", status=503))
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"
    assert d == {"ok": 0, "truncated": 0, "error": 1}


# --- client disconnect ---------------------------------------------------------------


async def _call_asgi_and_disconnect(app: Any, *, after_chunks: int, timeout: float = 5) -> None:
    """Drive the ASGI app by hand: read ``after_chunks`` body chunks, then disconnect."""
    body = json.dumps(BODY).encode()
    sent_request = False
    chunks_seen = 0
    disconnect = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal chunks_seen
        if message["type"] == "http.response.body" and message.get("body"):
            chunks_seen += 1
            if chunks_seen >= after_chunks:
                disconnect.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"host", b"gateway"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"authorization", b"Bearer sk-test"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("gateway", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=timeout)


async def test_client_disconnect_records_nothing_and_releases_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow(
        body: Any, *, upstreams: Any, policy: Any, timeout: Any, client: Any
    ) -> AsyncIterator[bytes]:
        yield ROLE
        yield HELLO
        await asyncio.sleep(30)  # the upstream is still generating when the client leaves
        yield DONE

    monkeypatch.setattr(fallback, "stream_chat", slow)
    app = create_app(_config(max_inflight=2, max_queue=0))
    before = {o: _count(o) for o in ("ok", "truncated", "error", "shed")}

    async with app.router.lifespan_context(app):
        await _call_asgi_and_disconnect(app, after_chunks=2)
        # Let the cancelled generator's cleanup run.
        for _ in range(20):
            await asyncio.sleep(0)
            if app.state.controller.stats.inflight == 0:
                break

        assert app.state.controller.stats.inflight == 0, "admission slot leaked"

    after = {o: _count(o) for o in before}
    assert after == before, "a disconnect must record neither ok nor truncated"


# --- httpx pool limits -----------------------------------------------------------------


def test_config_pool_defaults_cover_max_inflight() -> None:
    cfg = Config()
    assert cfg.pool_max_connections >= cfg.max_inflight
    assert cfg.pool_max_keepalive >= cfg.max_inflight
    # The default of 256 in-flight must not be capped by httpx's own default of 100.
    assert cfg.pool_max_connections > 100

    big = Config(max_inflight=1000)
    assert big.pool_max_connections >= 1000 and big.pool_max_keepalive >= 1000


def test_config_pool_defaults_follow_the_environment_max_inflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("GATEWAY_MAX_CONNECTIONS", "GATEWAY_MAX_KEEPALIVE_CONNECTIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GATEWAY_MAX_INFLIGHT", "512")
    cfg = load_config()
    assert cfg.pool_max_connections >= 512
    assert cfg.pool_max_keepalive >= 512


def test_config_pool_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_MAX_CONNECTIONS", "777")
    monkeypatch.setenv("GATEWAY_MAX_KEEPALIVE_CONNECTIONS", "55")
    cfg = load_config()
    assert cfg.pool_max_connections == 777
    assert cfg.pool_max_keepalive == 55


def test_build_limits_reflects_config() -> None:
    limits = build_limits(_config(max_connections=300, max_keepalive_connections=120))
    assert isinstance(limits, httpx.Limits)
    assert limits.max_connections == 300
    assert limits.max_keepalive_connections == 120

    derived = build_limits(_config(max_inflight=200))
    assert derived.max_connections is not None and derived.max_connections >= 200
    assert (
        derived.max_keepalive_connections is not None and derived.max_keepalive_connections >= 200
    )


def test_created_client_uses_the_configured_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Config] = []
    real = gateway_app.build_limits

    def spy(cfg: Config) -> httpx.Limits:
        seen.append(cfg)
        return real(cfg)

    monkeypatch.setattr(gateway_app, "build_limits", spy)
    cfg = _config(max_connections=321, max_keepalive_connections=123)
    with TestClient(create_app(cfg)) as client:
        assert client.get("/health").status_code == 200
        pool = client.app.state.client._transport._pool  # type: ignore[attr-defined]
        assert pool._max_connections == 321
        assert pool._max_keepalive_connections == 123
    assert seen == [cfg]


# --- PoolTimeout -------------------------------------------------------------------------

UPSTREAMS = [
    Upstream(name="primary", chat_url="http://primary/v1/chat/completions"),
    Upstream(name="secondary", chat_url="http://secondary/v1/chat/completions"),
]


def _pool_timeout_client(calls: list[str]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary":
            raise httpx.PoolTimeout("no free connection", request=request)
        return httpx.Response(200, content=HELLO + DONE)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_pool_exhausted_is_not_an_upstream_error() -> None:
    assert not issubclass(PoolExhausted, UpstreamError)


async def test_stream_chat_pool_timeout_raises_pool_exhausted_without_failover() -> None:
    calls: list[str] = []
    fallbacks_before, retries_before = _fallbacks(), _retries()
    async with _pool_timeout_client(calls) as client:
        with pytest.raises(PoolExhausted):
            async for _ in fallback.stream_chat(
                {"messages": []},
                upstreams=UPSTREAMS,
                policy=RetryPolicy(max_retries=3),
                timeout=httpx.Timeout(5.0),
                client=client,
            ):
                pass
    assert calls == ["primary"], "no retry on the primary and no call to the secondary"
    assert _fallbacks() == fallbacks_before
    assert _retries() == retries_before


async def test_complete_chat_pool_timeout_raises_pool_exhausted_without_failover() -> None:
    calls: list[str] = []
    fallbacks_before, retries_before = _fallbacks(), _retries()
    async with _pool_timeout_client(calls) as client:
        with pytest.raises(PoolExhausted):
            await fallback.complete_chat(
                {"messages": []},
                upstreams=UPSTREAMS,
                policy=RetryPolicy(max_retries=3),
                timeout=httpx.Timeout(5.0),
                client=client,
            )
    assert calls == ["primary"]
    assert _fallbacks() == fallbacks_before
    assert _retries() == retries_before


def _raising_stream(exc: Exception) -> Callable[..., AsyncIterator[bytes]]:
    async def fake(
        body: Any, *, upstreams: Any, policy: Any, timeout: Any, client: Any
    ) -> AsyncIterator[bytes]:
        raise exc
        yield b""  # pragma: no cover - makes this an async generator

    return fake


@pytest.mark.parametrize("stream", [True, False])
def test_app_answers_503_gateway_saturated_and_records_pool_timeout(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    exc = PoolExhausted("pool full")

    async def fake_complete(body: Any, **kwargs: Any) -> dict[str, Any]:
        raise exc

    monkeypatch.setattr(fallback, "stream_chat", _raising_stream(exc))
    monkeypatch.setattr(fallback, "complete_chat", fake_complete)
    before = {o: _count(o) for o in ("pool_timeout", "error", "ok", "truncated")}
    fallbacks_before = _fallbacks()

    app = create_app(_config(max_inflight=1, max_queue=0))
    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=HEADERS)
        assert app.state.controller.stats.inflight == 0, "admission slot leaked"
        # A second request is admitted, so the slot really was released.
        resp2 = client.post(
            "/v1/chat/completions", json={**BODY, "stream": stream}, headers=HEADERS
        )

    assert resp.status_code == 503 and resp2.status_code == 503
    assert resp.json()["error"]["type"] == "gateway_saturated"
    assert int(resp.headers["Retry-After"]) >= 1
    assert _count("pool_timeout") - before["pool_timeout"] == 2
    for label in ("error", "ok", "truncated"):
        assert _count(label) == before[label]
    assert _fallbacks() == fallbacks_before


def test_app_end_to_end_pool_timeout_through_real_fallback() -> None:
    """Real stream_chat against a transport that raises PoolTimeout: 503, secondary untouched."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        raise httpx.PoolTimeout("no free connection", request=request)

    before = _count("pool_timeout")
    fallbacks_before = _fallbacks()
    cfg = _config(primary_pool="http://primary", secondary_pool="http://secondary")
    app = create_app(cfg)
    with TestClient(app) as client:
        client.app.state.client = httpx.AsyncClient(  # type: ignore[attr-defined]
            transport=httpx.MockTransport(handler)
        )
        resp = client.post("/v1/chat/completions", json=BODY, headers=HEADERS)
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "gateway_saturated"
    assert _count("pool_timeout") - before == 1
    assert calls == ["primary"], "the secondary pool must never be tried"
    assert _fallbacks() == fallbacks_before


# --- non-streaming path and complete_chat (shares the pool and failover rules) -------------


def test_non_stream_ok_and_upstream_error_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Exception | dict[str, Any]] = [
        {"choices": [{"message": {"content": "hi"}}]},
        UpstreamError("down", status=503),
    ]

    async def fake_complete(body: Any, **kwargs: Any) -> dict[str, Any]:
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(fallback, "complete_chat", fake_complete)
    before = {o: _count(o) for o in ("ok", "error")}
    with TestClient(create_app(_config())) as client:
        ok = client.post("/v1/chat/completions", json={**BODY, "stream": False}, headers=HEADERS)
        bad = client.post("/v1/chat/completions", json={**BODY, "stream": False}, headers=HEADERS)
    assert ok.status_code == 200 and ok.json()["choices"][0]["message"]["content"] == "hi"
    assert bad.status_code == 502 and bad.json()["error"]["type"] == "upstream_error"
    assert _count("ok") - before["ok"] == 1
    assert _count("error") - before["error"] == 1


async def test_complete_chat_fails_over_on_a_real_upstream_error() -> None:
    """An ordinary 503 still fails over (only PoolTimeout is exempt) and counts a fallback."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "primary":
            return httpx.Response(503, text="down")
        return httpx.Response(200, json={"choices": []})

    fallbacks_before = _fallbacks()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await fallback.complete_chat(
            {"messages": []},
            upstreams=UPSTREAMS,
            policy=RetryPolicy(max_retries=0),
            timeout=httpx.Timeout(5.0),
            client=client,
        )
    assert result == {"choices": []}
    assert calls == ["primary", "secondary"]
    assert _fallbacks() - fallbacks_before == 1


def test_blank_pool_env_vars_mean_derive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_MAX_CONNECTIONS", "  ")
    monkeypatch.setenv("GATEWAY_MAX_KEEPALIVE_CONNECTIONS", "")
    cfg = load_config()
    assert cfg.max_connections is None and cfg.max_keepalive_connections is None


async def test_functions_close_a_client_they_created_themselves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no client passed in, stream_chat and complete_chat own one and must close it."""
    made: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["stream"]:
            return httpx.Response(200, content=HELLO + DONE)
        return httpx.Response(200, json={"choices": []})

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        client = real_client(transport=httpx.MockTransport(handler))
        made.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    kwargs: dict[str, Any] = {
        "upstreams": UPSTREAMS[:1],
        "policy": RetryPolicy(max_retries=0),
        "timeout": httpx.Timeout(5.0),
    }
    out = b"".join([c async for c in fallback.stream_chat({"messages": []}, **kwargs)])
    assert out == HELLO + DONE
    await fallback.complete_chat({"messages": []}, **kwargs)
    assert len(made) == 2 and all(c.is_closed for c in made)


# --- B1: in-stream error frames and non-clean finish reasons --------------------------------

ERROR_FRAME = b'data: {"error": {"message": "engine died", "type": "InternalServerError"}}\n\n'


def _finish(reason: str | None) -> bytes:
    value = "null" if reason is None else json.dumps(reason)
    return b'data: {"choices":[{"index":0,"delta":{},"finish_reason":' + value.encode() + b"}]}\n\n"


def test_error_frame_then_done_is_truncated_without_a_second_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM sends an error frame then [DONE] when it fails mid-stream: not a success."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, ERROR_FRAME, DONE])
    assert resp.status_code == 200
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + HELLO + ERROR_FRAME + DONE
    assert b"upstream_truncated" not in resp.content


@pytest.mark.parametrize("reason", ["abort", "content_filter", "error"])
def test_non_clean_finish_reason_then_done_is_truncated_with_no_frame_after_done(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """Clients stop reading at [DONE], so a frame after it would never be seen: skip it."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, _finish(reason), DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + HELLO + _finish(reason) + DONE
    assert b"upstream_truncated" not in resp.content


@pytest.mark.parametrize("reason", ["stop", "tool_calls", "function_call", "length"])
def test_clean_finish_reasons_are_ok(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """``length`` stays ok at the gateway: it cannot know whether the client expected it."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, _finish(reason), DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}
    assert b"upstream_truncated" not in resp.content


def test_null_finish_reason_on_every_delta_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    null_frame = b'data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}\n\n'
    resp, d = _post_stream(monkeypatch, [null_frame, null_frame, _finish("stop"), DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_error_frame_split_across_chunks_is_still_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    for split in (5, 12, len(ERROR_FRAME) // 2, len(ERROR_FRAME) - 3):
        resp, d = _post_stream(monkeypatch, [ROLE, ERROR_FRAME[:split], ERROR_FRAME[split:], DONE])
        assert d == {"ok": 0, "truncated": 1, "error": 0}, split
        assert b"upstream_truncated" not in resp.content


def test_abort_finish_split_across_chunks_is_still_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _finish("abort")
    resp, d = _post_stream(monkeypatch, [ROLE, frame[:30], frame[30:60], frame[60:], DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}


def test_error_text_inside_content_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    quoted = b'data: {"choices":[{"index":0,"delta":{"content":"\\"error\\""}}]}\n\n'
    quoted2 = b'data: {"choices":[{"index":0,"delta":{"content":"\\"error\\": {\\"a\\": 1}"}}]}\n\n'
    finish_text = (
        b'data: {"choices":[{"index":0,"delta":{"content":"\\"finish_reason\\": \\"abort\\""}}]}'
        b"\n\n"
    )
    resp, d = _post_stream(monkeypatch, [ROLE, quoted, quoted2, finish_text, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


@pytest.mark.parametrize("value", ["false", '""', "null", "{}", "0", "[]"])
def test_falsy_error_values_are_not_errors(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    frame = b'data: {"error": ' + value.encode() + b', "choices":[{"delta":{"content":"x"}}]}\n\n'
    resp, d = _post_stream(monkeypatch, [ROLE, frame, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


@pytest.mark.parametrize("value", ['"boom"', '{"message": "x"}', "true"])
def test_truthy_error_values_are_errors(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    frame = b'data: {"error": ' + value.encode() + b"}\n\n"
    resp, d = _post_stream(monkeypatch, [ROLE, frame, DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}


def test_only_choice_zero_finish_reason_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    other = (
        b'data: {"choices":[{"index":1,"finish_reason":"abort"},'
        b'{"index":0,"finish_reason":"stop"}]}\n\n'
    )
    resp, d = _post_stream(monkeypatch, [ROLE, other, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_error_frame_without_done_gets_no_second_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, ERROR_FRAME])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + ERROR_FRAME


def test_unterminated_final_error_frame_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, ERROR_FRAME.rstrip(b"\n")])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert b"upstream_truncated" not in resp.content


def test_late_transport_error_after_clean_done_stays_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, d = _post_stream(
        monkeypatch, [ROLE, _finish("stop"), DONE], then_raise=UpstreamError("late")
    )
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_error_frame_then_done_then_transport_error_is_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, ERROR_FRAME, DONE], then_raise=UpstreamError("late"))
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + ERROR_FRAME + DONE


def test_overlong_line_is_skipped_not_parsed_and_does_not_break_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = b'data: {"error": "' + b"x" * (200 * 1024) + b'"}\n\n'  # over the 64 KiB cap
    resp, d = _post_stream(monkeypatch, [ROLE, big[:70000], big[70000:], HELLO, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_tracker_hot_path_only_parses_lines_that_could_matter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bytes] = []
    real = json.loads

    def spy(s: Any, *a: Any, **k: Any) -> Any:
        calls.append(s)
        return real(s, *a, **k)

    monkeypatch.setattr(json, "loads", spy)
    tracker = gateway_app.DoneTracker()
    for frame in (ROLE, HELLO, WORLD, _finish(None), DONE):
        tracker.feed(frame)
    tracker.close()
    assert calls == [] and tracker.seen
    tracker.feed(b"")  # no-op after the marker
    t2 = gateway_app.DoneTracker()
    t2.feed(ERROR_FRAME)
    t2.close()
    assert len(calls) == 1 and t2.error_frame


# --- S3: the gateway frame must not merge into a half-sent upstream frame -------------------


def test_truncated_frame_after_a_mid_frame_cut_parses_as_one_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from harness.protocol import StreamParser

    partial = b'data: {"choices":[{"index":0,"delta":{"content":" wor'
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, partial])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    parser = StreamParser(started_at=0.0)
    parser.feed(resp.content, 1.0)
    result = parser.finish(1.0, eof=True)
    assert result.error_type == "upstream_truncated"
    # The cut frame is the one unparseable line; the gateway frame is not merged into it.
    assert result.n_malformed_frames == 1
    assert resp.content.endswith(b"\n\n" + TRUNC_FRAME)
    assert resp.content.count(b"upstream_truncated") == 1


@pytest.mark.parametrize(
    ("tail", "terminator"),
    [
        (b'data: {"a":1}\n\n', b""),  # event already terminated
        (b'data: {"a":1}\r\n\r\n', b""),
        (b'data: {"a":1}\n', b"\n"),  # one newline short of a blank line
        (b'data: {"a":1}\r\n', b"\n"),
        (b'data: {"a":1}', b"\n\n"),  # cut mid-line
    ],
)
def test_truncated_frame_gets_only_the_missing_terminator(
    monkeypatch: pytest.MonkeyPatch, tail: bytes, terminator: bytes
) -> None:
    resp, _ = _post_stream(monkeypatch, [tail])
    assert resp.content == tail + terminator + TRUNC_FRAME


# --- S4: every httpx transport failure is an upstream failure, and no slot leaks -------------


def _flaky_client(make: Callable[[httpx.Request], Exception]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise make(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


_NON_POOL_ERRORS: list[Callable[[httpx.Request], Exception]] = [
    lambda r: httpx.WriteTimeout("slow write", request=r),
    lambda r: httpx.WriteError("broken pipe", request=r),
    lambda r: httpx.LocalProtocolError("bad request line"),
    lambda r: httpx.CloseError("close failed", request=r),
    lambda r: httpx.DecodingError("bad gzip", request=r),
    lambda r: httpx.UnsupportedProtocol("no scheme", request=r),
]


@pytest.mark.parametrize("make", _NON_POOL_ERRORS)
async def test_stream_chat_turns_any_transport_failure_into_upstream_error(
    make: Callable[[httpx.Request], Exception],
) -> None:
    async with _flaky_client(make) as client:
        with pytest.raises(UpstreamError):
            async for _ in fallback.stream_chat(
                {"messages": []},
                upstreams=UPSTREAMS[:1],
                policy=RetryPolicy(max_retries=0),
                timeout=httpx.Timeout(5.0),
                client=client,
            ):
                pass


@pytest.mark.parametrize("make", _NON_POOL_ERRORS)
async def test_complete_chat_turns_any_transport_failure_into_upstream_error(
    make: Callable[[httpx.Request], Exception],
) -> None:
    async with _flaky_client(make) as client:
        with pytest.raises(UpstreamError):
            await fallback.complete_chat(
                {"messages": []},
                upstreams=UPSTREAMS[:1],
                policy=RetryPolicy(max_retries=0),
                timeout=httpx.Timeout(5.0),
                client=client,
            )


def test_transport_errors_cover_the_write_side_too() -> None:
    # PoolTimeout is a TransportError as well; it stays a PoolExhausted because every except
    # chain tests it first (test_stream_chat_pool_timeout_raises_pool_exhausted_without_failover
    # and its complete_chat twin pin that ordering).
    for exc in (
        httpx.WriteTimeout,
        httpx.WriteError,
        httpx.LocalProtocolError,
        httpx.DecodingError,
    ):
        assert issubclass(exc, fallback._TRANSPORT_ERRORS)


@pytest.mark.parametrize("stream", [True, False])
def test_app_write_timeout_before_the_first_chunk_is_a_clean_502_and_frees_the_slot(
    stream: bool,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.WriteTimeout("slow write", request=request)

    before = _count("error")
    app = create_app(_config(max_inflight=1, max_queue=0, max_retries=0))
    with TestClient(app) as client:
        client.app.state.client = httpx.AsyncClient(  # type: ignore[attr-defined]
            transport=httpx.MockTransport(handler)
        )
        resp = client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=HEADERS)
        assert app.state.controller.stats.inflight == 0
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"
    assert _count("error") - before == 1


class _BrokenBody(httpx.AsyncByteStream):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield ROLE + HELLO
        raise self._exc


def test_app_mid_relay_write_error_is_truncated_with_a_frame_and_frees_the_slot() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=_BrokenBody(httpx.WriteError("broken pipe", request=request))
        )

    before = {o: _count(o) for o in ("ok", "truncated", "error")}
    app = create_app(_config(max_inflight=1, max_queue=0, max_retries=0))
    with TestClient(app) as client:
        client.app.state.client = httpx.AsyncClient(  # type: ignore[attr-defined]
            transport=httpx.MockTransport(handler)
        )
        resp = client.post("/v1/chat/completions", json=BODY, headers=HEADERS)
        assert app.state.controller.stats.inflight == 0
    assert resp.status_code == 200 and resp.content.endswith(TRUNC_FRAME)
    assert {o: _count(o) - before[o] for o in before} == {"ok": 0, "truncated": 1, "error": 0}


@pytest.mark.parametrize("stream", [True, False])
def test_app_unexpected_exception_before_the_first_chunk_is_a_500_and_frees_the_slot(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    async def boom(body: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("bug")

    monkeypatch.setattr(fallback, "stream_chat", _raising_stream(RuntimeError("bug")))
    monkeypatch.setattr(fallback, "complete_chat", boom)
    before = _count("error")
    app = create_app(_config(max_inflight=1, max_queue=0))
    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=HEADERS)
        assert app.state.controller.stats.inflight == 0
        resp2 = client.post(
            "/v1/chat/completions", json={**BODY, "stream": stream}, headers=HEADERS
        )
    assert resp.status_code == 500 and resp2.status_code == 500
    assert resp.json()["error"]["type"] == "internal_error"
    assert _count("error") - before == 2


def test_app_unexpected_exception_mid_relay_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO], then_raise=RuntimeError("bug"))
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content.endswith(TRUNC_FRAME)


async def test_cancel_while_priming_records_nothing_and_releases_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hang(
        body: Any, *, upstreams: Any, policy: Any, timeout: Any, client: Any
    ) -> AsyncIterator[bytes]:
        await asyncio.sleep(30)
        yield ROLE

    monkeypatch.setattr(fallback, "stream_chat", hang)
    app = create_app(_config(max_inflight=2, max_queue=0))
    before = {o: _count(o) for o in ("ok", "truncated", "error")}
    async with app.router.lifespan_context(app):
        with pytest.raises(asyncio.TimeoutError):
            await _call_asgi_and_disconnect(app, after_chunks=1, timeout=0.3)
        assert app.state.controller.stats.inflight == 0, "admission slot leaked"
    assert {o: _count(o) for o in before} == before


# --- NIT 2: pool settings are validated, and the pool wait is short -------------------------


def test_pool_smaller_than_max_inflight_is_rejected() -> None:
    with pytest.raises(ValueError, match="GATEWAY_MAX_CONNECTIONS"):
        Config(max_inflight=64, max_connections=10)


def test_pool_size_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="GATEWAY_MAX_CONNECTIONS"):
        Config(max_inflight=0, max_connections=0)


def test_pool_equal_to_max_inflight_is_accepted() -> None:
    assert Config(max_inflight=64, max_connections=64).pool_max_connections == 64


def test_pool_validation_applies_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_MAX_INFLIGHT", "100")
    monkeypatch.setenv("GATEWAY_MAX_CONNECTIONS", "50")
    with pytest.raises(ValueError, match="GATEWAY_MAX_INFLIGHT"):
        load_config()


def test_pool_timeout_is_short_and_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Config().pool_timeout == 5.0
    app = create_app(_config(pool_timeout=2.5, request_timeout=120.0, connect_timeout=4.0))
    timeout = app.state.timeout
    assert timeout.pool == 2.5
    assert timeout.read == 120.0 and timeout.connect == 4.0
    monkeypatch.setenv("GATEWAY_POOL_TIMEOUT", "1.5")
    assert load_config().pool_timeout == 1.5


def test_tracker_tolerates_garbage_and_odd_shapes_and_crlf_split_across_chunks() -> None:
    tracker = gateway_app.DoneTracker()
    for line in (
        b'data: {"error": not json}\n',  # looks like an error, is not JSON: ignored
        b'data: ["error"]\n',  # JSON but not an object: ignored
        b'data: {"choices": "finish_reason"}\n',  # choices is not a list
        b'data: {"choices": ["x"], "finish_reason": "abort"}\n',  # choice is not an object
        b'data: {"choices": [{"index": 0, "finish_reason": "stop"}]}\n',
    ):
        tracker.feed(line)
    tracker.feed(b'data: {"choices": [{"finish_reason": "abort"}]}\r')
    tracker.feed(b"\n")  # the \n of a \r\n split across two chunks, not a second line
    tracker.feed(b"data: [DONE]\r\n\r\n")
    assert tracker.seen and tracker.error_frame is False
    assert tracker.bad_finish == "abort" and not tracker.clean


# --- second review: unwrapped vLLM error object, [DONE] ordering, CR terminators, 500 --------

_UNWRAPPED_FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "sse"
    / "synthetic"
    / "error_frame_unwrapped_vllm_object.sse"
)


def test_unwrapped_vllm_error_object_then_done_is_truncated_with_no_extra_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM's own error object has no `error` member: {"object": "error", "message": ...}."""
    fixture = _UNWRAPPED_FIXTURE.read_bytes()
    assert b'"object":"error"' in fixture
    resp, d = _post_stream(monkeypatch, [fixture, DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == fixture + DONE


def test_unwrapped_vllm_error_object_split_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _UNWRAPPED_FIXTURE.read_bytes() + DONE
    start = fixture.rindex(b'data: {"object":"error"')
    for split in (start + 3, start + 20, start + 30, len(fixture) - 20, len(fixture) - 3):
        resp, d = _post_stream(monkeypatch, [fixture[:split], fixture[split:]])
        assert d == {"ok": 0, "truncated": 1, "error": 0}, split
        assert resp.content == fixture
    # one byte at a time
    resp, d = _post_stream(monkeypatch, [fixture[i : i + 1] for i in range(len(fixture))])
    assert d == {"ok": 0, "truncated": 1, "error": 0}


def test_unwrapped_vllm_error_object_without_done_gets_no_extra_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _UNWRAPPED_FIXTURE.read_bytes()
    resp, d = _post_stream(monkeypatch, [fixture])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == fixture


@pytest.mark.parametrize("obj", ["chat.completion.chunk", "error_budget", "list"])
def test_other_object_values_are_not_errors(monkeypatch: pytest.MonkeyPatch, obj: str) -> None:
    frame = b'data: {"object": "' + obj.encode() + b'", "choices":[{"delta":{"content":"x"}}]}\n\n'
    resp, d = _post_stream(monkeypatch, [ROLE, frame, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_top_level_error_true_is_an_error_even_with_object_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = b'data: {"object": "chat.completion.chunk", "error": true}\n\n'
    resp, d = _post_stream(monkeypatch, [ROLE, frame, DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + frame + DONE


def test_abort_then_done_records_truncated_and_adds_no_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, _finish("abort"), DONE])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert not resp.content.endswith(TRUNC_FRAME)


def test_done_without_any_finish_reason_is_ok_at_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Documented decision: the gateway cannot know a finish reason was expected."""
    resp, d = _post_stream(monkeypatch, [ROLE, HELLO, DONE])
    assert d == {"ok": 1, "truncated": 0, "error": 0}


def test_cr_cut_event_gets_a_full_blank_line_before_the_gateway_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream cut right after the CR of a CRLF pair: `\\r` + `\\n` is ONE line end, so the
    gateway frame would merge into the cut event. It needs `\\n\\n`."""
    from harness.protocol import StreamParser

    cut = b'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}\r'
    resp, d = _post_stream(monkeypatch, [ROLE, cut])
    assert d == {"ok": 0, "truncated": 1, "error": 0}
    assert resp.content == ROLE + cut + b"\n\n" + TRUNC_FRAME
    parser = StreamParser(started_at=0.0)
    parser.feed(resp.content, 1.0)
    result = parser.finish(1.0, eof=True)
    assert result.error_type == "upstream_truncated"
    assert result.n_malformed_frames == 0
    assert resp.content.count(b"upstream_truncated") == 1


def test_terminator_unit_cases() -> None:
    cases = {
        b"": b"",
        b"x\n\n": b"",
        b"x\r\n\r\n": b"",
        b"x\r\r": b"",
        b"x\n": b"\n",
        b"x\r\n": b"\n",
        b"x\r": b"\n\n",
        b"\r": b"\n\n",
        b"x": b"\n\n",
    }
    for tail, want in cases.items():
        tracker = gateway_app.DoneTracker()
        tracker.feed(tail)
        assert tracker.terminator() == want, tail


def test_non_stream_unrenderable_result_is_one_error_and_no_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upstream completion with -inf/NaN cannot be rendered as JSON: 500, counted once."""

    async def fake_complete(body: Any, **kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"logprob": float("-inf")}]}

    monkeypatch.setattr(fallback, "complete_chat", fake_complete)
    before = {o: _count(o) for o in ("ok", "error")}
    app = create_app(_config(max_inflight=1, max_queue=0))
    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json={**BODY, "stream": False}, headers=HEADERS)
        assert app.state.controller.stats.inflight == 0
    assert resp.status_code == 500 and resp.json()["error"]["type"] == "internal_error"
    assert _count("ok") - before["ok"] == 0
    assert _count("error") - before["error"] == 1
