"""Gateway behaviour: auth, the 429 shape, SSE framing, and the fallback path.

The streaming tests replace the upstream with a fake generator, so they check the
gateway's own behaviour without a running engine. The fallback test drives the real
``fallback.stream_chat`` against an httpx MockTransport, so the failover logic itself
is exercised, not mocked away.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway import fallback
from gateway.app import create_app
from gateway.config import Config
from gateway.fallback import Upstream
from gateway.retries import RetryPolicy


def _config(**overrides) -> Config:
    base = dict(
        api_keys={"sk-test": "tester"},
        primary_pool="http://engine:8000",
        max_inflight=64,
        max_queue=16,
        rate_per_sec=1000.0,
        rate_burst=1000,
    )
    base.update(overrides)
    return Config(**base)


async def _fake_stream(body, *, upstreams, policy, timeout, client):
    """Stand-in upstream: three well-formed SSE frames then [DONE]."""
    yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
    yield b'data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
    yield b'data: {"choices":[{"index":0,"delta":{"content":" world"}}]}\n\n'
    yield b"data: [DONE]\n\n"


_BODY = {
    "model": "zai-org/GLM-5.2",
    "messages": [{"role": "user", "content": "hi"}],
    "stream": True,
}


def test_auth_rejects_missing_and_bad_keys(monkeypatch):
    monkeypatch.setattr(fallback, "stream_chat", _fake_stream)
    with TestClient(create_app(_config())) as client:
        # No key.
        r = client.post("/v1/chat/completions", json=_BODY)
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "invalid_api_key"
        # Wrong key.
        r = client.post(
            "/v1/chat/completions", json=_BODY, headers={"Authorization": "Bearer nope"}
        )
        assert r.status_code == 401


def test_sse_frames_are_well_formed(monkeypatch):
    monkeypatch.setattr(fallback, "stream_chat", _fake_stream)
    with TestClient(create_app(_config())) as client:
        r = client.post(
            "/v1/chat/completions", json=_BODY, headers={"Authorization": "Bearer sk-test"}
        )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.text
        # Every non-empty line is a `data:` line, and the stream ends with [DONE].
        for line in body.splitlines():
            if line.strip():
                assert line.startswith("data:")
        assert "Hello" in body and "world" in body
        assert "data: [DONE]" in body


def test_rate_limit_returns_clean_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(fallback, "stream_chat", _fake_stream)
    # Burst of one, negligible refill: the second request in the same instant is
    # refused with a 429, not an error.
    cfg = _config(rate_per_sec=0.01, rate_burst=1)
    with TestClient(create_app(cfg)) as client:
        headers = {"Authorization": "Bearer sk-test"}
        first = client.post("/v1/chat/completions", json=_BODY, headers=headers)
        assert first.status_code == 200
        second = client.post("/v1/chat/completions", json=_BODY, headers=headers)
        assert second.status_code == 429
        assert "Retry-After" in second.headers
        assert second.json()["error"]["type"] == "rate_limit_exceeded"


def test_health_and_ready(monkeypatch):
    with TestClient(create_app(_config())) as client:
        assert client.get("/health").json() == {"status": "ok"}
        # Auth is configured and a pool exists, so ready is 200.
        assert client.get("/ready").status_code == 200
    # With no keys configured, ready refuses.
    with TestClient(create_app(_config(api_keys={}))) as client:
        assert client.get("/ready").status_code == 503


@pytest.mark.asyncio
async def test_fallback_moves_to_the_next_pool_before_first_byte():
    """A 503 from the primary fails over to the secondary, which streams the answer."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary":
            return httpx.Response(503, text="primary down")
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"from-secondary"}}]}\n\ndata: [DONE]\n\n',
        )

    transport = httpx.MockTransport(handler)
    upstreams = [
        Upstream(name="primary", chat_url="http://primary/v1/chat/completions"),
        Upstream(name="secondary", chat_url="http://secondary/v1/chat/completions"),
    ]
    out = b""
    async with httpx.AsyncClient(transport=transport) as client:
        async for chunk in fallback.stream_chat(
            {"messages": []},
            upstreams=upstreams,
            policy=RetryPolicy(max_retries=0),  # fail over immediately, no retry wait
            timeout=httpx.Timeout(5.0),
            client=client,
        ):
            out += chunk
    # The bytes came from the secondary, which proves the fallback path was taken.
    assert b"from-secondary" in out
    assert b"[DONE]" in out
