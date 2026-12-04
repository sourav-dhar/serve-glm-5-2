"""Cross-engine fallback that does not amplify an outage.

The gateway forwards a chat request to the first upstream in an ordered list: the
primary vLLM pool, then a secondary pool, then, if configured, a hosted API of last
resort. It moves to the next upstream only when the current one fails *before the
client has seen a single token*, because after the first token the response is
committed (see retries.py). Two disciplines keep fallback from making an outage
worse:

- **Bounded work.** Each upstream gets at most ``policy.max_retries`` transient
  retries with backoff, then the gateway moves on. There is no retry storm.
- **No mid-stream replay.** Once a token has been streamed, a later upstream error
  surfaces as a truncated response, never as a silent restart on another pool.

The streaming body is passed through untouched, so the gateway stays
OpenAI-compatible: whatever SSE frames vLLM emits are what the client receives.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncGenerator, AsyncIterator, List, Optional

import httpx

from .config import Config
from .metrics import FALLBACKS, RETRIES
from .retries import RetryPolicy, can_retry, is_retryable_status


class UpstreamError(Exception):
    """An upstream failed. ``status`` is the HTTP code, or 503 for a transport error."""

    def __init__(self, message: str, status: int = 503) -> None:
        super().__init__(message)
        self.status = status


class PoolExhausted(Exception):
    """The gateway's own httpx connection pool had no free connection in time.

    This is local saturation, not an upstream failure, so it is deliberately not an
    :class:`UpstreamError`: it must not fail over to another pool (that would push the
    same overload onto a healthy pool), must not be retried, and must not count against
    upstream health. The caller answers 503 ``gateway_saturated``.
    """


@dataclass(frozen=True)
class Upstream:
    name: str
    chat_url: str
    api_key: Optional[str] = None
    kind: str = "self"  # "self" (vLLM pool) or "hosted" (API of last resort)


def build_upstreams(config: Config) -> List[Upstream]:
    """Ordered upstream list from config: self pools first, hosted fallback last."""
    upstreams: List[Upstream] = []
    for i, base in enumerate(config.pools):
        name = "primary" if i == 0 else f"pool-{i}"
        upstreams.append(
            Upstream(name=name, chat_url=base.rstrip("/") + "/v1/chat/completions", kind="self")
        )
    if config.has_hosted_fallback:
        upstreams.append(
            Upstream(
                name="hosted",
                chat_url=config.hosted_fallback_url.rstrip("/") + "/chat/completions",
                api_key=config.hosted_fallback_key or None,
                kind="hosted",
            )
        )
    return upstreams


# Every httpx transport failure (connect, read, write, close, protocol, proxy, unsupported
# scheme) is an upstream failure, plus DecodingError, which is a RequestError but not a
# TransportError. A hand-listed subset let httpx.WriteTimeout escape as an HTTP 500 that
# recorded nothing and leaked the admission slot.
#
# httpx.PoolTimeout is a TransportError too, but it is handled *before* this tuple in
# every `except` chain (see PoolExhausted): it is local saturation, not an upstream failure.
_TRANSPORT_ERRORS = (httpx.TransportError, httpx.DecodingError)


async def _open_stream(
    client: httpx.AsyncClient, upstream: Upstream, body: dict[str, Any]
) -> AsyncIterator[bytes]:
    """Stream one upstream's response bytes, or raise :class:`UpstreamError`.

    The error is raised before the first byte when the upstream refuses the
    request (bad status) or the connection fails. If bytes have already been
    yielded and the connection then drops, the error propagates to the caller,
    which must treat it as a truncated (already-committed) response.
    """
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if upstream.api_key:
        headers["Authorization"] = f"Bearer {upstream.api_key}"
    payload = dict(body)
    payload["stream"] = True
    try:
        async with client.stream("POST", upstream.chat_url, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", "replace")[:500]
                raise UpstreamError(
                    f"{upstream.name} returned {resp.status_code}: {detail}",
                    status=resp.status_code,
                )
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk
    except httpx.PoolTimeout as exc:
        raise PoolExhausted(f"connection pool exhausted before reaching {upstream.name}") from exc
    except _TRANSPORT_ERRORS as exc:
        raise UpstreamError(f"{upstream.name} transport error: {exc}", status=503) from exc


async def stream_chat(
    body: dict[str, Any],
    *,
    upstreams: List[Upstream],
    policy: RetryPolicy,
    timeout: httpx.Timeout,
    client: Optional[httpx.AsyncClient] = None,
) -> AsyncGenerator[bytes, None]:
    """Forward ``body`` to the upstreams in order, streaming the winner's bytes.

    Yields raw SSE bytes. Raises :class:`UpstreamError` if every upstream fails
    before any token is streamed, or if a committed stream is cut off mid-flight.
    Raises :class:`PoolExhausted` (no failover, no retry) if the local connection pool
    is full.
    """
    owns_client = client is None
    http = client if client is not None else httpx.AsyncClient(timeout=timeout)

    streamed_any = False
    last_error: Optional[UpstreamError] = None
    try:
        for idx, upstream in enumerate(upstreams):
            attempt = 0
            while True:
                try:
                    async for chunk in _open_stream(http, upstream, body):
                        streamed_any = True
                        yield chunk
                    return  # upstream finished cleanly
                except UpstreamError as exc:
                    last_error = exc
                    if streamed_any:
                        # The client already holds part of this answer. We cannot
                        # retry or fail over without splicing two generations.
                        raise
                    if is_retryable_status(exc.status) and can_retry(policy, attempt, 0):
                        RETRIES.labels(pool=upstream.name).inc()
                        await asyncio.sleep(policy.backoff(attempt))
                        attempt += 1
                        continue  # retry the same upstream
                    if idx + 1 < len(upstreams):
                        FALLBACKS.labels(
                            from_pool=upstream.name, to_pool=upstreams[idx + 1].name
                        ).inc()
                    break  # give up on this upstream, move to the next
        raise last_error or UpstreamError("no upstreams configured", status=503)
    finally:
        if owns_client:
            await http.aclose()


async def complete_chat(
    body: dict[str, Any],
    *,
    upstreams: List[Upstream],
    policy: RetryPolicy,
    timeout: httpx.Timeout,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Non-streaming forward: return the upstream's JSON completion.

    Same failover and bounded-retry rules as :func:`stream_chat`, but simpler,
    because a unary response is not committed until it returns, so any upstream may
    be tried until one succeeds or the list is exhausted.
    """
    owns_client = client is None
    http = client if client is not None else httpx.AsyncClient(timeout=timeout)
    last_error: Optional[UpstreamError] = None
    try:
        for idx, upstream in enumerate(upstreams):
            headers = {"Content-Type": "application/json"}
            if upstream.api_key:
                headers["Authorization"] = f"Bearer {upstream.api_key}"
            payload = dict(body)
            payload["stream"] = False
            attempt = 0
            while True:
                try:
                    resp = await http.post(upstream.chat_url, json=payload, headers=headers)
                    if resp.status_code >= 400:
                        raise UpstreamError(
                            f"{upstream.name} returned {resp.status_code}", status=resp.status_code
                        )
                    result: dict[str, Any] = resp.json()
                    return result
                except httpx.PoolTimeout as exc:
                    raise PoolExhausted(
                        f"connection pool exhausted before reaching {upstream.name}"
                    ) from exc
                except (UpstreamError, *_TRANSPORT_ERRORS) as exc:
                    last_error = (
                        exc
                        if isinstance(exc, UpstreamError)
                        else UpstreamError(f"{upstream.name} transport error: {exc}", status=503)
                    )
                    if is_retryable_status(last_error.status) and can_retry(policy, attempt, 0):
                        RETRIES.labels(pool=upstream.name).inc()
                        await asyncio.sleep(policy.backoff(attempt))
                        attempt += 1
                        continue
                    if idx + 1 < len(upstreams):
                        FALLBACKS.labels(
                            from_pool=upstream.name, to_pool=upstreams[idx + 1].name
                        ).inc()
                    break
        raise last_error or UpstreamError("no upstreams configured", status=503)
    finally:
        if owns_client:
            await http.aclose()
