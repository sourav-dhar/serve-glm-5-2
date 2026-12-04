"""The inference gateway, as a FastAPI app.

Request path for ``POST /v1/chat/completions``:

    authenticate  ->  rate-limit (per identity)  ->  admit or shed  ->
    forward with retries + fallback  ->  stream SSE back, recording TTFT/ITL/E2E

The endpoint is OpenAI-compatible, so an existing GLM-5.2 client points at the
gateway by changing only its base URL. Streaming is primed before the response
starts: a failure before the first token returns a clean 502, while a failure
after the first token is surfaced as a truncated stream rather than a silent
replay on another pool.

Build the app with :func:`create_app`. The module also exposes ``app`` for
``uvicorn gateway.app:app``.
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.background import BackgroundTask

from . import fallback
from .auth import AuthError, extract_bearer, identify, require_auth_configured
from .config import Config, load_config
from .fallback import PoolExhausted, UpstreamError, build_upstreams
from .metrics import (
    E2E,
    INFLIGHT,
    ITL,
    TTFT,
    WAITING,
    record_outcome,
)
from .ratelimit import RateLimiter
from .retries import RetryPolicy
from .shed import AdmissionController, Shed

_TRUNCATED_FRAME = b'data: {"error": {"type": "upstream_truncated", "message": "stream ended early"}}\n\n'

# Seconds the client is told to wait after the gateway's own connection pool filled up.
POOL_RETRY_AFTER_S = 1

# The SSE end-of-stream marker, anchored to a line start so that a model quoting the text
# inside a JSON content delta (where a newline is always escaped) can never match. The
# `data:` space is optional and CRLF, LF or end-of-stream may terminate the line.
_DONE_AT_START = re.compile(rb"(?:^|[\r\n])data:[ \t]*\[DONE\][ \t]*(?:\r\n|\r|\n|$)")
_DONE_MID_STREAM = re.compile(rb"[\r\n]data:[ \t]*\[DONE\][ \t]*(?:\r\n|\r|\n|$)")
_TAIL_BYTES = 64


class DoneTracker:
    """Detects ``data: [DONE]`` in a relayed byte stream, however it is chunked.

    Keeps only a short tail of the stream, because the marker can span two network
    chunks. ``seen`` latches once the marker has crossed.
    """

    def __init__(self) -> None:
        self.seen = False
        self._tail = b""
        self._from_start = True  # the buffer still begins at byte 0 of the stream

    def feed(self, chunk: bytes) -> None:
        if self.seen or not chunk:
            return
        buf = self._tail + chunk
        pattern = _DONE_AT_START if self._from_start else _DONE_MID_STREAM
        if pattern.search(buf):
            self.seen = True
            return
        if len(buf) > _TAIL_BYTES:
            buf = buf[-_TAIL_BYTES:]
            self._from_start = False
        self._tail = buf


def build_limits(cfg: Config) -> httpx.Limits:
    """httpx pool limits sized to the admission ceiling, not httpx's default of 100."""
    return httpx.Limits(
        max_connections=cfg.pool_max_connections,
        max_keepalive_connections=cfg.pool_max_keepalive,
    )


def _saturated_response() -> JSONResponse:
    """503 for local pool exhaustion: the gateway is saturated, not the upstream and not
    this caller's quota (so not a 429 shed, and not a 502 that would blame the engine)."""
    return JSONResponse(
        status_code=503,
        content=_error_body("gateway_saturated", "gateway connection pool exhausted, retry shortly"),
        headers={"Retry-After": str(POOL_RETRY_AFTER_S)},
    )


def _error_body(kind: str, message: str) -> dict[str, Any]:
    """OpenAI-shaped error object, so existing clients parse it without surprise."""
    return {"error": {"type": kind, "message": message}}


def create_app(config: Optional[Config] = None) -> FastAPI:
    cfg = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One shared httpx client for the process, opened on startup and closed on
        # shutdown, so connections to the engine pools are pooled and reused.
        app.state.client = httpx.AsyncClient(
            timeout=app.state.timeout, limits=build_limits(cfg)
        )
        try:
            yield
        finally:
            await app.state.client.aclose()

    app = FastAPI(title="serve-glm-5-2 gateway", version="0.1.0", lifespan=lifespan)

    app.state.config = cfg
    app.state.limiter = RateLimiter(cfg.rate_per_sec, cfg.rate_burst)
    app.state.controller = AdmissionController(cfg.max_inflight, cfg.max_queue)
    app.state.upstreams = build_upstreams(cfg)
    app.state.policy = RetryPolicy(max_retries=cfg.max_retries)
    app.state.timeout = httpx.Timeout(cfg.request_timeout, connect=cfg.connect_timeout)
    app.state.client = None  # replaced by the lifespan-managed client on startup

    # --- probes and metrics ----------------------------------------------------
    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Liveness: the process is up and serving HTTP."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> Response:
        """Readiness: refuse traffic until auth is configured and an upstream exists."""
        problems = []
        if not require_auth_configured(cfg.api_keys):
            problems.append("no api keys configured")
        if not app.state.upstreams:
            problems.append("no upstream pool configured")
        if problems:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reasons": problems})
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        """Minimal OpenAI models list, so tooling that probes it does not break."""
        return {
            "object": "list",
            "data": [{"id": "zai-org/GLM-5.2", "object": "model", "owned_by": "self-hosted"}],
        }

    # --- the main endpoint -----------------------------------------------------
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_start = time.perf_counter()

        # 1. Authenticate.
        try:
            identity = identify(extract_bearer(request.headers.get("authorization")), cfg.api_keys)
        except AuthError as exc:
            record_outcome("anonymous", "unauthorized")
            return JSONResponse(status_code=401, content=_error_body("invalid_api_key", str(exc)))

        # 2. Rate-limit per identity (client fairness).
        allowed, retry_after = app.state.limiter.check(identity)
        if not allowed:
            record_outcome(identity, "rate_limited")
            return JSONResponse(
                status_code=429,
                content=_error_body("rate_limit_exceeded", "per-key rate limit exceeded"),
                headers={"Retry-After": str(max(1, round(retry_after)))},
            )

        # 3. Parse the request.
        try:
            body = await request.json()
        except Exception:
            record_outcome(identity, "error")
            return JSONResponse(status_code=400, content=_error_body("invalid_request", "body is not valid JSON"))
        model = str(body.get("model") or "zai-org/GLM-5.2")
        wants_stream = bool(body.get("stream", False))

        # 4. Admission control (whole-service protection). Shed if at capacity.
        slot = app.state.controller.slot()
        try:
            await slot.__aenter__()
        except Shed as exc:
            record_outcome(identity, "shed")
            return JSONResponse(
                status_code=429,
                content=_error_body("service_overloaded", "at capacity, retry shortly"),
                headers={"Retry-After": str(max(1, round(exc.retry_after)))},
            )
        INFLIGHT.set(app.state.controller.stats.inflight)
        WAITING.set(app.state.controller.stats.waiting)

        kwargs = dict(
            upstreams=app.state.upstreams,
            policy=app.state.policy,
            timeout=app.state.timeout,
            client=app.state.client,
        )

        # 5a. Non-streaming path: buffer the completion and return JSON.
        if not wants_stream:
            try:
                result = await fallback.complete_chat(body, **kwargs)
                record_outcome(identity, "ok")
                E2E.labels(identity=identity, model=model).observe(time.perf_counter() - request_start)
                return JSONResponse(result)
            except PoolExhausted:
                record_outcome(identity, "pool_timeout")
                return _saturated_response()
            except UpstreamError as exc:
                record_outcome(identity, "error")
                return JSONResponse(status_code=502, content=_error_body("upstream_error", str(exc)))
            finally:
                await slot.__aexit__(None, None, None)
                INFLIGHT.set(app.state.controller.stats.inflight)

        # 5b. Streaming path: prime the first token before committing a 200.
        source = fallback.stream_chat(body, **kwargs)
        agen = source
        try:
            first_chunk = await agen.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except PoolExhausted:
            await slot.__aexit__(None, None, None)
            INFLIGHT.set(app.state.controller.stats.inflight)
            record_outcome(identity, "pool_timeout")
            return _saturated_response()
        except UpstreamError as exc:
            await slot.__aexit__(None, None, None)
            INFLIGHT.set(app.state.controller.stats.inflight)
            record_outcome(identity, "error")
            return JSONResponse(status_code=502, content=_error_body("upstream_error", str(exc)))

        # First token arrived (or the stream was empty). We are committed to 200.
        first_at = time.perf_counter()
        TTFT.labels(identity=identity, model=model).observe(first_at - request_start)

        async def relay() -> AsyncIterator[bytes]:
            last_at = first_at
            done = DoneTracker()
            try:
                if first_chunk is not None:
                    done.feed(first_chunk)
                    yield first_chunk
                async for chunk in agen:
                    now = time.perf_counter()
                    ITL.labels(identity=identity, model=model).observe(now - last_at)
                    last_at = now
                    done.feed(chunk)
                    yield chunk
                if done.seen:
                    record_outcome(identity, "ok")
                else:
                    # The upstream closed cleanly but never sent [DONE]: the answer is
                    # incomplete, so it is not a success. Tell the client explicitly.
                    record_outcome(identity, "truncated")
                    yield _TRUNCATED_FRAME
            except UpstreamError:
                if done.seen:
                    # The answer was complete ([DONE] already crossed); a transport
                    # error while closing the connection afterwards loses nothing.
                    record_outcome(identity, "ok")
                else:
                    # A committed stream was cut off. We do not replay onto another
                    # pool; we end the stream with an explicit error frame. It is
                    # `truncated`, not `error`: the client already holds part of an answer.
                    record_outcome(identity, "truncated")
                    yield _TRUNCATED_FRAME
            # A client disconnect (GeneratorExit / CancelledError) skips both branches
            # above on purpose: nothing is recorded, the finally below frees the slot.
            finally:
                E2E.labels(identity=identity, model=model).observe(time.perf_counter() - request_start)
                await agen.aclose()  # close the upstream stream
                await slot.__aexit__(None, None, None)
                INFLIGHT.set(app.state.controller.stats.inflight)

        async def release_slot() -> None:
            # Safety net for the case Starlette closes the streaming generator
            # before it ever starts (a client that disconnects the instant the
            # response begins): the generator's finally never runs, so the slot
            # would leak and admission capacity would silently erode. This
            # background task runs after the response finishes either way, and the
            # release is idempotent, so it never double-frees a slot the generator
            # already released.
            await slot.__aexit__(None, None, None)
            INFLIGHT.set(app.state.controller.stats.inflight)

        return StreamingResponse(
            relay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(release_slot),
        )

    return app


app = create_app()
