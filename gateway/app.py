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

import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.background import BackgroundTask

from . import fallback
from .auth import AuthError, extract_bearer, identify, require_auth_configured
from .config import Config, load_config
from .fallback import UpstreamError, build_upstreams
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


def _error_body(kind: str, message: str) -> dict:
    """OpenAI-shaped error object, so existing clients parse it without surprise."""
    return {"error": {"type": kind, "message": message}}


def create_app(config: Config | None = None) -> FastAPI:
    cfg = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One shared httpx client for the process, opened on startup and closed on
        # shutdown, so connections to the engine pools are pooled and reused.
        app.state.client = httpx.AsyncClient(timeout=app.state.timeout)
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
    async def health() -> dict:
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
            return JSONResponse(
                status_code=503, content={"status": "not_ready", "reasons": problems}
            )
        return JSONResponse(status_code=200, content={"status": "ready"})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> dict:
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
            return JSONResponse(
                status_code=400, content=_error_body("invalid_request", "body is not valid JSON")
            )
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
                E2E.labels(identity=identity, model=model).observe(
                    time.perf_counter() - request_start
                )
                return JSONResponse(result)
            except UpstreamError as exc:
                record_outcome(identity, "error")
                return JSONResponse(
                    status_code=502, content=_error_body("upstream_error", str(exc))
                )
            finally:
                await slot.__aexit__(None, None, None)
                INFLIGHT.set(app.state.controller.stats.inflight)

        # 5b. Streaming path: prime the first token before committing a 200.
        source = fallback.stream_chat(body, **kwargs)
        agen = source.__aiter__()
        try:
            first_chunk = await agen.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except UpstreamError as exc:
            await slot.__aexit__(None, None, None)
            INFLIGHT.set(app.state.controller.stats.inflight)
            record_outcome(identity, "error")
            return JSONResponse(status_code=502, content=_error_body("upstream_error", str(exc)))

        # First token arrived (or the stream was empty). We are committed to 200.
        first_at = time.perf_counter()
        TTFT.labels(identity=identity, model=model).observe(first_at - request_start)

        async def relay():
            last_at = first_at
            try:
                if first_chunk is not None:
                    yield first_chunk
                async for chunk in agen:
                    now = time.perf_counter()
                    ITL.labels(identity=identity, model=model).observe(now - last_at)
                    last_at = now
                    yield chunk
                record_outcome(identity, "ok")
            except UpstreamError:
                # A committed stream was cut off. We do not replay onto another
                # pool; we end the stream. The client sees a short answer, which
                # its own timeout or [DONE]-absence detects.
                record_outcome(identity, "error")
                yield b'data: {"error": {"type": "upstream_truncated", "message": "stream ended early"}}\n\n'
            finally:
                E2E.labels(identity=identity, model=model).observe(
                    time.perf_counter() - request_start
                )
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
