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

import asyncio
import json
import logging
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

logger = logging.getLogger(__name__)

_TRUNCATED_FRAME = (
    b'data: {"error": {"type": "upstream_truncated", "message": "stream ended early"}}\n\n'
)

# Seconds the client is told to wait after the gateway's own connection pool filled up.
POOL_RETRY_AFTER_S = 1

# The SSE end-of-stream marker, anchored to a line start so that a model quoting the text
# inside a JSON content delta (where a newline is always escaped) can never match. The
# `data:` space is optional and CRLF, LF or end-of-stream may terminate the line.
_DONE_AT_START = re.compile(rb"(?:^|[\r\n])data:[ \t]*\[DONE\][ \t]*(?:\r\n|\r|\n|$)")
_DONE_MID_STREAM = re.compile(rb"[\r\n]data:[ \t]*\[DONE\][ \t]*(?:\r\n|\r|\n|$)")
_TAIL_BYTES = 64


# Longest single SSE line the tracker buffers while looking for an error frame or a finish
# reason. A longer line is skipped, not parsed, so a hostile or broken upstream cannot make
# the gateway hold an unbounded buffer. Real frames are far smaller.
_MAX_LINE_BYTES = 64 * 1024
_LINE_BREAK = re.compile(rb"\r\n|\n|\r")
# Cheap pre-checks, so the hot path (ordinary token frames) never reaches json.loads: a line
# is parsed only if it contains an `"error"` key or a `"finish_reason"` that is not null.
_MAYBE_ERROR = b'"error"'
_MAYBE_FINISH = re.compile(rb'"finish_reason"\s*:\s*"')
# Choice-0 finish reasons that end a generation as the engine intended. `length` is in the
# set on purpose, see DoneTracker.
_CLEAN_FINISH = frozenset({"stop", "length", "tool_calls", "function_call"})


def _is_error_value(value: Any) -> bool:
    """An SSE ``error`` member that really signals failure: a non-empty object or string, or true.

    ``false``, ``null``, ``""``, ``{}``, ``0`` and ``[]`` are not errors.
    """
    if value is True:
        return True
    return isinstance(value, (dict, str)) and len(value) > 0


class DoneTracker:
    """Watches a relayed SSE byte stream, however it is chunked, and judges how it ended.

    It latches three things:

    * ``seen``: ``data: [DONE]`` crossed, detected at a line start by regex over a short tail
      (the marker can span two network chunks). A model quoting the text inside a JSON
      content delta cannot match, because a newline is escaped there.
    * ``error_frame``: a ``data:`` line whose JSON object has a top-level ``error`` member
      that is a non-empty object or string, or true, or whose top-level ``object`` is
      ``"error"`` (vLLM's unwrapped error object). vLLM sends such a frame and then
      ``[DONE]`` when it fails mid-stream. The harness is aligned to the same two rules.
    * ``bad_finish``: the first choice-0 ``finish_reason`` that is not stop, length,
      tool_calls or function_call (for example ``abort``, ``content_filter``, ``error``).

    A stream is ``clean`` only if ``[DONE]`` crossed and neither of the other two fired.

    Decision: ``finish_reason=length`` counts as clean at the gateway. The gateway cannot
    know whether the client asked for a length stop (a capped benchmark request) or wanted a
    complete answer; the harness decides that with ``expect_length_stop`` and its verdict is
    the study's. Likewise a clean ``[DONE]`` followed by a late transport error stays ``ok``.

    Decision: ``[DONE]`` with no ``finish_reason`` seen at all is also clean here. The
    gateway cannot know whether a finish reason was expected (the harness scores that
    stream as ``upstream_truncated``), so the gateway's ``ok`` is a transport-level verdict
    and the harness's is the study's.

    Lines are reassembled in a bounded buffer (``_MAX_LINE_BYTES``, 64 KiB; the harness
    parser's cap is 1 MiB, so a 64 KiB to 1 MiB error or finish frame is judged by the
    harness only); an overlong line is skipped, not parsed. Call :meth:`close` when the
    upstream ends so an unterminated final line is still judged.
    """

    def __init__(self) -> None:
        self.seen = False
        self.error_frame = False
        self.bad_finish: Optional[str] = None
        self._tail = b""
        self._from_start = True  # the buffer still begins at byte 0 of the stream
        self._line = bytearray()  # the current, unterminated line
        self._skipping = False  # inside an overlong line: drop bytes until it ends
        self._lines_done = False  # [DONE] reached: later lines no longer matter
        self._last = b""  # the last few relayed bytes, for the terminator decision
        self._pending_cr = False  # the last chunk ended with \r: a leading \n belongs to it

    @property
    def clean(self) -> bool:
        return self.seen and not self.error_frame and self.bad_finish is None

    def terminator(self) -> bytes:
        """The bytes needed to end the event in progress before the gateway adds a frame.

        Nothing if nothing was relayed or the stream already ended on a blank line; one
        newline if it ended on a single LF line break; two if it was cut mid-line or right
        after a bare CR (which a following LF would turn into a single CRLF line end).
        Without this, the gateway's frame would merge into a half-sent upstream frame.
        """
        tail = self._last
        if not tail:
            return b""
        if tail.endswith((b"\n\n", b"\r\r", b"\r\n\r\n", b"\n\r\n", b"\r\n\r", b"\n\r")):
            return b""
        if tail.endswith(b"\r"):
            # A bare CR: the stream was cut right after the CR of a CRLF pair. A single `\n`
            # would complete that pair into ONE line end and merge the gateway frame into the
            # cut event, so end the line and add a blank one.
            return b"\n\n"
        if tail.endswith(b"\n"):
            return b"\n"
        return b"\n\n"

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._last = (self._last + chunk)[-4:]
        if self.seen:
            return
        self._feed_done(chunk)
        if not self._lines_done:
            self._feed_lines(chunk)

    def close(self) -> None:
        """The upstream ended: judge a final line that had no terminator."""
        if self._line and not self._skipping and not self._lines_done:
            self._judge(bytes(self._line))
        self._line.clear()

    def _feed_done(self, chunk: bytes) -> None:
        buf = self._tail + chunk
        pattern = _DONE_AT_START if self._from_start else _DONE_MID_STREAM
        if pattern.search(buf):
            self.seen = True
            return
        if len(buf) > _TAIL_BYTES:
            buf = buf[-_TAIL_BYTES:]
            self._from_start = False
        self._tail = buf

    def _feed_lines(self, chunk: bytes) -> None:
        if self._pending_cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]  # the \n of a \r\n split across two chunks
        self._pending_cr = chunk.endswith(b"\r")
        parts = _LINE_BREAK.split(chunk)
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            if not self._skipping:
                self._line += part
                if len(self._line) > _MAX_LINE_BYTES:
                    self._line.clear()
                    self._skipping = True
            if last:
                return  # still inside this line: wait for its terminator
            # A terminator followed `part`: the line is complete.
            if not self._skipping:
                self._judge(bytes(self._line))
                self._line.clear()
            self._skipping = False
            if self._lines_done:
                return

    def _judge(self, line: bytes) -> None:
        name, _, value = line.partition(b":")
        if name != b"data":
            return
        payload = value.strip()
        if payload == b"[DONE]":
            self._lines_done = True
            return
        wants_error = _MAYBE_ERROR in payload
        wants_finish = bool(_MAYBE_FINISH.search(payload))
        if not (wants_error or wants_finish):
            return
        try:
            obj = json.loads(payload)
        except (ValueError, RecursionError):
            return
        if not isinstance(obj, dict):
            return
        if _is_error_value(obj.get("error")) or obj.get("object") == "error":
            # vLLM's own unwrapped error object is {"object": "error", "message": ..., "code": ...}
            # with no `error` member; the OpenAI-style wrapper is {"error": {...}}.
            self.error_frame = True
        if self.bad_finish is None:
            self.bad_finish = _bad_finish_reason(obj.get("choices"))


def _bad_finish_reason(choices: Any) -> Optional[str]:
    """The choice-0 finish_reason when it is a non-clean one, else None."""
    if not isinstance(choices, list):
        return None
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        index = choice.get("index", 0)
        if index != 0 or isinstance(index, bool):
            continue
        reason = choice.get("finish_reason")
        if isinstance(reason, str) and reason and reason not in _CLEAN_FINISH:
            return reason
        return None
    return None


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
        content=_error_body(
            "gateway_saturated", "gateway connection pool exhausted, retry shortly"
        ),
        headers={"Retry-After": str(POOL_RETRY_AFTER_S)},
    )


def _internal_error_response() -> JSONResponse:
    """500 for a failure the gateway did not anticipate (distinct from a 502 upstream error)."""
    return JSONResponse(
        status_code=500,
        content=_error_body("internal_error", "the gateway failed to handle this request"),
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
        app.state.client = httpx.AsyncClient(timeout=app.state.timeout, limits=build_limits(cfg))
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
    app.state.timeout = httpx.Timeout(
        cfg.request_timeout, connect=cfg.connect_timeout, pool=cfg.pool_timeout
    )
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
            return JSONResponse(
                status_code=503, content={"status": "not_ready", "reasons": problems}
            )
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
                # Render first: a result that cannot be rendered (NaN or -inf from upstream)
                # raises here and must count once, as an error, never as ok as well.
                response = JSONResponse(result)
                record_outcome(identity, "ok")
                E2E.labels(identity=identity, model=model).observe(
                    time.perf_counter() - request_start
                )
                return response
            except PoolExhausted:
                record_outcome(identity, "pool_timeout")
                return _saturated_response()
            except UpstreamError as exc:
                record_outcome(identity, "error")
                return JSONResponse(
                    status_code=502, content=_error_body("upstream_error", str(exc))
                )
            except Exception:
                logger.exception("unexpected failure on the non-streaming path")
                record_outcome(identity, "error")
                return _internal_error_response()
            finally:
                await slot.__aexit__(None, None, None)
                INFLIGHT.set(app.state.controller.stats.inflight)

        # 5b. Streaming path: prime the first token before committing a 200.
        source = fallback.stream_chat(body, **kwargs)

        async def free_slot() -> None:
            await slot.__aexit__(None, None, None)
            INFLIGHT.set(app.state.controller.stats.inflight)

        try:
            first_chunk: Optional[bytes] = await source.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except PoolExhausted:
            await free_slot()
            record_outcome(identity, "pool_timeout")
            return _saturated_response()
        except UpstreamError as exc:
            await free_slot()
            record_outcome(identity, "error")
            return JSONResponse(status_code=502, content=_error_body("upstream_error", str(exc)))
        except Exception:
            # Anything else before the first byte (a bug, or an httpx error the fallback layer
            # did not map) must still free the slot and be counted, never leak as a bare 500.
            logger.exception("unexpected failure before the first streamed byte")
            await free_slot()
            record_outcome(identity, "error")
            return _internal_error_response()
        except asyncio.CancelledError:
            # The client left while we waited for the first token: nothing to record, but the
            # slot must not leak.
            await free_slot()
            raise

        # First token arrived (or the stream was empty). We are committed to 200.
        first_at = time.perf_counter()
        TTFT.labels(identity=identity, model=model).observe(first_at - request_start)

        async def relay() -> AsyncIterator[bytes]:
            last_at = first_at
            done = DoneTracker()
            try:
                try:
                    if first_chunk is not None:
                        done.feed(first_chunk)
                        yield first_chunk
                    async for chunk in source:
                        now = time.perf_counter()
                        ITL.labels(identity=identity, model=model).observe(now - last_at)
                        last_at = now
                        done.feed(chunk)
                        yield chunk
                except Exception as exc:
                    # UpstreamError is the expected one; anything else (a transport error
                    # that slipped through, a bug) is treated the same way, because the
                    # response is already committed to 200 and must still end with a
                    # verdict and a frame. A client disconnect (GeneratorExit or
                    # CancelledError) is not an Exception: it skips the verdict on purpose,
                    # so nothing is recorded, and the finally below frees the slot.
                    if not isinstance(exc, UpstreamError):
                        logger.exception("unexpected failure while relaying a stream")
                done.close()
                if done.clean:
                    # [DONE] crossed with no error frame and a clean finish reason: the
                    # answer is complete, even if closing the connection then failed.
                    record_outcome(identity, "ok")
                else:
                    # A committed stream that did not complete cleanly: no [DONE], cut
                    # mid-flight, an in-stream error frame, or a non-clean finish reason.
                    # It is `truncated`, not `error`: the client already holds part of an
                    # answer, and we never replay onto another pool.
                    record_outcome(identity, "truncated")
                    # No gateway frame when the upstream already sent its own error frame, and
                    # none after [DONE]: clients stop reading there, so it would go unseen.
                    if not done.error_frame and not done.seen:
                        yield done.terminator() + _TRUNCATED_FRAME
            finally:
                E2E.labels(identity=identity, model=model).observe(
                    time.perf_counter() - request_start
                )
                await source.aclose()  # close the upstream stream
                await free_slot()

        # `free_slot` is also the safety net for a client that disconnects the instant the
        # response begins: Starlette then closes the generator before it ever starts, so its
        # finally never runs and the slot would leak. This background task runs after the
        # response finishes either way, and the release is idempotent, so it never
        # double-frees a slot the generator already released.
        return StreamingResponse(
            relay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(free_slot),
        )

    return app


app = create_app()
