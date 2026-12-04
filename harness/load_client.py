"""An async, OpenAI-compatible streaming load client.

It sends chat requests at a chosen concurrency, streams each response over SSE, and hands the
raw bytes, with real arrival times, to the SSE state machine in ``harness.protocol``. The
result is one ``RequestRecord`` per request carrying the numbers the SLO is scored on: the
outcome (``ok``, ``upstream_truncated``, ``timeout``, ``shed`` and the rest), three TTFT
variants, inter-chunk latency, token counts and the send time. It is a smaller,
dependency-light alternative to GuideLLM for driving the same endpoint; GuideLLM stays the
reference for a full production sweep, and ``loadtest/scenarios.md`` explains where each is
the better tool.

Honesty notes:

- The prompt is padded to roughly the requested token count with filler text. It is an
  approximation of a 512-token prompt, not a tokenizer-exact one; GuideLLM uses a real
  tokenized dataset when that precision matters. The latency it measures is real regardless.
- Output tokens come from the engine's own ``usage.completion_tokens`` when the stream carries
  it (the request asks for ``include_usage`` and ``continuous_usage_stats``), not from counting
  streamed deltas: under multi-token prediction (MTP) one delta can carry several tokens, so a
  frame count would undercount. When the engine reports no usage, the token count is the
  client's estimate of one token per token-carrying chunk and the record is flagged
  ``usage_missing``. Treat that figure as an estimate, never as the engine's count.
- A stream is a success only if ``[DONE]`` arrived and the finish reason was a normal one. A
  stream that ends without ``[DONE]`` is ``upstream_truncated`` however much content it
  carried (the starter client scored that as success).

Two clocks, two kinds of timeout:

- ``RequestSpec.deadline_s`` is a **whole-request deadline**, send to last byte, enforced here
  with ``asyncio.wait_for`` (which works on Python 3.10, unlike ``asyncio.timeout``). A stream
  that keeps trickling tokens still hits it. It is the value timeouts are censored at in
  ``harness.metrics.summarize``.
- ``RequestSpec.timeout_s`` is the httpx **per-operation** timeout (connect, write, read). It
  never bounds a stream that keeps sending bytes, so it is not a deadline; it only stops a request
  from hanging on a dead connection. The pool wait is shorter (``_POOL_WAIT_S``): waiting for a
  free connection is the load generator's own limit, not the service's latency.

How a client-side failure is recorded (``RequestRecord.error_type`` says which):

- ``pool_timeout``, ``connect_timeout``, ``write_timeout``, ``connect_error``: outcome ``error``;
  nothing here says the service was slow. ``transport_error``: the connection broke (no bytes:
  ``error``; some bytes: ``upstream_truncated``).
- ``read_timeout``: a read stall, outcome ``timeout`` with the real elapsed time. The
  whole-request deadline is also ``timeout`` (``error_type`` unset), with the deadline as elapsed.
- Any other exception inside a request becomes an ``error`` record named after the exception class,
  so one bug never loses a level's records (``run_level``).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace

import httpx

from .metrics import RequestRecord
from .protocol import Outcome, StreamParser, StreamResult, classify_http_error

_FILLER = (
    "Summarise the trade-offs a serving team weighs when it chooses a concurrency "
    "ceiling for a large language model under a latency service level objective. "
)

# The default httpx pool is 100 connections. Above that, requests queue silently inside the
# client and the wait is booked as server latency, so the pool always sits above the run's
# concurrency, never below the httpx default.
_POOL_FLOOR = 100
_POOL_SLACK = 16

# The longest a request waits for a free connection before it is recorded as the load generator's
# own ``pool_timeout`` error. It must stay well under the whole-request deadline (60 s by
# default), or the deadline would fire first and book the wait as a service timeout.
_POOL_WAIT_S = 10.0

# Added to the deadline when a timeout is declared from outside the parser, so the parser's
# strictly-greater-than check sees the deadline as passed even if the two clocks differ by a hair.
_DEADLINE_EPS_S = 1e-6


def make_prompt(prompt_tokens: int) -> str:
    """Approximate a prompt of ``prompt_tokens`` tokens with repeated filler.

    Roughly 0.75 words per token is a common English rule of thumb, so we repeat the
    filler until the word count lands near the target. This is deliberately
    approximate; see the module docstring.
    """
    target_words = max(4, int(prompt_tokens * 0.75))
    words: list[str] = []
    while len(words) < target_words:
        words.extend(_FILLER.split())
    return " ".join(words[:target_words])


@dataclass
class RequestSpec:
    """What one request asks for, and how long it is allowed to take.

    ``deadline_s`` defaults to 60 s: three times the 20 s end-to-end bound in
    ``loadtest/slo.yaml``. FACTS section 5 requires the censoring deadline to exceed every
    latency bound it censors against. A deadline equal to the bound would turn "slow" into
    "timed out" and make the p99 a lower bound at the bound itself; 60 s lets a request that
    misses the 20 s bound finish and be measured, while a stalled one still frees its slot long
    before the starter's 120 s.
    """

    base_url: str
    api_key: str | None
    model: str
    prompt_tokens: int
    output_tokens: int
    timeout_s: float = 120.0  # httpx per-operation timeout, not a deadline
    deadline_s: float = 60.0  # whole-request deadline, send to last byte
    expect_length_stop: bool = False  # finish_reason=length is intended (fixed-length workload)
    continuous_usage_stats: bool = True  # ask for per-chunk token counts (needed under MTP)

    @property
    def requested_max_tokens(self) -> int:
        return self.output_tokens


class _Exchange:
    """What the inner coroutine learned, so the caller can score it if it is cut short."""

    def __init__(self, parser: StreamParser) -> None:
        self.parser = parser
        self.status = 0  # HTTP status once headers arrive; 0 while there is no response
        self.http_error: StreamResult | None = None


def _timeout(spec: RequestSpec) -> httpx.Timeout:
    """Per-operation httpx timeouts: ``timeout_s`` for connect, read and write; a short pool wait."""
    return httpx.Timeout(spec.timeout_s, pool=min(_POOL_WAIT_S, spec.timeout_s))


def client_limits(concurrency: int) -> httpx.Limits:
    """Pool limits that cover ``concurrency`` in-flight requests, with some slack.

    ``max_connections`` is at least the run's concurrency and never below httpx's default of
    100; keep-alive covers the same count so a level does not reconnect on every request.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")
    size = max(concurrency, _POOL_FLOOR) + _POOL_SLACK
    return httpx.Limits(max_connections=size, max_keepalive_connections=size)


def _payload(spec: RequestSpec) -> dict[str, object]:
    return {
        "model": spec.model,
        "messages": [{"role": "user", "content": make_prompt(spec.prompt_tokens)}],
        "max_tokens": spec.requested_max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {
            "include_usage": True,
            "continuous_usage_stats": spec.continuous_usage_stats,
        },
    }


async def _exchange(
    client: httpx.AsyncClient, spec: RequestSpec, ex: _Exchange, started: float
) -> None:
    headers = {"Accept": "text/event-stream"}
    if spec.api_key:
        headers["Authorization"] = f"Bearer {spec.api_key}"
    url = spec.base_url.rstrip("/") + "/chat/completions"
    async with client.stream(
        "POST",
        url,
        json=_payload(spec),
        headers=headers,
        timeout=_timeout(spec),
    ) as resp:
        ex.status = resp.status_code
        if resp.status_code >= 300:
            body = await resp.aread()
            ex.http_error = classify_http_error(
                resp.status_code, body, started_at=started, now=time.perf_counter()
            )
            return
        async for chunk in resp.aiter_bytes():
            ex.parser.feed(chunk, time.perf_counter())


def _client_error(error_type: str, started: float) -> StreamResult:
    """An ``error`` that is the client's or the network's doing, at the real elapsed time."""
    return StreamResult(
        outcome=Outcome.ERROR, error_type=error_type, elapsed_s=time.perf_counter() - started
    )


async def one_request(
    client: httpx.AsyncClient, spec: RequestSpec, *, run_start: float | None = None
) -> RequestRecord:
    """Send one streaming request and score it.

    ``run_start`` is a ``time.perf_counter()`` reading; ``sent_at`` on the record is the send
    time in seconds after it, which is what the measurement window uses. Left as None the
    record's ``sent_at`` stays unset (always inside any window), as in the starter client.
    """
    started = time.perf_counter()
    parser = StreamParser(
        started_at=started,
        deadline_s=spec.deadline_s,
        expect_length_stop=spec.expect_length_stop,
        requested_max_tokens=spec.requested_max_tokens,
    )
    ex = _Exchange(parser)
    declared_timeout = started + spec.deadline_s + _DEADLINE_EPS_S
    try:
        await asyncio.wait_for(_exchange(client, spec, ex, started), timeout=spec.deadline_s)
        result = ex.http_error or parser.finish(time.perf_counter())
    except asyncio.TimeoutError:
        result = parser.finish(max(time.perf_counter(), declared_timeout))
    except httpx.PoolTimeout:
        # Client-side saturation: no connection was free. That is the load generator's limit,
        # not a slow service, so it must not be censored in as a service timeout.
        result = _client_error("pool_timeout", started)
    except httpx.ConnectTimeout:
        result = _client_error("connect_timeout", started)
    except httpx.WriteTimeout:
        result = _client_error("write_timeout", started)
    except httpx.TimeoutException:
        # What is left is a read stall (and httpx's own whole-operation timeouts): no bytes for
        # ``timeout_s``. A timeout, recorded at the real time it took.
        result = replace(
            parser.finish(time.perf_counter(), timed_out=True), error_type="read_timeout"
        )
    except httpx.ConnectError:
        result = _client_error("connect_error", started)
    except httpx.HTTPError:
        # A reset or protocol error. With no bytes it is an error; with some it is a cut stream
        # (the parser decides); either way the cause is a transport failure.
        result = parser.finish(time.perf_counter(), eof=False)
        if result.error_type is None:
            result = replace(result, error_type="transport_error")
    result = replace(result, http_status=ex.status)
    sent_at = 0.0 if run_start is None else started - run_start
    record = RequestRecord.from_stream_result(result, sent_at=sent_at)
    if run_start is None:
        record.sent_at = None
    return record


async def run_level(
    spec: RequestSpec,
    *,
    concurrency: int,
    num_requests: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[RequestRecord], float]:
    """Fire ``num_requests`` at a fixed ``concurrency`` and return records + wall time.

    A semaphore holds the number of in-flight requests at ``concurrency``. The wall time spans
    from the first request dispatched to the last one finished, which is what the throughput
    rates in ``summarize`` divide by. Records come back in send order, each with ``sent_at``
    in seconds after the level started. ``transport`` is for tests (an in-process app or a
    mock); leave it None to use the network.
    """
    sem = asyncio.Semaphore(concurrency)
    limits = client_limits(concurrency)
    timeout = _timeout(spec)

    async with httpx.AsyncClient(limits=limits, timeout=timeout, transport=transport) as client:
        start = time.perf_counter()

        async def worker() -> RequestRecord:
            async with sem:
                sent_at = time.perf_counter() - start
                try:
                    return await one_request(client, spec, run_start=start)
                except Exception as exc:  # retained as a failure, never lost with the level
                    return RequestRecord(
                        ttft_s=None,
                        e2e_s=None,
                        output_tokens=0,
                        status=0,
                        outcome=Outcome.ERROR.value,
                        error_type=type(exc).__name__,
                        sent_at=sent_at,
                    )

        records = list(await asyncio.gather(*(worker() for _ in range(num_requests))))
        duration = time.perf_counter() - start

    records.sort(key=lambda r: r.sent_at if r.sent_at is not None else 0.0)
    return records, duration
