"""An async, OpenAI-compatible streaming load client.

It sends chat requests at a chosen concurrency, streams each response over SSE, and
records the numbers the SLO is scored on: time to first token, inter-token latency,
end-to-end latency, output token count, and the outcome (completed, shed with a 429,
or failed). It is a smaller, dependency-light alternative to GuideLLM for driving the
same endpoint; GuideLLM stays the reference for a full production sweep, and
``loadtest/scenarios.md`` explains where each is the better tool.

Two honesty notes:

- The prompt is padded to roughly the requested token count with filler text. It is
  an approximation of a 512-token prompt, not a tokenizer-exact one; GuideLLM uses a
  real tokenized dataset when that precision matters. The latency it measures is
  real regardless.
- Output tokens are counted as streamed content deltas. vLLM streams one token per
  delta, so this is close, but it is a measured proxy, not the engine's own count.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from .metrics import RequestRecord

_FILLER = (
    "Summarise the trade-offs a serving team weighs when it chooses a concurrency "
    "ceiling for a large language model under a latency service level objective. "
)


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
    base_url: str
    api_key: str | None
    model: str
    prompt_tokens: int
    output_tokens: int
    timeout_s: float = 120.0


async def one_request(client: httpx.AsyncClient, spec: RequestSpec) -> RequestRecord:
    """Send one streaming request and measure it."""
    payload = {
        "model": spec.model,
        "messages": [{"role": "user", "content": make_prompt(spec.prompt_tokens)}],
        "max_tokens": spec.output_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    headers = {"Accept": "text/event-stream"}
    if spec.api_key:
        headers["Authorization"] = f"Bearer {spec.api_key}"

    url = spec.base_url.rstrip("/") + "/chat/completions"
    start = time.perf_counter()
    first_at: float | None = None
    last_at: float | None = None
    itl: list[float] = []
    output_tokens = 0

    try:
        async with client.stream(
            "POST", url, json=payload, headers=headers, timeout=spec.timeout_s
        ) as resp:
            if resp.status_code == 429:
                await resp.aread()
                return RequestRecord(
                    ttft_s=None,
                    e2e_s=None,
                    output_tokens=0,
                    status=429,
                    success=False,
                    shed=True,
                )
            if resp.status_code >= 400:
                await resp.aread()
                return RequestRecord(
                    ttft_s=None,
                    e2e_s=None,
                    output_tokens=0,
                    status=resp.status_code,
                    success=False,
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = _content_delta(event)
                if not delta:
                    continue
                if first_at is None:
                    first_at = now
                else:
                    itl.append(now - (last_at if last_at is not None else now))
                last_at = now
                output_tokens += 1
    except (httpx.HTTPError, asyncio.TimeoutError):
        return RequestRecord(
            ttft_s=None,
            e2e_s=None,
            output_tokens=output_tokens,
            status=0,
            success=False,
        )

    end = time.perf_counter()
    if first_at is None:
        # Connected, returned 200, but streamed no content. Treat as a failure.
        return RequestRecord(
            ttft_s=None,
            e2e_s=None,
            output_tokens=0,
            status=200,
            success=False,
        )
    return RequestRecord(
        ttft_s=first_at - start,
        e2e_s=end - start,
        output_tokens=output_tokens,
        status=200,
        success=True,
        itl_samples=itl,
    )


def _content_delta(event: dict) -> str:
    """Pull the streamed text out of one OpenAI chunk, if any."""
    try:
        choice = event["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    delta = choice.get("delta") or {}
    return delta.get("content") or ""


async def run_level(
    spec: RequestSpec,
    *,
    concurrency: int,
    num_requests: int,
) -> tuple[list[RequestRecord], float]:
    """Fire ``num_requests`` at a fixed ``concurrency`` and return records + wall time.

    A semaphore holds the number of in-flight requests at ``concurrency``. The wall
    time spans from the first request dispatched to the last one finished, which is
    what the throughput rates in ``summarize`` divide by.
    """
    sem = asyncio.Semaphore(concurrency)
    records: list[RequestRecord] = []

    async with httpx.AsyncClient() as client:

        async def worker() -> None:
            async with sem:
                rec = await one_request(client, spec)
                records.append(rec)

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(num_requests)))
        duration = time.perf_counter() - start

    return records, duration
