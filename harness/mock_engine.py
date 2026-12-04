#!/usr/bin/env python3
"""A tiny OpenAI-compatible streaming stub, for wiring only.

This exists so a student can run the gateway and the harness end to end on a laptop
without a GPU: it speaks the same ``/v1/chat/completions`` streaming shape vLLM does,
so the gateway forwards to it and the harness measures it. It is emphatically **not**
GLM-5.2 and its latency is **not** a serving benchmark. It streams a fixed number of
throwaway tokens with a small, configurable per-token delay so you can watch TTFT,
ITL, admission control, and the goodput curve behave. Any number the harness reports
against this stub describes the stub, and the harness output labels the target URL so
that is never confused with a model measurement.

Run it with ``python -m harness.mock_engine --port 8000``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="mock-engine (wiring stub, not GLM-5.2)")

# Latency knobs. These shape the stub's timing so the load test has something to
# measure; they say nothing about a real model.
PREFILL_DELAY_S = 0.05  # stand-in for time-to-first-token work
PER_TOKEN_DELAY_S = 0.01  # stand-in for decode inter-token latency


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict:
    return {"object": "list", "data": [{"id": "mock-engine", "object": "model"}]}


def _chunk(completion_id: str, model: str, content: str | None, finish: str | None) -> str:
    delta = {}
    if content is not None:
        delta["content"] = content
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = str(body.get("model") or "mock-engine")
    max_tokens = int(body.get("max_tokens") or 64)
    stream = bool(body.get("stream", False))
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    await asyncio.sleep(PREFILL_DELAY_S)

    if not stream:
        text = " ".join(f"tok{i}" for i in range(max_tokens))
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": max_tokens,
                    "total_tokens": max_tokens,
                },
            }
        )

    async def gen():
        yield _chunk(completion_id, model, "", None)  # role/open frame
        for i in range(max_tokens):
            await asyncio.sleep(PER_TOKEN_DELAY_S)
            yield _chunk(completion_id, model, f"tok{i} ", None)
        yield _chunk(completion_id, model, None, "length")
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
