#!/usr/bin/env python3
"""Liveness and readiness probes for the vLLM engine.

Kubernetes needs two different checks. Liveness answers "is the process alive"; a
failing liveness restarts the pod. Readiness answers "can it serve a real request";
a failing readiness pulls the pod out of the load-balancer rotation without killing
it. For an LLM engine the distinction matters, because a pod can be alive and loading
weights for minutes before it can serve, and restarting it during that window only
resets the clock.

- ``--live`` hits the engine's ``/health`` and passes if it answers.
- ``--ready`` also asks for a one-token generation, which fails while the model is
  still loading and passes once it can actually decode.

Exit code 0 means healthy, 1 means not. The engine URL is read from the
environment; no secret is embedded here.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx

ENGINE_URL = os.environ.get("ENGINE_URL", "http://localhost:8000")
MODEL_ID = os.environ.get("MODEL_ID", "zai-org/GLM-5.2")


def check_live(timeout: float) -> bool:
    try:
        resp = httpx.get(f"{ENGINE_URL}/health", timeout=timeout)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def check_ready(timeout: float) -> bool:
    """Ask for one token. Succeeds only once the model can decode."""
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    try:
        resp = httpx.post(f"{ENGINE_URL}/v1/chat/completions", json=payload, timeout=timeout)
    except httpx.HTTPError:
        return False
    if resp.status_code != 200:
        return False
    body = resp.json()
    return bool(body.get("choices"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true", help="liveness: engine answers /health")
    group.add_argument(
        "--ready", action="store_true", help="readiness: engine can decode one token"
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    ok = check_live(args.timeout) if args.live else check_ready(args.timeout)
    print("ok" if ok else "not-ready", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
