"""Loader for the SSE fixtures under ``tests/fixtures/sse/``.

Two directories are understood: ``synthetic/`` (hand-built, no engine involved) and ``real/``
(engine transcripts that arrive in WP-09, each stamped with the image digest that produced it).
``real/`` may not exist yet, in which case it simply yields no cases.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness import protocol

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "sse"
SYNTHETIC_DIR = FIXTURE_ROOT / "synthetic"
REAL_DIR = FIXTURE_ROOT / "real"

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class SseCase:
    """One fixture: raw bytes, how they arrived, how to score them and what to expect."""

    name: str
    source: str  # "synthetic" or "real"
    path: Path
    kind: str  # "sse" (streaming body) or "http" (a complete HTTP error response)
    raw: bytes
    timing: dict[str, Any] | None
    params: dict[str, Any]
    expected: dict[str, Any]
    description: str
    image_digest: str | None


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def load_cases(directory: Path, *, source: str) -> list[SseCase]:
    """Load every case in ``directory``; a missing directory yields an empty list."""
    if source not in ("synthetic", "real"):
        raise ValueError(f"unknown fixture source {source!r}")
    if not directory.is_dir():
        return []
    cases: list[SseCase] = []
    for expected_path in sorted(directory.glob("*.expected.json")):
        name = expected_path.name.removesuffix(".expected.json")
        sse_path = directory / f"{name}.sse"
        http_path = directory / f"{name}.http"
        if sse_path.exists() == http_path.exists():
            raise ValueError(f"{name}: need exactly one of {name}.sse and {name}.http")
        kind = "sse" if sse_path.exists() else "http"
        meta = _read_json(expected_path)
        digest = meta.get("image_digest")
        if source == "real":
            if not isinstance(digest, str) or not DIGEST_RE.match(digest):
                raise ValueError(
                    f"{name}: a real fixture needs an image_digest stamp (sha256:<64 hex>)"
                )
        elif digest is not None or meta.get("synthetic") is not True:
            raise ValueError(f"{name}: a synthetic fixture must set synthetic=true and no digest")
        timing_path = directory / f"{name}.timing.json"
        cases.append(
            SseCase(
                name=name,
                source=source,
                path=sse_path if kind == "sse" else http_path,
                kind=kind,
                raw=(sse_path if kind == "sse" else http_path).read_bytes(),
                timing=_read_json(timing_path) if timing_path.exists() else None,
                params=dict(meta.get("params") or {}),
                expected=dict(meta["expected"]),
                description=str(meta.get("description", "")),
                image_digest=digest if isinstance(digest, str) else None,
            )
        )
    return cases


def synthetic_cases() -> list[SseCase]:
    return load_cases(SYNTHETIC_DIR, source="synthetic")


def real_cases() -> list[SseCase]:
    return load_cases(REAL_DIR, source="real")


def all_cases() -> list[SseCase]:
    return synthetic_cases() + real_cases()


def run_case(case: SseCase) -> protocol.StreamResult:
    """Score a case the way the CLI does (the replay path, not a private shortcut)."""
    if case.kind == "http":
        status, body = protocol.parse_http_response(case.raw)
        return protocol.classify_http_error(status, body, started_at=0.0, now=0.01)
    return protocol.replay(case.raw, case.timing, **case.params)
