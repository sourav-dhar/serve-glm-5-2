"""SSE stream state machine and outcome taxonomy (WP-04).

Turns the bytes of one streaming chat-completions response, with their arrival times, into one
``StreamResult``: exactly one ``Outcome``, the finish reason, three TTFT variants, token counts
reconciled against the engine's usage, and inter-chunk / inter-token latency samples. The module
is pure: no I/O, no clock of its own (every method takes ``now``), so a stream replays
deterministically. ``python -m harness.protocol --replay <file.sse>`` scores a saved body.

Honesty notes (FACTS section 5):

- The tests and fixtures behind this module are **synthetic**: hand-built frames, not engine
  output (``tests/fixtures/sse/synthetic/``). Real engine transcripts, stamped with the image
  digest that produced them, arrive in WP-09 under ``tests/fixtures/sse/real/``. Until then the
  parser is tolerant by design (it never raises, it counts what it cannot read), not verified
  against a real server.
- A streamed delta is **not** one token. Under multi-token prediction (MTP) one chunk can carry
  several. Per-chunk token counts are taken from the cumulative ``usage.completion_tokens`` of
  ``continuous_usage_stats`` when every token-carrying chunk has it. Without it the parser falls
  back to one token per delta (an estimate, flagged by ``continuous_usage=False``) and reports the
  difference to the final usage count in ``token_discrepancy``.

Design decisions a reviewer should know:

- **Frames.** Each ``data:`` line is one frame (OpenAI-style streams never split a payload over
  lines). Lines end in CRLF, LF or CR. A line counts at the arrival time of the chunk that
  completes it, so any split of the same bytes gives the same result. Comment lines (``:``),
  blank lines and ``event:``/``id:``/``retry:`` lines are ignored; any other line, invalid JSON, or
  JSON that is not an object counts in ``n_malformed_frames``. Frames after ``[DONE]`` are ignored.
- **Which tokens.** Choice index 0 only. A delta counts if it has non-empty ``content``, a
  non-empty ``tool_calls`` list, or non-empty ``reasoning_content`` / ``reasoning``. Role-only and
  empty frames are not tokens. Reasoning tokens are chunks with reasoning and no visible part; a
  chunk with both (the phase boundary) counts as visible. ``visible_tokens`` therefore includes tool
  calls.
- **ITL estimator.** Per-token inter-token latency exists only when per-chunk counts exist
  (``continuous_usage``). For every token-carrying chunk after the first, the gap to the previous
  token-carrying chunk is divided by that chunk's token count and the quotient is repeated once per
  token. So ``len(itl_samples_s) == client_tokens - chunk_tokens[0]``, and percentiles over the
  samples are token-weighted.
- **Timeout.** ``deadline_s`` is a whole-request deadline measured from ``started_at`` against
  ``now``, checked on every ``feed`` and in ``finish``. A chunk arriving strictly after it is
  discarded and latches the timeout, however steadily tokens had been trickling in. At timeout the
  fields describe what arrived in time; censoring the latency is the caller's job.
- **429.** ``service_overloaded`` is ``shed``; ``rate_limit_exceeded`` is ``rate_limited``. Any
  other 429 (unknown type, unparseable body) is ``shed``, on purpose: a quota hit by one tenant is
  excluded from the service's availability alert, so an unlabelled 429 must not hide there.
- **Missing ``[DONE]``** is ``upstream_truncated`` even when a finish reason was seen. A transport
  failure with no bytes received at all (``eof=False``) is ``error`` (``transport_error``); with
  some bytes it is a cut stream, ``upstream_truncated``.
- **End-to-end latency.** ``e2e_s`` is the send to the last token-carrying chunk (FACTS section 5).
  The time after that chunk until the terminal frames (finish, usage, ``[DONE]``) or the close
  is not in ``e2e_s``; it is in ``elapsed_s``.
- **Fixed-length workloads** (``expect_length_stop``). The no-visible-answer exception is for
  finish ``length`` at the requested count only. Under the flag, finish ``length`` is ``ok`` when
  the token count (usage if present, else the client count) reaches ``requested_max_tokens`` (or
  that is unknown), else ``length_truncated``. A normal finish (``stop``, ``tool_calls``,
  ``function_call``) with zero tokens is ``empty_visible_answer``; one that stops short of a known
  requested count is ``length_truncated`` (the label is reused: "stopped short of the fixed
  length"); one at or above it is ``ok`` only with a visible answer (a tool call counts as one),
  else ``empty_visible_answer``, so the exception never extends to a non-``length`` finish. If the
  requested count is unknown, visible tokens are required, as without the flag. A ``length`` finish
  with zero tokens and an unknown requested count is ``ok`` (FACTS allows a length finish without
  visible content) but such a record has no first token and so no TTFT: it can never be good.
- **Error frames.** A frame's ``error`` is an error when it is ``true`` or a non-empty string or
  object (the gateway's rule); ``false``, ``""``, ``null``, ``{}``, ``0`` and ``[]`` are not. vLLM's unwrapped error object
  (``{"object": "error", "message": ..., "type": ...}``, no ``error`` key) is an error too, typed
  by its ``type``.
- **Never raises, stays cheap.** The line scan resumes where the previous feed stopped, so work is
  linear in the bytes fed. A pending line without a terminator is capped at ``max_line_bytes``
  (``MAX_LINE_BYTES``, 1 MiB): beyond it the line is discarded, counted once in
  ``n_malformed_frames``, and the parser keeps dropping bytes until the next line terminator. A
  line is over the cap by its length alone, so the rule does not depend on how the bytes were
  chunked.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class Outcome(str, Enum):
    """What happened to one request. Exactly one per request (FACTS section 5)."""

    OK = "ok"
    LENGTH_TRUNCATED = "length_truncated"
    UPSTREAM_TRUNCATED = "upstream_truncated"
    EMPTY_VISIBLE_ANSWER = "empty_visible_answer"
    ERROR = "error"
    TIMEOUT = "timeout"
    SHED = "shed"
    RATE_LIMITED = "rate_limited"


@dataclass(frozen=True)
class StreamResult:
    """The scored result of one request. Times are seconds from the send time."""

    outcome: Outcome
    finish_reason: str | None = None
    http_status: int = 200
    error_type: str | None = None
    ttft_first_s: float | None = None
    ttft_reasoning_s: float | None = None
    ttft_visible_s: float | None = None
    e2e_s: float | None = None
    inter_chunk_s: tuple[float, ...] = ()
    itl_samples_s: tuple[float, ...] = ()
    client_tokens: int = 0
    reasoning_tokens: int = 0
    visible_tokens: int = 0
    usage_completion_tokens: int | None = None
    usage_reasoning_tokens: int | None = None
    token_discrepancy: int | None = None
    usage_missing: bool = True
    saw_done: bool = False
    n_chunks: int = 0
    n_malformed_frames: int = 0
    # Beyond the core fields: what the metrics need to tell an estimate from a count.
    continuous_usage: bool = False
    chunk_times_s: tuple[float, ...] = ()
    chunk_tokens: tuple[int, ...] = ()
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dict (the outcome as its string value, tuples left as tuples)."""
        d = asdict(self)
        d["outcome"] = self.outcome.value
        return d


@dataclass
class _Chunk:
    """One token-carrying frame."""

    t: float
    reasoning: bool
    visible: bool
    cum: int | None  # cumulative usage.completion_tokens on this frame, if any


MAX_LINE_BYTES = 1 << 20  # longest line the parser will hold or parse (see the module docstring)

_LINE_END = re.compile(rb"\r\n|\n|\r")
_NORMAL_FINISH = frozenset({"stop", "tool_calls", "function_call"})
_FIELDS = frozenset({b"event", b"id", b"retry"})


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _non_empty(x: Any) -> bool:
    return isinstance(x, (str, list)) and len(x) > 0


def _choice_zero(choices: Any) -> dict[str, Any] | None:
    if not isinstance(choices, list):
        return None
    for pos, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        index = choice.get("index", pos)
        if _is_int(index) and index == 0:
            return choice
    return None


def _delta_kinds(choice: dict[str, Any]) -> tuple[bool, bool]:
    """(has a reasoning token, has a visible token) for one choice."""
    delta = choice.get("delta")
    if isinstance(delta, dict):
        reasoning = _non_empty(delta.get("reasoning_content")) or _non_empty(delta.get("reasoning"))
        visible = _non_empty(delta.get("content")) or _non_empty(delta.get("tool_calls"))
        return reasoning, visible
    if "delta" not in choice:  # completions-style stream
        return False, _non_empty(choice.get("text"))
    return False, False


def _error_type_of(err: Any) -> str | None:
    if isinstance(err, dict):
        kind = err.get("type")
        if isinstance(kind, str) and kind:
            return kind
    return None


def _is_error_value(err: Any) -> bool:
    """A frame's ``error`` member counts when it is ``true`` or a non-empty string or object.

    The gateway applies the same rule, so the harness and the gateway agree on what an error
    frame is.
    """
    if err is True:
        return True
    return isinstance(err, (str, dict)) and len(err) > 0


def _frame_error(obj: dict[str, Any]) -> tuple[bool, str | None]:
    """(is this frame an error, its type): the ``error`` member, or vLLM's unwrapped object."""
    err = obj.get("error")
    if _is_error_value(err):
        return True, _error_type_of(err)
    if obj.get("object") == "error":
        return True, _error_type_of(obj)
    return False, None


class StreamParser:
    """Feed it the raw bytes of one response as they arrive; ``finish`` returns the result."""

    def __init__(
        self,
        *,
        started_at: float,
        deadline_s: float | None = None,
        expect_length_stop: bool = False,
        requested_max_tokens: int | None = None,
        max_line_bytes: int = MAX_LINE_BYTES,
    ) -> None:
        self._started_at = started_at
        self._deadline_s = deadline_s
        self._expect_length_stop = expect_length_stop
        self._requested_max_tokens = requested_max_tokens
        self._max_line = max_line_bytes
        self._buf = bytearray()
        self._scan = 0  # no line terminator lies in self._buf[: self._scan]
        self._skipping = False  # dropping the rest of an over-long line
        self._chunks: list[_Chunk] = []
        self._last_now = started_at
        self._cur_rel: float  # set by feed/finish before every drain; never read before
        self._timed_out = False
        self._saw_done = False
        self._finish_reason: str | None = None
        self._has_error = False
        self._error_type: str | None  # set together with _has_error; read only when it is True
        self._usage_completion: int | None = None
        self._usage_reasoning: int | None = None
        self._n_frames = 0
        self._malformed = 0
        self._bytes_seen = 0
        self._result: StreamResult | None = None

    # -- input -------------------------------------------------------------------------------

    def feed(self, data: bytes, now: float) -> None:
        """Add bytes that arrived at time ``now``. Never raises, whatever the bytes are."""
        if self._result is not None or self._timed_out or self._saw_done:
            return
        t = self._clamp(now)
        if self._deadline_hit(t):
            self._timed_out = True
            self._buf.clear()
            return
        self._bytes_seen += len(data)
        self._buf += data
        self._cur_rel = t - self._started_at
        self._drain(final=False)

    def finish(self, now: float, *, eof: bool = True, timed_out: bool = False) -> StreamResult:
        """Close the stream at ``now`` and return the result (idempotent).

        ``eof`` is False when the transport raised or disconnected instead of closing cleanly.
        ``timed_out`` declares a timeout the whole-request deadline did not see (a read stall the
        transport gave up on): the result is ``timeout`` with the real elapsed time, unless the
        stream already ended with ``[DONE]``.
        """
        if self._result is not None:
            return self._result
        t = self._clamp(now)
        if not self._timed_out and not self._saw_done:
            if timed_out or self._deadline_hit(t):
                self._timed_out = True
            else:
                self._cur_rel = t - self._started_at
                self._drain(final=True)
        self._result = self._build(elapsed=t - self._started_at, eof=eof)
        return self._result

    # -- clock -------------------------------------------------------------------------------

    def _clamp(self, now: float) -> float:
        self._last_now = max(now, self._last_now)
        return self._last_now

    def _deadline_hit(self, t: float) -> bool:
        return self._deadline_s is not None and (t - self._started_at) > self._deadline_s

    # -- bytes to lines to frames ------------------------------------------------------------

    def _drain(self, *, final: bool) -> None:
        buf = self._buf
        line_start = 0
        scan = self._scan
        while not self._saw_done:
            m = _LINE_END.search(buf, scan)
            if m is None:
                break
            if self._skipping:  # the end of an over-long line that was already counted
                self._skipping = False
            elif m.start() - line_start > self._max_line:
                self._malformed += 1
            else:
                self._line(bytes(buf[line_start : m.start()]))
            line_start = scan = m.end()
        rest = len(buf) - line_start
        if self._saw_done or self._skipping:
            buf.clear()
        elif final:  # what is left is at most the cap: feed() discards anything longer
            self._line(bytes(buf[line_start:]))
            buf.clear()
        elif rest > self._max_line:
            self._malformed += 1
            self._skipping = True
            buf.clear()
        else:
            del buf[:line_start]
        self._scan = len(buf)

    def _line(self, line: bytes) -> None:
        if self._saw_done or not line.strip() or line.startswith(b":"):
            return
        name, _, value = line.partition(b":")
        if name == b"data":
            self._data(value)  # the optional space after the colon is stripped with the payload
        elif name not in _FIELDS:
            self._malformed += 1

    def _data(self, value: bytes) -> None:
        payload = value.strip()
        if not payload:
            return
        if payload == b"[DONE]":
            self._saw_done = True
            return
        try:
            obj = json.loads(payload.decode("utf-8", "replace"))
        except (ValueError, RecursionError):
            self._malformed += 1
            return
        if not isinstance(obj, dict):
            self._malformed += 1
            return
        self._frame(obj)

    def _frame(self, obj: dict[str, Any]) -> None:
        self._n_frames += 1
        is_error, error_type = _frame_error(obj)
        if is_error and not self._has_error:
            self._has_error = True
            self._error_type = error_type
        cum: int | None = None
        usage = obj.get("usage")
        if isinstance(usage, dict):
            completion = usage.get("completion_tokens")
            if _is_int(completion):
                cum = completion
                self._usage_completion = completion
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict) and _is_int(details.get("reasoning_tokens")):
                self._usage_reasoning = details["reasoning_tokens"]
        choice = _choice_zero(obj.get("choices"))
        if choice is None:
            return
        reason = choice.get("finish_reason")
        if isinstance(reason, str) and reason:
            self._finish_reason = reason
        reasoning, visible = _delta_kinds(choice)
        if reasoning or visible:
            self._chunks.append(_Chunk(self._cur_rel, reasoning, visible, cum))

    # -- result ------------------------------------------------------------------------------

    def _chunk_token_counts(self) -> tuple[tuple[int, ...], bool]:
        chunks = self._chunks
        if chunks and all(c.cum is not None for c in chunks):
            counts: list[int] = []
            seen = 0
            for c in chunks:
                assert c.cum is not None
                counts.append(max(c.cum - seen, 1))
                seen = max(seen, c.cum)
            return tuple(counts), True
        return (1,) * len(chunks), False

    def _classify(self, *, eof: bool, visible_tokens: int) -> tuple[Outcome, str | None]:
        if self._timed_out:
            return Outcome.TIMEOUT, None
        if self._has_error:
            if self._error_type == "upstream_truncated":
                return Outcome.UPSTREAM_TRUNCATED, self._error_type
            return Outcome.ERROR, self._error_type or "error"
        if not self._saw_done:
            if not eof and self._bytes_seen == 0:
                return Outcome.ERROR, "transport_error"
            return Outcome.UPSTREAM_TRUNCATED, None
        reason = self._finish_reason
        if reason is None:
            return Outcome.UPSTREAM_TRUNCATED, None
        if reason == "length":
            if not self._expect_length_stop:
                return Outcome.LENGTH_TRUNCATED, None
            requested = self._requested_max_tokens
            usage = self._usage_completion
            got = usage if usage is not None else sum(self._chunk_token_counts()[0])
            if requested is not None and got < requested:
                return Outcome.LENGTH_TRUNCATED, None  # capped before the requested count
            return Outcome.OK, None
        if reason in _NORMAL_FINISH:
            return self._classify_normal_finish(visible_tokens)
        return Outcome.ERROR, f"finish_{reason}"

    def _classify_normal_finish(self, visible_tokens: int) -> tuple[Outcome, str | None]:
        """A stop-like finish. Under the fixed-length flag the requested count decides."""
        requested = self._requested_max_tokens
        if self._expect_length_stop and requested is not None:
            usage = self._usage_completion
            tokens = usage if usage is not None else sum(self._chunk_token_counts()[0])
            if tokens == 0:
                return Outcome.EMPTY_VISIBLE_ANSWER, None
            if tokens < requested:
                return Outcome.LENGTH_TRUNCATED, None  # stopped short of the fixed length
            # At or above the count: the no-visible-answer exception is for finish ``length``
            # only, so a normal finish still needs a visible answer (a tool call is visible).
        if visible_tokens == 0:
            return Outcome.EMPTY_VISIBLE_ANSWER, None
        return Outcome.OK, None

    def _build(self, *, elapsed: float, eof: bool) -> StreamResult:
        chunks = self._chunks
        times = tuple(c.t for c in chunks)
        counts, continuous = self._chunk_token_counts()
        reasoning_tokens = sum(
            n for c, n in zip(chunks, counts, strict=True) if c.reasoning and not c.visible
        )
        client_tokens = sum(counts)
        visible_tokens = client_tokens - reasoning_tokens
        gaps = tuple(b - a for a, b in zip(times, times[1:], strict=False))
        itl: list[float] = []
        if continuous:
            for gap, n in zip(gaps, counts[1:], strict=True):
                itl.extend([gap / n] * n)
        outcome, error_type = self._classify(eof=eof, visible_tokens=visible_tokens)
        usage = self._usage_completion
        return StreamResult(
            outcome=outcome,
            finish_reason=self._finish_reason,
            error_type=error_type,
            ttft_first_s=times[0] if chunks else None,
            ttft_reasoning_s=next((c.t for c in chunks if c.reasoning), None),
            ttft_visible_s=next((c.t for c in chunks if c.visible), None),
            e2e_s=times[-1] if chunks else None,
            inter_chunk_s=gaps,
            itl_samples_s=tuple(itl),
            client_tokens=client_tokens,
            reasoning_tokens=reasoning_tokens,
            visible_tokens=visible_tokens,
            usage_completion_tokens=usage,
            usage_reasoning_tokens=self._usage_reasoning,
            token_discrepancy=None if usage is None else usage - client_tokens,
            usage_missing=usage is None,
            saw_done=self._saw_done,
            n_chunks=self._n_frames,
            n_malformed_frames=self._malformed,
            continuous_usage=continuous,
            chunk_times_s=times,
            chunk_tokens=counts,
            elapsed_s=max(elapsed, 0.0),
        )


def classify_http_error(status: int, body: bytes, *, started_at: float, now: float) -> StreamResult:
    """Score a response that was an HTTP error instead of a stream.

    429 is ``shed`` unless the body says ``rate_limit_exceeded`` (see the module docstring for why
    an unknown or unparseable 429 is shed). Every other status, 5xx included, is ``error``.
    """
    error_type: str | None = None
    try:
        parsed = json.loads(body.decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        parsed = None
    if isinstance(parsed, dict):
        error_type = _error_type_of(parsed.get("error"))
        if error_type is None and isinstance(parsed.get("type"), str):
            error_type = parsed["type"] or None
    if status == 429:
        outcome = Outcome.RATE_LIMITED if error_type == "rate_limit_exceeded" else Outcome.SHED
    else:
        outcome = Outcome.ERROR
        error_type = error_type or f"http_{status}"
    return StreamResult(
        outcome=outcome,
        http_status=status,
        error_type=error_type,
        elapsed_s=max(now - started_at, 0.0),
    )


def parse_stream(
    chunks: Iterable[tuple[float, bytes]],
    *,
    started_at: float,
    deadline_s: float | None = None,
    expect_length_stop: bool = False,
    requested_max_tokens: int | None = None,
    end_s: float | None = None,
    eof: bool = True,
) -> StreamResult:
    """Feed timestamped chunks and finish at ``end_s`` (default: the last chunk's time)."""
    parser = StreamParser(
        started_at=started_at,
        deadline_s=deadline_s,
        expect_length_stop=expect_length_stop,
        requested_max_tokens=requested_max_tokens,
    )
    last = started_at
    for when, data in chunks:
        parser.feed(data, when)
        last = max(last, when)
    return parser.finish(last if end_s is None else end_s, eof=eof)


# ---- replaying saved bodies (fixtures, the CLI) ------------------------------------------------


@dataclass(frozen=True)
class ReplaySchedule:
    """Chunks of a saved body with arrival times in seconds after the send."""

    chunks: tuple[tuple[float, bytes], ...]
    finish_t: float | None
    eof: bool


def _iter_lines(body: bytes) -> Iterator[tuple[int, int, int]]:
    """(start, end, next_start) of each line, ending in CRLF, LF, CR or the end of the body."""
    pos = 0
    for m in _LINE_END.finditer(body):
        yield pos, m.start(), m.end()
        pos = m.end()
    if pos < len(body):
        yield pos, len(body), len(body)


def _split_events(body: bytes) -> list[bytes]:
    """Cut a body after each run of blank lines that follows content. Joined, they equal the body."""
    events: list[bytes] = []
    cur = 0
    seen = False
    closing = False
    for start, end, _ in _iter_lines(body):
        if not body[start:end].strip():
            closing = closing or seen
            continue
        if closing:
            events.append(body[cur:start])
            cur = start
            closing = False
        seen = True
    if cur < len(body):
        events.append(body[cur:])
    return events


def build_replay(
    body: bytes, timing: Mapping[str, Any] | None = None, *, gap_s: float = 0.01
) -> ReplaySchedule:
    """Chunk a saved body for replay.

    Without ``timing`` each event (a frame plus its blank-line delimiter) arrives ``gap_s`` after
    the previous one. ``timing`` may give ``times`` (one per event), or ``chunks`` (a list of
    ``{"end": cumulative byte offset, "t": seconds}`` cutting the body at arbitrary bytes, with any
    remainder arriving at the last time), plus ``finish_t`` and ``eof``. Raises ValueError if the
    timing does not fit the body.
    """
    spec: Mapping[str, Any] = timing or {}
    out: list[tuple[float, bytes]] = []
    cuts = spec.get("chunks")
    if cuts is not None:
        pos = 0
        when = gap_s
        for item in cuts:
            end, when = int(item["end"]), float(item["t"])
            if end <= pos:
                raise ValueError("chunk offsets must be increasing")
            if end > len(body):
                raise ValueError("chunk offset past the end of the body")
            out.append((when, body[pos:end]))
            pos = end
        if pos < len(body):
            out.append((when, body[pos:]))
    else:
        events = _split_events(body)
        times = spec.get("times")
        if times is None:
            times = [gap_s * (i + 1) for i in range(len(events))]
        elif len(times) != len(events):
            raise ValueError(f"timing has {len(times)} times for {len(events)} events")
        out = [(float(t), e) for t, e in zip(times, events, strict=True)]
    finish_t = spec.get("finish_t")
    return ReplaySchedule(
        chunks=tuple(out),
        finish_t=None if finish_t is None else float(finish_t),
        eof=bool(spec.get("eof", True)),
    )


def replay(
    body: bytes,
    timing: Mapping[str, Any] | None = None,
    *,
    deadline_s: float | None = None,
    expect_length_stop: bool = False,
    requested_max_tokens: int | None = None,
    started_at: float = 0.0,
    gap_s: float = 0.01,
) -> StreamResult:
    """Score a saved stream body deterministically (see ``build_replay`` for the timing)."""
    sched = build_replay(body, timing, gap_s=gap_s)
    return parse_stream(
        [(started_at + t, c) for t, c in sched.chunks],
        started_at=started_at,
        deadline_s=deadline_s,
        expect_length_stop=expect_length_stop,
        requested_max_tokens=requested_max_tokens,
        end_s=None if sched.finish_t is None else started_at + sched.finish_t,
        eof=sched.eof,
    )


def parse_http_response(raw: bytes) -> tuple[int, bytes]:
    """Split a minimal saved HTTP response into (status, body). Raises ValueError if it is not one."""
    cuts = [(i, n) for i, n in ((raw.find(b"\r\n\r\n"), 4), (raw.find(b"\n\n"), 2)) if i >= 0]
    head, body = (raw[: min(cuts)[0]], raw[min(cuts)[0] + min(cuts)[1] :]) if cuts else (raw, b"")
    parts = head.split(b"\n", 1)[0].split()
    if len(parts) < 2 or not parts[0].startswith(b"HTTP/") or not parts[1].isdigit():
        raise ValueError("not an HTTP response: expected a status line like 'HTTP/1.1 429 ...'")
    return int(parts[1]), body


# ---- command line --------------------------------------------------------------------------


def _fmt(x: float | None) -> str:
    return "none" if x is None else f"{x:.4f}"


def _stats(values: Sequence[float]) -> str:
    if not values:
        return "n=0"
    return (
        f"n={len(values)} mean={statistics.fmean(values):.4f} "
        f"p50={statistics.median(values):.4f} max={max(values):.4f}"
    )


def format_result(r: StreamResult) -> str:
    """Human-readable lines for the replay command."""
    tokens = (
        f"tokens: client={r.client_tokens} reasoning={r.reasoning_tokens} "
        f"visible={r.visible_tokens} usage={r.usage_completion_tokens} "
        f"usage_reasoning={r.usage_reasoning_tokens} discrepancy={r.token_discrepancy}"
    )
    lines = [
        f"outcome: {r.outcome.value}",
        f"finish_reason: {r.finish_reason}",
        f"http_status: {r.http_status}",
        f"error_type: {r.error_type}",
        f"ttft_first_s: {_fmt(r.ttft_first_s)}",
        f"ttft_reasoning_s: {_fmt(r.ttft_reasoning_s)}",
        f"ttft_visible_s: {_fmt(r.ttft_visible_s)}",
        f"e2e_s: {_fmt(r.e2e_s)}",
        tokens,
        f"usage_missing: {r.usage_missing}",
        f"chunks: n={r.n_chunks} token_chunks={len(r.chunk_tokens)} "
        f"malformed={r.n_malformed_frames} saw_done={r.saw_done} "
        f"continuous_usage={r.continuous_usage}",
        f"inter_chunk_s: {_stats(r.inter_chunk_s)}",
        f"itl_samples_s: {_stats(r.itl_samples_s)}",
    ]
    return "\n".join(lines)


def _sidecar(path: Path, suffix: str) -> dict[str, Any] | None:
    side = path.with_suffix(suffix)
    if not side.exists():
        return None
    data = json.loads(side.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{side}: expected a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m harness.protocol --replay <file.sse|file.http> [--json]``."""
    ap = argparse.ArgumentParser(
        prog="python -m harness.protocol",
        description="Score a saved SSE body (or HTTP error) and print the outcome and latencies.",
    )
    ap.add_argument(
        "--replay", required=True, type=Path, help="a .sse stream body or .http response"
    )
    ap.add_argument("--json", action="store_true", help="print the StreamResult as JSON")
    ap.add_argument("--deadline", type=float, help="whole-request deadline in seconds")
    ap.add_argument(
        "--expect-length-stop",
        action=argparse.BooleanOptionalAction,
        help="finish_reason=length is the intended finish (fixed-length workloads)",
    )
    ap.add_argument("--max-tokens", type=int, help="the max_tokens the request asked for")
    args = ap.parse_args(argv)
    path: Path = args.replay
    try:
        raw = path.read_bytes()
        if path.suffix == ".http":
            status, body = parse_http_response(raw)
            result = classify_http_error(status, body, started_at=0.0, now=0.01)
        else:
            timing = _sidecar(path, ".timing.json")
            params = ((_sidecar(path, ".expected.json") or {}).get("params")) or {}
            deadline = args.deadline if args.deadline is not None else params.get("deadline_s")
            expect = args.expect_length_stop
            if expect is None:
                expect = bool(params.get("expect_length_stop"))
            max_tokens = (
                args.max_tokens
                if args.max_tokens is not None
                else params.get("requested_max_tokens")
            )
            result = replay(
                raw,
                timing,
                deadline_s=deadline,
                expect_length_stop=expect,
                requested_max_tokens=max_tokens,
            )
    except OSError as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2) if args.json else format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
