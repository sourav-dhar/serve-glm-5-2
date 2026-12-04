"""Admission control: shed instead of drowning.

This is the control the whole project is built around. An inference server has a
finite number of concurrent requests it can decode before latency for everyone in
flight blows past the SLO. Past that point, accepting one more request does not
serve one more user; it degrades every user already being served. The correct
response is to refuse the new request quickly with a 429 so its caller can retry
elsewhere or back off, while the requests already admitted keep their latency.

The controller admits up to ``max_inflight`` requests and lets a bounded
``max_queue`` more wait briefly for a slot. Past ``max_inflight + max_queue`` it
sheds. Unbounded queueing is the failure mode we are preventing: a queue with no
ceiling turns a load spike into a latency cascade, because every request waits
behind every request before it.

The FastAPI layer owns the HTTP; this class owns the counting and is deliberately
transport-free so it can be unit-tested without a server.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


class Shed(Exception):
    """Raised when the service is at capacity and the request must be refused."""

    def __init__(self, retry_after: float = 1.0) -> None:
        super().__init__("service at capacity")
        self.retry_after = retry_after


@dataclass
class AdmissionStats:
    inflight: int
    waiting: int
    admitted_total: int
    shed_total: int


class AdmissionController:
    """Bounds concurrent in-flight requests and the wait queue in front of them.

    Use it as an async context manager around the upstream call::

        async with controller.slot():
            await forward_to_engine(...)

    Entering acquires a slot or raises :class:`Shed`. Leaving releases the slot and
    wakes one waiter. A caller waits at most ``queue_timeout`` seconds for a slot;
    if none frees up in that window it is shed rather than held indefinitely. All
    state changes happen under one condition lock, so the queue bound holds even
    under heavy concurrency.
    """

    def __init__(
        self,
        max_inflight: int,
        max_queue: int = 0,
        *,
        queue_timeout: float = 0.5,
    ) -> None:
        if max_inflight <= 0:
            raise ValueError("max_inflight must be positive")
        if max_queue < 0:
            raise ValueError("max_queue must be non-negative")
        self.max_inflight = int(max_inflight)
        self.max_queue = int(max_queue)
        self.queue_timeout = float(queue_timeout)
        self._cond = asyncio.Condition()
        self._inflight = 0
        self._waiting = 0
        self._admitted_total = 0
        self._shed_total = 0

    @property
    def stats(self) -> AdmissionStats:
        return AdmissionStats(
            inflight=self._inflight,
            waiting=self._waiting,
            admitted_total=self._admitted_total,
            shed_total=self._shed_total,
        )

    def slot(self) -> "_Slot":
        return _Slot(self)

    async def _acquire(self) -> None:
        async with self._cond:
            # A slot is free right now: take it and go.
            if self._inflight < self.max_inflight:
                self._inflight += 1
                self._admitted_total += 1
                return

            # No slot free. Only max_queue callers may wait; the rest are shed
            # immediately with a clean signal to back off.
            if self._waiting >= self.max_queue:
                self._shed_total += 1
                raise Shed(retry_after=1.0)

            self._waiting += 1
            loop = asyncio.get_event_loop()
            deadline = loop.time() + self.queue_timeout
            try:
                while self._inflight >= self.max_inflight:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        self._shed_total += 1
                        raise Shed(retry_after=1.0)
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        self._shed_total += 1
                        raise Shed(retry_after=1.0)
                self._inflight += 1
                self._admitted_total += 1
            finally:
                self._waiting -= 1

    async def _release(self) -> None:
        async with self._cond:
            self._inflight -= 1
            self._cond.notify(1)


class _Slot:
    """Async context manager returned by :meth:`AdmissionController.slot`."""

    def __init__(self, controller: AdmissionController) -> None:
        self._controller = controller
        self._held = False

    async def __aenter__(self) -> "_Slot":
        await self._controller._acquire()
        self._held = True
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        # Idempotent: flip _held before awaiting, so a second call (for example a
        # response background task after the generator's own finally already ran)
        # is a no-op and never double-releases. The check-and-set is synchronous,
        # so on a single event loop two callers cannot both pass the guard.
        if self._held:
            self._held = False
            await self._controller._release()
