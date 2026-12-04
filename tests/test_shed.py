"""Admission control sheds instead of queueing without bound.

These tests drive the controller directly, with no HTTP, because the counting is
where the correctness lives. The key property: past ``max_inflight + max_queue``
concurrent requests, the next one is refused with :class:`Shed`, and a slot that frees
up is handed to a waiter rather than to a newly arriving request that should be shed.
"""

from __future__ import annotations

import asyncio

import pytest

from gateway.shed import AdmissionController, Shed


async def test_sheds_immediately_when_full_and_no_queue():
    c = AdmissionController(max_inflight=2, max_queue=0, queue_timeout=0.05)
    s1, s2 = c.slot(), c.slot()
    await s1.__aenter__()
    await s2.__aenter__()
    assert c.stats.inflight == 2

    # The third request has no slot and no room in the (zero-length) queue.
    with pytest.raises(Shed):
        await c.slot().__aenter__()
    assert c.stats.shed_total == 1
    assert c.stats.inflight == 2

    # Freeing a slot lets the next request in.
    await s1.__aexit__(None, None, None)
    s3 = c.slot()
    await s3.__aenter__()
    assert c.stats.inflight == 2
    assert c.stats.admitted_total == 3

    await s2.__aexit__(None, None, None)
    await s3.__aexit__(None, None, None)
    assert c.stats.inflight == 0


async def test_context_manager_releases_on_exit():
    c = AdmissionController(max_inflight=1, max_queue=0)
    async with c.slot():
        assert c.stats.inflight == 1
    assert c.stats.inflight == 0
    # A second use works because the first released.
    async with c.slot():
        assert c.stats.inflight == 1
    assert c.stats.inflight == 0


async def test_waiter_gets_the_freed_slot():
    c = AdmissionController(max_inflight=1, max_queue=1, queue_timeout=1.0)
    s1 = c.slot()
    await s1.__aenter__()

    async def waiter():
        s = c.slot()
        await s.__aenter__()
        return s

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.05)  # let the waiter reach the queue
    assert c.stats.waiting == 1

    # A third arrival, with the queue already full, is shed at once.
    with pytest.raises(Shed):
        await c.slot().__aenter__()

    # Release the held slot; the waiter should be handed it.
    await s1.__aexit__(None, None, None)
    s2 = await asyncio.wait_for(task, timeout=1.0)
    assert c.stats.inflight == 1
    assert c.stats.admitted_total == 2
    await s2.__aexit__(None, None, None)


async def test_queue_timeout_sheds_a_waiter():
    # One slot, a queue of one, and a short timeout. The held slot is never
    # released, so the waiter times out and is shed rather than held forever.
    c = AdmissionController(max_inflight=1, max_queue=1, queue_timeout=0.1)
    s1 = c.slot()
    await s1.__aenter__()
    with pytest.raises(Shed):
        await c.slot().__aenter__()
    assert c.stats.shed_total == 1
    await s1.__aexit__(None, None, None)
