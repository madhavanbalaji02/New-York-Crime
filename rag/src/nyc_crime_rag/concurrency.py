"""Capacity limits, per-conversation locks, a task registry and a bounded SSE channel.

* `Capacity`: at most `max_active` turns run at once and at most `max_waiting` wait for a slot.
  Anything beyond that is refused immediately (the API answers 503 with Retry-After) instead
  of piling up requests the model quota could never serve.
* `ThreadLocks`: one asyncio.Lock per conversation, so two requests can never mutate the same
  LangGraph checkpoint at the same time. A conversation may have one turn running and one
  waiting; a third is refused (429). Locks are dropped when nobody holds or waits for them.
* `TaskRegistry`: strong references to background tasks (asyncio keeps only weak ones), removed
  by a done callback, drained or cancelled on shutdown.
* `Channel`: a bounded queue between a turn and its SSE response. When the client disconnects
  the channel closes and further events are discarded, while the turn itself runs to the end
  so its state is still saved.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Coroutine
from typing import Any

log = logging.getLogger(__name__)


class CapacityFull(Exception):
    def __init__(self, retry_after: int):
        super().__init__("capacity full")
        self.retry_after = retry_after


class ThreadBusy(Exception):
    def __init__(self, retry_after: int):
        super().__init__("conversation busy")
        self.retry_after = retry_after


class Reservation:
    """A place held for one admitted request until its turn claims a slot (or gives up)."""

    def __init__(self, capacity: Capacity):
        self._capacity = capacity
        self.live = True

    def release(self) -> None:
        if self.live:
            self.live = False
            self._capacity.reserved -= 1


class Capacity:
    def __init__(self, max_active: int, max_waiting: int, retry_after: int = 30):
        self.max_active = max_active
        self.max_waiting = max_waiting
        self.retry_after = retry_after
        self._sem = asyncio.Semaphore(max_active)
        self.active = 0
        self.waiting = 0
        self.reserved = 0

    def check(self) -> None:
        """Refuse now (CapacityFull) if a new turn could not even queue. Reserved places
        (admitted requests whose turn has not started yet) count as taken."""
        if (self.active + self.waiting + self.reserved
                >= self.max_active + self.max_waiting):
            raise CapacityFull(self.retry_after)

    def reserve(self) -> Reservation:
        """Admit a request now, synchronously: the HTTP handler calls this before it spawns
        the turn, so a burst is refused with 503 at the door instead of being accepted and
        then failing inside the stream (the turn's task claims its slot only later)."""
        self.check()
        self.reserved += 1
        return Reservation(self)

    @contextlib.asynccontextmanager
    async def slot(self, timeout: float | None = None,
                   reservation: Reservation | None = None):
        if reservation is not None and reservation.live:
            reservation.release()  # its place becomes a queue place, with no await between
        else:
            self.check()
        self.waiting += 1
        try:
            if timeout is None:
                await self._sem.acquire()
            else:
                await asyncio.wait_for(self._sem.acquire(), timeout)
        except TimeoutError as exc:
            raise CapacityFull(self.retry_after) from exc
        finally:
            self.waiting -= 1
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            self._sem.release()

    def snapshot(self) -> dict:
        return {"active": self.active, "waiting": self.waiting, "reserved": self.reserved,
                "max_active": self.max_active, "max_waiting": self.max_waiting}


class ThreadLocks:
    def __init__(self, max_pending_per_thread: int = 2, retry_after: int = 10):
        self.max_pending = max_pending_per_thread
        self.retry_after = retry_after
        self._locks: dict[str, asyncio.Lock] = {}
        self._pending: dict[str, int] = {}

    def reserve(self, thread_id: str) -> None:
        """Count a turn against its conversation now (raises ThreadBusy when full)."""
        if self._pending.get(thread_id, 0) >= self.max_pending:
            raise ThreadBusy(self.retry_after)
        self._pending[thread_id] = self._pending.get(thread_id, 0) + 1
        self._locks.setdefault(thread_id, asyncio.Lock())

    def release_reservation(self, thread_id: str) -> None:
        n = self._pending.get(thread_id, 0) - 1
        if n <= 0:
            self._pending.pop(thread_id, None)
            lock = self._locks.get(thread_id)
            if lock and not lock.locked():
                self._locks.pop(thread_id, None)
        else:
            self._pending[thread_id] = n

    @contextlib.asynccontextmanager
    async def hold(self, thread_id: str):
        """Serialise turns of one conversation. Requires a prior reserve()."""
        lock = self._locks.setdefault(thread_id, asyncio.Lock())
        try:
            async with lock:
                yield
        finally:
            self.release_reservation(thread_id)

    def __len__(self) -> int:
        return len(self._locks)


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: set[asyncio.Task] = set()

    def spawn(self, coro: Coroutine[Any, Any, Any], name: str | None = None) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("background task %s failed: %s", task.get_name(), type(task.exception()).__name__)

    def __len__(self) -> int:
        return len(self._tasks)

    async def shutdown(self, grace_s: float) -> None:
        """Let running tasks finish for up to grace_s, then cancel the rest."""
        if not self._tasks:
            return
        _done, pending = await asyncio.wait(set(self._tasks), timeout=grace_s)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            log.warning("cancelled %d background tasks at shutdown", len(pending))


class Channel:
    """Events from a turn to its SSE stream. send() never blocks the turn forever: once the
    client is gone (close()) events are dropped; while it is connected the bounded queue
    applies backpressure, with a timeout after which the client counts as gone."""

    END = object()

    def __init__(self, maxsize: int = 256, put_timeout_s: float = 30.0):
        self._q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.closed = False
        self.dropped = 0
        self._put_timeout = put_timeout_s

    async def send(self, item: Any) -> None:
        if self.closed:
            self.dropped += 1
            return
        try:
            await asyncio.wait_for(self._q.put(item), self._put_timeout)
        except TimeoutError:
            log.warning("SSE client stopped reading; discarding its remaining events")
            self.close()
            self.dropped += 1

    async def finish(self) -> None:
        if not self.closed:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._q.put(self.END), self._put_timeout)

    async def get(self, timeout: float) -> Any:
        """The next event, or None after `timeout` seconds (time for a heartbeat)."""
        try:
            return await asyncio.wait_for(self._q.get(), timeout)
        except TimeoutError:
            return None

    def close(self) -> None:
        self.closed = True
        while not self._q.empty():
            self._q.get_nowait()
