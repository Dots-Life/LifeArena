"""Worker-owned resource permits inherited by its trial coroutines."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from collections.abc import Awaitable, Callable
from pathlib import Path

from life_arena.core.execution_profile import SchedulerProfile


@dataclass(frozen=True)
class WorkerResources:
    prepare: asyncio.Semaphore
    archive: asyncio.Semaphore
    export: asyncio.Semaphore


_resources: ContextVar[WorkerResources | None] = ContextVar(
    "worker_resources", default=None
)
_agent_end_callbacks: ContextVar[list[Callable[[], Awaitable[None]]] | None] = ContextVar(
    "trial_agent_end_callbacks", default=None
)

def defer_agent_end(callback: Callable[[], Awaitable[None]]) -> bool:
    """Share cleanup registrations with Harbor AGENT_END across child tasks."""
    callbacks = _agent_end_callbacks.get()
    if callbacks is None:
        return False
    callbacks.append(callback)
    return True


async def finish_agent_end() -> None:
    callbacks = _agent_end_callbacks.get()
    if not callbacks:
        return
    pending = list(callbacks)
    callbacks.clear()
    failures = []
    for callback in pending:
        try:
            await callback()
        except Exception as exc:
            failures.append(exc)
    if failures:
        raise failures[0]


@contextmanager
def trial_scope(directory: Path):
    cleanup_token = _agent_end_callbacks.set([])
    try:
        yield
    finally:
        _agent_end_callbacks.reset(cleanup_token)


@contextmanager
def worker_scope(settings: SchedulerProfile):
    value = WorkerResources(
        asyncio.Semaphore(settings.prepare_concurrency),
        asyncio.Semaphore(settings.archive_concurrency),
        asyncio.Semaphore(settings.export_concurrency),
    )
    token = _resources.set(value)
    try:
        yield value
    finally:
        _resources.reset(token)


def worker_resources() -> WorkerResources:
    value = _resources.get()
    if value is None:
        raise RuntimeError("trials must run inside an explicit worker_scope")
    return value
