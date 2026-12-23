"""
verity/api/concurrency.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Shared single-worker inference coordinator for Verity AI API routes.
Ensures at most one CPU-heavy inference operation (claim verification OR
AI Assistant generation) executes at any time, returning HTTP 429 on contention
and retaining lock ownership until synchronous threadpool work completes even
if the caller cancels.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_INFERENCE_LOCK = asyncio.Lock()


class InferenceBusyError(RuntimeError):
    """Raised when the single local CPU inference worker is already busy."""


def get_inference_lock() -> asyncio.Lock:
    """Return the shared process-level asyncio.Lock for inference routes."""
    return _INFERENCE_LOCK


def is_inference_busy() -> bool:
    """Return True if an inference operation currently holds the shared lock."""
    return _INFERENCE_LOCK.locked()


async def run_serialized_inference(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """
    Execute synchronous ``fn(*args, **kwargs)`` in a worker thread under the
    shared inference lock.

    - Raises ``InferenceBusyError`` immediately if the lock is already held.
    - Releases the lock on normal completion or exception.
    - On ``asyncio.CancelledError``, retains lock ownership until the underlying
      threadpool task finishes before releasing and re-raising.
    """
    if _INFERENCE_LOCK.locked():
        raise InferenceBusyError(
            "Another verification or AI Assistant generation job is already running on this local CPU worker. Please wait for it to finish."
        )

    async with _INFERENCE_LOCK:
        if _INFERENCE_LOCK.locked() is False:  # pragma: no cover
            raise RuntimeError("Inference lock invariant violated.")
        task = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except Exception:
                pass
            raise
