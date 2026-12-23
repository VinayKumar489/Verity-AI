# Verity AI — Phase 11.6.2 Shared Concurrency Validation

- `verity/api/concurrency.py` provides process-level `_INFERENCE_LOCK = asyncio.Lock()` and `run_serialized_inference(...)`.
- Both `POST /api/v1/verify` and `POST /api/v1/assistant/generate` share this lock, returning `HTTP 429` immediately when the single CPU worker is busy.
- `test_17_18_19_shared_concurrency_lock_exception_and_cancellation_safety` and `test_20_25_api_routes_progress_cleanup_and_429_contention` deterministically verified: (1) busy contention raises `InferenceBusyError` / `429`, (2) exceptions release the lock, and (3) `asyncio.CancelledError` retains lock ownership until the underlying threadpool task finishes.
