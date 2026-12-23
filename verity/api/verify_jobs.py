from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from verity.api.concurrency import get_inference_lock

_DEFAULT_JOBS_DIR = Path(__file__).resolve().parent.parent.parent / "cache" / "verify_jobs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_dedup_key(
    answer: str,
    scheme: str | None,
    reference_date: str | None,
    *,
    retrieval_mode: str = "LOCAL_C4",
    custom_scheme_name: str | None = None,
    government_level: str | None = None,
    state: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "answer": " ".join(answer.strip().split()),
            "scheme": (scheme or "").strip(),
            "custom_scheme_name": " ".join((custom_scheme_name or "").strip().split()).lower(),
            "government_level": (government_level or "").strip().upper(),
            "state": " ".join((state or "").strip().split()).lower(),
            "retrieval_mode": (retrieval_mode or "LOCAL_C4").strip().upper(),
            "reference_date": (reference_date or "").strip(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class VerifyJobManager:
    """
    Durable disk-backed metadata manager for background verification jobs.
    - Persists job state in cache/verify_jobs/<job_id>.json
    - Marks leftover QUEUED/RUNNING jobs from a prior process as INTERRUPTED on startup
    - Prevents duplicate concurrent submissions via dedup_key
    """

    def __init__(self, jobs_dir: str | Path | None = None) -> None:
        self._dir = Path(jobs_dir) if jobs_dir else _DEFAULT_JOBS_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._cancelled_queued: set[str] = set()
        self._mark_stale_jobs_interrupted()

    def _job_path(self, job_id: str) -> Path:
        return self._dir / f"{job_id}.json"

    def _result_path(self, job_id: str) -> Path:
        return self._dir / f"{job_id}_result.json"

    def _read_job_unlocked(self, path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _write_job_unlocked(self, job_id: str, data: dict[str, Any]) -> None:
        tmp = self._dir / f".{job_id}.tmp"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._job_path(job_id))

    def _mark_stale_jobs_interrupted(self) -> None:
        with self._lock:
            for p in self._dir.glob("job-*.json"):
                if p.name.endswith("_result.json"):
                    continue
                data = self._read_job_unlocked(p)
                if not data:
                    continue
                if data.get("status") in ("QUEUED", "RUNNING") and data.get("pid") != self._pid:
                    data["status"] = "INTERRUPTED"
                    data["stage"] = "Interrupted"
                    data["error"] = (
                        "Backend process restarted while job was in progress; "
                        "in-flight inference cannot automatically resume."
                    )
                    data["completed_at"] = _utc_now()
                    self._write_job_unlocked(data["job_id"], data)

    def find_active_duplicate(self, dedup_key: str, client_request_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            for p in self._dir.glob("job-*.json"):
                if p.name.endswith("_result.json"):
                    continue
                data = self._read_job_unlocked(p)
                if not data or data.get("status") not in ("QUEUED", "RUNNING"):
                    continue
                if data.get("dedup_key") == dedup_key or (
                    client_request_id and data.get("client_request_id") == client_request_id
                ):
                    out = dict(data)
                    out["worker_busy"] = get_inference_lock().locked()
                    return out
        return None

    def create_job(
        self,
        *,
        dedup_key: str,
        client_request_id: str | None,
        scheme: str | None,
        reference_date: str | None,
        source_answer_id: str | None,
        retrieval_mode: str = "LOCAL_C4",
        custom_scheme_name: str | None = None,
        government_level: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        job_id = f"job-{uuid4().hex[:12]}"
        record = {
            "job_id": job_id,
            "client_request_id": client_request_id or job_id,
            "dedup_key": dedup_key,
            "source_answer_id": source_answer_id,
            "scheme": scheme,
            "custom_scheme_name": custom_scheme_name,
            "government_level": government_level,
            "state": state,
            "retrieval_mode": retrieval_mode,
            "reference_date": reference_date,
            "status": "QUEUED",
            "stage": "Queued",
            "completed_claims": 0,
            "total_claims": None,
            "elapsed_s": 0.0,
            "verification_id": None,
            "error": None,
            "created_at": _utc_now(),
            "started_at": None,
            "completed_at": None,
            "pid": self._pid,
        }
        with self._lock:
            self._write_job_unlocked(job_id, record)
        out = dict(record)
        out["worker_busy"] = get_inference_lock().locked()
        return out

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            p = self._job_path(job_id)
            if not p.exists():
                return None
            data = self._read_job_unlocked(p)
            if not data:
                return None
            data.update(fields)
            self._write_job_unlocked(job_id, data)
            out = dict(data)
            out["worker_busy"] = get_inference_lock().locked()
            return out

    def save_result(self, job_id: str, result_dict: dict[str, Any]) -> None:
        with self._lock:
            tmp = self._dir / f".{job_id}_result.tmp"
            tmp.write_text(json.dumps(result_dict, indent=2, default=str), encoding="utf-8")
            tmp.replace(self._result_path(job_id))

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            p = self._job_path(job_id)
            if not p.exists():
                return None
            data = self._read_job_unlocked(p)
            if not data:
                return None
            out = dict(data)
            out["worker_busy"] = get_inference_lock().locked()
            return out

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rp = self._result_path(job_id)
            if not rp.exists():
                return None
            return self._read_job_unlocked(rp)

    def cancel_queued_job(self, job_id: str) -> tuple[str, dict[str, Any] | None]:
        with self._lock:
            p = self._job_path(job_id)
            if not p.exists():
                return "NOT_FOUND", None
            data = self._read_job_unlocked(p)
            if not data:
                return "NOT_FOUND", None
            if data.get("status") == "QUEUED":
                self._cancelled_queued.add(job_id)
                data["status"] = "CANCELLED"
                data["stage"] = "Cancelled"
                data["completed_at"] = _utc_now()
                self._write_job_unlocked(job_id, data)
                out = dict(data)
                out["worker_busy"] = get_inference_lock().locked()
                return "CANCELLED", out
            out = dict(data)
            out["worker_busy"] = get_inference_lock().locked()
            return str(data.get("status")), out

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled_queued


_job_manager: VerifyJobManager | None = None


def get_verify_job_manager() -> VerifyJobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = VerifyJobManager()
    return _job_manager
