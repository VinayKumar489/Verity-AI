from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from verity.api.main import app
from verity.api.verify_jobs import VerifyJobManager, compute_dedup_key
from verity.services.assistant_service import (
    ASSISTANT_PROMPT_VERSION,
    AssistantService,
    _ASSISTANT_SYSTEM_INSTRUCTION,
    build_adaptive_answer_plan,
    get_assistant_chunk_overlay,
)
from verity.services.verification_service import get_verification_service


def test_verify_job_manager_restart_marks_interrupted(tmp_path):
    stale = {
        "job_id": "job-stale123456",
        "client_request_id": "ui-stale",
        "dedup_key": "abc",
        "status": "RUNNING",
        "stage": "Evidence retrieval",
        "pid": 99999999,
        "created_at": "2026-12-22T10:00:00Z",
    }
    (tmp_path / "job-stale123456.json").write_text(json.dumps(stale), encoding="utf-8")

    mgr = VerifyJobManager(jobs_dir=tmp_path)
    recovered = mgr.get_job("job-stale123456")
    assert recovered is not None
    assert recovered["status"] == "INTERRUPTED"
    assert "restarted" in recovered["error"].lower()


def test_verify_job_manager_dedup_and_cancel(tmp_path):
    mgr = VerifyJobManager(jobs_dir=tmp_path)
    dk = compute_dedup_key("PM-KISAN provides Rs. 6,000 per year.", "PM-KISAN", "2024-06-01")
    job = mgr.create_job(
        dedup_key=dk,
        client_request_id="ui-1",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
        source_answer_id="asst-1",
    )
    assert job["status"] == "QUEUED"

    dup = mgr.find_active_duplicate(dk, "ui-other")
    assert dup is not None
    assert dup["job_id"] == job["job_id"]

    c_stat, c_job = mgr.cancel_queued_job(job["job_id"])
    assert c_stat == "CANCELLED"
    assert c_job["status"] == "CANCELLED"

    # Running job cannot be cancelled mid-flight
    job2 = mgr.create_job(
        dedup_key="other",
        client_request_id="ui-2",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
        source_answer_id=None,
    )
    mgr.update_job(job2["job_id"], status="RUNNING", stage="NLI")
    r_stat, _ = mgr.cancel_queued_job(job2["job_id"])
    assert r_stat == "RUNNING"


def test_verify_jobs_api_202_lifecycle_and_recovery(tmp_path):
    mgr = VerifyJobManager(jobs_dir=tmp_path)
    fake_resp = SimpleNamespace(
        request_id="req-test1",
        answer_id="ans-test1",
        query_scheme="PM-KISAN",
        reference_date="2024-06-01",
        claim_count=1,
        claims=[],
        summary="Overall Answer Verification: SUPPORTED",
        status="COMPLETED",
        processing_time_ms=120.0,
        external_search_attempted=False,
        limitations=[],
        created_at="2026-12-22T11:00:00Z",
        overall_decision=None,
        verification_id="ver-test1",
        persistence_status="PERSISTED",
        persistence_error=None,
        model_dump=lambda: {
            "request_id": "req-test1",
            "answer_id": "ans-test1",
            "query_scheme": "PM-KISAN",
            "reference_date": "2024-06-01",
            "claim_count": 1,
            "claims": [],
            "summary": "Overall Answer Verification: SUPPORTED",
            "status": "COMPLETED",
            "processing_time_ms": 120.0,
            "external_search_attempted": False,
            "limitations": [],
            "created_at": "2026-12-22T11:00:00Z",
            "overall_decision": None,
            "verification_id": "ver-test1",
            "persistence_status": "PERSISTED",
            "persistence_error": None,
        },
    )

    mock_svc = MagicMock()
    mock_svc.verify_answer.return_value = fake_resp

    app.dependency_overrides[get_verification_service] = lambda: mock_svc
    try:
        with patch("verity.api.routes.verification.get_verify_job_manager", return_value=mgr):
            with TestClient(app) as client:
                res = client.post(
                    "/api/v1/verify/jobs",
                    json={"answer": "PM-KISAN provides Rs. 6,000 per year.", "scheme": "PM-KISAN", "reference_date": "2024-06-01"},
                )
                assert res.status_code == 202
                job_id = res.json()["job_id"]

                # Poll until completed
                for _ in range(40):
                    st = client.get(f"/api/v1/verify/jobs/{job_id}")
                    assert st.status_code == 200
                    if st.json()["status"] == "COMPLETED":
                        break
                    time.sleep(0.05)

                res_out = client.get(f"/api/v1/verify/jobs/{job_id}/result")
                assert res_out.status_code == 200
                assert res_out.json()["verification_id"] == "ver-test1"
    finally:
        app.dependency_overrides.clear()


def test_policy_version_overlay_and_prompt_version():
    assert ASSISTANT_PROMPT_VERSION == "v11.7.6"
    assert ASSISTANT_PROMPT_VERSION in _ASSISTANT_SYSTEM_INSTRUCTION

    ov = get_assistant_chunk_overlay("921785bbe7cd4f0b253d3d39a0be7e2b94429032a8c018844ef0fdb2b2bb9fb8")
    assert ov is not None
    assert ov["historical_date"] == "2019-02-23"
    assert "removed" in ov["historical_note"].lower()

    plan = build_adaptive_answer_plan("Who is eligible for PM-KISAN?", "PM-KISAN", ["eligibility"])
    assert any("irrespective of landholding size" in q for q in plan["retrieval_subqueries"])
