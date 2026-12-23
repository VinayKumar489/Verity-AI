"""
tests/test_api_integration_step_11_2.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Deterministic synthetic integration tests for Phase 11.2 FastAPI-Frontend contract.
Uses synthetic fixtures only (zero DEV/TEST benchmark claims, zero live LLM calls).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from verity.api.main import create_app
from verity.api.routes import verification as verification_route
from verity.config import get_settings
from verity.services.schemas import (
    ClaimDecisionSummary,
    ClaimVerificationResult,
    OverallDecisionSummary,
    RankedEvidenceSummary,
    VerifyResponse,
)
from verity.services.verification_service import get_verification_service


def _synthetic_response(category: str, *, with_evidence: bool = True, persistence_failed: bool = False) -> VerifyResponse:
    evidence = (
        [
            RankedEvidenceSummary(
                evidence_id="ev-syn-1",
                chunk_id="chunk-syn-1",
                rank=1,
                ranking_score=0.91,
                relationship="SUPPORTS" if category == "SUPPORTED" else "NEUTRAL",
                similarity_score=0.88,
                confidence=0.85,
                doc_title="Synthetic Policy Circular",
                source_url="https://example.gov.in/circular",
                published_date="2024-01-10",
                effective_date="2024-01-15",
                authority_tier=1,
                evidence_text="Synthetic policy excerpt for UI and contract validation.",
                is_external=False,
            )
        ]
        if with_evidence
        else []
    )
    return VerifyResponse(
        request_id="req-syn-001",
        answer_id="ans-syn-001",
        query_scheme="PM-KISAN",
        reference_date="2024-02-01",
        claim_count=1,
        claims=[
            ClaimVerificationResult(
                claim_id="clm-syn-1",
                claim_text="Synthetic welfare claim for contract verification.",
                claim_index=0,
                status="COMPLETED",
                evidence_count=len(evidence),
                ranked_evidence=evidence,
                final_decision=ClaimDecisionSummary(
                    category=category,
                    decision_strength=0.8,
                    explanation=f"Synthetic explanation for {category}.",
                ),
            )
        ],
        summary=f"Synthetic summary ({category}).",
        status="COMPLETED",
        processing_time_ms=12.5,
        external_search_attempted=False,
        limitations=[],
        created_at=datetime.now(timezone.utc).isoformat(),
        overall_decision=OverallDecisionSummary(
            category=category,
            decision_strength=0.8,
            claims_breakdown={category: 1},
            total_claims=1,
            summary=f"Overall synthetic {category}.",
        ),
        verification_id=None if persistence_failed else "11111111-1111-1111-1111-111111111111",
        persistence_status="FAILED" if persistence_failed else "PERSISTED",
        persistence_error="Simulated DB failure" if persistence_failed else None,
    )


def test_health_and_cors_headers():
    app = create_app()
    client = TestClient(app)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health/database").status_code == 200

    cors_resp = client.options(
        "/api/v1/verify",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_verify_request_validation_rejects_empty_and_bad_date():
    app = create_app()
    client = TestClient(app)

    resp_short = client.post("/api/v1/verify", json={"answer": "abc"})
    assert resp_short.status_code == 422

    resp_bad_date = client.post(
        "/api/v1/verify",
        json={"answer": "Synthetic policy claim text.", "reference_date": "01-02-2024"},
    )
    assert resp_bad_date.status_code == 422


@pytest.mark.parametrize(
    "category",
    [
        "SUPPORTED",
        "CONTRADICTED",
        "PARTIALLY_SUPPORTED",
        "INSUFFICIENT_EVIDENCE",
        "CONFLICTING_EVIDENCE",
        "TEMPORALLY_UNDETERMINED",
    ],
)
def test_verify_all_six_verdict_categories(category: str):
    app = create_app()
    mock_service = MagicMock()
    mock_service.verify_answer.return_value = _synthetic_response(category)
    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    resp = client.post(
        "/api/v1/verify",
        json={
            "answer": "Synthetic welfare policy claim for schema test.",
            "scheme": "PM-KISAN",
            "reference_date": "2024-02-01",
            "enable_external_search": False,
            "persist": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_decision"]["category"] == category
    assert data["claims"][0]["final_decision"]["category"] == category
    assert data["persistence_status"] == "PERSISTED"


def test_verify_without_evidence_and_persistence_warning():
    app = create_app()
    mock_service = MagicMock()
    mock_service.verify_answer.return_value = _synthetic_response(
        "INSUFFICIENT_EVIDENCE", with_evidence=False, persistence_failed=True
    )
    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    resp = client.post("/api/v1/verify", json={"answer": "Synthetic claim with no evidence."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["claims"][0]["ranked_evidence"] == []
    assert data["persistence_status"] == "FAILED"
    assert data["persistence_error"] == "Simulated DB failure"


def test_verify_concurrency_lock_returns_429_when_busy():
    app = create_app()
    client = TestClient(app)

    async def _run_locked():
        await verification_route._verification_lock.acquire()
        try:
            resp = client.post("/api/v1/verify", json={"answer": "Synthetic concurrent claim."})
            assert resp.status_code == 429
        finally:
            verification_route._verification_lock.release()

    asyncio.run(_run_locked())


def test_local_ollama_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "480.0")
    monkeypatch.setenv("DATABASE__PERSIST_RUNS", "true")
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.llm.provider == "ollama"
        assert s.llm.ollama.model == "qwen3:4b-instruct-2507-q4_K_M"
        assert s.llm.ollama.timeout == 480.0
        assert s.database.persist_runs is True
    finally:
        get_settings.cache_clear()
