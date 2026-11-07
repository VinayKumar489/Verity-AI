"""
tests/test_api_verification.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Integration tests for the /api/v1/verify FastAPI endpoint.
Uses FastAPI TestClient and dependency overrides to verify HTTP transport,
request validation, response serialization, and error handling.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from verity.api.main import app
from verity.api.schemas import (
    ClaimVerificationResult,
    ClassificationSummary,
    RankedEvidenceSummary,
    SynthesisSummary,
    VerifyResponse,
)
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    EvidenceRetrievalFailureError,
    InvalidVerificationRequestError,
    VerificationService,
    get_verification_service,
)


@pytest.fixture
def mock_verification_service():
    service = MagicMock(spec=VerificationService)

    sample_claim = ClaimVerificationResult(
        claim_id="claim-sample-01",
        claim_text="PM-KISAN provides Rs 6,000 annually.",
        claim_index=0,
        status="COMPLETED",
        classification=ClassificationSummary(
            primary_category="FINANCIAL",
            secondary_categories=[],
            confidence=0.95,
            rationale="Monetary benefit claim.",
        ),
        evidence_count=1,
        ranked_evidence=[
            RankedEvidenceSummary(
                evidence_id="ev-01",
                chunk_id="chunk-01",
                rank=1,
                ranking_score=0.92,
                relationship="SUPPORTS",
                similarity_score=0.88,
                confidence=0.95,
                doc_title="PM-KISAN Guidelines",
                source_url="https://pmkisan.gov.in/guidelines.pdf",
                published_date="2020-01-01",
                effective_date="2019-12-01",
                version_label="v2.0",
                authority_tier=1,
                start_page=3,
                end_page=4,
                evidence_text="PM-KISAN provides Rs 6,000 annually in three equal installments.",
                ranking_reasons=["Direct support"],
            )
        ],
        synthesis=SynthesisSummary(
            total_evidence_count=1,
            supporting_count=1,
            contradicting_count=0,
            other_count=0,
            disagreements_count=0,
            disagreements=[],
            missing_signals={},
            warnings=[],
        ),
        provenance_trail=[],
    )

    sample_response = VerifyResponse(
        request_id="req-sample-123",
        answer_id="ans-sample-456",
        query_scheme="PM-KISAN",
        reference_date="2024-01-01",
        claim_count=1,
        claims=[sample_claim],
        summary="Extracted 1 factual claim. Evaluated against official documents.",
        status="COMPLETED",
        processing_time_ms=12.5,
        limitations=[],
        created_at="2024-01-01T00:00:00Z",
    )

    service.verify_answer.return_value = sample_response
    return service


@pytest.fixture
def client(mock_verification_service):
    app.dependency_overrides[get_verification_service] = lambda: mock_verification_service
    test_client = TestClient(app)
    yield test_client
    app.dependency_overrides.clear()


class TestVerifyEndpointSuccess:
    def test_verify_endpoint_success_200(self, client, mock_verification_service):
        payload = {
            "answer": "PM-KISAN provides Rs 6,000 annually in three equal installments.",
            "scheme": "PM-KISAN",
            "reference_date": "2024-01-01",
            "source_answer_id": "ans-user-test-01",
        }

        response = client.post("/api/v1/verify", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["request_id"] == "req-sample-123"
        assert data["answer_id"] == "ans-sample-456"
        assert data["claim_count"] == 1
        assert data["status"] == "COMPLETED"
        assert len(data["claims"]) == 1

        claim_data = data["claims"][0]
        assert claim_data["claim_id"] == "claim-sample-01"
        assert claim_data["classification"]["primary_category"] == "FINANCIAL"
        assert len(claim_data["ranked_evidence"]) == 1
        assert claim_data["ranked_evidence"][0]["relationship"] == "SUPPORTS"

        mock_verification_service.verify_answer.assert_called_once_with(
            answer="PM-KISAN provides Rs 6,000 annually in three equal installments.",
            scheme="PM-KISAN",
            reference_date="2024-01-01",
            source_answer_id="ans-user-test-01",
        )

    def test_verify_endpoint_minimal_payload(self, client, mock_verification_service):
        payload = {
            "answer": "PM-KISAN provides 6000 rupees.",
        }
        response = client.post("/api/v1/verify", json=payload)
        assert response.status_code == 200
        mock_verification_service.verify_answer.assert_called_once_with(
            answer="PM-KISAN provides 6000 rupees.",
            scheme=None,
            reference_date=None,
            source_answer_id=None,
        )


class TestVerifyEndpointValidation:
    def test_missing_answer_returns_422(self, client):
        response = client.post("/api/v1/verify", json={})
        assert response.status_code == 422
        data = response.json()
        assert data["error"] == "Validation Error"

    def test_empty_answer_returns_422(self, client):
        response = client.post("/api/v1/verify", json={"answer": "   "})
        assert response.status_code == 422

    def test_too_short_answer_returns_422(self, client):
        response = client.post("/api/v1/verify", json={"answer": "abc"})
        assert response.status_code == 422

    def test_invalid_date_format_returns_422(self, client):
        payload = {
            "answer": "PM-KISAN provides 6000 rupees.",
            "reference_date": "not-a-date",
        }
        response = client.post("/api/v1/verify", json=payload)
        assert response.status_code == 422


class TestVerifyEndpointErrorHandling:
    def test_invalid_request_in_service_returns_400(self, client, mock_verification_service):
        mock_verification_service.verify_answer.side_effect = InvalidVerificationRequestError(
            "Answer contains invalid formatting."
        )
        response = client.post("/api/v1/verify", json={"answer": "Valid length answer."})
        assert response.status_code == 400
        assert "Answer contains invalid formatting." in response.json()["detail"]

    def test_claim_extraction_failure_returns_502(self, client, mock_verification_service):
        mock_verification_service.verify_answer.side_effect = ClaimExtractionFailureError(
            "Gemini quota exhausted."
        )
        response = client.post("/api/v1/verify", json={"answer": "Valid length answer."})
        assert response.status_code == 502
        assert "Claim extraction upstream service failed" in response.json()["detail"]

    def test_evidence_retrieval_failure_returns_500(self, client, mock_verification_service):
        mock_verification_service.verify_answer.side_effect = EvidenceRetrievalFailureError(
            "Vector store index read failed."
        )
        response = client.post("/api/v1/verify", json={"answer": "Valid length answer."})
        assert response.status_code == 500
        assert "Evidence retrieval stage encountered an internal failure" in response.json()["detail"]

    def test_unexpected_exception_redacts_stack_trace_and_secrets(self, client, mock_verification_service):
        mock_verification_service.verify_answer.side_effect = RuntimeError(
            "CRITICAL_INTERNAL_DB_PASSWORD_12345 leaked"
        )
        response = client.post("/api/v1/verify", json={"answer": "Valid length answer."})
        assert response.status_code == 500
        assert "CRITICAL_INTERNAL_DB_PASSWORD_12345" not in response.text
        assert "RuntimeError" not in response.text
        assert "Traceback" not in response.text


class TestAPIIntegrationAndDocumentation:
    def test_health_endpoints_remain_functional(self, client):
        """Health endpoints work seamlessly alongside verify endpoint."""
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert res_root.json()["status"] == "ok"

        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "ok"

        res_v1_health = client.get("/api/v1/health")
        assert res_v1_health.status_code == 200
        assert res_v1_health.json()["status"] == "ok"

    def test_openapi_contains_verify_route(self, client):
        """OpenAPI JSON contains /api/v1/verify documentation and schemas."""
        res = client.get("/openapi.json")
        assert res.status_code == 200
        spec = res.json()
        paths = spec.get("paths", {})
        assert "/api/v1/verify" in paths
        assert "post" in paths["/api/v1/verify"]
        post_spec = paths["/api/v1/verify"]["post"]
        assert "Verification" in post_spec.get("tags", [])

