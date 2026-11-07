"""
tests/test_api_history.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Automated unit and integration tests for Step 6.6 Verification History API.

Verifies:
  1. GET /api/v1/verifications (paged listing, offset/limit pagination, status filter, sorting newest first)
  2. GET /api/v1/verifications/{verification_id} (retrieval, 404 for missing, 422 for bad UUID)
  3. GET /api/v1/verifications/{verification_id}/claims (claims ordered by claim_index ASC, 404 for missing run)
  4. GET /api/v1/claims/{claim_id}/evidence (evidence ordered by rank ASC, 404 for missing claim)
  5. GET /api/v1/claims/{claim_id}/signals (signals preserving structured JSON diagnostics, 404 for missing claim)
  6. HTTP error codes: 400 for bad query parameters, 404 for missing, 422 for malformed UUID, 503 for DB unavailable
  7. Read-only semantics: no state mutation, non-GET methods rejected
  8. OpenAPI schema presence and metadata
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Generator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from verity.api.main import app
from verity.db import (
    Base,
    ClaimRecord,
    EvidenceRecord,
    VerificationRun,
    VerificationSignal,
)
from verity.db.session import DatabaseConnectionError, DatabaseNotConfiguredError, get_db


# ── Database & Client Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """
    Isolated in-memory SQLite database session using StaticPool and check_same_thread=False
    so FastAPI threadpool workers share the exact same database.
    """
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with session_factory() as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """TestClient with get_db overridden to use isolated in-memory session."""
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def seeded_db(db_session: Session) -> dict[str, Any]:
    """
    Populates the database with multiple verification runs, claims, evidence, and signals.
    """
    now = datetime.now(timezone.utc)

    # Run 1: Older completed run with 2 claims
    run1 = VerificationRun(
        id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        request_id="req-hist-001",
        source_answer_id="ans-001",
        query_scheme="PM-KISAN",
        reference_date=date(2024, 1, 1),
        input_answer="PM-KISAN provides Rs 6,000 annually. Farmers must register online.",
        status="COMPLETED",
        claims_count=2,
        processing_time_ms=125.5,
        summary="PM-KISAN benefits verified through official guidelines.",
        started_at=now - timedelta(hours=2),
        completed_at=now - timedelta(hours=2, minutes=-1),
        created_at=now - timedelta(hours=2),
    )

    # Run 2: Newer failed run
    run2 = VerificationRun(
        id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
        request_id="req-hist-002",
        source_answer_id="ans-002",
        query_scheme="Ayushman Bharat",
        reference_date=date(2024, 2, 1),
        input_answer="PM-JAY covers tertiary care up to Rs 5 lakh per family.",
        status="FAILED",
        claims_count=1,
        processing_time_ms=45.0,
        processing_error="Simulated pipeline timeout during retrieval.",
        started_at=now - timedelta(hours=1),
        completed_at=now - timedelta(hours=1, minutes=-1),
        created_at=now - timedelta(hours=1),
    )

    # Run 3: Newest completed run
    run3 = VerificationRun(
        id=uuid.UUID("33333333-3333-3333-3333-333333333333"),
        request_id="req-hist-003",
        source_answer_id="ans-003",
        query_scheme="PMAY",
        reference_date=date(2024, 3, 1),
        input_answer="PMAY provides housing subsidies to eligible rural households.",
        status="COMPLETED",
        claims_count=1,
        processing_time_ms=210.0,
        summary="PMAY guidelines verified.",
        started_at=now,
        completed_at=now + timedelta(seconds=2),
        created_at=now,
    )

    db_session.add_all([run1, run2, run3])
    db_session.flush()

    # Claims for Run 1
    claim1_1 = ClaimRecord(
        id=uuid.UUID("aaaa0001-0000-0000-0000-000000000000"),
        verification_id=run1.id,
        claim_identifier="claim-001",
        claim_text="PM-KISAN provides Rs 6,000 annually.",
        claim_index=0,
        claim_type="factual",
        status="VERIFIED",
        classification_category="financial",
        classification_confidence=0.98,
        classification_rationale="Monetary benefit proposition.",
        created_at=now - timedelta(hours=2),
    )
    claim1_2 = ClaimRecord(
        id=uuid.UUID("aaaa0002-0000-0000-0000-000000000000"),
        verification_id=run1.id,
        claim_identifier="claim-002",
        claim_text="Farmers must register online.",
        claim_index=1,
        claim_type="factual",
        status="VERIFIED",
        classification_category="eligibility",
        classification_confidence=0.92,
        classification_rationale="Registration requirement.",
        created_at=now - timedelta(hours=2),
    )
    db_session.add_all([claim1_1, claim1_2])
    db_session.flush()

    # Evidence for Claim 1_1
    ev1 = EvidenceRecord(
        id=uuid.UUID("eeee0001-0000-0000-0000-000000000000"),
        claim_id=claim1_1.id,
        evidence_identifier="ev-001",
        chunk_id="chunk-pmk-01",
        source_id="pm-kisan-guidelines",
        source_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        scheme_name="PM-KISAN",
        rank=1,
        page_number=4,
        end_page=5,
        similarity_score=0.91,
        composite_score=0.95,
        confidence=0.96,
        relationship_type="SUPPORTS",
        is_external=False,
        content_sha256="abc123hash",
        passage_quote="Under the Scheme, Rs 6000/- per year is transferred in three installments.",
        created_at=now - timedelta(hours=2),
    )
    ev2 = EvidenceRecord(
        id=uuid.UUID("eeee0002-0000-0000-0000-000000000000"),
        claim_id=claim1_1.id,
        evidence_identifier="ev-002",
        chunk_id="chunk-pmk-ext-01",
        source_id="pib-pmkisan-update",
        source_title="PIB PM-KISAN Press Release",
        source_url="https://pib.gov.in/pmkisan.pdf",
        scheme_name="PM-KISAN",
        rank=2,
        page_number=1,
        end_page=1,
        similarity_score=0.85,
        composite_score=0.88,
        confidence=0.90,
        relationship_type="SUPPORTS",
        is_external=True,
        content_sha256="def456hash",
        passage_quote="The financial benefit of Rs. 6,000 per annum is deposited into bank accounts.",
        created_at=now - timedelta(hours=2),
    )
    db_session.add_all([ev1, ev2])

    # Signals for Claim 1_1
    sig1 = VerificationSignal(
        id=uuid.UUID("bbbb0001-0000-0000-0000-000000000000"),
        claim_id=claim1_1.id,
        signal_name="NLI",
        signal_status="SUCCESS",
        confidence=0.96,
        details={"label": "entailment", "probabilities": {"entailment": 0.96, "neutral": 0.03, "contradiction": 0.01}},
        explanation="Evidence explicitly entails that ₹6,000 is provided annually.",
        created_at=now - timedelta(hours=2),
    )
    sig2 = VerificationSignal(
        id=uuid.UUID("bbbb0002-0000-0000-0000-000000000000"),
        claim_id=claim1_1.id,
        signal_name="CONSISTENCY",
        signal_status="SUCCESS",
        confidence=1.0,
        details={"claim_numbers": [6000.0], "evidence_numbers": [6000.0], "matches": True},
        explanation="Numerical amount Rs 6,000 exactly matches official evidence.",
        created_at=now - timedelta(hours=2),
    )
    db_session.add_all([sig1, sig2])
    db_session.commit()

    return {
        "runs": [run1, run2, run3],
        "claims": [claim1_1, claim1_2],
        "evidence": [ev1, ev2],
        "signals": [sig1, sig2],
    }


# ── Tests for GET /api/v1/verifications ────────────────────────────────────────

class TestListVerificationsEndpoint:
    def test_list_verifications_empty_database(self, client: TestClient):
        response = client.get("/api/v1/verifications")
        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []
        assert data["total"] == 0
        assert data["limit"] == 50
        assert data["offset"] == 0
        assert data["has_more"] is False

    def test_list_verifications_returns_newest_first(self, client: TestClient, seeded_db):
        response = client.get("/api/v1/verifications")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["items"]) == 3
        assert data["has_more"] is False

        # Verify ordering: Run 3 (newest), then Run 2, then Run 1 (oldest)
        item_ids = [item["id"] for item in data["items"]]
        assert item_ids == [
            "33333333-3333-3333-3333-333333333333",
            "22222222-2222-2222-2222-222222222222",
            "11111111-1111-1111-1111-111111111111",
        ]

    def test_list_verifications_pagination(self, client: TestClient, seeded_db):
        # Page 1: limit=2, offset=0
        r1 = client.get("/api/v1/verifications?limit=2&offset=0")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["total"] == 3
        assert len(d1["items"]) == 2
        assert d1["limit"] == 2
        assert d1["offset"] == 0
        assert d1["has_more"] is True
        assert d1["items"][0]["id"] == "33333333-3333-3333-3333-333333333333"
        assert d1["items"][1]["id"] == "22222222-2222-2222-2222-222222222222"

        # Page 2: limit=2, offset=2
        r2 = client.get("/api/v1/verifications?limit=2&offset=2")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["total"] == 3
        assert len(d2["items"]) == 1
        assert d2["limit"] == 2
        assert d2["offset"] == 2
        assert d2["has_more"] is False
        assert d2["items"][0]["id"] == "11111111-1111-1111-1111-111111111111"

    def test_list_verifications_status_filter(self, client: TestClient, seeded_db):
        # Filter completed
        r_comp = client.get("/api/v1/verifications?status=COMPLETED")
        assert r_comp.status_code == 200
        d_comp = r_comp.json()
        assert d_comp["total"] == 2
        assert len(d_comp["items"]) == 2
        assert all(item["status"] == "COMPLETED" for item in d_comp["items"])

        # Filter failed
        r_fail = client.get("/api/v1/verifications?status=FAILED")
        assert r_fail.status_code == 200
        d_fail = r_fail.json()
        assert d_fail["total"] == 1
        assert len(d_fail["items"]) == 1
        assert d_fail["items"][0]["id"] == "22222222-2222-2222-2222-222222222222"

        # Filter non-existent status
        r_none = client.get("/api/v1/verifications?status=NONEXISTENT")
        assert r_none.status_code == 200
        d_none = r_none.json()
        assert d_none["total"] == 0
        assert d_none["items"] == []

    def test_list_verifications_bad_query_parameters_returns_400(self, client: TestClient):
        # limit < 1
        r1 = client.get("/api/v1/verifications?limit=0")
        assert r1.status_code == 400
        assert "limit must be between 1 and 100" in r1.json()["detail"]

        # limit > 100
        r2 = client.get("/api/v1/verifications?limit=101")
        assert r2.status_code == 400
        assert "limit must be between 1 and 100" in r2.json()["detail"]

        # offset < 0
        r3 = client.get("/api/v1/verifications?offset=-1")
        assert r3.status_code == 400
        assert "offset must be greater than or equal to 0" in r3.json()["detail"]

    def test_list_verifications_invalid_type_returns_422(self, client: TestClient):
        response = client.get("/api/v1/verifications?limit=abc")
        assert response.status_code == 422
        assert response.json()["error"] == "Validation Error"


# ── Tests for GET /api/v1/verifications/{verification_id} ──────────────────────

class TestGetVerificationRunDetailEndpoint:
    def test_get_run_detail_success_200(self, client: TestClient, seeded_db):
        run_id = "11111111-1111-1111-1111-111111111111"
        response = client.get(f"/api/v1/verifications/{run_id}")
        assert response.status_code == 200
        data = response.json()

        assert data["id"] == run_id
        assert data["request_id"] == "req-hist-001"
        assert data["source_answer_id"] == "ans-001"
        assert data["query_scheme"] == "PM-KISAN"
        assert data["reference_date"] == "2024-01-01"
        assert "PM-KISAN provides Rs 6,000 annually" in data["input_answer"]
        assert data["status"] == "COMPLETED"
        assert data["claims_count"] == 2
        assert data["processing_time_ms"] == 125.5
        assert "verified through official guidelines" in data["summary"]
        assert data["processing_error"] is None
        assert "created_at" in data
        assert "started_at" in data
        assert "completed_at" in data

    def test_get_run_detail_failed_run_includes_error(self, client: TestClient, seeded_db):
        run_id = "22222222-2222-2222-2222-222222222222"
        response = client.get(f"/api/v1/verifications/{run_id}")
        assert response.status_code == 200
        data = response.json()

        assert data["id"] == run_id
        assert data["status"] == "FAILED"
        assert "Simulated pipeline timeout" in data["processing_error"]

    def test_get_run_detail_not_found_returns_404(self, client: TestClient, seeded_db):
        missing_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/verifications/{missing_id}")
        assert response.status_code == 404
        assert f"Verification run '{missing_id}' not found" in response.json()["detail"]

    def test_get_run_detail_invalid_uuid_returns_422(self, client: TestClient):
        response = client.get("/api/v1/verifications/not-a-valid-uuid")
        assert response.status_code == 422
        assert response.json()["error"] == "Validation Error"


# ── Tests for GET /api/v1/verifications/{verification_id}/claims ───────────────

class TestListClaimsForRunEndpoint:
    def test_list_claims_success_ordered_by_index(self, client: TestClient, seeded_db):
        run_id = "11111111-1111-1111-1111-111111111111"
        response = client.get(f"/api/v1/verifications/{run_id}/claims")
        assert response.status_code == 200
        claims = response.json()
        assert len(claims) == 2

        # Verify ordering: claim_index 0, then 1
        assert claims[0]["claim_index"] == 0
        assert claims[0]["claim_identifier"] == "claim-001"
        assert claims[0]["claim_text"] == "PM-KISAN provides Rs 6,000 annually."
        assert claims[0]["classification_category"] == "financial"
        assert claims[0]["classification_confidence"] == 0.98

        assert claims[1]["claim_index"] == 1
        assert claims[1]["claim_identifier"] == "claim-002"
        assert claims[1]["claim_text"] == "Farmers must register online."
        assert claims[1]["classification_category"] == "eligibility"

    def test_list_claims_empty_for_run_with_no_claims(self, client: TestClient, seeded_db):
        # Run 3 has no claims inserted
        run_id = "33333333-3333-3333-3333-333333333333"
        response = client.get(f"/api/v1/verifications/{run_id}/claims")
        assert response.status_code == 200
        assert response.json() == []

    def test_list_claims_non_existent_run_returns_404(self, client: TestClient, seeded_db):
        missing_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/verifications/{missing_id}/claims")
        assert response.status_code == 404
        assert f"Verification run '{missing_id}' not found" in response.json()["detail"]

    def test_list_claims_invalid_uuid_returns_422(self, client: TestClient):
        response = client.get("/api/v1/verifications/invalid-uuid/claims")
        assert response.status_code == 422
        assert response.json()["error"] == "Validation Error"


# ── Tests for GET /api/v1/claims/{claim_id}/evidence ───────────────────────────

class TestListEvidenceForClaimEndpoint:
    def test_list_evidence_success_ordered_by_rank(self, client: TestClient, seeded_db):
        claim_id = "aaaa0001-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{claim_id}/evidence")
        assert response.status_code == 200
        evidence_list = response.json()
        assert len(evidence_list) == 2

        # Verify ordering: rank 1, then rank 2
        assert evidence_list[0]["rank"] == 1
        assert evidence_list[0]["evidence_identifier"] == "ev-001"
        assert evidence_list[0]["source_id"] == "pm-kisan-guidelines"
        assert evidence_list[0]["is_external"] is False
        assert evidence_list[0]["relationship_type"] == "SUPPORTS"
        assert evidence_list[0]["composite_score"] == 0.95
        assert "Rs 6000/- per year" in evidence_list[0]["passage_quote"]

        assert evidence_list[1]["rank"] == 2
        assert evidence_list[1]["evidence_identifier"] == "ev-002"
        assert evidence_list[1]["source_id"] == "pib-pmkisan-update"
        assert evidence_list[1]["is_external"] is True
        assert evidence_list[1]["composite_score"] == 0.88

    def test_list_evidence_empty_when_no_evidence_for_claim(self, client: TestClient, seeded_db):
        # Claim 1_2 has no evidence inserted
        claim_id = "aaaa0002-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{claim_id}/evidence")
        assert response.status_code == 200
        assert response.json() == []

    def test_list_evidence_non_existent_claim_returns_404(self, client: TestClient, seeded_db):
        missing_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{missing_id}/evidence")
        assert response.status_code == 404
        assert f"Claim '{missing_id}' not found" in response.json()["detail"]

    def test_list_evidence_invalid_uuid_returns_422(self, client: TestClient):
        response = client.get("/api/v1/claims/invalid-uuid/evidence")
        assert response.status_code == 422
        assert response.json()["error"] == "Validation Error"


# ── Tests for GET /api/v1/claims/{claim_id}/signals ────────────────────────────

class TestListSignalsForClaimEndpoint:
    def test_list_signals_success_preserves_structured_json(self, client: TestClient, seeded_db):
        claim_id = "aaaa0001-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{claim_id}/signals")
        assert response.status_code == 200
        signals = response.json()
        assert len(signals) == 2

        # Verify NLI signal
        nli_sig = next(s for s in signals if s["signal_name"] == "NLI")
        assert nli_sig["signal_status"] == "SUCCESS"
        assert nli_sig["confidence"] == 0.96
        assert isinstance(nli_sig["details"], dict)
        assert nli_sig["details"]["label"] == "entailment"
        assert nli_sig["details"]["probabilities"]["entailment"] == 0.96
        assert "explicitly entails" in nli_sig["explanation"]

        # Verify CONSISTENCY signal
        cons_sig = next(s for s in signals if s["signal_name"] == "CONSISTENCY")
        assert cons_sig["signal_status"] == "SUCCESS"
        assert cons_sig["confidence"] == 1.0
        assert cons_sig["details"]["matches"] is True
        assert cons_sig["details"]["claim_numbers"] == [6000.0]

    def test_list_signals_empty_when_no_signals_for_claim(self, client: TestClient, seeded_db):
        claim_id = "aaaa0002-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{claim_id}/signals")
        assert response.status_code == 200
        assert response.json() == []

    def test_list_signals_non_existent_claim_returns_404(self, client: TestClient, seeded_db):
        missing_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/api/v1/claims/{missing_id}/signals")
        assert response.status_code == 404
        assert f"Claim '{missing_id}' not found" in response.json()["detail"]

    def test_list_signals_invalid_uuid_returns_422(self, client: TestClient):
        response = client.get("/api/v1/claims/invalid-uuid/signals")
        assert response.status_code == 422
        assert response.json()["error"] == "Validation Error"


# ── Tests for Database Unavailable & Error Handling (503) ──────────────────────

class TestDatabaseUnavailableHandling:
    def test_get_db_unconfigured_returns_503(self):
        def failing_get_db():
            raise DatabaseNotConfiguredError("DATABASE_URL is not configured.")
            yield

        app.dependency_overrides[get_db] = failing_get_db
        with TestClient(app) as test_client:
            response = test_client.get("/api/v1/verifications")
            assert response.status_code == 503
            data = response.json()
            assert data["error"] == "Service Unavailable"
            assert data["detail"] == "Database service is unavailable"
        app.dependency_overrides.clear()

    def test_get_db_connection_error_returns_503(self):
        def failing_get_db():
            raise DatabaseConnectionError("Failed to connect to Neon PostgreSQL.")
            yield

        app.dependency_overrides[get_db] = failing_get_db
        with TestClient(app) as test_client:
            response = test_client.get("/api/v1/verifications/11111111-1111-1111-1111-111111111111")
            assert response.status_code == 503
            data = response.json()
            assert data["error"] == "Service Unavailable"
            assert data["detail"] == "Database service is unavailable"
        app.dependency_overrides.clear()

    def test_database_operational_error_during_query_returns_503(self, client: TestClient):
        with patch("verity.db.repositories.VerificationRepository.list_runs", side_effect=OperationalError("SELECT 1", {}, Exception("Database locked"))):
            response = client.get("/api/v1/verifications")
            assert response.status_code == 503
            assert response.json()["detail"] == "Database service is unavailable"

    def test_database_error_does_not_leak_credentials_or_sql(self):
        def credential_leaking_db():
            raise DatabaseConnectionError("Connection to postgresql+psycopg://secret_user:super_secret_password@db.neon.tech/neondb failed")
            yield

        app.dependency_overrides[get_db] = credential_leaking_db
        with TestClient(app) as test_client:
            response = test_client.get("/api/v1/verifications")
            assert response.status_code == 503
            body = response.text
            assert "super_secret_password" not in body
            assert "secret_user" not in body
            assert "neon.tech" not in body
        app.dependency_overrides.clear()


# ── Tests for Read-Only Semantics & OpenAPI Schema ─────────────────────────────

class TestReadOnlySemanticsAndOpenAPI:
    def test_history_endpoints_are_read_only_and_do_not_mutate(self, client: TestClient, seeded_db, db_session: Session):
        run_id = "11111111-1111-1111-1111-111111111111"
        claim_id = "aaaa0001-0000-0000-0000-000000000000"

        # Count runs before
        count_before = db_session.query(VerificationRun).count()

        # Execute GET requests
        client.get("/api/v1/verifications")
        client.get(f"/api/v1/verifications/{run_id}")
        client.get(f"/api/v1/verifications/{run_id}/claims")
        client.get(f"/api/v1/claims/{claim_id}/evidence")
        client.get(f"/api/v1/claims/{claim_id}/signals")

        # Count runs after
        count_after = db_session.query(VerificationRun).count()
        assert count_before == count_after

    def test_non_get_methods_rejected(self, client: TestClient):
        run_id = "11111111-1111-1111-1111-111111111111"
        claim_id = "aaaa0001-0000-0000-0000-000000000000"

        # POST /api/v1/verifications
        r1 = client.post("/api/v1/verifications", json={})
        assert r1.status_code in (404, 405)

        # DELETE /api/v1/verifications/{id}
        r2 = client.delete(f"/api/v1/verifications/{run_id}")
        assert r2.status_code == 405

        # PUT /api/v1/claims/{id}/evidence
        r3 = client.put(f"/api/v1/claims/{claim_id}/evidence", json={})
        assert r3.status_code == 405

    def test_openapi_schema_contains_history_routes(self, client: TestClient):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        paths = schema["paths"]

        assert "/api/v1/verifications" in paths
        assert "get" in paths["/api/v1/verifications"]

        assert "/api/v1/verifications/{verification_id}" in paths
        assert "get" in paths["/api/v1/verifications/{verification_id}"]

        assert "/api/v1/verifications/{verification_id}/claims" in paths
        assert "get" in paths["/api/v1/verifications/{verification_id}/claims"]

        assert "/api/v1/claims/{claim_id}/evidence" in paths
        assert "get" in paths["/api/v1/claims/{claim_id}/evidence"]

        assert "/api/v1/claims/{claim_id}/signals" in paths
        assert "get" in paths["/api/v1/claims/{claim_id}/signals"]
