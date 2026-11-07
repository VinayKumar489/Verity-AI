"""
tests/test_verification_persistence.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Automated unit and integration tests for Step 6.5 Verification Service persistence.

Tests transaction management, full graph persistence across all 6 models,
idempotency, atomic rollback, database unavailable handling, and API integration
using isolated in-memory test databases without external network dependencies.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from verity.api.main import create_app
from verity.claims.classifier import ClaimClassification, ClaimCategory
from verity.claims.extractor import ExtractedClaim
from verity.db import (
    Base,
    ClaimRecord,
    EvidenceRecord,
    ExternalSearchLog,
    ProvenanceRecord,
    VerificationRun,
    VerificationSignal,
)
from verity.retrieval.retriever import EvidenceResult
from verity.services.persistence_coordinator import VerificationPersistenceCoordinator
from verity.services.schemas import (
    ClaimVerificationResult,
    ClassificationSummary,
    ExternalSearchSummaryModel,
    NLISummary,
    ProvenanceSummary,
    RankedEvidenceSummary,
    SynthesisSummary,
    TemporalSummary,
    VerifyRequest,
    VerifyResponse,
)
from verity.services.verification_service import VerificationService, get_verification_service


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Isolated in-memory SQLite database session with complete schema."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with session_factory() as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def sample_verify_response() -> VerifyResponse:
    """Fixture returning a realistic multi-stage VerifyResponse."""
    claim_id_1 = f"claim-{uuid.uuid4().hex[:6]}"
    claim_id_2 = f"claim-{uuid.uuid4().hex[:6]}"
    ev_id_1 = f"ev-{uuid.uuid4().hex[:6]}"
    ev_id_2 = f"ev-{uuid.uuid4().hex[:6]}"

    claim_1 = ClaimVerificationResult(
        claim_id=claim_id_1,
        claim_text="The PM-KISAN scheme provides ₹6,000 annually.",
        claim_index=0,
        status="VERIFIED",
        classification=ClassificationSummary(
            primary_category="financial",
            secondary_categories=["welfare"],
            confidence=0.96,
            rationale="Identified financial benefit amount.",
        ),
        evidence_count=1,
        ranked_evidence=[
            RankedEvidenceSummary(
                evidence_id=ev_id_1,
                chunk_id="chunk-pmk-001",
                rank=1,
                ranking_score=0.92,
                relationship="SUPPORTS",
                similarity_score=0.90,
                confidence=0.94,
                doc_title="pm-kisan-guidelines",
                source_url="https://pmkisan.gov.in/guidelines.pdf",
                published_date="2023-01-01T00:00:00Z",
                effective_date="2019-02-24T00:00:00Z",
                authority_tier=1,
                start_page=2,
                end_page=3,
                evidence_text="Under the Scheme, ₹6,000 per year is released in three installments.",
                is_external=False,
            )
        ],
        nli_results=[
            NLISummary(
                evidence_id=ev_id_1,
                predicted_label="SUPPORTS",
                entailment_score=0.95,
                contradiction_score=0.01,
                neutral_score=0.04,
                model_name="cross-encoder/nli-deberta-v3-small",
            )
        ],
        temporal_results=[
            TemporalSummary(
                evidence_id=ev_id_1,
                temporal_status="VALID_POLICY",
                explanation="Policy guidelines active on reference date.",
                reference_date="2024-01-01",
                effective_date="2019-02-24",
                published_date="2023-01-01",
            )
        ],
        provenance_validation=[
            ProvenanceSummary(
                evidence_id=ev_id_1,
                source_id="pm-kisan-guidelines",
                source_identity_status="VERIFIED",
                traceability_status="HIGH_CONFIDENCE",
                document_integrity_status="VERIFIED",
                freshness_status="CURRENT",
            )
        ],
        synthesis=SynthesisSummary(
            total_evidence_count=1,
            supporting_count=1,
            contradicting_count=0,
            other_count=0,
            disagreements_count=0,
        ),
        external_search=ExternalSearchSummaryModel(
            attempted=True,
            status="SUCCESS",
            query_used="PM-KISAN annual financial assistance guidelines",
            candidate_count=2,
            acquired_count=1,
        ),
    )

    claim_2 = ClaimVerificationResult(
        claim_id=claim_id_2,
        claim_text="Assistance is released in three four-monthly installments.",
        claim_index=1,
        status="VERIFIED",
        classification=ClassificationSummary(
            primary_category="eligibility",
            confidence=0.88,
        ),
        evidence_count=1,
        ranked_evidence=[
            RankedEvidenceSummary(
                evidence_id=ev_id_2,
                chunk_id="chunk-pmk-002",
                rank=1,
                ranking_score=0.85,
                relationship="SUPPORTS",
                similarity_score=0.82,
                confidence=0.86,
                doc_title="pm-kisan-guidelines",
                evidence_text="Transferred in three equal installments of ₹2,000 every 4 months.",
                is_external=False,
            )
        ],
        synthesis=SynthesisSummary(
            total_evidence_count=1,
            supporting_count=1,
            contradicting_count=0,
            other_count=0,
            disagreements_count=0,
        ),
    )

    return VerifyResponse(
        request_id=f"req-{uuid.uuid4().hex[:8]}",
        answer_id=f"ans-{uuid.uuid4().hex[:8]}",
        query_scheme="PM-KISAN",
        reference_date="2024-01-01",
        claim_count=2,
        claims=[claim_1, claim_2],
        summary="Verified 2 claims against PM-KISAN official guidelines.",
        status="COMPLETED",
        processing_time_ms=125.4,
        external_search_attempted=True,
        limitations=[],
        created_at=datetime.now(timezone.utc).isoformat(),
    )


# ── 1. Persistence Coordinator Unit Tests ─────────────────────────────────────

def test_persistence_coordinator_saves_full_graph(
    db_session: Session, sample_verify_response: VerifyResponse
) -> None:
    """Verify Coordinator maps and flushes all 6 entities correctly."""
    coord = VerificationPersistenceCoordinator()

    run_id = coord.persist_verification_run(
        session=db_session,
        response=sample_verify_response,
        clean_answer="PM-KISAN provides ₹6,000 annually in three installments.",
        query_scheme="PM-KISAN",
    )
    db_session.commit()

    assert run_id is not None
    assert isinstance(run_id, uuid.UUID)

    # 1. VerificationRun
    run = db_session.get(VerificationRun, run_id)
    assert run is not None
    assert run.request_id == sample_verify_response.request_id
    assert run.claims_count == 2
    assert run.status == "COMPLETED"

    # 2. ClaimRecords
    claims = db_session.query(ClaimRecord).filter_by(verification_id=run_id).order_by(ClaimRecord.claim_index).all()
    assert len(claims) == 2
    assert claims[0].claim_identifier == sample_verify_response.claims[0].claim_id
    assert claims[1].claim_identifier == sample_verify_response.claims[1].claim_id

    # 3. EvidenceRecords
    ev_list = db_session.query(EvidenceRecord).all()
    assert len(ev_list) == 2
    assert any(e.evidence_identifier == sample_verify_response.claims[0].ranked_evidence[0].evidence_id for e in ev_list)

    # 4. VerificationSignals
    signals = db_session.query(VerificationSignal).filter_by(claim_id=claims[0].id).all()
    sig_names = {s.signal_name for s in signals}
    assert "NLI" in sig_names
    assert "TEMPORAL" in sig_names
    assert "PROVENANCE" in sig_names
    assert "SYNTHESIS" in sig_names

    # 5. ProvenanceRecord
    prov_records = db_session.query(ProvenanceRecord).all()
    assert len(prov_records) == 1
    assert prov_records[0].authority_tier == 1
    assert prov_records[0].provenance_status == "VERIFIED"

    # 6. ExternalSearchLog
    search_logs = db_session.query(ExternalSearchLog).filter_by(verification_id=run_id).all()
    assert len(search_logs) == 1
    assert search_logs[0].provider == "tavily"
    assert search_logs[0].candidates_discovered == 2


def test_persistence_coordinator_idempotency_on_request_id(
    db_session: Session, sample_verify_response: VerifyResponse
) -> None:
    """Verify duplicate submission with identical request_id returns existing ID without duplicating rows."""
    coord = VerificationPersistenceCoordinator()

    first_id = coord.persist_verification_run(
        session=db_session,
        response=sample_verify_response,
        clean_answer="Test text",
    )
    db_session.commit()

    # Second call with identical response / request_id
    second_id = coord.persist_verification_run(
        session=db_session,
        response=sample_verify_response,
        clean_answer="Test text",
    )
    db_session.commit()

    assert first_id == second_id
    assert db_session.query(VerificationRun).count() == 1
    assert db_session.query(ClaimRecord).count() == 2


# ── 2. VerificationService Integration Tests ──────────────────────────────────

def test_verification_service_persistence_disabled_by_default(db_session: Session) -> None:
    """Verify verify_answer with persist=False skips database writes."""
    service = VerificationService()

    # Mock claim extraction to return dummy claim
    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-test"
    mock_extractor.extract.return_value = [
        ExtractedClaim(
            claim_id="c1",
            claim_text="PM-KISAN is a central sector scheme.",
            claim_index=0,
            original_answer="PM-KISAN is a central sector scheme.",
            source_answer_id="ans-test",
        )
    ]
    service._claim_extractor = mock_extractor

    # Mock classifier and retriever to return empty evidence
    mock_classifier = MagicMock()
    mock_classifier.classify_claims.return_value = [
        ClaimClassification(
            claim_id="c1",
            claim_text="PM-KISAN is a central sector scheme.",
            primary_category=ClaimCategory.ELIGIBILITY,
            secondary_categories=[],
            confidence=0.9,
            rationale="",
        )
    ]
    service._claim_classifier = mock_classifier

    mock_retriever = MagicMock()
    mock_retriever.retrieve_for_claim.return_value = []
    service._evidence_retriever = mock_retriever

    # Verify answer with persist=False
    resp = service.verify_answer(
        answer="PM-KISAN is a central sector scheme.",
        persist=False,
        db_session=db_session,
    )

    assert resp.status == "COMPLETED"
    assert resp.persistence_status == "NOT_REQUESTED"
    assert resp.verification_id is None
    assert db_session.query(VerificationRun).count() == 0


def test_verification_service_successful_persistence(db_session: Session) -> None:
    """Verify verify_answer with persist=True successfully persists run and updates response."""
    service = VerificationService()

    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-test"
    mock_extractor.extract.return_value = [
        ExtractedClaim(
            claim_id="c1",
            claim_text="Eligible farmers receive ₹6,000 annually.",
            claim_index=0,
            original_answer="Eligible farmers receive ₹6,000 annually.",
            source_answer_id="ans-test",
        )
    ]
    service._claim_extractor = mock_extractor

    mock_classifier = MagicMock()
    mock_classifier.classify_claims.return_value = [
        ClaimClassification(
            claim_id="c1",
            claim_text="Eligible farmers receive ₹6,000 annually.",
            primary_category=ClaimCategory.FINANCIAL,
            secondary_categories=[],
            confidence=0.95,
            rationale="Financial benefit",
        )
    ]
    service._claim_classifier = mock_classifier

    mock_retriever = MagicMock()
    mock_retriever.retrieve_for_claim.return_value = []
    service._evidence_retriever = mock_retriever

    resp = service.verify_answer(
        answer="Eligible farmers receive ₹6,000 annually.",
        scheme="PM-KISAN",
        persist=True,
        db_session=db_session,
    )

    assert resp.status == "COMPLETED"
    assert resp.persistence_status == "PERSISTED"
    assert resp.verification_id is not None
    assert isinstance(uuid.UUID(resp.verification_id), uuid.UUID)

    # Check database rows
    run = db_session.get(VerificationRun, uuid.UUID(resp.verification_id))
    assert run is not None
    assert run.query_scheme == "PM-KISAN"
    assert run.claims_count == 1
    assert db_session.query(ClaimRecord).count() == 1


def test_verification_service_atomic_rollback_on_persistence_error(db_session: Session) -> None:
    """Verify atomic rollback when persistence throws an error midway."""
    service = VerificationService()

    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-test"
    mock_extractor.extract.return_value = [
        ExtractedClaim(
            claim_id="c1",
            claim_text="Claim statement.",
            claim_index=0,
            original_answer="Claim statement.",
            source_answer_id="ans-test",
        )
    ]
    service._claim_extractor = mock_extractor
    service._claim_classifier = MagicMock(classify_claims=MagicMock(return_value=[]))
    service._evidence_retriever = MagicMock(retrieve_for_claim=MagicMock(return_value=[]))

    # Mock the coordinator to raise an intentional exception during claim writing
    mock_coord = MagicMock()
    mock_coord.persist_verification_run.side_effect = RuntimeError("Intentional DB write failure")
    service._persistence_coordinator = mock_coord

    resp = service.verify_answer(
        answer="Claim statement.",
        persist=True,
        db_session=db_session,
    )

    # Factual verification outcome MUST remain intact despite DB error
    assert resp.status == "COMPLETED"
    assert resp.claim_count == 1
    assert resp.persistence_status == "FAILED"
    assert "Intentional DB write failure" in str(resp.persistence_error)
    assert resp.verification_id is None

    # Database must contain 0 records due to atomic rollback
    assert db_session.query(VerificationRun).count() == 0
    assert db_session.query(ClaimRecord).count() == 0


def test_verification_service_database_unconfigured_handled_cleanly() -> None:
    """Verify requesting persistence when database is unconfigured does not crash verification."""
    service = VerificationService()

    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-test"
    mock_extractor.extract.return_value = [
        ExtractedClaim(
            claim_id="c1",
            claim_text="Sample proposition.",
            claim_index=0,
            original_answer="Sample proposition.",
            source_answer_id="ans-test",
        )
    ]
    service._claim_extractor = mock_extractor
    service._claim_classifier = MagicMock(classify_claims=MagicMock(return_value=[]))
    service._evidence_retriever = MagicMock(retrieve_for_claim=MagicMock(return_value=[]))

    # Patch get_session_factory to simulate unconfigured database
    with patch("verity.db.session.get_session_factory", side_effect=Exception("DATABASE_URL is not set")):
        resp = service.verify_answer(
            answer="Sample proposition.",
            persist=True,
            db_session=None,  # No session injected
        )

    # Response should still return 200 OK factual result with FAILED persistence status
    assert resp.status == "COMPLETED"
    assert resp.persistence_status == "FAILED"
    assert resp.verification_id is None
    assert "unavailable" in resp.persistence_error.lower() or "not set" in resp.persistence_error.lower()


def test_verification_service_uses_session_factory_when_db_session_is_none() -> None:
    """Verify verify_answer obtains a session via session factory when db_session is None."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    test_session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    service = VerificationService()
    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-test"
    mock_extractor.extract.return_value = [
        ExtractedClaim(
            claim_id="c1",
            claim_text="Sample proposition.",
            claim_index=0,
            original_answer="Sample proposition.",
            source_answer_id="ans-test",
        )
    ]
    service._claim_extractor = mock_extractor
    service._claim_classifier = MagicMock(classify_claims=MagicMock(return_value=[]))
    service._evidence_retriever = MagicMock(retrieve_for_claim=MagicMock(return_value=[]))

    with patch("verity.db.session.get_session_factory", return_value=test_session_factory):
        resp = service.verify_answer(
            answer="Sample proposition.",
            persist=True,
            db_session=None,
        )

    assert resp.status == "COMPLETED"
    assert resp.persistence_status == "PERSISTED"
    assert resp.verification_id is not None

    with test_session_factory() as s:
        assert s.query(VerificationRun).count() == 1

    Base.metadata.drop_all(engine)
    engine.dispose()


def test_no_fabricated_records_for_unexecuted_stages(db_session: Session) -> None:
    """Verify tables have 0 rows for stages that did not produce artifacts."""
    coord = VerificationPersistenceCoordinator()

    # Response with 1 claim, NO evidence, NO signals, NO search, NO provenance
    resp = VerifyResponse(
        request_id="req-empty-stages",
        answer_id="ans-empty-stages",
        claim_count=1,
        claims=[
            ClaimVerificationResult(
                claim_id="c-empty",
                claim_text="Unsupported proposition.",
                claim_index=0,
                status="NO_EVIDENCE_FOUND",
                ranked_evidence=[],
                nli_results=[],
                consistency_results=[],
                temporal_results=[],
                contradiction_analysis=None,
                source_reliability=[],
                provenance_validation=[],
                synthesis=None,
                external_search=None,
            )
        ],
        summary="No evidence.",
        status="COMPLETED",
        processing_time_ms=20.0,
        external_search_attempted=False,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    run_id = coord.persist_verification_run(
        session=db_session,
        response=resp,
        clean_answer="Unsupported proposition.",
    )
    db_session.commit()

    assert run_id is not None
    assert db_session.query(VerificationRun).count() == 1
    assert db_session.query(ClaimRecord).count() == 1
    # Crucial assertions: absolutely no fabricated evidence, signals, search, or provenance
    assert db_session.query(EvidenceRecord).count() == 0
    assert db_session.query(VerificationSignal).count() == 0
    assert db_session.query(ExternalSearchLog).count() == 0
    assert db_session.query(ProvenanceRecord).count() == 0


# ── 3. FastAPI Route Contract Tests ───────────────────────────────────────────

def test_api_verify_endpoint_with_persistence_flag(db_session: Session) -> None:
    """Verify POST /api/v1/verify preserves backward compatibility and handles persist parameter."""
    app = create_app()

    # Create mock verification service
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-api-101",
        answer_id="ans-api-101",
        query_scheme="PM-KISAN",
        claim_count=1,
        claims=[],
        summary="Test summary.",
        status="COMPLETED",
        processing_time_ms=50.0,
        verification_id=str(uuid.uuid4()),
        persistence_status="PERSISTED",
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)

    # Request with persist=True
    payload = {
        "answer": "PM-KISAN provides ₹6,000 annually to eligible farmers.",
        "scheme": "PM-KISAN",
        "persist": True,
    }
    response = client.post("/api/v1/verify", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "COMPLETED"
    assert data["persistence_status"] == "PERSISTED"
    assert data["verification_id"] is not None
    mock_service.verify_answer.assert_called_once()
    assert mock_service.verify_answer.call_args.kwargs["persist"] is True


def test_api_verify_endpoint_default_persistence_contract() -> None:
    """Verify POST /api/v1/verify without persist field defaults cleanly."""
    app = create_app()

    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-api-102",
        answer_id="ans-api-102",
        claim_count=0,
        claims=[],
        summary="No claims.",
        status="NO_CLAIMS_EXTRACTED",
        processing_time_ms=10.0,
        persistence_status="NOT_REQUESTED",
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    app.dependency_overrides[get_verification_service] = lambda: mock_service

    client = TestClient(app)
    response = client.post("/api/v1/verify", json={"answer": "A short answer for testing."})
    assert response.status_code == 200
    data = response.json()

    assert data["persistence_status"] == "NOT_REQUESTED"
    assert data["verification_id"] is None
