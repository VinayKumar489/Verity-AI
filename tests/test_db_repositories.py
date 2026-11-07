"""
tests/test_db_repositories.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Automated unit tests for Verity AI repository and CRUD layer.

Verifies CRUD operations, UUID coercions, bulk operations, relationship queries,
filtering, ordering, pagination, missing record handling, and transactional boundaries.
Runs against isolated SQLite in-memory sessions without live network access.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Generator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from verity.db import (
    Base,
    ClaimRecord,
    ClaimRepository,
    EvidenceRecord,
    EvidenceRepository,
    ExternalSearchLog,
    ExternalSearchRepository,
    ProvenanceRecord,
    ProvenanceRepository,
    VerificationRepository,
    VerificationRun,
    VerificationSignal,
    VerificationSignalRepository,
)


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Isolated in-memory SQLite session with full schema initialized."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with session_factory() as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


# ── 1. VerificationRepository Tests ───────────────────────────────────────────

def test_verification_repository_create_and_get(db_session: Session) -> None:
    """Test creating and retrieving a VerificationRun by UUID and request_id."""
    repo = VerificationRepository(db_session)

    run = repo.create(
        input_answer="PM-KISAN provides Rs 6,000 annually.",
        request_id="req-test-101",
        query_scheme="PM-KISAN",
        reference_date=date(2024, 1, 1),
    )

    assert run.id is not None
    assert isinstance(run.id, uuid.UUID)
    assert run.status == "PROCESSING"
    assert run.input_answer == "PM-KISAN provides Rs 6,000 annually."

    # Retrieve by UUID object
    fetched_by_uuid = repo.get_by_id(run.id)
    assert fetched_by_uuid is not None
    assert fetched_by_uuid.id == run.id

    # Retrieve by string UUID representation
    fetched_by_str = repo.get_by_id(str(run.id))
    assert fetched_by_str is not None
    assert fetched_by_str.id == run.id

    # Retrieve by request ID
    fetched_by_req = repo.get_by_request_id("req-test-101")
    assert fetched_by_req is not None
    assert fetched_by_req.id == run.id

    # Non-existent lookups
    assert repo.get_by_id(uuid.uuid4()) is None
    assert repo.get_by_request_id("non-existent-req") is None


def test_verification_repository_pagination_and_sorting(db_session: Session) -> None:
    """Test list_runs with pagination, status filtering, and chronological sorting."""
    repo = VerificationRepository(db_session)

    # Insert 5 runs
    for i in range(5):
        repo.create(
            input_answer=f"Answer proposition {i}",
            request_id=f"req-{i}",
            status="COMPLETED" if i % 2 == 0 else "FAILED",
        )

    assert repo.count_runs() == 5
    assert repo.count_runs(status="COMPLETED") == 3
    assert repo.count_runs(status="FAILED") == 2

    # Paged listing
    page_1 = repo.list_runs(limit=2, offset=0)
    assert len(page_1) == 2

    page_2 = repo.list_runs(limit=2, offset=2)
    assert len(page_2) == 2

    page_3 = repo.list_runs(limit=2, offset=4)
    assert len(page_3) == 1

    # Filtered listing
    completed_runs = repo.list_runs(status="COMPLETED")
    assert len(completed_runs) == 3
    assert all(r.status == "COMPLETED" for r in completed_runs)


def test_verification_repository_updates_and_delete(db_session: Session) -> None:
    """Test updating status, completing run metrics, and deletion."""
    repo = VerificationRepository(db_session)
    run = repo.create(input_answer="Initial answer")

    # Update status to failed
    updated = repo.update_status(run.id, status="FAILED", processing_error="Timeout")
    assert updated is not None
    assert updated.status == "FAILED"
    assert updated.processing_error == "Timeout"

    # Complete run
    completed = repo.complete_run(
        run.id,
        processing_time_ms=250.5,
        summary="Verified successfully.",
        claims_count=3,
    )
    assert completed is not None
    assert completed.status == "COMPLETED"
    assert completed.processing_time_ms == 250.5
    assert completed.completed_at is not None
    assert completed.claims_count == 3

    # Delete run
    deleted = repo.delete_run(run.id)
    assert deleted is True
    assert repo.get_by_id(run.id) is None
    assert repo.delete_run(run.id) is False  # Second delete returns False


# ── 2. ClaimRepository Tests ──────────────────────────────────────────────────

def test_claim_repository_crud_and_ordering(db_session: Session) -> None:
    """Test creating, batch creating, and sequence-preserving claim retrieval."""
    v_repo = VerificationRepository(db_session)
    c_repo = ClaimRepository(db_session)

    run = v_repo.create(input_answer="Answer with claims")

    # Single create
    c1 = c_repo.create(
        verification_id=run.id,
        claim_identifier="claim-001",
        claim_text="Farmer receives assistance.",
        claim_index=0,
        classification_category="eligibility",
        classification_confidence=0.95,
    )
    assert c1.id is not None
    assert c1.claim_identifier == "claim-001"

    # Batch create
    batch_claims = [
        {
            "verification_id": run.id,
            "claim_identifier": "claim-002",
            "claim_text": "Benefit is Rs 6000 per year.",
            "claim_index": 1,
            "classification_category": "financial",
        },
        {
            "verification_id": run.id,
            "claim_identifier": "claim-003",
            "claim_text": "Paid in three installments.",
            "claim_index": 2,
            "classification_category": "financial",
        },
    ]
    created_batch = c_repo.create_many(batch_claims)
    assert len(created_batch) == 2

    # Retrieval preserving claim_index ordering
    all_claims = c_repo.list_by_verification_id(run.id)
    assert len(all_claims) == 3
    assert [c.claim_index for c in all_claims] == [0, 1, 2]
    assert [c.claim_identifier for c in all_claims] == ["claim-001", "claim-002", "claim-003"]

    # Retrieval by identifier
    fetched_c2 = c_repo.get_by_identifier(run.id, "claim-002")
    assert fetched_c2 is not None
    assert fetched_c2.claim_text == "Benefit is Rs 6000 per year."

    # Delete claim
    assert c_repo.delete_claim(c1.id) is True
    assert c_repo.get_by_id(c1.id) is None
    assert len(c_repo.list_by_verification_id(run.id)) == 2


# ── 3. EvidenceRepository Tests ───────────────────────────────────────────────

def test_evidence_repository_crud_and_filtering(db_session: Session) -> None:
    """Test local vs external evidence filtering and chunk/source lookups."""
    v_repo = VerificationRepository(db_session)
    c_repo = ClaimRepository(db_session)
    e_repo = EvidenceRepository(db_session)

    run = v_repo.create(input_answer="Answer")
    claim = c_repo.create(verification_id=run.id, claim_identifier="c-1", claim_text="Fact")

    # Local evidence
    e1 = e_repo.create(
        claim_id=claim.id,
        source_id="pm-kisan-guidelines",
        chunk_id="chunk-01",
        passage_quote="Local passage text.",
        rank=1,
        similarity_score=0.92,
        is_external=False,
    )
    assert e1.id is not None

    # External evidence batch
    batch_evidence = [
        {
            "claim_id": claim.id,
            "source_id": "pib-press-release",
            "chunk_id": "chunk-ext-01",
            "passage_quote": "External press release passage.",
            "rank": 2,
            "similarity_score": 0.88,
            "is_external": True,
        },
        {
            "claim_id": claim.id,
            "source_id": "pm-kisan-guidelines",
            "chunk_id": "chunk-02",
            "passage_quote": "Another local passage.",
            "rank": 3,
            "is_external": False,
        },
    ]
    e_repo.create_many(batch_evidence)

    # List all for claim ordered by rank
    all_ev = e_repo.list_by_claim_id(claim.id)
    assert len(all_ev) == 3
    assert [e.rank for e in all_ev] == [1, 2, 3]

    # Filter local only
    local_ev = e_repo.list_by_claim_id(claim.id, is_external=False)
    assert len(local_ev) == 2
    assert all(e.is_external is False for e in local_ev)

    # Filter external only
    ext_ev = e_repo.list_by_claim_id(claim.id, is_external=True)
    assert len(ext_ev) == 1
    assert ext_ev[0].source_id == "pib-press-release"

    # List by source ID
    pm_ev = e_repo.list_by_source_id("pm-kisan-guidelines")
    assert len(pm_ev) == 2

    # List by chunk ID
    chunk_ev = e_repo.list_by_chunk_id("chunk-01")
    assert len(chunk_ev) == 1
    assert chunk_ev[0].id == e1.id

    # Delete evidence
    assert e_repo.delete_evidence(e1.id) is True
    assert e_repo.get_by_id(e1.id) is None


# ── 4. VerificationSignalRepository Tests ─────────────────────────────────────

def test_signal_repository_crud_and_json_payloads(db_session: Session) -> None:
    """Test recording and querying D1–D7 verification signals with structured details."""
    v_repo = VerificationRepository(db_session)
    c_repo = ClaimRepository(db_session)
    s_repo = VerificationSignalRepository(db_session)

    run = v_repo.create(input_answer="Answer")
    claim = c_repo.create(verification_id=run.id, claim_identifier="c-1", claim_text="Claim")

    sig_nli = s_repo.create(
        claim_id=claim.id,
        signal_name="NLI",
        signal_status="SUCCESS",
        confidence=0.94,
        details={"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04},
        explanation="High entailment confidence.",
    )
    assert sig_nli.id is not None
    assert sig_nli.details["entailment"] == 0.94

    batch_signals = [
        {
            "claim_id": claim.id,
            "signal_name": "CONSISTENCY",
            "confidence": 1.0,
            "details": {"extracted_amount": 6000, "status": "EXACT_MATCH"},
        },
        {
            "claim_id": claim.id,
            "signal_name": "TEMPORAL",
            "confidence": 0.90,
            "details": {"temporal_alignment": "VALID_POLICY"},
        },
    ]
    s_repo.create_many(batch_signals)

    # Retrieve all signals for claim
    signals = s_repo.list_by_claim_id(claim.id)
    assert len(signals) == 3
    sig_names = {s.signal_name for s in signals}
    assert sig_names == {"NLI", "CONSISTENCY", "TEMPORAL"}

    # Retrieve by specific signal name
    nli_lookup = s_repo.get_by_claim_and_signal_name(claim.id, "NLI")
    assert nli_lookup is not None
    assert nli_lookup.id == sig_nli.id
    assert nli_lookup.details["entailment"] == 0.94

    # Non-existent signal name
    assert s_repo.get_by_claim_and_signal_name(claim.id, "NON_EXISTENT") is None

    # Delete signal
    assert s_repo.delete_signal(sig_nli.id) is True
    assert s_repo.get_by_id(sig_nli.id) is None


# ── 5. ExternalSearchRepository Tests ─────────────────────────────────────────

def test_external_search_repository_crud(db_session: Session) -> None:
    """Test recording and querying external discovery audit logs."""
    v_repo = VerificationRepository(db_session)
    search_repo = ExternalSearchRepository(db_session)

    run = v_repo.create(input_answer="Answer")

    log1 = search_repo.create(
        verification_id=run.id,
        query_text="PM-KISAN eligibility criteria guidelines",
        provider="tavily",
        search_triggered=True,
        trigger_reason="local_evidence_insufficient",
        candidates_discovered=5,
        documents_acquired=2,
        search_status="SUCCESS",
        search_metadata={"domains": ["pmkisan.gov.in", "pib.gov.in"], "latency_ms": 140.2},
    )
    assert log1.id is not None
    assert log1.candidates_discovered == 5
    assert log1.search_metadata["domains"] == ["pmkisan.gov.in", "pib.gov.in"]

    log2 = search_repo.create(
        verification_id=run.id,
        query_text="Ayushman Bharat hospital coverage",
        candidates_discovered=0,
        search_status="EMPTY",
    )

    logs = search_repo.list_by_verification_id(run.id)
    assert len(logs) == 2
    assert logs[0].id == log1.id
    assert logs[1].id == log2.id

    assert search_repo.delete_search_log(log1.id) is True
    assert search_repo.get_by_id(log1.id) is None
    assert len(search_repo.list_by_verification_id(run.id)) == 1


# ── 6. ProvenanceRepository Tests ─────────────────────────────────────────────

def test_provenance_repository_crud(db_session: Session) -> None:
    """Test recording and querying source provenance and cryptographic hashes."""
    v_repo = VerificationRepository(db_session)
    c_repo = ClaimRepository(db_session)
    e_repo = EvidenceRepository(db_session)
    p_repo = ProvenanceRepository(db_session)

    run = v_repo.create(input_answer="Answer")
    claim = c_repo.create(verification_id=run.id, claim_identifier="c-1", claim_text="Claim")
    ev = e_repo.create(claim_id=claim.id, source_id="pm-kisan-guidelines", passage_quote="Quote")

    prov = p_repo.create(
        evidence_record_id=ev.id,
        source_id="pm-kisan-guidelines",
        original_url="https://pmkisan.gov.in/guidelines.pdf",
        content_sha256="abc1234567890abcdef1234567890abcdef",
        authority_tier=1,
        integrity_status="VERIFIED",
        provenance_status="VALID",
        freshness_status="CURRENT",
        downloaded_date=date(2024, 1, 15),
    )
    assert prov.id is not None
    assert prov.content_sha256 == "abc1234567890abcdef1234567890abcdef"
    assert prov.authority_tier == 1

    # Lookup by evidence ID
    by_ev = p_repo.list_by_evidence_id(ev.id)
    assert len(by_ev) == 1
    assert by_ev[0].id == prov.id

    # Lookup by source ID
    by_src = p_repo.list_by_source_id("pm-kisan-guidelines")
    assert len(by_src) == 1
    assert by_src[0].id == prov.id

    # Lookup by evidence and source
    exact_lookup = p_repo.get_by_evidence_and_source(ev.id, "pm-kisan-guidelines")
    assert exact_lookup is not None
    assert exact_lookup.id == prov.id

    # Batch create
    batch_prov = [
        {
            "evidence_record_id": ev.id,
            "source_id": "pib-circular",
            "authority_tier": 2,
            "provenance_status": "VALID",
        }
    ]
    created_batch = p_repo.create_many(batch_prov)
    assert len(created_batch) == 1
    assert len(p_repo.list_by_evidence_id(ev.id)) == 2

    # Delete
    assert p_repo.delete_provenance(prov.id) is True
    assert p_repo.get_by_id(prov.id) is None


# ── 7. Transactional Boundaries & Rollback Tests ──────────────────────────────

def test_repositories_do_not_commit_and_support_rollback(db_session: Session) -> None:
    """Verify repository operations do not commit automatically and changes roll back cleanly."""
    v_repo = VerificationRepository(db_session)
    c_repo = ClaimRepository(db_session)

    # 1. Create run and claim inside an uncommitted transaction
    run = v_repo.create(input_answer="Uncommitted text", request_id="req-uncommitted")
    claim = c_repo.create(verification_id=run.id, claim_identifier="c-temp", claim_text="Temp claim")

    # The entities have flushed IDs
    run_id = run.id
    claim_id = claim.id
    assert run_id is not None
    assert claim_id is not None

    # Verify they can be found within the current active session
    assert v_repo.get_by_id(run_id) is not None
    assert c_repo.get_by_id(claim_id) is not None

    # 2. Rollback the active transaction
    db_session.rollback()

    # 3. Verify records were NOT committed and no longer exist in the database
    assert v_repo.get_by_id(run_id) is None
    assert c_repo.get_by_id(claim_id) is None
    assert v_repo.get_by_request_id("req-uncommitted") is None


def test_repositories_exported_from_db_package() -> None:
    """Verify all repository classes and BaseRepository are exported from verity.db."""
    import verity.db as db
    import verity.db.repositories as repos_pkg

    expected = [
        "BaseRepository",
        "VerificationRepository",
        "ClaimRepository",
        "EvidenceRepository",
        "VerificationSignalRepository",
        "ExternalSearchRepository",
        "ProvenanceRepository",
    ]
    for cls_name in expected:
        assert hasattr(db, cls_name), f"Missing {cls_name} in verity.db"
        assert hasattr(repos_pkg, cls_name), f"Missing {cls_name} in verity.db.repositories"


def test_base_repository_count_and_helpers(db_session: Session) -> None:
    """Verify BaseRepository count and UUID coercion helpers."""
    v_repo = VerificationRepository(db_session)
    assert v_repo.count() == 0

    run = v_repo.create(input_answer="Answer for count")
    assert v_repo.count() == 1

    # Test BaseRepository._ensure_uuid
    uid = uuid.uuid4()
    assert v_repo._ensure_uuid(uid) == uid
    assert v_repo._ensure_uuid(str(uid)) == uid
