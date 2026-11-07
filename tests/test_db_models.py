"""
tests/test_db_models.py
~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Verity AI SQLAlchemy 2.x ORM models and schema.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Generator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateTable

import verity.db as db
from verity.db import (
    Base,
    ClaimRecord,
    EvidenceRecord,
    ExternalSearchLog,
    ProvenanceRecord,
    VerificationRun,
    VerificationSignal,
)


@pytest.fixture
def in_memory_session() -> Generator[Session, None, None]:
    """Provides an isolated in-memory SQLite session with all tables created."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with session_factory() as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_models_exported_from_db_packages() -> None:
    """Verify all 6 ORM models and Base are exported from verity.db and verity.db.models."""
    import verity.db.models as models_pkg

    expected_models = [
        "VerificationRun",
        "ClaimRecord",
        "EvidenceRecord",
        "VerificationSignal",
        "ExternalSearchLog",
        "ProvenanceRecord",
    ]
    for model_name in expected_models:
        assert hasattr(db, model_name), f"Missing {model_name} in verity.db"
        assert hasattr(models_pkg, model_name), f"Missing {model_name} in verity.db.models"
    assert hasattr(db, "Base")


def test_metadata_table_registration() -> None:
    """Verify all 6 table schemas are registered on Base.metadata."""
    expected_tables = {
        "verification_runs",
        "claims",
        "evidence_records",
        "verification_signals",
        "external_search_logs",
        "provenance_records",
    }
    actual_tables = set(Base.metadata.tables.keys())
    assert expected_tables.issubset(actual_tables)


def test_foreign_key_definitions_and_cascades() -> None:
    """Verify foreign key target columns and ON DELETE CASCADE integrity across tables."""
    fk_map = {}
    for table_name, table in Base.metadata.tables.items():
        for fk in table.foreign_keys:
            fk_map[f"{table_name}.{fk.parent.name}"] = (fk.target_fullname, fk.ondelete)

    assert fk_map["claims.verification_id"] == ("verification_runs.id", "CASCADE")
    assert fk_map["evidence_records.claim_id"] == ("claims.id", "CASCADE")
    assert fk_map["verification_signals.claim_id"] == ("claims.id", "CASCADE")
    assert fk_map["external_search_logs.verification_id"] == ("verification_runs.id", "CASCADE")
    assert fk_map["provenance_records.evidence_record_id"] == ("evidence_records.id", "CASCADE")


def test_indexes_registration() -> None:
    """Verify appropriate indexes are defined on models for query performance."""
    tables = Base.metadata.tables

    # verification_runs indexes
    v_indexes = {idx.name for idx in tables["verification_runs"].indexes}
    assert "ix_verification_runs_request_id" in v_indexes
    assert "ix_verification_runs_status" in v_indexes
    assert "ix_verification_runs_created_at_desc" in v_indexes

    # claims indexes
    c_indexes = {idx.name for idx in tables["claims"].indexes}
    assert "ix_claims_verification_id" in c_indexes
    assert "ix_claims_claim_identifier" in c_indexes
    assert "ix_claims_verification_id_index" in c_indexes

    # evidence_records indexes
    e_indexes = {idx.name for idx in tables["evidence_records"].indexes}
    assert "ix_evidence_records_claim_id" in e_indexes
    assert "ix_evidence_records_source_id" in e_indexes
    assert "ix_evidence_records_claim_rank" in e_indexes

    # verification_signals indexes
    s_indexes = {idx.name for idx in tables["verification_signals"].indexes}
    assert "ix_verification_signals_claim_id" in s_indexes
    assert "ix_verification_signals_signal_name" in s_indexes
    assert "ix_verification_signals_claim_signal" in s_indexes

    # external_search_logs indexes
    search_indexes = {idx.name for idx in tables["external_search_logs"].indexes}
    assert "ix_external_search_logs_verification_id" in search_indexes

    # provenance_records indexes
    p_indexes = {idx.name for idx in tables["provenance_records"].indexes}
    assert "ix_provenance_records_evidence_record_id" in p_indexes
    assert "ix_provenance_records_source_id" in p_indexes


def test_postgresql_ddl_compilation() -> None:
    """Verify DDL compiles cleanly under postgresql dialect with UUID and JSONB types."""
    pg_dialect = postgresql.dialect()
    for table_name in [
        "verification_runs",
        "claims",
        "evidence_records",
        "verification_signals",
        "external_search_logs",
        "provenance_records",
    ]:
        table = Base.metadata.tables[table_name]
        ddl = str(CreateTable(table).compile(dialect=pg_dialect))
        assert "CREATE TABLE " + table_name in ddl
        assert "UUID" in ddl

    # Verify JSONB in tables that contain structured json
    signals_ddl = str(CreateTable(Base.metadata.tables["verification_signals"]).compile(dialect=pg_dialect))
    assert "details JSONB" in signals_ddl

    search_ddl = str(CreateTable(Base.metadata.tables["external_search_logs"]).compile(dialect=pg_dialect))
    assert "search_metadata JSONB" in search_ddl


def test_orm_instance_creation_and_defaults(in_memory_session: Session) -> None:
    """Verify default values and column attributes when persisting ORM objects."""
    vrun = VerificationRun(input_answer="Under PM-KISAN, farmers receive Rs 6,000 per year.")
    claim = ClaimRecord(
        verification_run=vrun,
        claim_identifier="claim-001",
        claim_text="Farmers receive Rs 6,000 per year.",
    )
    ev = EvidenceRecord(
        claim=claim,
        source_id="pm-kisan-guidelines",
        passage_quote="PM-KISAN provides Rs 6,000.",
    )
    sig = VerificationSignal(
        claim=claim,
        signal_name="NLI",
    )
    search = ExternalSearchLog(
        verification_run=vrun,
        query_text="PM-KISAN eligibility criteria",
    )
    prov = ProvenanceRecord(
        evidence_record=ev,
        source_id="pm-kisan-guidelines",
    )

    in_memory_session.add_all([vrun, claim, ev, sig, search, prov])
    in_memory_session.flush()

    assert vrun.status == "PROCESSING"
    assert vrun.claims_count == 0
    assert vrun.id is not None
    assert isinstance(vrun.id, uuid.UUID)
    assert vrun.started_at is not None
    assert vrun.created_at is not None

    assert claim.claim_index == 0
    assert claim.claim_type == "factual"
    assert claim.status == "VERIFIED"
    assert claim.id is not None
    assert isinstance(claim.id, uuid.UUID)

    assert ev.rank == 1
    assert ev.is_external is False
    assert ev.id is not None
    assert isinstance(ev.id, uuid.UUID)

    assert sig.signal_status == "SUCCESS"
    assert sig.id is not None
    assert isinstance(sig.id, uuid.UUID)

    assert search.provider == "tavily"
    assert search.search_triggered is True
    assert search.candidates_discovered == 0
    assert search.documents_acquired == 0
    assert search.search_status == "SUCCESS"
    assert search.id is not None

    assert prov.source_id == "pm-kisan-guidelines"
    assert prov.id is not None


def test_orm_in_memory_persistence_and_relationships(in_memory_session: Session) -> None:
    """Verify full graph persistence and bidirectional relationship traversal."""
    vrun = VerificationRun(
        request_id="req-test-001",
        source_answer_id="ans-hash-001",
        query_scheme="PM-KISAN",
        reference_date=date(2024, 1, 1),
        input_answer="PM-KISAN provides Rs 6000 per year in three installments.",
        status="COMPLETED",
        claims_count=1,
        processing_time_ms=145.2,
        summary="Claim verified against official scheme guidelines.",
    )

    claim = ClaimRecord(
        claim_identifier="claim-001",
        claim_text="PM-KISAN provides Rs 6000 per year.",
        claim_index=0,
        claim_type="factual",
        status="VERIFIED",
        classification_category="financial",
        classification_confidence=0.98,
        classification_rationale="Identified direct benefit transfer financial amount.",
    )
    vrun.claims.append(claim)

    search_log = ExternalSearchLog(
        claim_identifier="claim-001",
        query_text="PM-KISAN financial benefit guidelines",
        provider="tavily",
        search_triggered=True,
        trigger_reason="Verification pipeline audit",
        candidates_discovered=3,
        documents_acquired=1,
        search_status="SUCCESS",
        search_metadata={"domains": ["pmkisan.gov.in"], "latency_ms": 120.5},
    )
    vrun.external_search_logs.append(search_log)

    evidence = EvidenceRecord(
        evidence_identifier="ev-001",
        chunk_id="pmkisan-chunk-002",
        source_id="pm-kisan-official-guidelines",
        source_title="PM-KISAN Operational Guidelines",
        source_url="https://pmkisan.gov.in/guidelines.pdf",
        scheme_name="PM-KISAN",
        rank=1,
        page_number=3,
        end_page=3,
        similarity_score=0.91,
        composite_score=0.95,
        confidence=0.93,
        relationship_type="SUPPORTS",
        is_external=False,
        content_sha256="abc123sha256fakehash",
        passage_quote="Under the Scheme, an amount of Rs 6000 per year is released in three installments.",
    )
    claim.evidence_records.append(evidence)

    signal = VerificationSignal(
        signal_name="NLI",
        signal_status="SUCCESS",
        confidence=0.96,
        details={"entailment": 0.96, "contradiction": 0.01, "neutral": 0.03},
        explanation="Textual premise entails the hypothesis with high confidence.",
    )
    claim.verification_signals.append(signal)

    provenance = ProvenanceRecord(
        source_id="pm-kisan-official-guidelines",
        original_url="https://pmkisan.gov.in/guidelines.pdf",
        content_sha256="abc123sha256fakehash",
        downloaded_date=date(2024, 1, 15),
        authority_tier=1,
        integrity_status="VERIFIED",
        provenance_status="VALID",
        freshness_status="CURRENT",
    )
    evidence.provenance_records.append(provenance)

    in_memory_session.add(vrun)
    in_memory_session.commit()

    run_id = vrun.id
    assert run_id is not None

    # Query back in a clean session state
    in_memory_session.expire_all()
    queried_run = in_memory_session.get(VerificationRun, run_id)
    assert queried_run is not None
    assert queried_run.request_id == "req-test-001"
    assert len(queried_run.claims) == 1
    assert len(queried_run.external_search_logs) == 1

    queried_claim = queried_run.claims[0]
    assert queried_claim.claim_identifier == "claim-001"
    assert queried_claim.verification_run.id == run_id
    assert len(queried_claim.evidence_records) == 1
    assert len(queried_claim.verification_signals) == 1

    queried_ev = queried_claim.evidence_records[0]
    assert queried_ev.source_id == "pm-kisan-official-guidelines"
    assert queried_ev.claim.id == queried_claim.id
    assert len(queried_ev.provenance_records) == 1

    queried_sig = queried_claim.verification_signals[0]
    assert queried_sig.signal_name == "NLI"
    assert queried_sig.claim.id == queried_claim.id
    assert queried_sig.details["entailment"] == 0.96

    queried_prov = queried_ev.provenance_records[0]
    assert queried_prov.authority_tier == 1
    assert queried_prov.evidence_record.id == queried_ev.id


def test_cascade_deletion_from_verification_run(in_memory_session: Session) -> None:
    """Verify deleting a VerificationRun cascades to claims, evidence, signals, search, provenance."""
    vrun = VerificationRun(input_answer="Scheme details answer.")
    claim = ClaimRecord(claim_identifier="c-1", claim_text="Claim 1")
    vrun.claims.append(claim)
    search_log = ExternalSearchLog(query_text="search query")
    vrun.external_search_logs.append(search_log)

    evidence = EvidenceRecord(
        source_id="src-1",
        passage_quote="Evidence passage quote.",
    )
    claim.evidence_records.append(evidence)

    signal = VerificationSignal(signal_name="CONSISTENCY", signal_status="SUCCESS")
    claim.verification_signals.append(signal)

    provenance = ProvenanceRecord(source_id="src-1")
    evidence.provenance_records.append(provenance)

    in_memory_session.add(vrun)
    in_memory_session.commit()

    run_id = vrun.id
    assert in_memory_session.query(VerificationRun).count() == 1
    assert in_memory_session.query(ClaimRecord).count() == 1
    assert in_memory_session.query(EvidenceRecord).count() == 1
    assert in_memory_session.query(VerificationSignal).count() == 1
    assert in_memory_session.query(ExternalSearchLog).count() == 1
    assert in_memory_session.query(ProvenanceRecord).count() == 1

    # Delete VerificationRun
    run_to_delete = in_memory_session.get(VerificationRun, run_id)
    assert run_to_delete is not None
    in_memory_session.delete(run_to_delete)
    in_memory_session.commit()

    # Everything cascading from it should be gone
    assert in_memory_session.query(VerificationRun).count() == 0
    assert in_memory_session.query(ClaimRecord).count() == 0
    assert in_memory_session.query(EvidenceRecord).count() == 0
    assert in_memory_session.query(VerificationSignal).count() == 0
    assert in_memory_session.query(ExternalSearchLog).count() == 0
    assert in_memory_session.query(ProvenanceRecord).count() == 0


def test_cascade_deletion_from_claim(in_memory_session: Session) -> None:
    """Verify deleting a single ClaimRecord removes only its children, preserving run and sibling claims."""
    vrun = VerificationRun(input_answer="Answer with two claims.")
    claim1 = ClaimRecord(claim_identifier="c-1", claim_text="Claim 1", claim_index=0)
    claim2 = ClaimRecord(claim_identifier="c-2", claim_text="Claim 2", claim_index=1)
    vrun.claims.extend([claim1, claim2])

    ev1 = EvidenceRecord(source_id="src-1", passage_quote="Ev for claim 1")
    claim1.evidence_records.append(ev1)
    sig1 = VerificationSignal(signal_name="NLI", signal_status="SUCCESS")
    claim1.verification_signals.append(sig1)

    ev2 = EvidenceRecord(source_id="src-2", passage_quote="Ev for claim 2")
    claim2.evidence_records.append(ev2)

    in_memory_session.add(vrun)
    in_memory_session.commit()

    assert in_memory_session.query(ClaimRecord).count() == 2
    assert in_memory_session.query(EvidenceRecord).count() == 2
    assert in_memory_session.query(VerificationSignal).count() == 1

    # Delete claim1
    claim1_ref = in_memory_session.get(ClaimRecord, claim1.id)
    assert claim1_ref is not None
    in_memory_session.delete(claim1_ref)
    in_memory_session.commit()

    assert in_memory_session.query(VerificationRun).count() == 1
    assert in_memory_session.query(ClaimRecord).count() == 1
    assert in_memory_session.query(EvidenceRecord).count() == 1
    assert in_memory_session.query(VerificationSignal).count() == 0

    remaining_claim = in_memory_session.query(ClaimRecord).first()
    assert remaining_claim is not None
    assert remaining_claim.claim_identifier == "c-2"


def test_model_repr_methods() -> None:
    """Verify __repr__ formats for all 6 models."""
    vrun = VerificationRun(request_id="req-123", status="PROCESSING", claims_count=2, input_answer="text")
    assert "<VerificationRun" in repr(vrun)
    assert "req-123" in repr(vrun)

    claim = ClaimRecord(
        claim_identifier="claim-1",
        classification_category="financial",
        claim_text="Short claim proposition",
    )
    assert "<ClaimRecord" in repr(claim)
    assert "claim-1" in repr(claim)
    assert "financial" in repr(claim)

    ev = EvidenceRecord(source_id="pm-kisan-doc", rank=1, is_external=True, passage_quote="text")
    assert "<EvidenceRecord" in repr(ev)
    assert "pm-kisan-doc" in repr(ev)
    assert "external=True" in repr(ev)

    sig = VerificationSignal(signal_name="TEMPORAL", signal_status="SUCCESS", confidence=0.92)
    assert "<VerificationSignal" in repr(sig)
    assert "TEMPORAL" in repr(sig)

    search = ExternalSearchLog(provider="tavily", search_status="SUCCESS", candidates_discovered=5, query_text="query")
    assert "<ExternalSearchLog" in repr(search)
    assert "tavily" in repr(search)
    assert "candidates=5" in repr(search)

    prov = ProvenanceRecord(source_id="pm-kisan-doc", provenance_status="VALID")
    assert "<ProvenanceRecord" in repr(prov)
    assert "pm-kisan-doc" in repr(prov)
    assert "VALID" in repr(prov)
