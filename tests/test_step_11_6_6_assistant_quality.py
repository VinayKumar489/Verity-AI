"""
tests/test_step_11_6_6_assistant_quality.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.6.6 deterministic tests for intent-aware retrieval expansion,
source diversity, deduplication, temporal weighting, graceful abstention,
and strict uncited substantive answer rejection.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from verity.api.main import create_app
from verity.retrieval.retriever import EvidenceResult
from verity.services.assistant_service import (
    AssistantGenerationError,
    AssistantService,
    detect_question_intent,
    get_assistant_service,
)
from verity.verification.source_reliability import AuthorityTier, ReliabilityLabel
from verity.verification.temporal import TemporalStatus


def _ev(eid: str, source_id: str, sim: float, text: str, eff: str | None = "2020-03-29") -> EvidenceResult:
    return EvidenceResult(
        evidence_id=eid,
        claim_id="q0",
        chunk_id=f"chk-{eid}",
        evidence_text=text,
        similarity_score=sim,
        source_id=source_id,
        doc_title=f"Doc {source_id}",
        source_url=f"https://example.gov.in/{source_id}",
        scheme="PM-KISAN",
        published_date=eff,
        effective_date=eff,
        version_label="v1",
        authority_tier=1,
        start_page=1,
        end_page=1,
        source_file=f"{source_id}.pdf",
    )


@pytest.mark.parametrize(
    "q,expected",
    [
        ("Who is eligible to receive benefits under PM-KISAN?", "eligibility"),
        ("Who is excluded from PM-KISAN?", "exclusions"),
        ("What is the annual financial assistance amount?", "benefits"),
        ("Is e-KYC document mandatory?", "documentation"),
        ("How to apply on the portal?", "application"),
        ("When was the revised amendment effective?", "temporal_amendment"),
        ("Tell me about PM-KISAN.", "general"),
    ],
)
def test_intent_detection_categories(q: str, expected: str):
    assert detect_question_intent(q) == expected


def test_wider_pool_source_diversity_and_deduplication():
    # Primary pool has 4 duplicates/chunks from SRC_A + 1 from SRC_B; expansion brings SRC_C (guidelines)
    primary = [
        _ev("a1", "SRC_A", 0.92, "Introductory paragraph about scheme goals."),
        _ev("a1_dup", "SRC_A", 0.91, "Introductory paragraph about scheme goals."),
        _ev("a2", "SRC_A", 0.90, "Second chunk from SRC_A."),
        _ev("a3", "SRC_A", 0.89, "Third chunk from SRC_A."),
        _ev("b1", "SRC_B", 0.88, "Exclusion examples from SRC_B.", eff=None),
    ]
    secondary = [
        _ev("c1", "SRC_C", 0.86, "Statutory eligibility criteria and exclusion exceptions for beneficiary families."),
    ]
    retriever = MagicMock()
    retriever.retrieve_evidence.side_effect = [primary, secondary]

    llm = MagicMock()
    llm.generate.return_value = {
        "status": "ANSWERED",
        "answer": "### General Eligibility\n- Eligible farmer families [0].\n### Exclusions\n- Exclusions apply [2].",
        "cited_indices": [0, 2],
        "limitations": [],
    }
    temporal = MagicMock()
    temporal.validate.side_effect = lambda evidence, reference_date=None: SimpleNamespace(
        temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE if evidence.effective_date else TemporalStatus.TEMPORAL_UNDETERMINED
    )
    rel = MagicMock()
    rel.assess_source.return_value = SimpleNamespace(authority_tier=AuthorityTier.TIER_1, reliability_label=ReliabilityLabel.HIGH)

    svc = AssistantService(
        llm_client=llm,
        evidence_retriever=retriever,
        temporal_validator=temporal,
        source_reliability_assessor=rel,
    )
    resp = svc.generate_answer(question="Who is eligible to receive benefits under PM-KISAN?", scheme="PM-KISAN", reference_date="2024-06-01")
    assert retriever.retrieve_evidence.call_count == 2
    assert resp.generation_status == "COMPLETED"
    # Verify SRC_C was included in prompt despite lower raw similarity than SRC_A's 3rd chunk!
    prompt_sent = llm.generate.call_args.kwargs["prompt"]
    assert "SRC_C" in prompt_sent
    assert "SRC_B" in prompt_sent
    assert "SRC_A" in prompt_sent


def test_graceful_insufficient_evidence_abstention_returns_200():
    app = create_app()
    llm = MagicMock()
    llm.generate.return_value = {
        "status": "INSUFFICIENT_EVIDENCE",
        "answer": "The retrieved official PM-KISAN passages do not contain individual beneficiary bank account numbers.",
        "cited_indices": [],
        "limitations": ["Personal beneficiary bank records are not present in the public policy corpus."],
    }
    retriever = MagicMock()
    retriever.retrieve_evidence.return_value = [_ev("e0", "PMK_HOME", 0.85, "Public PM-KISAN guidelines.")]
    temporal = MagicMock()
    temporal.validate.return_value = SimpleNamespace(temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE)
    rel = MagicMock()
    rel.assess_source.return_value = SimpleNamespace(authority_tier=AuthorityTier.TIER_1, reliability_label=ReliabilityLabel.HIGH)

    svc = AssistantService(llm_client=llm, evidence_retriever=retriever, temporal_validator=temporal, source_reliability_assessor=rel)
    app.dependency_overrides[get_assistant_service] = lambda: svc
    client = TestClient(app)

    r = client.post(
        "/api/v1/assistant/generate",
        json={"question": "What are the individual bank account numbers of every PM-KISAN beneficiary?", "scheme": "PM-KISAN", "reference_date": "2024-06-01"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["generation_status"] == "INSUFFICIENT_EVIDENCE"
    assert body["verification_status"] == "NOT_YET_VERIFIED"
    assert body["citations"] == []


def test_uncited_substantive_answered_still_raises_502():
    llm = MagicMock()
    llm.generate.return_value = {
        "status": "ANSWERED",
        "answer": "Substantive factual claim with no citations.",
        "cited_indices": [],
    }
    retriever = MagicMock()
    retriever.retrieve_evidence.return_value = [_ev("e0", "PMK_HOME", 0.85, "Public PM-KISAN guidelines.")]
    temporal = MagicMock()
    temporal.validate.return_value = SimpleNamespace(temporal_status=TemporalStatus.VALID_AT_REFERENCE_DATE)
    rel = MagicMock()
    rel.assess_source.return_value = SimpleNamespace(authority_tier=AuthorityTier.TIER_1, reliability_label=ReliabilityLabel.HIGH)

    svc = AssistantService(llm_client=llm, evidence_retriever=retriever, temporal_validator=temporal, source_reliability_assessor=rel)
    with pytest.raises(AssistantGenerationError, match="without valid 'cited_indices'"):
        svc.generate_answer(question="Who is eligible?", scheme="PM-KISAN", reference_date="2024-06-01")
