"""
tests/test_c4_matcher_reliability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Step 9.2.4:
- Complete index coverage validation.
- Missing, duplicate, and out-of-range index detection.
- Explicit NOT_RELEVANT relationship handling.
- Controlled 1-attempt repair/retry workflow.
- Incomplete response failure without fabricated data.
- EvaluationRunner ExecutionStatus mapping for C4 matcher failures.
- Ground-truth isolation and persistence-disabled verification.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
import pytest

from verity.claims import (
    ClaimEvidenceMatch,
    ClaimEvidenceMatcher,
    ExtractedClaim,
    MatchRelationship,
    MatcherAPIError,
    MatcherIncompleteError,
    MatcherParsingError,
)
from verity.evaluation.benchmark_schema import BenchmarkRecord, SplitType
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import (
    ClaimMappingStatus,
    EvaluationRunConfig,
    ExecutionStatus,
)
from verity.retrieval import EvidenceResult
from verity.services.schemas import ClaimVerificationResult, VerifyResponse
from verity.services.verification_service import VerificationService


# ── Mock Client Helper ────────────────────────────────────────────────────────

class SequenceMockClient:
    """Mock LLM client returning a sequential list of canned responses."""

    def __init__(self, responses: list[dict | str | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> dict | str:
        self.calls.append({"prompt": prompt, **kwargs})
        if not self.responses:
            raise RuntimeError("SequenceMockClient exhausted responses.")
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


def _make_claim(claim_id: str = "c1", text: str = "Sample claim text") -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_text=text,
        claim_index=0,
        original_answer=text,
        source_answer_id="ans-1",
    )


def _make_evidence(ev_id: str, text: str) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=ev_id,
        claim_id="c1",
        chunk_id=f"chunk-{ev_id}",
        evidence_text=text,
        similarity_score=0.90,
        source_id="SCHEME_DOC_1",
        scheme="PM-KISAN",
        doc_title="Official Scheme Guidelines",
        source_url="https://gov.in/doc.pdf",
        published_date="2024-01-01",
        effective_date="2024-01-01",
        version_label="v1",
        authority_tier=1,
        start_page=1,
        end_page=2,
        source_file="doc.pdf",
        metadata={},
    )


# ── Index Coverage and Validation Tests ────────────────────────────────────────

def test_complete_index_coverage() -> None:
    """Verify clean 1-pass execution when all indices 0..N-1 are present."""
    claim = _make_claim("c1", "CSSS provides 82,000 scholarships.")
    evs = [_make_evidence("ev0", "Text 0"), _make_evidence("ev1", "Text 1"), _make_evidence("ev2", "Text 2")]

    mock_client = SequenceMockClient([
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.95, "rationale": "Direct match."},
                {"evidence_index": 1, "relationship": "NOT_RELEVANT", "confidence": 0.85, "rationale": "Unrelated topic."},
                {"evidence_index": 2, "relationship": "INSUFFICIENT_EVIDENCE", "confidence": 0.70, "rationale": "Vague mention."},
            ]
        }
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    matches = matcher.match(claim, evs)

    assert len(matches) == 3
    assert len(mock_client.calls) == 1
    assert matches[0].evidence_id == "ev0"
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[1].evidence_id == "ev1"
    assert matches[1].relationship == MatchRelationship.NOT_RELEVANT
    assert matches[2].evidence_id == "ev2"
    assert matches[2].relationship == MatchRelationship.INSUFFICIENT_EVIDENCE


def test_missing_index_triggers_repair_and_succeeds() -> None:
    """Verify that a response missing indices triggers at most one repair retry, which succeeds."""
    claim = _make_claim("c1", "CSSS provides 82,000 scholarships.")
    evs = [_make_evidence("ev0", "Text 0"), _make_evidence("ev1", "Text 1")]

    # Initial response only contains index 0; repair retry contains index 0 and 1
    mock_client = SequenceMockClient([
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.95, "rationale": "Match 0."},
            ]
        },
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.95, "rationale": "Match 0."},
                {"evidence_index": 1, "relationship": "NOT_RELEVANT", "confidence": 0.90, "rationale": "Match 1."},
            ]
        },
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    matches = matcher.match(claim, evs)

    assert len(matches) == 2
    assert len(mock_client.calls) == 2  # 1 initial + 1 repair
    assert "Missing evidence indices: [1]" in mock_client.calls[1]["prompt"]
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[1].relationship == MatchRelationship.NOT_RELEVANT


def test_repair_combines_initial_and_repaired_entries() -> None:
    """Verify that if repair returns only the missing indices, they merge cleanly with valid initial entries."""
    claim = _make_claim("c1", "Claim text")
    evs = [_make_evidence("ev0", "Text 0"), _make_evidence("ev1", "Text 1"), _make_evidence("ev2", "Text 2")]

    mock_client = SequenceMockClient([
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R0"},
                {"evidence_index": 1, "relationship": "PARTIALLY_SUPPORTS", "confidence": 0.80, "rationale": "R1"},
            ]
        },
        {
            "matches": [
                {"evidence_index": 2, "relationship": "NOT_RELEVANT", "confidence": 0.95, "rationale": "R2"},
            ]
        },
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    matches = matcher.match(claim, evs)

    assert len(matches) == 3
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[1].relationship == MatchRelationship.PARTIALLY_SUPPORTS
    assert matches[2].relationship == MatchRelationship.NOT_RELEVANT


def test_retry_exhaustion_raises_matcher_incomplete_error() -> None:
    """Verify that if repair retry also omits indices, MatcherIncompleteError is raised without fabrication."""
    claim = _make_claim("c1", "Claim text")
    evs = [_make_evidence("ev0", "Text 0"), _make_evidence("ev1", "Text 1")]

    # Both initial and retry omit index 1
    mock_client = SequenceMockClient([
        {"matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R0"}]},
        {"matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R0"}]},
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    with pytest.raises(MatcherIncompleteError) as exc_info:
        matcher.match(claim, evs)

    assert exc_info.value.missing_indices == [1]
    assert exc_info.value.received_indices == [0]
    assert len(mock_client.calls) == 2


def test_duplicate_index_detection() -> None:
    """Verify that duplicate evidence indices in response raise MatcherParsingError after failed repair."""
    claim = _make_claim("c1", "Claim text")
    evs = [_make_evidence("ev0", "Text 0"), _make_evidence("ev1", "Text 1")]

    mock_client = SequenceMockClient([
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R0"},
                {"evidence_index": 0, "relationship": "CONTRADICTS", "confidence": 0.85, "rationale": "R0 duplicate"},
            ]
        },
        {
            "matches": [
                {"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R0"},
                {"evidence_index": 0, "relationship": "CONTRADICTS", "confidence": 0.85, "rationale": "R0 duplicate"},
            ]
        },
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    with pytest.raises(MatcherParsingError, match="Duplicate evidence index"):
        matcher.match(claim, evs)


def test_out_of_range_index_detection() -> None:
    """Verify that out-of-range indices raise MatcherParsingError after failed repair."""
    claim = _make_claim("c1", "Claim text")
    evs = [_make_evidence("ev0", "Text 0")]

    mock_client = SequenceMockClient([
        {"matches": [{"evidence_index": 5, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R5"}]},
        {"matches": [{"evidence_index": 5, "relationship": "SUPPORTS", "confidence": 0.90, "rationale": "R5"}]},
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    with pytest.raises(MatcherParsingError, match="Out-of-range evidence index"):
        matcher.match(claim, evs)


def test_not_relevant_explicitly_assessed() -> None:
    """Verify that irrelevant evidence explicitly assessed as NOT_RELEVANT retains full metadata."""
    claim = _make_claim("c1", "Scholarship is ₹10,000")
    evs = [_make_evidence("ev0", "Passport application instructions.")]

    mock_client = SequenceMockClient([
        {
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "NOT_RELEVANT",
                    "confidence": 0.92,
                    "rationale": "Passage discusses passports, not scholarships.",
                }
            ]
        }
    ])

    matcher = ClaimEvidenceMatcher(llm_client=mock_client)
    (match,) = matcher.match(claim, evs)
    assert match.relationship == MatchRelationship.NOT_RELEVANT
    assert match.confidence == 0.92
    assert "passports" in match.rationale


# ── Status Classification in EvaluationRunner Tests ──────────────────────────

def test_evaluation_runner_status_mapping_for_matcher_incomplete() -> None:
    """Verify that a C4 matcher incomplete error is classified as MATCHER_INCOMPLETE."""
    mock_service = MagicMock(spec=VerificationService)
    # Verification response with a claim that failed due to MATCHER_INCOMPLETE
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-1",
        answer_id="ans-1",
        claim_count=1,
        status="PARTIAL_FAILURE",
        summary="One claim failed.",
        processing_time_ms=120.0,
        created_at="2026-11-08T00:00:00Z",
        claims=[
            ClaimVerificationResult(
                claim_id="c1",
                claim_text="Some claim",
                claim_index=0,
                status="MATCHER_INCOMPLETE",
                error_message="Processing failed for this claim: [MatcherIncompleteError] missing indices [1]",
            )
        ],
    )

    runner = EvaluationRunner(service=mock_service)
    record = BenchmarkRecord(
        case_id="BENCH-TEST-001",
        scheme="PM-KISAN",
        claim_text="Some claim",
        reference_date="2024-01-01",
        expected_category="SUPPORTED",
        annotation_rationale="Test rationale",
        split=SplitType.DEV,
    )

    result = runner.evaluate_case(record)
    assert result.execution_status == ExecutionStatus.MATCHER_INCOMPLETE
    assert result.predicted_category is None


def test_evaluation_runner_status_mapping_for_matcher_failed() -> None:
    """Verify that a C4 matcher parsing error is classified as MATCHER_FAILED."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-2",
        answer_id="ans-2",
        claim_count=1,
        status="PARTIAL_FAILURE",
        summary="One claim failed.",
        processing_time_ms=100.0,
        created_at="2026-11-08T00:00:00Z",
        claims=[
            ClaimVerificationResult(
                claim_id="c2",
                claim_text="Another claim",
                claim_index=0,
                status="MATCHER_FAILED",
                error_message="Processing failed for this claim: [MatcherParsingError] Malformed JSON",
            )
        ],
    )

    runner = EvaluationRunner(service=mock_service)
    record = BenchmarkRecord(
        case_id="BENCH-TEST-002",
        scheme="PM-KISAN",
        claim_text="Another claim",
        reference_date="2024-01-01",
        expected_category="CONTRADICTED",
        annotation_rationale="Test rationale",
        split=SplitType.DEV,
    )

    result = runner.evaluate_case(record)
    assert result.execution_status == ExecutionStatus.MATCHER_FAILED
    assert result.predicted_category is None


# ── Ground-Truth Isolation & Persistence Disabled Tests ────────────────────────

def test_ground_truth_isolation_and_persistence_disabled() -> None:
    """Verify ground truth is never passed into verify_answer and persist=False is strictly enforced."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-iso",
        answer_id="ans-iso",
        claim_count=1,
        status="SUCCESS",
        summary="Verified",
        processing_time_ms=50.0,
        created_at="2026-11-08T00:00:00Z",
        claims=[],
    )

    runner = EvaluationRunner(service=mock_service, config=EvaluationRunConfig(enable_external_search=False))
    record = BenchmarkRecord(
        case_id="BENCH-ISO-001",
        scheme="PMAY-U",
        claim_text="PMAY-U beneficiary receives subsidy.",
        reference_date="2024-01-01",
        expected_category="SUPPORTED",
        gold_source_ids=["PMAY_DOC_1"],
        gold_page_numbers=[4],
        gold_passage_quotes=["Subsidy is provided."],
        annotation_rationale="Strictly confidential gold rationale",
        split=SplitType.DEV,
    )

    runner.evaluate_case(record)

    mock_service.verify_answer.assert_called_once()
    kwargs = mock_service.verify_answer.call_args.kwargs
    assert kwargs["answer"] == "PMAY-U beneficiary receives subsidy."
    assert kwargs["scheme"] == "PM Awas Yojana Urban"
    assert kwargs["reference_date"] == "2024-01-01"
    assert kwargs["persist"] is False  # Persistence strictly disabled

    # Verify zero ground truth annotations leaked into verify_answer
    assert "expected_category" not in kwargs
    assert "gold_source_ids" not in kwargs
    assert "gold_evidence" not in kwargs
    assert "annotation_rationale" not in kwargs


def test_cross_scheme_runner_execution_mocked(tmp_path: Any) -> None:
    """Verify EvaluationRunner executes cases across all 5 schemes without cross-scheme corruption."""
    mock_service = MagicMock(spec=VerificationService)
    from verity.services.schemas import ClaimDecisionSummary
    mock_service.verify_answer.return_value = VerifyResponse(
        request_id="req-cross",
        answer_id="ans-cross",
        claim_count=1,
        status="SUCCESS",
        summary="Verified",
        processing_time_ms=50.0,
        created_at="2026-11-08T00:00:00Z",
        claims=[
            ClaimVerificationResult(
                claim_id="c1",
                claim_text="Cross scheme claim",
                claim_index=0,
                status="SUCCESS",
                final_decision=ClaimDecisionSummary(
                    category="SUPPORTED",
                    decision_strength=0.9,
                    reasons=["test"],
                ),
            )
        ],
    )

    schemes = [
        "PM-KISAN",
        "Ayushman Bharat PM-JAY",
        "PMAY-U",
        "PM Ujjwala Yojana",
        "National Scholarship Portal - CSSS",
    ]

    records = [
        BenchmarkRecord(
            case_id=f"BENCH-CROSS-00{i+1}",
            scheme=s,
            claim_text=f"Claim for {s}",
            reference_date="2024-01-01",
            expected_category="SUPPORTED",
            annotation_rationale=f"Rationale for {s}",
            split=SplitType.DEV,
        )
        for i, s in enumerate(schemes)
    ]

    out_file = tmp_path / "mock_eval_results.jsonl"
    runner = EvaluationRunner(service=mock_service, config=EvaluationRunConfig(output_path=out_file))
    manifest = runner.run_evaluation(records=records)

    assert manifest.total_cases_selected == 5
    assert manifest.total_cases_executed == 5
    assert manifest.successful_cases == 5
    assert mock_service.verify_answer.call_count == 5
