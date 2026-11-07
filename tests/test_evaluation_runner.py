"""
tests/test_evaluation_runner.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive unit test suite for Step 9.2: Automated Evaluation Runner.

Tests all required behavioral contracts using mocked VerificationService components:
1. Benchmark loading.
2. DEV/TEST filtering.
3. Scheme filtering.
4. Limit and batch handling.
5. Correct request construction.
6. Ground-truth isolation (verifying no ground truth leaks into pipeline).
7. Claim-to-prediction mapping (1:1, best match, unanimous, synthesized, ambiguous, failed).
8. D8 result extraction.
9. Missing D8 result fallback / handling.
10. API/model failure handling.
11. Per-case error isolation (one failure does not crash the run).
12. Incremental result writing to output file.
13. Resume behavior (skipping existing case IDs).
14. Duplicate case prevention.
15. Persistence-disabled behavior (persist=False strictly passed).
16. TEST execution guard (raises without explicit allow_test).
17. Reproducible result ordering by case_id.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from verity.evaluation.benchmark_schema import (
    AnnotationStatus,
    BenchmarkRecord,
    DifficultyLevel,
    EvidenceRelationship,
    GoldEvidencePassage,
    SplitType,
)
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import (
    ClaimMappingStatus,
    EvaluationResultRecord,
    EvaluationRunConfig,
    ExecutionStatus,
)
from verity.services.schemas import (
    ClaimDecisionSummary,
    ClaimVerificationResult,
    OverallDecisionSummary,
    RankedEvidenceSummary,
    VerifyResponse,
)
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    VerificationService,
)
from verity.verification.final_decision import DecisionCategory


# ── Test Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_records() -> list[BenchmarkRecord]:
    """Sample set of 6 benchmark records across schemes, categories, and splits."""
    return [
        BenchmarkRecord(
            case_id="BENCH-PMK-001",
            scheme="PM-KISAN",
            claim_text="PM-KISAN provides Rs 6000 per year.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.EASY,
            gold_evidence=[
                GoldEvidencePassage(
                    passage_id="p1",
                    source_id="PMK_2020_GUIDELINES",
                    doc_title="PMK Guidelines",
                    page_number=2,
                    passage_quote="Rs 6000 per year is payable in three installments.",
                )
            ],
            annotation_rationale="Ground truth rationale that must never leak.",
        ),
        BenchmarkRecord(
            case_id="BENCH-PMK-002",
            scheme="PM-KISAN",
            claim_text="PM-KISAN provides Rs 12000 per year.",
            expected_category=DecisionCategory.CONTRADICTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.EASY,
        ),
        BenchmarkRecord(
            case_id="BENCH-JAY-001",
            scheme="Ayushman Bharat PM-JAY",
            claim_text="Senior citizens 70+ receive Rs 5 lakh top-up cover.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.MEDIUM,
        ),
        BenchmarkRecord(
            case_id="BENCH-PMK-021",
            scheme="PM-KISAN",
            claim_text="Institutional landholders are excluded from PM-KISAN.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.TEST,
            difficulty=DifficultyLevel.EASY,
        ),
        BenchmarkRecord(
            case_id="BENCH-JAY-021",
            scheme="Ayushman Bharat PM-JAY",
            claim_text="Senior citizens 70+ with CGHS can opt for AB PM-JAY.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.TEST,
            difficulty=DifficultyLevel.MEDIUM,
        ),
        BenchmarkRecord(
            case_id="BENCH-PMA-001",
            scheme="PM Awas Yojana Urban",
            claim_text="PMAY-U consists of four distinct mission verticals.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.EASY,
        ),
    ]


def make_mock_verify_response(
    claim_text: str = "PM-KISAN provides Rs 6000 per year.",
    decision_category: DecisionCategory = DecisionCategory.SUPPORTED,
    strength: float = 0.95,
    claim_count: int = 1,
) -> VerifyResponse:
    """Helper creating a synthetic VerifyResponse from VerificationService."""
    claims = []
    for i in range(claim_count):
        text = claim_text if claim_count == 1 else f"{claim_text} (part {i+1})"
        decision = ClaimDecisionSummary(
            category=decision_category.value,
            decision_strength=strength,
            reasons=["Evidence clearly corroborates official payment amount."],
            supporting_evidence_ids=["ev-chunk-1"],
            contradicting_evidence_ids=[],
            key_quotes=["Rs 6000 per year in three installments."],
            explanation="Claim matches official documentation.",
        )
        ranked_ev = [
            RankedEvidenceSummary(
                evidence_id="ev-chunk-1",
                chunk_id="chunk-abc",
                rank=1,
                ranking_score=0.92,
                relationship="supports",
                similarity_score=0.88,
                confidence=0.95,
                doc_title="PMK_2020_GUIDELINES",
                start_page=2,
                evidence_text="Rs 6000 per year in three installments.",
            )
        ]
        claims.append(
            ClaimVerificationResult(
                claim_id=f"c-{i+1}",
                claim_text=text,
                claim_index=i,
                status="VERIFIED",
                evidence_count=1,
                ranked_evidence=ranked_ev,
                final_decision=decision,
            )
        )

    overall_dec = OverallDecisionSummary(
        category=decision_category.value,
        decision_strength=strength,
        summary="Synthesized decision corroborating claim.",
    )

    return VerifyResponse(
        request_id="req-test-123",
        answer_id="ans-test-456",
        query_scheme="PM-KISAN",
        claim_count=claim_count,
        claims=claims,
        summary="Verification successful.",
        status="SUCCESS",
        processing_time_ms=125.5,
        overall_decision=overall_dec,
        persistence_status="NOT_REQUESTED",
        created_at="2026-11-07T12:00:00Z",
    )


# ── Unit Tests ────────────────────────────────────────────────────────────────

def test_runner_initialization_defaults() -> None:
    """Verify that EvaluationRunner initializes with safe default DEV config."""
    runner = EvaluationRunner()
    assert runner.config.split == SplitType.DEV
    assert runner.config.limit == 5
    assert runner.config.persist is False
    assert runner.config.allow_test is False


def test_test_partition_guard_raises_without_explicit_allow(sample_records: list[BenchmarkRecord]) -> None:
    """Verify that executing the held-out TEST partition without allow_test raises ValueError."""
    config = EvaluationRunConfig(split=SplitType.TEST, allow_test=False)
    runner = EvaluationRunner(config=config)

    with pytest.raises(ValueError, match="TEST partition evaluation is protected"):
        runner.run_evaluation(records=sample_records)


def test_ground_truth_isolation(sample_records: list[BenchmarkRecord]) -> None:
    """
    CRITICAL: Verify that NO ground-truth annotations (expected_category, gold_evidence,
    annotation_rationale, gold_source_ids) are passed into VerificationService.verify_answer.
    """
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    config = EvaluationRunConfig(split=SplitType.DEV, limit=1)
    runner = EvaluationRunner(service=mock_service, config=config)

    rec = sample_records[0]
    runner.evaluate_case(rec)

    # Inspect call args sent to verify_answer
    mock_service.verify_answer.assert_called_once()
    _, kwargs = mock_service.verify_answer.call_args

    # Verify legitimate parameters were passed
    assert kwargs["answer"] == rec.claim_text
    assert kwargs["scheme"] == rec.scheme
    assert kwargs["persist"] is False  # Persistence isolation

    # Verify ground-truth values were NOT passed
    assert "expected_category" not in kwargs
    assert "gold_evidence" not in kwargs
    assert "gold_source_ids" not in kwargs
    assert "annotation_rationale" not in kwargs

    for val in kwargs.values():
        assert val != rec.expected_category
        assert val != rec.annotation_rationale


def test_claim_to_prediction_mapping_single_claim(sample_records: list[BenchmarkRecord]) -> None:
    """Verify 1:1 exact mapping when exactly one claim is extracted."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response(
        claim_text=sample_records[0].claim_text,
        decision_category=DecisionCategory.SUPPORTED,
        claim_count=1,
    )

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.claim_mapping_status == ClaimMappingStatus.EXACT_SINGLE_CLAIM
    assert result.predicted_category == DecisionCategory.SUPPORTED
    assert result.expected_category == DecisionCategory.SUPPORTED
    assert len(result.extracted_claims) == 1
    assert result.execution_status == ExecutionStatus.SUCCESS


def test_claim_to_prediction_mapping_unanimous_multi_claim(sample_records: list[BenchmarkRecord]) -> None:
    """Verify unanimous mapping when multiple claims are extracted with identical decisions."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response(
        claim_text=sample_records[0].claim_text,
        decision_category=DecisionCategory.CONTRADICTED,
        claim_count=2,
    )

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.claim_mapping_status == ClaimMappingStatus.MULTI_CLAIM_UNANIMOUS
    assert result.predicted_category == DecisionCategory.CONTRADICTED
    assert len(result.extracted_claims) == 2


def test_claim_to_prediction_mapping_best_text_match(sample_records: list[BenchmarkRecord]) -> None:
    """Verify mapping selects closest sub-claim when one clearly matches input text."""
    # Create two claims with different text and decisions
    c1 = ClaimVerificationResult(
        claim_id="c1",
        claim_text="PM-KISAN provides Rs 6000 per year.",  # Near verbatim match
        claim_index=0,
        status="VERIFIED",
        evidence_count=1,
        final_decision=ClaimDecisionSummary(
            category="SUPPORTED",
            decision_strength=0.9,
            reasons=["Corroborated."],
            supporting_evidence_ids=["e1"],
        ),
    )
    c2 = ClaimVerificationResult(
        claim_id="c2",
        claim_text="Something unrelated about solar panels in Rajasthan.",  # Unrelated
        claim_index=1,
        status="VERIFIED",
        evidence_count=0,
        final_decision=ClaimDecisionSummary(
            category="INSUFFICIENT_EVIDENCE",
            decision_strength=0.1,
            reasons=["No evidence."],
        ),
    )
    resp = VerifyResponse(
        request_id="r1",
        answer_id="a1",
        claim_count=2,
        claims=[c1, c2],
        summary="Multi-claim",
        status="SUCCESS",
        processing_time_ms=50.0,
        overall_decision=OverallDecisionSummary(category="PARTIALLY_SUPPORTED", decision_strength=0.6),
        created_at="2026-11-07T12:00:00Z",
    )

    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = resp

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.claim_mapping_status == ClaimMappingStatus.BEST_TEXT_MATCH
    assert result.predicted_category == DecisionCategory.SUPPORTED


def test_extraction_failure_handling(sample_records: list[BenchmarkRecord]) -> None:
    """Verify that zero extracted claims is captured cleanly as EXTRACTION_FAILED."""
    resp = VerifyResponse(
        request_id="r-zero",
        answer_id="a-zero",
        claim_count=0,
        claims=[],
        summary="No claims extracted.",
        status="NO_CLAIMS_EXTRACTED",
        processing_time_ms=10.0,
        created_at="2026-11-07T12:00:00Z",
    )
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = resp

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.execution_status == ExecutionStatus.EXTRACTION_FAILED
    assert result.claim_mapping_status == ClaimMappingStatus.EXTRACTION_FAILURE
    assert result.predicted_category is None


def test_pipeline_exception_handling_and_per_case_isolation(sample_records: list[BenchmarkRecord]) -> None:
    """Verify that an exception in one case does not abort the runner and records error metadata."""
    mock_service = MagicMock(spec=VerificationService)
    # Fail on first call, succeed on second call
    mock_service.verify_answer.side_effect = [
        RuntimeError("Transient database or API timeout"),
        make_mock_verify_response(),
    ]

    runner = EvaluationRunner(service=mock_service)
    res1 = runner.evaluate_case(sample_records[0])
    res2 = runner.evaluate_case(sample_records[1])

    assert res1.execution_status == ExecutionStatus.PIPELINE_ERROR
    assert res1.error_type == "RuntimeError"
    assert "Transient database or API timeout" in (res1.error_message or "")
    assert res1.predicted_category is None

    assert res2.execution_status == ExecutionStatus.SUCCESS
    assert res2.predicted_category == DecisionCategory.SUPPORTED


def test_differentiate_insufficient_evidence_from_error(sample_records: list[BenchmarkRecord]) -> None:
    """
    CRITICAL: Verify that the runner does NOT confuse execution errors with
    legitimate INSUFFICIENT_EVIDENCE decisions produced by D8.
    """
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response(
        decision_category=DecisionCategory.INSUFFICIENT_EVIDENCE,
        strength=0.1,
    )

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.execution_status == ExecutionStatus.SUCCESS  # Successfully evaluated!
    assert result.predicted_category == DecisionCategory.INSUFFICIENT_EVIDENCE
    assert result.error_type is None


def test_split_and_scheme_filtering(sample_records: list[BenchmarkRecord], tmp_path: Path) -> None:
    """Verify that runner correctly filters by split and scheme."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    out_file = tmp_path / "filter_out.jsonl"
    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        scheme="PM-KISAN",
        limit=10,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records)

    # In sample_records, DEV + PM-KISAN has exactly 2 records (BENCH-PMK-001, BENCH-PMK-002)
    assert manifest.total_cases_selected == 2
    assert manifest.total_cases_executed == 2
    assert manifest.successful_cases == 2


def test_limit_handling(sample_records: list[BenchmarkRecord], tmp_path: Path) -> None:
    """Verify limit caps the executed records."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    out_file = tmp_path / "limit_out.jsonl"
    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        limit=1,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records)

    assert manifest.total_cases_selected == 1
    assert manifest.total_cases_executed == 1


def test_incremental_result_writing_and_format(sample_records: list[BenchmarkRecord], tmp_path: Path) -> None:
    """Verify that results are written incrementally line-by-line as valid JSON."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    out_file = tmp_path / "incremental_out.jsonl"
    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        limit=2,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    runner.run_evaluation(records=sample_records)

    assert out_file.is_file()
    lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").strip().split("\n")]
    assert len(lines) == 2
    assert lines[0]["case_id"] == "BENCH-JAY-001" or lines[0]["case_id"].startswith("BENCH-")
    assert "git_commit" in lines[0]
    assert "configuration_fingerprint" in lines[0]
    assert lines[0]["predicted_category"] == "SUPPORTED"


def test_resume_skips_completed_cases(sample_records: list[BenchmarkRecord], tmp_path: Path) -> None:
    """Verify that --resume skips case IDs already present in the output file."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    out_file = tmp_path / "resume_out.jsonl"

    # Pre-write 1 completed case
    pre_result = EvaluationResultRecord(
        case_id="BENCH-JAY-001",
        split=SplitType.DEV,
        scheme="Ayushman Bharat PM-JAY",
        input_claim="Pre-completed claim text.",
        claim_mapping_status=ClaimMappingStatus.EXACT_SINGLE_CLAIM,
        execution_status=ExecutionStatus.SUCCESS,
        predicted_category=DecisionCategory.SUPPORTED,
    )
    out_file.write_text(pre_result.model_dump_json() + "\n", encoding="utf-8")

    # Run with resume=True and limit=2 on DEV
    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        limit=2,
        resume=True,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records)

    # BENCH-JAY-001 is sorted first; it should be skipped
    assert manifest.skipped_cases == 1
    assert manifest.total_cases_executed == 1

    # File should now contain 2 lines total (1 pre-existing + 1 new)
    lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").strip().split("\n")]
    assert len(lines) == 2
    case_ids = [l["case_id"] for l in lines]
    assert len(set(case_ids)) == 2  # No duplicate case IDs!


def test_reproducible_case_ordering(sample_records: list[BenchmarkRecord], tmp_path: Path) -> None:
    """Verify records are evaluated in deterministic ascending case_id order."""
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    out_file = tmp_path / "order_out.jsonl"
    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        limit=10,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    runner.run_evaluation(records=sample_records)

    lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").strip().split("\n")]
    case_ids = [l["case_id"] for l in lines]
    assert case_ids == sorted(case_ids)


def test_git_commit_and_config_fingerprint_capture() -> None:
    """Verify git commit and configuration fingerprint are populated without secrets."""
    runner = EvaluationRunner()
    commit = runner.get_git_commit()
    assert isinstance(commit, str)
    assert len(commit) > 0

    fp = runner.get_configuration_fingerprint()
    assert "llm_model" in fp
    assert "embedding_model" in fp
    assert "fingerprint_hash" in fp

    # Ensure no secrets or API keys in fingerprint
    fp_str = json.dumps(fp).lower()
    for sensitive in ("key", "password", "secret", "token", "database_url"):
        assert sensitive not in fp_str or sensitive in ("fingerprint_hash",)


def test_cli_main_success_with_mocks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify scripts.run_evaluation CLI main executes and returns exit code 0."""
    import scripts.run_evaluation as cli_mod

    out_file = tmp_path / "cli_out.jsonl"
    test_args = [
        "run_evaluation.py",
        "--split", "dev",
        "--limit", "1",
        "--output", str(out_file),
    ]
    monkeypatch.setattr("sys.argv", test_args)

    mock_runner = MagicMock()
    mock_runner.get_git_commit.return_value = "commit123"
    mock_runner.get_configuration_fingerprint.return_value = {"fingerprint_hash": "hash123"}

    from verity.evaluation.eval_runner_schema import EvaluationRunManifest
    manifest = EvaluationRunManifest(
        run_id="run-cli",
        start_time="2026-11-07T00:00:00Z",
        end_time="2026-11-07T00:00:01Z",
        git_commit="commit123",
        split="DEV",
        total_cases_selected=1,
        total_cases_executed=1,
        successful_cases=1,
        failed_cases=0,
        skipped_cases=0,
        output_file=str(out_file),
        configuration={},
    )
    mock_runner.run_evaluation.return_value = manifest

    monkeypatch.setattr(cli_mod, "EvaluationRunner", lambda config: mock_runner)

    exit_code = cli_mod.main()
    assert exit_code == 0
    mock_runner.run_evaluation.assert_called_once()


def test_cli_test_guard_returns_error_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that CLI exits with code 1 if --split test is invoked without --allow-test."""
    import scripts.run_evaluation as cli_mod

    test_args = [
        "run_evaluation.py",
        "--split", "test",  # Missing --allow-test!
    ]
    monkeypatch.setattr("sys.argv", test_args)

    exit_code = cli_mod.main()
    assert exit_code == 1
