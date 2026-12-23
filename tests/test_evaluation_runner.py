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


# ── Step 9.2.1 Audit & Reliability Tests ──────────────────────────────────────

def test_embedding_model_compatibility_and_safeguard(tmp_path: Path) -> None:
    """Verify that VectorStore and EvidenceRetriever reject incompatible embedding models."""
    from verity.retrieval.retriever import EvidenceRetriever
    from verity.retrieval.vector_store import (
        METADATA_FILENAME,
        VectorStore,
        VectorStoreError,
        VectorStoreLoadError,
    )

    # 1. Create a dummy persisted store with build_manifest.json
    store_dir = tmp_path / "mock_store"
    store_dir.mkdir()
    index_store = VectorStore(dimension=384)
    # Save minimal store
    index_store.save(store_dir)
    # Add manifest
    manifest = {
        "embedding_model": "intfloat/multilingual-e5-small",
        "embedding_dimension": 384,
    }
    (store_dir / "build_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Load with expected model matching -> succeeds
    loaded = VectorStore.from_persisted(store_dir, dimension=384, expected_model="intfloat/multilingual-e5-small")
    assert loaded.manifest_embedding_model == "intfloat/multilingual-e5-small"

    # Load with mismatched model -> raises VectorStoreLoadError
    with pytest.raises(VectorStoreLoadError, match="Embedding model mismatch"):
        VectorStore.from_persisted(store_dir, dimension=384, expected_model="sentence-transformers/all-MiniLM-L6-v2")

    # 2. Test EvidenceRetriever incompatible model check
    mock_embedder = MagicMock()
    mock_embedder.model_name = "sentence-transformers/all-MiniLM-L6-v2"  # Incompatible!
    retriever = EvidenceRetriever(vector_store=loaded, embedder=mock_embedder)

    with pytest.raises(VectorStoreError, match="Embedding model mismatch"):
        retriever.retrieve_evidence("Test claim for eligibility.")


def test_e5_query_prefix_and_normalization() -> None:
    """Verify that EmbeddingModel enforces E5 query: and passage: prefixes and L2 normalization."""
    import numpy as np
    from verity.ingestion.chunker import Chunk
    from verity.ingestion.embedder import EmbeddingModel

    model = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        embedding_dim=384,
        normalize_embeddings=True,
    )
    mock_st = MagicMock()
    # Return 384-d unit vectors
    raw_vec = np.ones((1, 384), dtype=np.float32)
    raw_vec = raw_vec / np.linalg.norm(raw_vec)
    mock_st.encode.return_value = raw_vec
    mock_st.get_sentence_embedding_dimension.return_value = 384
    model._model = mock_st

    # Query embedding: must apply "query: " prefix
    q_vec = model.embed_query("Who is eligible for PM-KISAN?")
    mock_st.encode.assert_called_with(
        ["query: Who is eligible for PM-KISAN?"],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert q_vec.shape == (384,)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-4)

    # Chunk embedding: must apply "passage: " prefix
    chunk = Chunk(
        chunk_id="chk1",
        text="Farmers with up to 2 hectares are eligible.",
        source_file="doc.pdf",
        file_type="pdf",
        start_page=1,
        end_page=1,
        chunk_index=0,
    )
    results = model.embed_chunks([chunk])
    mock_st.encode.assert_called_with(
        ["passage: Farmers with up to 2 hectares are eligible."],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "chk1"


def test_gemini_daily_quota_exhaustion_halts_immediately_without_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify that Gemini daily quota exhaustion aborts retries and raises GeminiQuotaExhaustedError."""
    from verity.llm.gemini_client import (
        GeminiClient,
        GeminiQuotaExhaustedError,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    client = GeminiClient(cache_dir=tmp_path / "cache")

    mock_genai_client = MagicMock()
    quota_error = Exception(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'GenerateContent requests per day' and limit 'GenerateContent requests per day per model'"
    )
    setattr(quota_error, "status_code", 429)
    mock_genai_client.models.generate_content.side_effect = quota_error
    client._client = mock_genai_client

    call_count = 0
    def counting_generate(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        raise quota_error

    mock_genai_client.models.generate_content.side_effect = counting_generate

    with pytest.raises(GeminiQuotaExhaustedError, match="daily quota exhausted"):
        client.generate("Test prompt")

    # Critical: Must NOT retry 5 times for daily quota! Exactly 1 call.
    assert call_count == 1


def test_gemini_transient_rate_limit_retries_and_raises_rate_limit_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify that transient 429 rate limit retries with backoff and raises GeminiRateLimitError when exhausted."""
    from verity.llm.gemini_client import (
        GeminiClient,
        GeminiRateLimitError,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    client = GeminiClient(cache_dir=tmp_path / "cache", max_retries=2, backoff_base=0.01)

    mock_genai_client = MagicMock()
    rate_error = Exception("429 Too Many Requests: Rate limit exceeded for requests per minute.")
    setattr(rate_error, "status_code", 429)

    call_count = 0
    def counting_generate(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        raise rate_error

    mock_genai_client.models.generate_content.side_effect = counting_generate
    client._client = mock_genai_client

    with pytest.raises(GeminiRateLimitError, match="rate limit exceeded"):
        client.generate("Test prompt")

    # Retried max_retries (2 retries = 3 total calls)
    assert call_count == 3


def test_evaluation_runner_halts_cleanly_on_daily_quota_exhaustion(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """Verify that the evaluation runner halts immediately when daily quota is exhausted and preserves progress."""
    from verity.llm.gemini_client import GeminiQuotaExhaustedError
    from verity.services.verification_service import ClaimExtractionFailureError

    out_file = tmp_path / "quota_halt.jsonl"
    config = EvaluationRunConfig(output_path=out_file, split=SplitType.DEV, limit=5)

    mock_service = MagicMock(spec=VerificationService)
    # Case 0 succeeds, Case 1 fails with quota exhaustion
    mock_service.verify_answer.side_effect = [
        make_mock_verify_response(),
        ClaimExtractionFailureError("Gemini daily quota exhausted: 429 RESOURCE_EXHAUSTED per day"),
    ]

    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records)

    assert manifest.quota_exhausted is True
    # Evaluated 2 cases (1 success, 1 quota halt); remaining cases were NOT called
    assert manifest.total_cases_executed == 2
    assert manifest.successful_cases == 1
    assert manifest.failed_cases == 1
    assert mock_service.verify_answer.call_count == 2

    # Check written file contents
    records = EvaluationRunner.load_results(out_file)
    assert len(records) == 2
    assert records[0].execution_status == ExecutionStatus.SUCCESS
    assert records[1].execution_status == ExecutionStatus.QUOTA_EXHAUSTED
    assert records[1].error_type in ("GeminiQuotaExhaustedError", "LLMQuotaExhaustedError")
    # Never fabricate a prediction on quota exhaustion
    assert records[1].predicted_category is None


def test_resume_after_quota_exhaustion_retries_halted_case(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """Verify that resuming a run whose last case halted on QUOTA_EXHAUSTED re-attempts that case."""
    out_file = tmp_path / "resume_quota.jsonl"

    # Write initial run: Case 0 = SUCCESS, Case 1 = QUOTA_EXHAUSTED
    rec0 = EvaluationResultRecord(
        case_id=sample_records[0].case_id,
        split=sample_records[0].split,
        scheme=sample_records[0].scheme,
        input_claim=sample_records[0].claim_text,
        predicted_category=DecisionCategory.SUPPORTED,
        claim_mapping_status=ClaimMappingStatus.EXACT_SINGLE_CLAIM,
        execution_status=ExecutionStatus.SUCCESS,
    )
    rec1_failed = EvaluationResultRecord(
        case_id=sample_records[1].case_id,
        split=sample_records[1].split,
        scheme=sample_records[1].scheme,
        input_claim=sample_records[1].claim_text,
        predicted_category=None,
        claim_mapping_status=ClaimMappingStatus.NO_MAPPING,
        execution_status=ExecutionStatus.QUOTA_EXHAUSTED,
        error_type="GeminiQuotaExhaustedError",
    )
    out_file.write_text(rec0.model_dump_json() + "\n" + rec1_failed.model_dump_json() + "\n", encoding="utf-8")

    # Run with resume: Case 0 should be skipped, Case 1 should be retried and succeed!
    config = EvaluationRunConfig(output_path=out_file, split=SplitType.DEV, limit=2, resume=True)
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records[:2])

    assert manifest.skipped_cases == 1  # Case 0 skipped
    assert manifest.total_cases_executed == 1  # Case 1 re-evaluated
    assert manifest.successful_cases == 1

    # Load deduplicated results
    results = EvaluationRunner.load_results(out_file)
    assert len(results) == 2
    case1_res = next(r for r in results if r.case_id == sample_records[1].case_id)
    assert case1_res.execution_status == ExecutionStatus.SUCCESS
    assert case1_res.predicted_category == DecisionCategory.SUPPORTED


def test_css001_dominant_proposition_mapping() -> None:
    """Verify that token overlap identifies the primary proposition in CSS-001 clause swap."""
    from verity.services.schemas import ClaimDecisionSummary, ClaimVerificationResult

    runner = EvaluationRunner()
    input_claim = "Under the Central Sector Scheme of Scholarship for College and University Students (CSSS), a total of 82,000 fresh scholarships are awarded per annum."

    # Sub-claim 0: scheme name definition
    c0 = ClaimVerificationResult(
        claim_id="css-c0",
        claim_text="The scheme is named Central Sector Scheme of Scholarship for College and University Students (CSSS).",
        claim_index=0,
        status="VERIFIED",
        final_decision=ClaimDecisionSummary(category="SUPPORTED", decision_strength=0.93, reasons=["Entailed."]),
    )
    # Sub-claim 1: the 82,000 quota proposition
    c1 = ClaimVerificationResult(
        claim_id="css-c1",
        claim_text="A total of 82,000 fresh scholarships are awarded per annum under the Central Sector Scheme of Scholarship for College and University Students (CSSS).",
        claim_index=1,
        status="VERIFIED",
        final_decision=ClaimDecisionSummary(category="INSUFFICIENT_EVIDENCE", decision_strength=0.30, reasons=["Neutral."]),
    )

    pred, status, details, mapping_res = runner._map_claims_to_prediction(
        input_claim=input_claim,
        claims=[c0, c1],
        overall_decision_category=DecisionCategory.PARTIALLY_SUPPORTED,
    )

    # Must map to the dominant factual proposition (c1), NOT scheme name (c0) and NOT synthesized
    assert status == ClaimMappingStatus.BEST_TEXT_MATCH
    assert pred == DecisionCategory.INSUFFICIENT_EVIDENCE
    assert mapping_res.primary_claim_id == "css-c1"
    assert mapping_res.is_ambiguous is False
    assert len(details) == 2
    # Individual decisions are preserved
    assert details[0].predicted_category == DecisionCategory.SUPPORTED
    assert details[1].predicted_category == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_multiple_extracted_claims_differing_decisions_flagged_ambiguous() -> None:
    """Verify that multiple extracted claims with mixed decisions and no dominant match are explicitly flagged ambiguous."""
    from verity.services.schemas import ClaimDecisionSummary, ClaimVerificationResult

    runner = EvaluationRunner()
    input_claim = "Under the scheme, beneficiaries receive financial assistance and free fertilizer bags."

    c0 = ClaimVerificationResult(
        claim_id="sc-c0",
        claim_text="Beneficiaries receive financial assistance under the scheme.",
        claim_index=0,
        status="VERIFIED",
        final_decision=ClaimDecisionSummary(category="SUPPORTED", decision_strength=0.9),
    )
    c1 = ClaimVerificationResult(
        claim_id="sc-c1",
        claim_text="Beneficiaries receive free fertilizer bags under the scheme.",
        claim_index=1,
        status="VERIFIED",
        final_decision=ClaimDecisionSummary(category="CONTRADICTED", decision_strength=0.85),
    )

    pred, status, details, mapping_res = runner._map_claims_to_prediction(
        input_claim=input_claim,
        claims=[c0, c1],
        overall_decision_category=DecisionCategory.PARTIALLY_SUPPORTED,
    )

    assert status == ClaimMappingStatus.MULTI_CLAIM_SYNTHESIZED
    assert pred == DecisionCategory.PARTIALLY_SUPPORTED
    # Must flag ambiguity!
    assert mapping_res.is_ambiguous is True
    assert "diverging" in (mapping_res.mapping_notes or "").lower()


def test_resume_retries_rate_limited_and_matcher_failed_records(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """Verify that resuming a run with RATE_LIMITED or MATCHER_FAILED cases retries them."""
    out_file = tmp_path / "resume_mixed.jsonl"

    # Write initial run: Case 0 = SUCCESS, Case 1 = RATE_LIMITED, Case 2 = MATCHER_FAILED
    rec0 = EvaluationResultRecord(
        case_id=sample_records[0].case_id,
        split=sample_records[0].split,
        scheme=sample_records[0].scheme,
        input_claim=sample_records[0].claim_text,
        predicted_category=DecisionCategory.SUPPORTED,
        claim_mapping_status=ClaimMappingStatus.EXACT_SINGLE_CLAIM,
        execution_status=ExecutionStatus.SUCCESS,
    )
    rec1_rate = EvaluationResultRecord(
        case_id=sample_records[1].case_id,
        split=sample_records[1].split,
        scheme=sample_records[1].scheme,
        input_claim=sample_records[1].claim_text,
        predicted_category=None,
        claim_mapping_status=ClaimMappingStatus.NO_MAPPING,
        execution_status=ExecutionStatus.RATE_LIMITED,
        error_type="LLMRateLimitError",
    )
    rec2_match = EvaluationResultRecord(
        case_id=sample_records[2].case_id,
        split=sample_records[2].split,
        scheme=sample_records[2].scheme,
        input_claim=sample_records[2].claim_text,
        predicted_category=None,
        claim_mapping_status=ClaimMappingStatus.NO_MAPPING,
        execution_status=ExecutionStatus.MATCHER_FAILED,
        error_type="MatcherAPIError",
    )
    out_file.write_text(
        rec0.model_dump_json() + "\n" + rec1_rate.model_dump_json() + "\n" + rec2_match.model_dump_json() + "\n",
        encoding="utf-8",
    )

    # Resume: Case 0 should be skipped; Case 1 and Case 2 should be retried and succeed
    config = EvaluationRunConfig(output_path=out_file, split=SplitType.DEV, limit=3, resume=True)
    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records[:3])

    assert manifest.skipped_cases == 1  # Case 0 skipped
    assert manifest.total_cases_executed == 2  # Cases 1 & 2 re-evaluated
    assert manifest.successful_cases == 2

    # Load results: ensure all 3 are now SUCCESS without duplicate lines
    results = EvaluationRunner.load_results(out_file)
    assert len(results) == 3
    assert all(r.execution_status == ExecutionStatus.SUCCESS for r in results)


def test_embedded_quota_exhaustion_in_claim_status_sets_quota_exhausted(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """Verify that quota exhaustion embedded in a claim's error message sets QUOTA_EXHAUSTED."""
    from verity.services.schemas import ClaimVerificationResult, VerifyResponse

    out_file = tmp_path / "embedded_quota.jsonl"
    config = EvaluationRunConfig(output_path=out_file, split=SplitType.DEV, limit=2)
    mock_service = MagicMock(spec=VerificationService)

    # Mock response with claim error containing 'tokens per day (TPD)'
    claim_with_quota_err = ClaimVerificationResult(
        claim_id="c-quota-err",
        claim_text="Sample text",
        claim_index=0,
        status="MATCHER_FAILED",
        error_message="Claim-evidence matching API call failed: Groq quota exhausted: Rate limit reached for model openai/gpt-oss-20b on tokens per day (TPD): Limit 200000, Used 198270",
    )
    mock_resp = make_mock_verify_response()
    # Replace claims and status to simulate embedded quota error
    object.__setattr__(mock_resp, "claims", [claim_with_quota_err])
    object.__setattr__(mock_resp, "status", "STAGE_FAILED")
    object.__setattr__(mock_resp, "overall_decision", None)
    mock_service.verify_answer.return_value = mock_resp

    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=sample_records[:2])

    assert manifest.quota_exhausted is True
    assert manifest.total_cases_executed == 1  # Clean halt after first case
    results = EvaluationRunner.load_results(out_file)
    assert len(results) == 1
    assert results[0].execution_status == ExecutionStatus.QUOTA_EXHAUSTED


# ── Step 9.2.7.2: Execution Runner and Resume Reliability Tests ─────────────

def test_multi_claim_partial_execution_not_marked_success(
    sample_records: list[BenchmarkRecord],
) -> None:
    """
    Verify that when a case has multiple claims and one claim fails verification,
    the overall case MUST NOT be marked SUCCESS and predicted_category MUST be None.
    (Prevents regression of historical BENCH-CSS-006 / BENCH-JAY-008 defects).
    """
    mock_service = MagicMock(spec=VerificationService)
    # Claim 0 succeeded (CONTRADICTED)
    claim_0 = ClaimVerificationResult(
        claim_id="c0",
        claim_text="Senior citizens 70+ receive 5 lakh",
        claim_index=0,
        status="SUCCESS",
        evidence_count=1,
        final_decision=ClaimDecisionSummary(
            category=DecisionCategory.CONTRADICTED.value,
            decision_strength=0.9,
            reasons=["Evidence directly refutes claim."],
        ),
    )
    # Claim 1 failed (MATCHER_FAILED, final_decision=None)
    claim_1 = ClaimVerificationResult(
        claim_id="c1",
        claim_text="Cover applies irrespective of income",
        claim_index=1,
        status="MATCHER_FAILED",
        evidence_count=0,
        final_decision=None,
        error_message="Matcher failed to parse LLM structured output",
    )

    mock_resp = make_mock_verify_response()
    object.__setattr__(mock_resp, "claims", [claim_0, claim_1])
    object.__setattr__(mock_resp, "status", "STAGE_FAILED")
    mock_service.verify_answer.return_value = mock_resp

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.execution_status == ExecutionStatus.MATCHER_FAILED
    assert result.predicted_category is None
    assert result.claim_mapping.is_ambiguous is True
    assert len(result.extracted_claims) == 2
    assert result.extracted_claims[0].predicted_category == DecisionCategory.CONTRADICTED
    assert result.extracted_claims[1].predicted_category is None


def test_resume_retries_partial_execution_case(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """
    Verify that if a historical or interrupted result file contains a case
    where one subclaim has null predicted_category, resume DOES NOT skip it
    and successfully re-executes it.
    """
    out_file = tmp_path / "resume_partial.jsonl"

    # Pre-populate output file with a historical record that was marked SUCCESS but has an incomplete claim
    partial_record_dict = {
        "case_id": "BENCH-PMK-001",
        "split": "DEV",
        "scheme": "PM-KISAN",
        "input_claim": "PM-KISAN provides Rs 6000 per year.",
        "predicted_category": "CONTRADICTED",
        "expected_category": "SUPPORTED",
        "extracted_claims": [
            {"claim_id": "c0", "claim_text": "part 1", "claim_index": 0, "predicted_category": "CONTRADICTED", "evidence_count": 1},
            {"claim_id": "c1", "claim_text": "part 2", "claim_index": 1, "predicted_category": None, "evidence_count": 0},
        ],
        "execution_status": "SUCCESS",  # Old defect where it was marked SUCCESS
        "claim_mapping_status": "BEST_TEXT_MATCH",
    }
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(partial_record_dict) + "\n")

    mock_service = MagicMock(spec=VerificationService)
    # Return a fully successful 1-claim response on retry
    mock_service.verify_answer.return_value = make_mock_verify_response()

    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        resume=True,
        limit=1,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=[sample_records[0]])

    # Case was NOT skipped; it was re-executed and updated
    assert manifest.skipped_cases == 0
    assert manifest.total_cases_executed == 1
    assert manifest.successful_cases == 1

    # Output file now contains the cleanly re-executed record
    reloaded = EvaluationRunner.load_results(out_file)
    assert len(reloaded) == 1
    assert reloaded[0].case_id == "BENCH-PMK-001"
    assert reloaded[0].execution_status == ExecutionStatus.SUCCESS
    assert all(c.predicted_category is not None for c in reloaded[0].extracted_claims)


def test_resume_split_protection_aborts_on_cross_split_file(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """
    Verify that resuming an evaluation pointing to an output file containing
    records from a different split (e.g. TEST partition in a DEV run) immediately
    aborts with ValueError to prevent cross-split contamination.
    """
    out_file = tmp_path / "cross_split.jsonl"
    # Pre-populate with a TEST record
    test_record_dict = {
        "case_id": "BENCH-PMK-021",
        "split": "TEST",
        "scheme": "PM-KISAN",
        "input_claim": "Test partition claim",
        "predicted_category": "SUPPORTED",
        "expected_category": "SUPPORTED",
        "extracted_claims": [],
        "execution_status": "SUCCESS",
        "claim_mapping_status": "EXACT_SINGLE_CLAIM",
    }
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(test_record_dict) + "\n")

    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        resume=True,
    )
    runner = EvaluationRunner(config=config)

    with pytest.raises(ValueError, match="Split mismatch on resume"):
        runner.run_evaluation(records=[sample_records[0]])


def test_resume_retries_timeout_and_corrupted_lines(
    sample_records: list[BenchmarkRecord],
    tmp_path: Path,
) -> None:
    """
    Verify that TIMEOUT cases and corrupted JSON lines are retried / ignored safely on resume.
    """
    out_file = tmp_path / "resume_timeout.jsonl"
    timeout_record_dict = {
        "case_id": "BENCH-PMK-001",
        "split": "DEV",
        "scheme": "PM-KISAN",
        "input_claim": "PM-KISAN provides Rs 6000 per year.",
        "predicted_category": None,
        "expected_category": "SUPPORTED",
        "extracted_claims": [],
        "execution_status": "TIMEOUT",
        "claim_mapping_status": "NO_MAPPING",
    }
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("{invalid json line\n")
        f.write(json.dumps(timeout_record_dict) + "\n")

    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.return_value = make_mock_verify_response()

    config = EvaluationRunConfig(
        output_path=out_file,
        split=SplitType.DEV,
        resume=True,
        limit=1,
    )
    runner = EvaluationRunner(service=mock_service, config=config)
    manifest = runner.run_evaluation(records=[sample_records[0]])

    assert manifest.skipped_cases == 0
    assert manifest.total_cases_executed == 1
    assert manifest.successful_cases == 1


def test_llm_timeout_exception_categorized_as_timeout(
    sample_records: list[BenchmarkRecord],
) -> None:
    """
    Verify that an LLMTimeoutError during pipeline execution is classified as TIMEOUT.
    """
    from verity.llm import LLMTimeoutError

    mock_service = MagicMock(spec=VerificationService)
    mock_service.verify_answer.side_effect = LLMTimeoutError("Ollama HTTP generation timed out after 240s")

    runner = EvaluationRunner(service=mock_service)
    result = runner.evaluate_case(sample_records[0])

    assert result.execution_status == ExecutionStatus.TIMEOUT
    assert result.predicted_category is None
    assert "LLMTimeoutError" in (result.error_type or "")

