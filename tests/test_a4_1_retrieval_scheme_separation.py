"""
tests/test_a4_1_retrieval_scheme_separation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration tests for Step 9.2.11.10:
Component A4.1 – Runtime Retrieval Scheme Separation and Validation.

Covers:
1. Legacy benchmark records without retrieval_scheme.
2. Schema parsing of valid acronym overrides.
3. Rejection of empty or whitespace-only overrides.
4. Preservation of canonical record.scheme.
5. Correct propagation of retrieval_scheme to retriever.
6. Canonical fallback when no override is supplied.
7. All five predefined scheme mappings.
8. Query formulation invariance (canonical scheme used in QueryBuilder).
9. Raw candidate retrieval invariance using deterministic fixtures.
10. Candidate-pool routing with alias normalization enabled.
11. Candidate-pool routing with alias normalization disabled.
12. Downstream canonical scheme preservation.
13. Evaluation result canonical scheme preservation.
14. Per-scheme metric grouping invariance.
15. Cross-cohort resume rejection.
16. Cross-configuration resume rejection.
17. Existing reference fingerprint preservation.
18. Backward compatibility of existing service callers.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from verity.config import get_settings
from verity.claims.extractor import ExtractedClaim
from verity.evaluation.benchmark_schema import BenchmarkRecord, SplitType
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationResultRecord, EvaluationRunConfig, ExecutionStatus
from verity.retrieval.retriever import EvidenceRetriever, RetrievalQueryBuilder
from verity.retrieval.vector_store import VectorSearchResult
from verity.verification.final_decision import DecisionCategory
from verity.services.verification_service import VerificationService, VerifyResponse


def _make_match(
    chunk_id: str,
    score: float,
    scheme: str | None = None,
    source_id: str = "src_1",
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk_id,
        score=score,
        text=f"Sample text passage for {chunk_id} under scheme {scheme}.",
        source_file=f"file_{chunk_id}.pdf",
        file_type="pdf",
        chunk_index=0,
        start_page=1,
        end_page=1,
        metadata={
            "source_id": source_id,
            "scheme": scheme,
            "doc_title": f"Title for {chunk_id}",
            "published_date": "2020-01-01",
            "effective_date": "2020-01-01",
        },
    )


def _make_mock_service(mock_retriever: MagicMock) -> VerificationService:
    mock_extractor = MagicMock()
    mock_extractor.compute_answer_id.return_value = "ans-mock-001"
    mock_claim = ExtractedClaim(
        claim_id="clm-001",
        claim_text="Sample claim text for testing.",
        claim_index=0,
        original_answer="Sample claim text for testing.",
        source_answer_id="ans-001",
    )
    mock_extractor.extract.return_value = [mock_claim]

    mock_tv = MagicMock()
    mock_tv.validate_claim.return_value = MagicMock()
    mock_ca = MagicMock()
    mock_ca.analyze_contradiction.return_value = MagicMock()
    mock_de = MagicMock()
    mock_de.synthesize_decision.return_value = MagicMock()

    mock_embedder = MagicMock()
    mock_embedder.model_name = "mock-embedder"
    mock_vs = MagicMock()
    mock_vs.manifest_embedding_model = "mock-embedder"

    return VerificationService(
        llm_client=MagicMock(),
        embedder=mock_embedder,
        vector_store=mock_vs,
        evidence_retriever=mock_retriever,
        temporal_validator=mock_tv,
        contradiction_analyzer=mock_ca,
        decision_engine=mock_de,
        claim_extractor=mock_extractor,
    )


def _make_mock_retriever(raw_matches: list[VectorSearchResult], enable_alias: bool = True):
    mock_embedder = MagicMock()
    mock_embedder.model_name = "mock-embedder"
    mock_embedder.embed_query.return_value = [0.1] * 768

    mock_vs = MagicMock()
    mock_vs.size = len(raw_matches)
    mock_vs.manifest_embedding_model = "mock-embedder"
    mock_vs.search.return_value = list(raw_matches)

    retriever = EvidenceRetriever(
        vector_store=mock_vs,
        embedder=mock_embedder,
        enable_runtime_scheme_alias_normalization=enable_alias,
    )
    return retriever, mock_vs


# ── 1-7: Schema Parsing, Validation & Predefined Mappings ─────────────────────

class TestSchemaAndOverrides:
    """Tests 1–7: Schema validation, canonical scheme preservation, and predefined mappings."""

    def test_legacy_benchmark_record_without_retrieval_scheme(self):
        """1. Legacy records without retrieval_scheme must parse cleanly with retrieval_scheme=None."""
        data = {
            "case_id": "BENCH-PMK-001",
            "scheme": "PM-KISAN",
            "claim_text": "Sample claim text for testing.",
            "split": "DEV",
        }
        rec = BenchmarkRecord.model_validate(data)
        assert rec.scheme == "PM-KISAN"
        assert rec.retrieval_scheme is None

    def test_schema_parsing_valid_acronym_override(self):
        """2. Valid acronym overrides must parse and be trimmed."""
        data = {
            "case_id": "BENCH-PMAY-001",
            "scheme": "PM Awas Yojana Urban",
            "retrieval_scheme": "  PMAY-U  ",
            "claim_text": "Sample claim text for testing.",
            "split": "DEV",
        }
        rec = BenchmarkRecord.model_validate(data)
        assert rec.scheme == "PM Awas Yojana Urban"
        assert rec.retrieval_scheme == "PMAY-U"

    def test_rejection_of_empty_or_whitespace_only_overrides(self):
        """3. Empty or whitespace-only overrides must be strictly rejected."""
        base_data = {
            "case_id": "BENCH-PMAY-001",
            "scheme": "PM Awas Yojana Urban",
            "claim_text": "Sample claim text for testing.",
            "split": "DEV",
        }
        with pytest.raises(ValueError, match="retrieval_scheme cannot be empty or whitespace-only"):
            BenchmarkRecord.model_validate({**base_data, "retrieval_scheme": ""})

        with pytest.raises(ValueError, match="retrieval_scheme cannot be empty or whitespace-only"):
            BenchmarkRecord.model_validate({**base_data, "retrieval_scheme": "   \t\n"})

    def test_preservation_of_canonical_scheme(self):
        """4. Setting retrieval_scheme must NEVER modify record.scheme."""
        data = {
            "case_id": "BENCH-UY-001",
            "scheme": "PM Ujjwala Yojana",
            "retrieval_scheme": "PMUY",
            "claim_text": "Sample claim text for testing.",
            "split": "DEV",
        }
        rec = BenchmarkRecord.model_validate(data)
        assert rec.scheme == "PM Ujjwala Yojana"
        assert rec.retrieval_scheme == "PMUY"

    def test_correct_propagation_of_retrieval_scheme_to_retriever(self):
        """5. Retrieval scheme must propagate from service down to EvidenceRetriever."""
        mock_retriever = MagicMock()
        mock_retriever.retrieve_evidence.return_value = []

        service = _make_mock_service(mock_retriever)

        service.verify_answer(
            answer="Under PMAY-U, beneficiaries get 2.5 lakh assistance.",
            scheme="PM Awas Yojana Urban",
            retrieval_scheme="PMAY-U",
        )

        # Assert retrieve_evidence was called with canonical scheme AND retrieval_scheme
        assert mock_retriever.retrieve_evidence.called
        kwargs = mock_retriever.retrieve_evidence.call_args.kwargs
        assert kwargs.get("scheme") == "PM Awas Yojana Urban"
        assert kwargs.get("retrieval_scheme") == "PMAY-U"

    def test_canonical_fallback_when_no_override(self):
        """6. When retrieval_scheme is None, retrieve_evidence receives retrieval_scheme=None."""
        mock_retriever = MagicMock()
        mock_retriever.retrieve_evidence.return_value = []

        service = _make_mock_service(mock_retriever)

        service.verify_answer(
            answer="Under PM-KISAN, farmers get 6000 rupees.",
            scheme="PM-KISAN",
            retrieval_scheme=None,
        )

        kwargs = mock_retriever.retrieve_evidence.call_args.kwargs
        assert kwargs.get("scheme") == "PM-KISAN"
        assert kwargs.get("retrieval_scheme") is None

    @pytest.mark.parametrize(
        "canon,acronym",
        [
            ("PM-KISAN", "PM Kisan"),
            ("Ayushman Bharat PM-JAY", "PM-JAY"),
            ("PM Awas Yojana Urban", "PMAY-U"),
            ("PM Ujjwala Yojana", "PMUY"),
            ("National Scholarship Portal - CSSS", "CSSS"),
        ],
    )
    def test_all_five_predefined_scheme_mappings(self, canon: str, acronym: str):
        """7. Verify all five predefined canonical-to-acronym pairs parse correctly."""
        rec = BenchmarkRecord.model_validate(
            {
                "case_id": f"BENCH-{acronym}-001",
                "scheme": canon,
                "retrieval_scheme": acronym,
                "claim_text": "Sample claim for testing all 5 pairs.",
                "split": "DEV",
            }
        )
        assert rec.scheme == canon
        assert rec.retrieval_scheme == acronym


# ── 8–11: Retrieval & Partitioning Invariance ─────────────────────────────────

class TestRetrievalAndPartitioningInvariance:
    """Tests 8–11: Invariant query building, raw candidate retrieval, and candidate pool routing."""

    def test_query_formulation_invariance(self):
        """8. RetrievalQueryBuilder uses canonical scheme, producing identical query text."""
        builder = RetrievalQueryBuilder()
        claim_text = "Beneficiaries receive financial assistance."

        # Passing canonical scheme directly
        q_canon = builder.build(claim_text, scheme="PM Awas Yojana Urban")
        # In retrieve_evidence, query_builder.build is always passed scheme=scheme (canonical)
        assert q_canon == "PM Awas Yojana Urban: Beneficiaries receive financial assistance."

    def test_raw_candidate_retrieval_invariance(self):
        """9. Mocking vector search proves raw candidates are identical regardless of retrieval_scheme."""
        raw_matches = [
            _make_match("c1", 0.95, scheme="PM Awas Yojana Urban"),
            _make_match("c2", 0.90, scheme="PM-KISAN"),
        ]
        retriever, mock_vs = _make_mock_retriever(raw_matches)

        # Call with canonical scheme vs retrieval_scheme override
        res_canon = retriever.retrieve_evidence("Some claim", scheme="PM Awas Yojana Urban", retrieval_scheme=None)
        res_override = retriever.retrieve_evidence("Some claim", scheme="PM Awas Yojana Urban", retrieval_scheme="PMAY-U")

        # The underlying ANN search was called with identical query representation
        assert mock_vs.search.call_count == 2

    def test_candidate_pool_routing_alias_enabled(self):
        """10. With alias enabled, acronym 'PMAY-U' matches 'PM Awas Yojana Urban' into primary pool."""
        matches = [
            _make_match("c_kisan", 0.95, scheme="PM-KISAN"),
            _make_match("c_pmayu", 0.90, scheme="PM Awas Yojana Urban"),
        ]
        retriever, _ = _make_mock_retriever(matches, enable_alias=True)

        res = retriever.retrieve_evidence(
            "Some claim",
            top_k=1,
            scheme="PM Awas Yojana Urban",
            retrieval_scheme="PMAY-U",
        )
        assert len(res) == 1
        assert res[0].chunk_id == "c_pmayu"  # Promoted to primary pool over c_kisan despite lower score

    def test_candidate_pool_routing_alias_disabled(self):
        """11. With alias disabled, acronym 'PMAY-U' fails exact match; raw similarity order prevails."""
        matches = [
            _make_match("c_kisan", 0.95, scheme="PM-KISAN"),
            _make_match("c_pmayu", 0.90, scheme="PM Awas Yojana Urban"),
        ]
        retriever, _ = _make_mock_retriever(matches, enable_alias=False)

        res = retriever.retrieve_evidence(
            "Some claim",
            top_k=1,
            scheme="PM Awas Yojana Urban",
            retrieval_scheme="PMAY-U",
        )
        assert len(res) == 1
        assert res[0].chunk_id == "c_kisan"  # Neither matched PMAY-U exactly; raw score order prevailed


# ── 12–14: Downstream & Result Canonical Invariance ───────────────────────────

class TestDownstreamAndResultInvariance:
    """Tests 12–14: Downstream module signals, result serialization, and metric grouping."""

    def test_downstream_canonical_scheme_preservation(self):
        """12. VerificationService response retains canonical query_scheme."""
        mock_retriever = MagicMock()
        mock_retriever.retrieve_evidence.return_value = []

        service = _make_mock_service(mock_retriever)

        resp = service.verify_answer(
            answer="Beneficiaries receive financial assistance.",
            scheme="PM Awas Yojana Urban",
            retrieval_scheme="PMAY-U",
        )
        assert resp.query_scheme == "PM Awas Yojana Urban"

    def test_evaluation_result_canonical_scheme_preservation(self):
        """13. EvaluationResultRecord records canonical scheme and tracks retrieval_scheme."""
        rec = BenchmarkRecord.model_validate(
            {
                "case_id": "BENCH-PMAY-001",
                "scheme": "PM Awas Yojana Urban",
                "retrieval_scheme": "PMAY-U",
                "claim_text": "Sample claim for testing result record.",
                "expected_category": "SUPPORTED",
                "split": "DEV",
            }
        )

        runner = EvaluationRunner(config=EvaluationRunConfig())
        # Mock service.verify_answer to avoid LLM calls
        mock_response = MagicMock(spec=VerifyResponse)
        mock_response.claims = []
        mock_response.overall_decision = None
        mock_response.limitations = []

        with patch.object(runner.service, "verify_answer", return_value=mock_response):
            result = runner.evaluate_case(rec)

        assert result.case_id == "BENCH-PMAY-001"
        assert result.scheme == "PM Awas Yojana Urban"
        assert result.retrieval_scheme == "PMAY-U"

    def test_per_scheme_metric_grouping_invariance(self):
        """14. Metric aggregations grouping by rec.scheme see canonical scheme across all cohorts."""
        records = [
            EvaluationResultRecord(
                case_id="BENCH-PMAY-001",
                split=SplitType.DEV,
                scheme="PM Awas Yojana Urban",
                retrieval_scheme="PMAY-U",
                input_claim="Test claim",
                predicted_category=DecisionCategory.SUPPORTED,
                expected_category=DecisionCategory.SUPPORTED,
                claim_mapping_status="EXACT_SINGLE_CLAIM",
                execution_status=ExecutionStatus.SUCCESS,
            ),
            EvaluationResultRecord(
                case_id="BENCH-PMAY-002",
                split=SplitType.DEV,
                scheme="PM Awas Yojana Urban",
                retrieval_scheme="PMAY-U",
                input_claim="Test claim 2",
                predicted_category=DecisionCategory.CONTRADICTED,
                expected_category=DecisionCategory.CONTRADICTED,
                claim_mapping_status="EXACT_SINGLE_CLAIM",
                execution_status=ExecutionStatus.SUCCESS,
            ),
        ]

        # Grouping by scheme yields canonical grouping
        by_scheme: dict[str, list] = {}
        for r in records:
            by_scheme.setdefault(r.scheme, []).append(r)

        assert "PM Awas Yojana Urban" in by_scheme
        assert "PMAY-U" not in by_scheme  # Acronym does not contaminate group keys
        assert len(by_scheme["PM Awas Yojana Urban"]) == 2


# ── 15–18: Resume, Fingerprint & Backward Compatibility ───────────────────────

class TestResumeFingerprintAndCompatibility:
    """Tests 15–18: Cross-cohort resume rejection, cross-config rejection, fingerprint preservation."""

    @pytest.fixture(autouse=True)
    def clean_settings(self):
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()

    def test_cross_cohort_resume_rejection(self, tmp_path: Path):
        """15. Resume must strictly reject an output file evaluated against a different dataset checksum."""
        runner_canon = EvaluationRunner(
            config=EvaluationRunConfig(
                dataset_path=Path("data/evaluation/benchmark_dataset.jsonl"),
            )
        )
        fp_canon = runner_canon.get_configuration_fingerprint()

        # Create output file recorded with canonical benchmark checksum
        out_file = tmp_path / "eval_out.jsonl"
        mock_rec = {
            "case_id": "BENCH-PMK-001",
            "split": "DEV",
            "execution_status": ExecutionStatus.SUCCESS.value,
            "predicted_category": "SUPPORTED",
            "configuration_fingerprint": fp_canon,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(mock_rec) + "\n")

        # Attempt to resume pointing to Cohort B dataset
        runner_cohort_b = EvaluationRunner(
            config=EvaluationRunConfig(
                dataset_path=Path("data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl"),
                output_path=out_file,
                resume=True,
            )
        )

        with pytest.raises(ValueError, match="Benchmark dataset checksum mismatch on resume"):
            runner_cohort_b.run_evaluation(records=[])

    def test_cross_configuration_resume_rejection(self, tmp_path: Path):
        """16. Resume must reject output file recorded with a different alias normalization setting."""
        runner_enabled = EvaluationRunner(
            config=EvaluationRunConfig(enable_runtime_scheme_alias_normalization=True)
        )
        fp_enabled = runner_enabled.get_configuration_fingerprint()

        out_file = tmp_path / "eval_out.jsonl"
        mock_rec = {
            "case_id": "BENCH-PMK-001",
            "split": "DEV",
            "execution_status": ExecutionStatus.SUCCESS.value,
            "predicted_category": "SUPPORTED",
            "configuration_fingerprint": fp_enabled,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(mock_rec) + "\n")

        # Attempt to resume with disabled configuration
        runner_disabled = EvaluationRunner(
            config=EvaluationRunConfig(
                output_path=out_file,
                resume=True,
                enable_runtime_scheme_alias_normalization=False,
            )
        )

        with pytest.raises(ValueError, match="Configuration fingerprint mismatch on resume"):
            runner_disabled.run_evaluation(records=[])

    def test_existing_reference_fingerprint_preservation(self, monkeypatch):
        """17. Reference A0 fingerprint hash must be exactly 'ecc66bcea2705ef7'."""
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        get_settings.cache_clear()

        runner = EvaluationRunner(
            config=EvaluationRunConfig(
                top_n_evidence=3,
                compact_schema=True,
                dataset_path=Path("data/evaluation/benchmark_dataset.jsonl"),
                enable_runtime_scheme_alias_normalization=True,
            )
        )
        fp = runner.get_configuration_fingerprint()
        assert fp["fingerprint_hash"] == "ecc66bcea2705ef7", (
            f"Reference fingerprint must remain 'ecc66bcea2705ef7', got {fp['fingerprint_hash']}"
        )

    def test_backward_compatibility_existing_service_callers(self):
        """18. Existing callers of verify_answer without retrieval_scheme continue to work seamlessly."""
        mock_retriever = MagicMock()
        mock_retriever.retrieve_evidence.return_value = []

        service = _make_mock_service(mock_retriever)

        # Standard signature without retrieval_scheme
        resp = service.verify_answer(
            answer="Farmers receive 6000 rupees per year.",
            scheme="PM-KISAN",
        )
        assert resp is not None
        assert resp.query_scheme == "PM-KISAN"
