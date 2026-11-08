"""
tests/test_evaluation_metrics.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for Verity AI evaluation metrics, reporting engine, and D2 numerical normalization.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner_schema import (
    ClaimMappingResult,
    ClaimMappingStatus,
    EvaluationResultRecord,
    ExecutionStatus,
    ExtractedClaimDetail,
)
from verity.evaluation.metrics import (
    CANONICAL_CATEGORIES,
    EvaluationMetricsCalculator,
    EvaluationSummaryReport,
)
from verity.evaluation.reporter import (
    EvaluationReportGenerator,
    load_evaluation_results,
    sanitize_config,
)
from verity.verification.consistency import ComparisonStatus, ConsistencyChecker
from verity.verification.fact_extractor import FactExtractor
from verity.verification.fact_normalizer import FactNormalizer
from verity.verification.final_decision import DecisionCategory


def _make_record(
    case_id: str = "BENCH-001",
    scheme: str = "PM-KISAN",
    expected: DecisionCategory = DecisionCategory.SUPPORTED,
    predicted: DecisionCategory | None = DecisionCategory.SUPPORTED,
    status: ExecutionStatus = ExecutionStatus.SUCCESS,
    mapping_status: ClaimMappingStatus = ClaimMappingStatus.EXACT_SINGLE_CLAIM,
    latency_ms: float = 1500.0,
    extracted_count: int = 1,
    is_ambiguous: bool = False,
) -> EvaluationResultRecord:
    claims = [
        ExtractedClaimDetail(
            claim_id=f"{case_id}-c{i}",
            claim_text=f"Claim text {i}",
            claim_index=i,
            predicted_category=predicted,
            decision_strength=0.85,
            evidence_count=2,
        )
        for i in range(extracted_count)
    ]
    return EvaluationResultRecord(
        case_id=case_id,
        split=SplitType.DEV,
        scheme=scheme,
        input_claim="Test input claim text",
        expected_category=expected,
        predicted_category=predicted,
        extracted_claims=claims,
        claim_mapping_status=mapping_status,
        is_ambiguous_mapping=is_ambiguous,
        execution_status=status,
        processing_time_ms=latency_ms,
        git_commit="abcdef123456",
        configuration_fingerprint={
            "llm_provider": "groq",
            "llm_model": "openai/gpt-oss-20b",
        },
    )


class TestClassificationMetrics:
    """Tests for multi-class classification evaluation across all 6 D8 categories."""

    def test_perfect_predictions(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(f"BENCH-{i}", expected=cat, predicted=cat)
            for i, cat in enumerate(CANONICAL_CATEGORIES)
        ]
        metrics = calc.compute_classification_metrics(records)

        assert metrics.total_evaluated == 6
        assert metrics.accuracy == 1.0
        assert metrics.macro_precision == 1.0
        assert metrics.macro_recall == 1.0
        assert metrics.macro_f1 == 1.0
        assert metrics.balanced_accuracy == 1.0

        # Check 6x6 diagonal
        for i in range(6):
            assert metrics.confusion_matrix[i][i] == 1
            for j in range(6):
                if i != j:
                    assert metrics.confusion_matrix[i][j] == 0

    def test_completely_incorrect_predictions(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(
                "BENCH-1",
                expected=DecisionCategory.SUPPORTED,
                predicted=DecisionCategory.CONTRADICTED,
            ),
            _make_record(
                "BENCH-2",
                expected=DecisionCategory.CONTRADICTED,
                predicted=DecisionCategory.SUPPORTED,
            ),
        ]
        metrics = calc.compute_classification_metrics(records)

        assert metrics.total_evaluated == 2
        assert metrics.accuracy == 0.0
        assert metrics.macro_f1 == 0.0

    def test_missing_prediction_categories_and_zero_division(self):
        """Zero-division policy must yield 0.0 without throwing exceptions."""
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(
                "BENCH-1",
                expected=DecisionCategory.SUPPORTED,
                predicted=DecisionCategory.SUPPORTED,
            )
        ]
        metrics = calc.compute_classification_metrics(records)

        assert metrics.total_evaluated == 1
        assert metrics.accuracy == 1.0

        # Categories with 0 support must have recall=0.0, precision=0.0, f1=0.0
        for cat in CANONICAL_CATEGORIES:
            if cat != DecisionCategory.SUPPORTED.value:
                pm = metrics.per_category[cat]
                assert pm.support == 0
                assert pm.precision == 0.0
                assert pm.recall == 0.0
                assert pm.f1_score == 0.0


class TestCoverageReliabilityMetrics:
    """Tests for decoupling pipeline failures from epistemic predictions."""

    def test_failed_execution_cases_excluded_from_confusion_matrix(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", status=ExecutionStatus.SUCCESS),
            _make_record(
                "BENCH-2",
                status=ExecutionStatus.MATCHER_FAILED,
                predicted=None,
            ),
            _make_record(
                "BENCH-3",
                status=ExecutionStatus.MODEL_API_FAILED,
                predicted=None,
            ),
        ]
        cov = calc.compute_coverage_metrics(records, total_selected=3)
        assert cov.total_selected_cases == 3
        assert cov.total_executed_cases == 3
        assert cov.successful_completions == 1
        assert cov.failed_cases == 2
        assert cov.prediction_coverage == pytest.approx(1 / 3, 0.001)

        # Classification matrix must only evaluate the 1 completed case
        cm = calc.compute_classification_metrics(records)
        assert cm.total_evaluated == 1

    def test_skipped_cases_in_eligible_denominator(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", status=ExecutionStatus.SUCCESS),
            _make_record("BENCH-2", status=ExecutionStatus.SKIPPED, predicted=None),
        ]
        cov = calc.compute_coverage_metrics(records, total_selected=2)
        assert cov.skipped_cases == 1
        assert cov.eligible_selected_cases == 1
        assert cov.successful_completions == 1
        assert cov.prediction_coverage == 1.0  # 1 / (2 - 1)

    def test_matcher_incomplete_coverage_tracking(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(
                "BENCH-1",
                status=ExecutionStatus.MATCHER_INCOMPLETE,
                predicted=None,
            )
        ]
        cov = calc.compute_coverage_metrics(records, total_selected=1)
        assert cov.failed_cases == 1
        assert "MATCHER_INCOMPLETE" in cov.failure_breakdown
        assert cov.failure_breakdown["MATCHER_INCOMPLETE"] == 1


class TestAbstentionAndUncertaintyMetrics:
    """Tests for treating uncertainty categories as valid epistemic decisions."""

    def test_insufficient_evidence_as_valid_prediction(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(
                "BENCH-1",
                expected=DecisionCategory.INSUFFICIENT_EVIDENCE,
                predicted=DecisionCategory.INSUFFICIENT_EVIDENCE,
            )
        ]
        cm = calc.compute_classification_metrics(records)
        assert cm.total_evaluated == 1
        assert cm.accuracy == 1.0
        assert cm.per_category[DecisionCategory.INSUFFICIENT_EVIDENCE.value].true_positives == 1

        abs_m = calc.compute_abstention_metrics(records)
        assert abs_m.abstention_count == 1
        assert abs_m.decisive_count == 0
        assert abs_m.abstention_rate == 1.0

    def test_conflicting_evidence_as_valid_prediction(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record(
                "BENCH-1",
                expected=DecisionCategory.CONFLICTING_EVIDENCE,
                predicted=DecisionCategory.CONFLICTING_EVIDENCE,
            )
        ]
        abs_m = calc.compute_abstention_metrics(records)
        assert abs_m.conflicting_evidence_count == 1
        assert abs_m.insufficient_evidence_count == 0  # Conflicting evidence is NOT an abstention
        assert abs_m.category_distribution[DecisionCategory.CONFLICTING_EVIDENCE.value] == 1

    def test_reporting_groups_separation(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", predicted=DecisionCategory.SUPPORTED),
            _make_record("BENCH-2", predicted=DecisionCategory.INSUFFICIENT_EVIDENCE),
            _make_record("BENCH-3", predicted=DecisionCategory.CONFLICTING_EVIDENCE),
            _make_record("BENCH-4", predicted=DecisionCategory.TEMPORALLY_UNDETERMINED),
        ]
        abs_m = calc.compute_abstention_metrics(records)
        assert abs_m.substantive_count == 1  # SUPPORTED
        assert abs_m.insufficient_evidence_count == 1  # INSUFFICIENT_EVIDENCE
        assert abs_m.conflicting_evidence_count == 1  # CONFLICTING_EVIDENCE
        assert abs_m.temporal_uncertainty_count == 1  # TEMPORALLY_UNDETERMINED
        assert abs_m.selective_prediction_coverage == 0.25

    def test_single_class_dataset_warning(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.SUPPORTED),
            _make_record("BENCH-2", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.PARTIALLY_SUPPORTED),
        ]
        cm = calc.compute_classification_metrics(records)
        assert cm.single_class_warning is not None
        assert "Single-class dataset representation warning" in cm.single_class_warning
        assert cm.weighted_metric_notes is not None

    def test_scheme_metrics_suppresses_macro_f1_for_small_sample(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", scheme="PM-KISAN", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.SUPPORTED)
        ]
        sm_dict = calc.compute_scheme_metrics(records)
        pmk = sm_dict["PM-KISAN"]
        assert pmk.total_cases == 1
        assert pmk.correct_predictions == 1
        assert pmk.macro_f1 is None
        assert pmk.sample_size_warning is not None
        assert "is too small for meaningful statistical performance estimation" in pmk.sample_size_warning


class TestClaimLevelAndMappingMetrics:
    """Tests for claim decomposition and mapping strategy distributions."""

    def test_multi_claim_mapping_distribution(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", mapping_status=ClaimMappingStatus.EXACT_SINGLE_CLAIM, extracted_count=1),
            _make_record("BENCH-2", mapping_status=ClaimMappingStatus.BEST_TEXT_MATCH, extracted_count=3),
            _make_record("BENCH-3", mapping_status=ClaimMappingStatus.MULTI_CLAIM_SYNTHESIZED, extracted_count=4, is_ambiguous=True),
        ]
        cl_m = calc.compute_claim_level_metrics(records)
        assert cl_m.total_records_evaluated == 3
        assert cl_m.total_extracted_claims_count == 8
        assert cl_m.average_extracted_claims_per_case == pytest.approx(8 / 3, 0.01)
        assert cl_m.ambiguous_mapping_count == 1
        assert cl_m.mapping_strategy_distribution["EXACT_SINGLE_CLAIM"] == 1
        assert cl_m.mapping_strategy_distribution["BEST_TEXT_MATCH"] == 1
        assert cl_m.mapping_strategy_distribution["MULTI_CLAIM_SYNTHESIZED"] == 1


class TestPerformanceMetrics:
    """Tests for latency percentiles and provider instrumentation."""

    def test_latency_metrics_with_missing_and_valid_values(self):
        calc = EvaluationMetricsCalculator()
        records = [
            _make_record("BENCH-1", latency_ms=1000.0),
            _make_record("BENCH-2", latency_ms=2000.0),
            _make_record("BENCH-3", latency_ms=0.0),  # Missing / not timed
        ]
        pm = calc.compute_performance_metrics(records)
        assert pm.latency is not None
        assert pm.latency.count == 2
        assert pm.latency.min_ms == 1000.0
        assert pm.latency.max_ms == 2000.0
        assert pm.latency.mean_ms == 1500.0
        assert pm.latency.median_ms == 1500.0


class TestBootstrapConfidenceIntervals:
    """Tests for bootstrap resampling and sample-size guard ($N >= 30$)."""

    def test_sample_size_guard_when_n_below_30(self):
        calc = EvaluationMetricsCalculator(min_bootstrap_samples=30)
        records = [_make_record(f"BENCH-{i}") for i in range(10)]
        cm = calc.compute_classification_metrics(records)
        assert cm.bootstrap_ci is None
        assert cm.statistical_advisory is not None
        assert "below minimum threshold" in cm.statistical_advisory

    def test_reproducible_bootstrap_ci_when_n_at_least_30(self):
        calc = EvaluationMetricsCalculator(bootstrap_resamples=500, random_seed=42, min_bootstrap_samples=30)
        # 30 cases: 20 correct, 10 incorrect
        records = [
            _make_record(f"BENCH-{i}", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.SUPPORTED)
            for i in range(20)
        ] + [
            _make_record(f"BENCH-{i+20}", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.CONTRADICTED)
            for i in range(10)
        ]
        cm = calc.compute_classification_metrics(records)
        assert cm.bootstrap_ci is not None
        ci_acc = cm.bootstrap_ci["accuracy"]
        assert ci_acc["point_estimate"] == pytest.approx(20 / 30, 0.001)
        assert 0.40 <= ci_acc["ci_lower"] <= ci_acc["ci_upper"] <= 0.90


class TestEvaluationReporter:
    """Tests for report generation (JSON + Markdown) and credential safety."""

    def test_sanitize_config_removes_sensitive_keys(self):
        raw_config = {
            "api_key": "secret123",
            "GROQ_API_KEY": "gsk_abc",
            "model": "gpt-oss-20b",
            "database_url": "postgresql://user:pass@host/db",
            "nested": {
                "auth_token": "bearer xyz",
                "temperature": 0.0,
            },
        }
        sanitized = sanitize_config(raw_config)
        assert "api_key" not in sanitized
        assert "GROQ_API_KEY" not in sanitized
        assert "database_url" not in sanitized
        assert sanitized["model"] == "gpt-oss-20b"
        assert "auth_token" not in sanitized["nested"]
        assert sanitized["nested"]["temperature"] == 0.0

    def test_json_and_markdown_generation(self, tmp_path):
        records = [
            _make_record("BENCH-1", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.SUPPORTED),
            _make_record("BENCH-2", expected=DecisionCategory.SUPPORTED, predicted=DecisionCategory.INSUFFICIENT_EVIDENCE),
        ]
        calc = EvaluationMetricsCalculator()
        summary = calc.generate_summary_report(records, run_id="test_run")
        reporter = EvaluationReportGenerator(summary=summary, records=records)

        # JSON output
        json_str = reporter.to_json()
        data = json.loads(json_str)
        assert data["run_id"] == "test_run"
        assert "classification_metrics" in data
        assert "coverage_metrics" in data

        # Markdown output
        md_str = reporter.to_markdown()
        assert "# Verity AI — Verification Pipeline Evaluation Report" in md_str
        assert "6x6 Confusion Matrix" in md_str
        assert "Zero-Division Policy" in md_str
        assert "BENCH-2" in md_str  # Disagreement audit section

        # Save files
        json_file = reporter.save_json(tmp_path / "test_report.json")
        md_file = reporter.save_markdown(tmp_path / "test_report.md")
        assert json_file.exists()
        assert md_file.exists()


class TestD2NumericalNormalization:
    """Tests for Phase 9 D2 numerical normalization improvements."""

    def test_extract_and_normalize_commas_and_modifiers(self):
        extractor = FactExtractor()
        normalizer = FactNormalizer()

        claim1 = "Under CSSS, a total of 82,000 fresh scholarships are awarded per annum."
        claim2 = "Under CSSS, a total of 82000 scholarships are awarded per annum."

        facts1 = extractor.extract(claim1)
        facts2 = extractor.extract(claim2)

        assert len(facts1) >= 1
        assert len(facts2) >= 1

        f1_norm = normalizer.normalize(facts1[0])
        f2_norm = normalizer.normalize(facts2[0])

        assert f1_norm.normalized_value == 82000.0
        assert f2_norm.normalized_value == 82000.0
        assert f1_norm.normalized_unit == "scholarship"
        assert f2_norm.normalized_unit == "scholarship"

    def test_consistency_checker_numerical_match(self):
        checker = ConsistencyChecker()
        claim_text = "Under CSSS, a total of 82,000 fresh scholarships are awarded per annum."
        evidence_text = "The Central Sector Scheme awards 82000 scholarships to college students every year."

        report = checker.check(claim_text, evidence_text)
        assert report.overall_status == "CONSISTENT"
        assert report.matched_count >= 1
        assert report.mismatched_count == 0

    def test_consistency_checker_numerical_mismatch(self):
        checker = ConsistencyChecker()
        claim_text = "Under CSSS, a total of 82,000 fresh scholarships are awarded per annum."
        evidence_text = "The scheme awards 5 million scholarships to students."

        report = checker.check(claim_text, evidence_text)
        assert report.overall_status == "INCONSISTENT"
        assert report.mismatched_count >= 1
