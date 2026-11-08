"""
verity/evaluation
~~~~~~~~~~~~~~~~~
Gold standard benchmark dataset schemas, loaders, validation framework,
and automated evaluation runner.
"""

from verity.evaluation.benchmark_loader import (
    export_benchmark_csv,
    filter_records,
    get_dataset_summary,
    load_benchmark_csv,
    load_benchmark_jsonl,
    save_benchmark_jsonl,
)
from verity.evaluation.benchmark_schema import (
    CANONICAL_SCHEMES,
    SCHEME_ALIASES,
    AnnotationStatus,
    BenchmarkRecord,
    DifficultyLevel,
    EvidenceRelationship,
    GoldEvidencePassage,
    SplitType,
)
from verity.evaluation.benchmark_validator import (
    BenchmarkValidationIssue,
    BenchmarkValidationReport,
    BenchmarkValidator,
)
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import (
    ClaimMappingResult,
    ClaimMappingStatus,
    EvaluationResultRecord,
    EvaluationRunConfig,
    EvaluationRunManifest,
    ExecutionStatus,
    ExtractedClaimDetail,
    ModuleSignalsSummary,
)
from verity.evaluation.metrics import (
    ABSTENTION_CATEGORIES,
    CANONICAL_CATEGORIES,
    CONFLICTING_EVIDENCE_CATEGORY,
    DECISIVE_CATEGORIES,
    INSUFFICIENT_EVIDENCE_CATEGORY,
    SUBSTANTIVE_CATEGORIES,
    TEMPORALLY_UNDETERMINED_CATEGORY,
    AbstentionMetrics,
    ClassificationMetrics,
    ClaimLevelMetrics,
    CoverageReliabilityMetrics,
    EvaluationMetricsCalculator,
    EvaluationSummaryReport,
    LatencyPercentiles,
    PerCategoryMetrics,
    PerformanceMetrics,
    SchemeMetrics,
)
from verity.evaluation.reporter import (
    EvaluationReportGenerator,
    load_evaluation_results,
    sanitize_config,
)

# Convenience aliases
ValidationIssue = BenchmarkValidationIssue
ValidationReport = BenchmarkValidationReport

__all__ = [
    "ABSTENTION_CATEGORIES",
    "CANONICAL_CATEGORIES",
    "CANONICAL_SCHEMES",
    "CONFLICTING_EVIDENCE_CATEGORY",
    "DECISIVE_CATEGORIES",
    "INSUFFICIENT_EVIDENCE_CATEGORY",
    "SCHEME_ALIASES",
    "SUBSTANTIVE_CATEGORIES",
    "TEMPORALLY_UNDETERMINED_CATEGORY",
    "AbstentionMetrics",
    "AnnotationStatus",
    "BenchmarkRecord",
    "BenchmarkValidationIssue",
    "BenchmarkValidationReport",
    "BenchmarkValidator",
    "ClaimLevelMetrics",
    "ClaimMappingResult",
    "ClaimMappingStatus",
    "ClassificationMetrics",
    "CoverageReliabilityMetrics",
    "DifficultyLevel",
    "EvaluationMetricsCalculator",
    "EvaluationReportGenerator",
    "EvaluationResultRecord",
    "EvaluationRunConfig",
    "EvaluationRunManifest",
    "EvaluationRunner",
    "EvaluationSummaryReport",
    "EvidenceRelationship",
    "ExecutionStatus",
    "ExtractedClaimDetail",
    "GoldEvidencePassage",
    "LatencyPercentiles",
    "ModuleSignalsSummary",
    "PerCategoryMetrics",
    "PerformanceMetrics",
    "SchemeMetrics",
    "SplitType",
    "ValidationIssue",
    "ValidationReport",
    "export_benchmark_csv",
    "filter_records",
    "get_dataset_summary",
    "load_benchmark_csv",
    "load_benchmark_jsonl",
    "load_evaluation_results",
    "sanitize_config",
    "save_benchmark_jsonl",
]
