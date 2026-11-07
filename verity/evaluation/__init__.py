"""
verity/evaluation
~~~~~~~~~~~~~~~~~
Gold standard benchmark dataset schemas, loaders, and validation framework.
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

# Convenience aliases
ValidationIssue = BenchmarkValidationIssue
ValidationReport = BenchmarkValidationReport

__all__ = [
    "CANONICAL_SCHEMES",
    "SCHEME_ALIASES",
    "AnnotationStatus",
    "BenchmarkRecord",
    "BenchmarkValidationIssue",
    "BenchmarkValidationReport",
    "BenchmarkValidator",
    "DifficultyLevel",
    "EvidenceRelationship",
    "GoldEvidencePassage",
    "SplitType",
    "ValidationIssue",
    "ValidationReport",
    "export_benchmark_csv",
    "filter_records",
    "get_dataset_summary",
    "load_benchmark_csv",
    "load_benchmark_jsonl",
    "save_benchmark_jsonl",
]
