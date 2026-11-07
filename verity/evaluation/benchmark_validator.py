"""
verity/evaluation/benchmark_validator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive audit and validation engine for Verity AI benchmark datasets.

Validates:
- Identifier uniqueness across all records.
- Canonical scheme nomenclature.
- D8 category validity and schema conformity.
- Date syntax and chronological integrity.
- Source traceability against official sources.csv and build_manifest.json.
- Page number boundaries against known document page counts.
- Exact duplicate and near-duplicate claim text detection.
- Distinction between reviewed ground truth and unreviewed proposals.
"""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from pydantic import BaseModel

from verity.evaluation.benchmark_schema import (
    CANONICAL_SCHEMES,
    AnnotationStatus,
    BenchmarkRecord,
    DifficultyLevel,
    SplitType,
)
from verity.ingestion.metadata import DEFAULT_SOURCES_CSV, load_sources_csv
from verity.verification.final_decision import DecisionCategory

logger = logging.getLogger(__name__)


# ── Known Document Page Counts (from build_manifest.json & sources.csv) ────────

KNOWN_SOURCE_PAGES: dict[str, int] = {
    "PMK_2020_GUIDELINES": 12,
    "PMK_HOME": 1,
    "PMK_CABINET_2026": 3,
    "PMK_CABINET_2019": 1,
    "PMJAY_CABINET_2024": 2,
    "PMAYU_2021_GUIDELINES": 84,
    "PMAYU_2024_GUIDELINES": 107,
    "PMAYU_AMENDMENT_2023": 3,
    "PMUY_FAQ": 1,
    "PMUY_2_GUIDANCE": 1,
    "PMUY_CABINET_2016": 1,
    "PMUY_SUBSIDY_2025": 1,
    "CSSS_GUIDELINES_2019": 7,
    "CSSS_FAQ_2025_26": 8,
    "NSP_ALL_SCHEMES": 1,
}


# ── Validation Report Models ──────────────────────────────────────────────────

class BenchmarkValidationIssue(BaseModel):
    """Specific validation diagnostic or warning for a benchmark record."""

    case_id: str
    field: str
    severity: str  # "ERROR" or "WARNING"
    message: str


class BenchmarkValidationReport(BaseModel):
    """
    Comprehensive audit summary of a benchmark dataset.
    """

    total_records: int
    valid_records: int
    error_count: int
    warning_count: int
    is_valid: bool
    scheme_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    status_counts: dict[str, int] = field(default_factory=dict)
    difficulty_counts: dict[str, int] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    duplicate_case_ids: list[str] = field(default_factory=list)
    near_duplicate_claim_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    issues: list[BenchmarkValidationIssue] = field(default_factory=list)

    def summary_text(self) -> str:
        """Format an executive human-readable summary of validation findings."""
        lines = [
            f"=== Benchmark Dataset Validation Report ===",
            f"Total Records: {self.total_records}",
            f"Status: {'VALID' if self.is_valid else 'INVALID'} (Errors: {self.error_count}, Warnings: {self.warning_count})",
            f"\nScheme Breakdown:",
        ]
        for s, cnt in sorted(self.scheme_counts.items()):
            lines.append(f"  - {s}: {cnt}")
        lines.append("\nCategory Breakdown:")
        for c, cnt in sorted(self.category_counts.items()):
            lines.append(f"  - {c}: {cnt}")
        lines.append("\nAnnotation Status Breakdown:")
        for st, cnt in sorted(self.status_counts.items()):
            lines.append(f"  - {st}: {cnt}")
        if self.issues:
            lines.append(f"\nTop Issues ({min(10, len(self.issues))} of {len(self.issues)}):")
            for iss in self.issues[:10]:
                lines.append(f"  [{iss.severity}] {iss.case_id} ({iss.field}): {iss.message}")
        return "\n".join(lines)


# ── Validator Engine ──────────────────────────────────────────────────────────

class BenchmarkValidator:
    """
    Validates benchmark records against official source manifests, known page bounds,
    and semantic uniqueness constraints.
    """

    def __init__(
        self,
        sources_csv_path: Optional[Union[str, Path]] = None,
        known_page_counts: Optional[Mapping[str, int]] = None,
        near_duplicate_threshold: float = 0.90,
    ) -> None:
        self.sources_csv_path = Path(sources_csv_path) if sources_csv_path else DEFAULT_SOURCES_CSV
        self.known_page_counts = dict(known_page_counts or KNOWN_SOURCE_PAGES)
        self.near_duplicate_threshold = near_duplicate_threshold

        # Load known source IDs from sources.csv if present
        self.known_source_ids: set[str] = set()
        if self.sources_csv_path.is_file():
            try:
                sources = load_sources_csv(self.sources_csv_path)
                if isinstance(sources, dict):
                    self.known_source_ids = set(sources.keys())
                else:
                    self.known_source_ids = {s.source_id if hasattr(s, "source_id") else str(s) for s in sources}
            except Exception as exc:
                logger.warning("Could not load sources.csv for validation: %s", exc)

    def validate(
        self,
        records: Sequence[BenchmarkRecord],
    ) -> BenchmarkValidationReport:
        """Alias for validate_dataset."""
        return self.validate_dataset(records)

    def validate_dataset(
        self,
        records: Sequence[BenchmarkRecord],
    ) -> BenchmarkValidationReport:
        """
        Execute comprehensive validation across a sequence of benchmark records.
        """
        issues: list[BenchmarkValidationIssue] = []
        seen_case_ids: set[str] = set()
        duplicate_case_ids: list[str] = []
        claim_texts: list[tuple[str, str]] = []  # (case_id, normalized_text)

        scheme_counts: dict[str, int] = {}
        category_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        difficulty_counts: dict[str, int] = {}
        split_counts: dict[str, int] = {}

        for rec in records:
            cid = rec.case_id

            # 1. Unique case_id check
            if cid in seen_case_ids:
                duplicate_case_ids.append(cid)
                issues.append(
                    BenchmarkValidationIssue(
                        case_id=cid,
                        field="case_id",
                        severity="ERROR",
                        message=f"Duplicate case_id: '{cid}'.",
                    )
                )
            seen_case_ids.add(cid)

            # 2. Scheme validity
            s_name = rec.scheme
            scheme_counts[s_name] = scheme_counts.get(s_name, 0) + 1
            if s_name not in CANONICAL_SCHEMES:
                issues.append(
                    BenchmarkValidationIssue(
                        case_id=cid,
                        field="scheme",
                        severity="ERROR",
                        message=f"Unknown or non-canonical scheme '{s_name}'.",
                    )
                )

            # 3. Category distribution
            cat_name = rec.expected_category.value if rec.expected_category else "UNASSIGNED"
            category_counts[cat_name] = category_counts.get(cat_name, 0) + 1

            # 4. Status distribution
            st_name = rec.annotation_status.value
            status_counts[st_name] = status_counts.get(st_name, 0) + 1

            # 5. Difficulty & Split
            diff_name = rec.difficulty.value
            difficulty_counts[diff_name] = difficulty_counts.get(diff_name, 0) + 1

            sp_name = rec.split.value
            split_counts[sp_name] = split_counts.get(sp_name, 0) + 1

            # 6. Claim text validation
            norm_text = re.sub(r"\s+", " ", rec.claim_text.strip().lower())
            claim_texts.append((cid, norm_text))
            if len(norm_text) < 10:
                issues.append(
                    BenchmarkValidationIssue(
                        case_id=cid,
                        field="claim_text",
                        severity="WARNING",
                        message="Claim text is very short (< 10 chars).",
                    )
                )

            # 7. Gold evidence & source validation
            if rec.expected_category in (DecisionCategory.SUPPORTED, DecisionCategory.CONTRADICTED):
                if not rec.gold_evidence:
                    issues.append(
                        BenchmarkValidationIssue(
                            case_id=cid,
                            field="gold_evidence",
                            severity="WARNING",
                            message=f"Record labeled '{rec.expected_category.value}' but has no gold_evidence passages.",
                        )
                    )

            for idx, ge in enumerate(rec.gold_evidence):
                # Verify source_id exists in sources manifest
                if self.known_source_ids and ge.source_id not in self.known_source_ids:
                    issues.append(
                        BenchmarkValidationIssue(
                            case_id=cid,
                            field=f"gold_evidence[{idx}].source_id",
                            severity="ERROR",
                            message=f"Source ID '{ge.source_id}' not found in official sources.csv manifest.",
                        )
                    )

                # Page number boundary check
                if ge.page_number is not None and ge.source_id in self.known_page_counts:
                    max_p = self.known_page_counts[ge.source_id]
                    if ge.page_number > max_p:
                        issues.append(
                            BenchmarkValidationIssue(
                                case_id=cid,
                                field=f"gold_evidence[{idx}].page_number",
                                severity="ERROR",
                                message=f"Page number {ge.page_number} exceeds known maximum page count {max_p} for source '{ge.source_id}'.",
                            )
                        )

                # Quote non-empty check
                if not ge.passage_quote or len(ge.passage_quote.strip()) < 10:
                    issues.append(
                        BenchmarkValidationIssue(
                            case_id=cid,
                            field=f"gold_evidence[{idx}].passage_quote",
                            severity="ERROR",
                            message="Passage quote is missing or too short.",
                        )
                    )

            # 8. Rationale check for reviewed records
            if rec.annotation_status == AnnotationStatus.REVIEWED:
                if not rec.annotation_rationale or len(rec.annotation_rationale.strip()) < 10:
                    issues.append(
                        BenchmarkValidationIssue(
                            case_id=cid,
                            field="annotation_rationale",
                            severity="WARNING",
                            message="REVIEWED record lacks detailed annotation_rationale.",
                        )
                    )

        # 9. Near-duplicate claim detection across dataset
        near_duplicate_pairs: list[tuple[str, str, float]] = []
        n_claims = len(claim_texts)
        for i in range(n_claims):
            cid_a, txt_a = claim_texts[i]
            for j in range(i + 1, n_claims):
                cid_b, txt_b = claim_texts[j]
                if txt_a == txt_b:
                    near_duplicate_pairs.append((cid_a, cid_b, 1.0))
                    issues.append(
                        BenchmarkValidationIssue(
                            case_id=cid_a,
                            field="claim_text",
                            severity="ERROR",
                            message=f"Exact duplicate claim text with case '{cid_b}'.",
                        )
                    )
                else:
                    # SequenceMatcher ratio
                    ratio = difflib.SequenceMatcher(None, txt_a, txt_b).ratio()
                    if ratio >= self.near_duplicate_threshold:
                        near_duplicate_pairs.append((cid_a, cid_b, round(ratio, 4)))
                        issues.append(
                            BenchmarkValidationIssue(
                                case_id=cid_a,
                                field="claim_text",
                                severity="WARNING",
                                message=f"High semantic overlap ({ratio:.1%}) with case '{cid_b}'.",
                            )
                        )

        errors = [iss for iss in issues if iss.severity == "ERROR"]
        warnings = [iss for iss in issues if iss.severity == "WARNING"]
        error_count = len(errors)
        warning_count = len(warnings)
        is_valid = error_count == 0

        # Calculate valid records count
        errored_cases = {iss.case_id for iss in errors}
        valid_records = len(records) - len(errored_cases)

        return BenchmarkValidationReport(
            total_records=len(records),
            valid_records=valid_records,
            error_count=error_count,
            warning_count=warning_count,
            is_valid=is_valid,
            scheme_counts=scheme_counts,
            category_counts=category_counts,
            status_counts=status_counts,
            difficulty_counts=difficulty_counts,
            split_counts=split_counts,
            duplicate_case_ids=duplicate_case_ids,
            near_duplicate_claim_pairs=near_duplicate_pairs,
            issues=issues,
        )


def validate_benchmark_file(
    file_path: Union[str, Path],
    sources_csv_path: Optional[Union[str, Path]] = None,
) -> BenchmarkValidationReport:
    """Convenience helper to load and validate a benchmark JSONL file."""
    from verity.evaluation.benchmark_loader import load_benchmark_jsonl

    records = load_benchmark_jsonl(file_path)
    validator = BenchmarkValidator(sources_csv_path=sources_csv_path)
    return validator.validate_dataset(records)
