"""
tests/test_benchmark_dataset.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for the Verity AI Gold Standard Benchmark Dataset,
schemas, loaders, and validation framework.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from verity.evaluation import (
    CANONICAL_SCHEMES,
    SCHEME_ALIASES,
    AnnotationStatus,
    BenchmarkRecord,
    BenchmarkValidationIssue,
    BenchmarkValidationReport,
    BenchmarkValidator,
    DifficultyLevel,
    EvidenceRelationship,
    GoldEvidencePassage,
    SplitType,
    export_benchmark_csv,
    filter_records,
    get_dataset_summary,
    load_benchmark_csv,
    load_benchmark_jsonl,
    save_benchmark_jsonl,
)
from verity.verification.final_decision import DecisionCategory

BENCHMARK_JSONL_PATH = Path("data/evaluation/benchmark_dataset.jsonl")
BENCHMARK_CSV_PATH = Path("data/evaluation/benchmark_dataset.csv")


# ── Schema Unit Tests ─────────────────────────────────────────────────────────

def test_benchmark_record_creation_and_convenience_sync() -> None:
    """Validate that BenchmarkRecord creates cleanly and synchronizes convenience lists."""
    rec = BenchmarkRecord(
        case_id="TEST-001",
        scheme="PM-KISAN",
        claim_text="PM-KISAN provides Rs. 6000 per year.",
        expected_category=DecisionCategory.SUPPORTED,
        gold_evidence=[
            GoldEvidencePassage(
                passage_id="p1",
                source_id="PMK_2020_GUIDELINES",
                doc_title="PMK Guidelines",
                page_number=2,
                passage_quote="The financial benefit of Rs. 6000/- per year is payable in three installments.",
                published_date="2020-03-29",
                relationship=EvidenceRelationship.SUPPORTS,
            )
        ],
        difficulty=DifficultyLevel.EASY,
        split=SplitType.DEV,
    )

    assert rec.case_id == "TEST-001"
    assert rec.scheme == "PM-KISAN"
    assert rec.gold_source_ids == ["PMK_2020_GUIDELINES"]
    assert rec.gold_page_numbers == [2]
    assert len(rec.gold_passage_quotes) == 1
    assert "Rs. 6000/-" in rec.gold_passage_quotes[0]


def test_scheme_alias_normalization() -> None:
    """Validate that common scheme aliases are normalized to canonical scheme names."""
    rec1 = BenchmarkRecord(
        case_id="TEST-002",
        scheme="pmkisan",
        claim_text="PM-KISAN eligible farmers test claim.",
    )
    assert rec1.scheme == "PM-KISAN"

    rec2 = BenchmarkRecord(
        case_id="TEST-003",
        scheme="pm-jay",
        claim_text="Ayushman Bharat PM-JAY test claim.",
    )
    assert rec2.scheme == "Ayushman Bharat PM-JAY"

    rec3 = BenchmarkRecord(
        case_id="TEST-004",
        scheme="pmay-u",
        claim_text="PMAY-U urban housing test claim.",
    )
    assert rec3.scheme == "PM Awas Yojana Urban"

    rec4 = BenchmarkRecord(
        case_id="TEST-005",
        scheme="pmuy",
        claim_text="PM Ujjwala Yojana test claim.",
    )
    assert rec4.scheme == "PM Ujjwala Yojana"

    rec5 = BenchmarkRecord(
        case_id="TEST-006",
        scheme="nsp-csss",
        claim_text="National scholarship portal test claim.",
    )
    assert rec5.scheme == "National Scholarship Portal - CSSS"


def test_invalid_scheme_raises_validation_error() -> None:
    """Validate that invalid scheme names are rejected."""
    with pytest.raises(ValueError, match="Invalid scheme"):
        BenchmarkRecord(
            case_id="TEST-ERR-1",
            scheme="Unknown Fake Scheme",
            claim_text="This claim has an invalid scheme name.",
        )


def test_invalid_claim_text_too_short() -> None:
    """Validate that empty or overly short claim texts are rejected."""
    with pytest.raises(ValueError, match="at least 5 characters"):
        BenchmarkRecord(
            case_id="TEST-ERR-2",
            scheme="PM-KISAN",
            claim_text="Hi",
        )


def test_invalid_date_format() -> None:
    """Validate that invalid reference date formats are rejected."""
    with pytest.raises(ValueError, match="reference_date must be valid ISO YYYY-MM-DD"):
        BenchmarkRecord(
            case_id="TEST-ERR-3",
            scheme="PM-KISAN",
            claim_text="Valid claim text for test.",
            reference_date="31/12/2024",
        )


def test_evidence_quote_minimum_length() -> None:
    """Validate that evidence quotes must contain at least 10 non-whitespace characters."""
    with pytest.raises(ValueError, match="at least 10 characters"):
        GoldEvidencePassage(
            passage_id="p_short",
            source_id="PMK_2020_GUIDELINES",
            doc_title="Guidelines",
            passage_quote="short",
        )


# ── Loader & Export Tests ─────────────────────────────────────────────────────

def test_jsonl_round_trip(tmp_path: Path) -> None:
    """Validate JSONL persistence and serialization fidelity."""
    file_path = tmp_path / "test_benchmark.jsonl"
    records = [
        BenchmarkRecord(
            case_id="RT-001",
            scheme="PM-KISAN",
            claim_text="Claim number one for round trip test.",
            expected_category=DecisionCategory.SUPPORTED,
            difficulty=DifficultyLevel.EASY,
            split=SplitType.DEV,
            tags=["tag1", "tag2"],
        ),
        BenchmarkRecord(
            case_id="RT-002",
            scheme="Ayushman Bharat PM-JAY",
            claim_text="Claim number two for round trip test.",
            expected_category=DecisionCategory.CONTRADICTED,
            difficulty=DifficultyLevel.HARD,
            split=SplitType.TEST,
            tags=["health"],
        ),
    ]

    save_benchmark_jsonl(records, file_path)
    loaded = load_benchmark_jsonl(file_path)

    assert len(loaded) == 2
    assert loaded[0].case_id == "RT-001"
    assert loaded[0].scheme == "PM-KISAN"
    assert loaded[0].expected_category == DecisionCategory.SUPPORTED
    assert loaded[0].tags == ["tag1", "tag2"]
    assert loaded[1].case_id == "RT-002"
    assert loaded[1].difficulty == DifficultyLevel.HARD


def test_csv_export_and_import_round_trip(tmp_path: Path) -> None:
    """Validate that exporting to CSV and re-importing faithfully restores models."""
    csv_path = tmp_path / "test_benchmark.csv"
    records = [
        BenchmarkRecord(
            case_id="CSV-001",
            scheme="PM Ujjwala Yojana",
            claim_text="PMUY provides Rs 1600 assistance for LPG.",
            expected_category=DecisionCategory.SUPPORTED,
            difficulty=DifficultyLevel.MEDIUM,
            split=SplitType.DEV,
            annotation_status=AnnotationStatus.REVIEWED,
            gold_evidence=[
                GoldEvidencePassage(
                    passage_id="p_uj1",
                    source_id="PMUY_FAQ",
                    doc_title="PMUY FAQ",
                    page_number=1,
                    passage_quote="Financial assistance of Rs. 1600 per connection is provided.",
                    relationship=EvidenceRelationship.SUPPORTS,
                )
            ],
            annotation_rationale="Matches PMUY FAQ Q2.",
            tags=["subsidy", "gas"],
        )
    ]

    export_benchmark_csv(records, csv_path)
    loaded = load_benchmark_csv(csv_path)

    assert len(loaded) == 1
    rec = loaded[0]
    assert rec.case_id == "CSV-001"
    assert rec.scheme == "PM Ujjwala Yojana"
    assert rec.expected_category == DecisionCategory.SUPPORTED
    assert rec.difficulty == DifficultyLevel.MEDIUM
    assert rec.split == SplitType.DEV
    assert len(rec.gold_evidence) == 1
    assert rec.gold_evidence[0].source_id == "PMUY_FAQ"
    assert rec.gold_evidence[0].page_number == 1


def test_filter_records() -> None:
    """Validate filtering helper across multiple record attributes."""
    records = [
        BenchmarkRecord(
            case_id="F-1",
            scheme="PM-KISAN",
            claim_text="PM-KISAN claim for filter test.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.EASY,
        ),
        BenchmarkRecord(
            case_id="F-2",
            scheme="PM-KISAN",
            claim_text="PM-KISAN claim two for filter test.",
            expected_category=DecisionCategory.CONTRADICTED,
            split=SplitType.TEST,
            difficulty=DifficultyLevel.MEDIUM,
        ),
        BenchmarkRecord(
            case_id="F-3",
            scheme="Ayushman Bharat PM-JAY",
            claim_text="PM-JAY claim for filter test.",
            expected_category=DecisionCategory.SUPPORTED,
            split=SplitType.DEV,
            difficulty=DifficultyLevel.HARD,
        ),
    ]

    res_scheme = filter_records(records, scheme="PM-KISAN")
    assert len(res_scheme) == 2

    res_cat = filter_records(records, expected_category=DecisionCategory.SUPPORTED)
    assert len(res_cat) == 2

    res_split = filter_records(records, split=SplitType.DEV)
    assert len(res_split) == 2

    res_combo = filter_records(
        records,
        scheme="PM-KISAN",
        expected_category=DecisionCategory.SUPPORTED,
        split=SplitType.DEV,
    )
    assert len(res_combo) == 1
    assert res_combo[0].case_id == "F-1"


def test_dataset_summary_metrics() -> None:
    """Validate summary calculation on sample records."""
    records = [
        BenchmarkRecord(
            case_id="S-1",
            scheme="PM-KISAN",
            claim_text="Summary record 1 claim text.",
            expected_category=DecisionCategory.SUPPORTED,
            annotation_status=AnnotationStatus.REVIEWED,
            difficulty=DifficultyLevel.EASY,
            split=SplitType.DEV,
            gold_evidence=[
                GoldEvidencePassage(
                    passage_id="p1",
                    source_id="PMK_2020_GUIDELINES",
                    doc_title="Guidelines",
                    passage_quote="Quoted evidence text for summary calculation.",
                )
            ],
        ),
        BenchmarkRecord(
            case_id="S-2",
            scheme="Ayushman Bharat PM-JAY",
            claim_text="Summary record 2 claim text.",
            expected_category=DecisionCategory.CONTRADICTED,
            annotation_status=AnnotationStatus.PENDING_REVIEW,
            difficulty=DifficultyLevel.HARD,
            split=SplitType.TEST,
        ),
    ]

    summary = get_dataset_summary(records)
    assert summary["total_records"] == 2
    assert summary["schemes"]["PM-KISAN"] == 1
    assert summary["schemes"]["Ayushman Bharat PM-JAY"] == 1
    assert summary["categories"]["SUPPORTED"] == 1
    assert summary["categories"]["CONTRADICTED"] == 1
    assert summary["statuses"]["REVIEWED"] == 1
    assert summary["statuses"]["PENDING_REVIEW"] == 1
    assert summary["difficulties"]["EASY"] == 1
    assert summary["difficulties"]["HARD"] == 1
    assert summary["splits"]["DEV"] == 1
    assert summary["splits"]["TEST"] == 1
    assert summary["records_with_evidence"] == 1
    assert summary["records_without_evidence"] == 1


# ── Validator Diagnostic Unit Tests ──────────────────────────────────────────

def test_validator_detects_duplicate_case_id() -> None:
    """Validate that the BenchmarkValidator detects and flags duplicate case IDs."""
    records = [
        BenchmarkRecord(
            case_id="DUP-001",
            scheme="PM-KISAN",
            claim_text="First occurrence of duplicate case id.",
        ),
        BenchmarkRecord(
            case_id="DUP-001",
            scheme="PM-KISAN",
            claim_text="Second occurrence of duplicate case id.",
        ),
    ]

    validator = BenchmarkValidator()
    report = validator.validate(records)

    assert report.is_valid is False
    assert report.error_count >= 1
    assert "DUP-001" in report.duplicate_case_ids


def test_validator_detects_near_duplicate_claims() -> None:
    """Validate that the BenchmarkValidator detects near-duplicate claims >= threshold."""
    records = [
        BenchmarkRecord(
            case_id="ND-001",
            scheme="PM-KISAN",
            claim_text="Under PM-KISAN, farmers receive six thousand rupees in three installments per annum.",
        ),
        BenchmarkRecord(
            case_id="ND-002",
            scheme="PM-KISAN",
            claim_text="Under PM-KISAN, farmers receive six thousand rupees in three installments per annum!",
        ),
    ]

    validator = BenchmarkValidator(near_duplicate_threshold=0.90)
    report = validator.validate(records)

    assert len(report.near_duplicate_claim_pairs) >= 1
    pair = report.near_duplicate_claim_pairs[0]
    assert pair[0] == "ND-001"
    assert pair[1] == "ND-002"
    assert pair[2] >= 0.90


def test_validator_detects_invalid_source_id() -> None:
    """Validate that the BenchmarkValidator flags evidence with non-existent source IDs."""
    records = [
        BenchmarkRecord(
            case_id="SRC-ERR-001",
            scheme="PM-KISAN",
            claim_text="Claim with invalid source ID in evidence.",
            gold_evidence=[
                GoldEvidencePassage(
                    passage_id="p_inv",
                    source_id="COMPLETELY_FAKE_SOURCE_ID",
                    doc_title="Fake Document",
                    passage_quote="This is some fake quote for invalid source test.",
                )
            ],
        )
    ]

    validator = BenchmarkValidator()
    report = validator.validate(records)

    assert report.is_valid is False
    assert any("source_id" in iss.field and iss.severity == "ERROR" for iss in report.issues)


def test_validator_detects_out_of_bounds_page_number() -> None:
    """Validate that the BenchmarkValidator flags evidence citations beyond known document page count."""
    records = [
        BenchmarkRecord(
            case_id="PAGE-ERR-001",
            scheme="PM-KISAN",
            claim_text="Claim with out of bounds page number.",
            gold_evidence=[
                GoldEvidencePassage(
                    passage_id="p_oob",
                    source_id="PMK_2020_GUIDELINES",  # has 12 pages
                    doc_title="PMK Guidelines",
                    page_number=999,  # out of bounds!
                    passage_quote="This is a quote with an impossible page number.",
                )
            ],
        )
    ]

    validator = BenchmarkValidator()
    report = validator.validate(records)

    assert report.is_valid is False
    assert any("page_number" in iss.field and iss.severity == "ERROR" for iss in report.issues)


# ── Canonical Benchmark Dataset Integration Tests ─────────────────────────────

def test_canonical_dataset_file_exists() -> None:
    """Verify that both canonical JSONL and companion CSV files exist on disk."""
    assert BENCHMARK_JSONL_PATH.is_file(), f"Missing canonical JSONL: {BENCHMARK_JSONL_PATH}"
    assert BENCHMARK_CSV_PATH.is_file(), f"Missing companion CSV: {BENCHMARK_CSV_PATH}"


def test_canonical_dataset_record_count_and_scheme_distribution() -> None:
    """Verify that the benchmark dataset contains exactly 200 records (40 per scheme)."""
    records = load_benchmark_jsonl(BENCHMARK_JSONL_PATH)

    assert len(records) == 200

    summary = get_dataset_summary(records)
    assert summary["total_records"] == 200

    expected_schemes = {
        "PM-KISAN": 40,
        "Ayushman Bharat PM-JAY": 40,
        "PM Awas Yojana Urban": 40,
        "PM Ujjwala Yojana": 40,
        "National Scholarship Portal - CSSS": 40,
    }
    assert summary["schemes"] == expected_schemes


def test_canonical_dataset_category_coverage() -> None:
    """Verify that all six canonical D8 decision categories are represented."""
    records = load_benchmark_jsonl(BENCHMARK_JSONL_PATH)
    categories = {rec.expected_category.value for rec in records if rec.expected_category}

    expected_cats = {
        "SUPPORTED",
        "CONTRADICTED",
        "PARTIALLY_SUPPORTED",
        "INSUFFICIENT_EVIDENCE",
        "CONFLICTING_EVIDENCE",
        "TEMPORALLY_UNDETERMINED",
    }
    assert categories == expected_cats


def test_canonical_dataset_split_distribution() -> None:
    """Verify that records are partitioned into 100 DEV and 100 TEST claims."""
    records = load_benchmark_jsonl(BENCHMARK_JSONL_PATH)
    summary = get_dataset_summary(records)

    assert summary["splits"]["DEV"] == 100
    assert summary["splits"]["TEST"] == 100


def test_canonical_dataset_validation_passes_cleanly() -> None:
    """Execute BenchmarkValidator on the canonical dataset and assert zero errors or warnings."""
    records = load_benchmark_jsonl(BENCHMARK_JSONL_PATH)
    validator = BenchmarkValidator()
    report = validator.validate(records)

    assert report.is_valid is True, f"Validation failed with {report.error_count} errors: {[i.message for i in report.issues if i.severity == 'ERROR']}"
    assert report.error_count == 0
    assert report.warning_count == 0


def test_data_evaluation_proxy_modules() -> None:
    """Verify that proxy modules in data/evaluation correctly import from verity.evaluation."""
    import data.evaluation as data_eval
    import data.evaluation.benchmark_loader as data_loader
    import data.evaluation.benchmark_schema as data_schema
    import data.evaluation.benchmark_validator as data_validator

    assert hasattr(data_schema, "BenchmarkRecord")
    assert hasattr(data_loader, "load_benchmark_jsonl")
    assert hasattr(data_validator, "BenchmarkValidator")
    assert hasattr(data_eval, "BenchmarkRecord")
