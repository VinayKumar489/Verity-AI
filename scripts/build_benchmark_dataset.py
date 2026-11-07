"""
scripts/build_benchmark_dataset.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generates the canonical 200-record Verity AI Gold Standard Benchmark Dataset.

Distribution:
- 40 claims per scheme across 5 schemes (Total: 200 claims):
  1. PM-KISAN (BENCH-PMK-001 to BENCH-PMK-040)
  2. Ayushman Bharat PM-JAY (BENCH-JAY-001 to BENCH-JAY-040)
  3. PM Awas Yojana Urban (BENCH-PMA-001 to BENCH-PMA-040)
  4. PM Ujjwala Yojana (BENCH-PMU-001 to BENCH-PMU-040)
  5. National Scholarship Portal - CSSS (BENCH-CSS-001 to BENCH-CSS-040)

Outputs:
- data/evaluation/benchmark_dataset.jsonl (Canonical machine-readable dataset)
- data/evaluation/benchmark_dataset.csv (Companion spreadsheet for review)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from scripts.dataset_builders import (
    build_csss_records,
    build_pm_jay_records,
    build_pm_kisan_records,
    build_pmay_urban_records,
    build_pmuy_records,
)
from verity.evaluation.benchmark_loader import (
    export_benchmark_csv,
    get_dataset_summary,
    save_benchmark_jsonl,
)
from verity.evaluation.benchmark_schema import BenchmarkRecord
from verity.evaluation.benchmark_validator import BenchmarkValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_benchmark_dataset")


def main() -> None:
    logger.info("Building Verity AI Gold Standard Benchmark Dataset...")

    all_records: list[BenchmarkRecord] = []

    # 1. PM-KISAN
    pmk_records = build_pm_kisan_records()
    logger.info(f"Loaded {len(pmk_records)} PM-KISAN records.")
    all_records.extend(pmk_records)

    # 2. Ayushman Bharat PM-JAY
    jay_records = build_pm_jay_records()
    logger.info(f"Loaded {len(jay_records)} Ayushman Bharat PM-JAY records.")
    all_records.extend(jay_records)

    # 3. PM Awas Yojana Urban
    pma_records = build_pmay_urban_records()
    logger.info(f"Loaded {len(pma_records)} PM Awas Yojana Urban records.")
    all_records.extend(pma_records)

    # 4. PM Ujjwala Yojana
    pmu_records = build_pmuy_records()
    logger.info(f"Loaded {len(pmu_records)} PM Ujjwala Yojana records.")
    all_records.extend(pmu_records)

    # 5. National Scholarship Portal - CSSS
    css_records = build_csss_records()
    logger.info(f"Loaded {len(css_records)} CSSS records.")
    all_records.extend(css_records)

    logger.info(f"Total benchmark records assembled: {len(all_records)}")
    assert len(all_records) == 200, f"Expected exactly 200 records, got {len(all_records)}"

    # Run BenchmarkValidator
    logger.info("Running BenchmarkValidator audit on assembled records...")
    validator = BenchmarkValidator()
    report = validator.validate(all_records)

    logger.info(f"Validation Report: valid={report.is_valid}, error_count={report.error_count}, warning_count={report.warning_count}")
    errors = [issue for issue in report.issues if issue.severity == "ERROR"]
    warnings = [issue for issue in report.issues if issue.severity == "WARNING"]
    if errors:
        for err in errors:
            logger.error(f"  [ERROR] {err.case_id} ({err.field}): {err.message}")
        raise ValueError(f"Benchmark dataset validation failed with {report.error_count} errors.")

    if warnings:
        for warn in warnings:
            logger.warning(f"  [WARN] {warn.case_id} ({warn.field}): {warn.message}")

    # Output directory
    out_dir = workspace_root / "data" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "benchmark_dataset.jsonl"
    csv_path = out_dir / "benchmark_dataset.csv"

    # Save JSONL
    save_benchmark_jsonl(all_records, jsonl_path)
    logger.info(f"Successfully saved canonical JSONL to: {jsonl_path}")

    # Export CSV
    export_benchmark_csv(all_records, csv_path)
    logger.info(f"Successfully exported CSV companion to: {csv_path}")

    # Print summary
    summary = get_dataset_summary(all_records)
    logger.info("=== Dataset Summary ===")
    logger.info(f"Total records: {summary['total_records']}")
    logger.info(f"By Scheme: {summary['schemes']}")
    logger.info(f"By Category: {summary['categories']}")
    logger.info(f"By Status: {summary['statuses']}")
    logger.info(f"By Split: {summary['splits']}")
    logger.info(f"By Difficulty: {summary['difficulties']}")
    logger.info("Done!")


if __name__ == "__main__":
    main()
