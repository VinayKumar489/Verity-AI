"""
verity/evaluation/benchmark_loader.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Utilities for loading, saving, exporting, and filtering Verity AI benchmark records.

Supports:
- Canonical JSON Lines (.jsonl) persistence.
- CSV export and import for spreadsheet-based annotator review.
- Query and filter helpers by scheme, status, category, difficulty, and split.
- Comprehensive summary generation.
"""
from __future__ import annotations

import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from verity.evaluation.benchmark_schema import (
    AnnotationStatus,
    BenchmarkRecord,
    DifficultyLevel,
    EvidenceRelationship,
    GoldEvidencePassage,
    SplitType,
)
from verity.verification.final_decision import DecisionCategory

logger = logging.getLogger(__name__)


# ── JSONL Load & Save ─────────────────────────────────────────────────────────

def load_benchmark_jsonl(file_path: Union[str, Path]) -> list[BenchmarkRecord]:
    """
    Load a list of validated BenchmarkRecord models from a JSONL file.

    Parameters
    ----------
    file_path : Path to .jsonl file.

    Returns
    -------
    list[BenchmarkRecord]
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    records: list[BenchmarkRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
                rec = BenchmarkRecord.model_validate(data)
                records.append(rec)
            except Exception as exc:
                raise ValueError(
                    f"Failed to parse benchmark record at line {line_no} in {path.name}: {exc}"
                ) from exc

    return records


def save_benchmark_jsonl(
    records: Sequence[BenchmarkRecord],
    file_path: Union[str, Path],
) -> None:
    """
    Save a sequence of BenchmarkRecord instances to a JSONL file.

    Parameters
    ----------
    records   : Sequence of validated records.
    file_path : Destination file path.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json(exclude_none=False) + "\n")


# ── CSV Export & Import ───────────────────────────────────────────────────────

CSV_FIELDNAMES = [
    "case_id",
    "scheme",
    "claim_text",
    "reference_date",
    "expected_category",
    "annotation_status",
    "difficulty",
    "split",
    "gold_source_ids",
    "gold_page_numbers",
    "gold_passage_quotes",
    "annotation_rationale",
    "tags",
    "notes",
    "gold_evidence_json",
]


def export_benchmark_csv(
    records: Sequence[BenchmarkRecord],
    file_path: Union[str, Path],
) -> None:
    """
    Export benchmark records to a CSV file for manual review in spreadsheet software.

    Parameters
    ----------
    records   : Sequence of validated records.
    file_path : Output CSV destination path.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()

        for rec in records:
            row = {
                "case_id": rec.case_id,
                "scheme": rec.scheme,
                "claim_text": rec.claim_text,
                "reference_date": rec.reference_date or "",
                "expected_category": rec.expected_category.value if rec.expected_category else "",
                "annotation_status": rec.annotation_status.value,
                "difficulty": rec.difficulty.value,
                "split": rec.split.value,
                "gold_source_ids": ";".join(rec.gold_source_ids),
                "gold_page_numbers": ";".join(str(p) for p in rec.gold_page_numbers),
                "gold_passage_quotes": " | ".join(rec.gold_passage_quotes),
                "annotation_rationale": rec.annotation_rationale,
                "tags": ";".join(rec.tags),
                "notes": rec.notes or "",
                "gold_evidence_json": json.dumps([e.model_dump() for e in rec.gold_evidence]),
            }
            writer.writerow(row)


def load_benchmark_csv(file_path: Union[str, Path]) -> list[BenchmarkRecord]:
    """
    Load benchmark records from an exported CSV file.

    Parameters
    ----------
    file_path : Path to .csv file.

    Returns
    -------
    list[BenchmarkRecord]
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")

    records: list[BenchmarkRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row_no, row in enumerate(reader, start=2):
            try:
                # Reconstitute gold_evidence
                ev_json = row.get("gold_evidence_json")
                gold_ev = []
                if ev_json and ev_json.strip():
                    raw_ev = json.loads(ev_json)
                    gold_ev = [GoldEvidencePassage.model_validate(e) for e in raw_ev]

                exp_cat = None
                if row.get("expected_category"):
                    exp_cat = DecisionCategory(row["expected_category"].strip())

                rec = BenchmarkRecord(
                    case_id=row["case_id"].strip(),
                    scheme=row["scheme"].strip(),
                    claim_text=row["claim_text"].strip(),
                    reference_date=row.get("reference_date", "").strip() or None,
                    expected_category=exp_cat,
                    gold_evidence=gold_ev,
                    gold_source_ids=[s.strip() for s in row.get("gold_source_ids", "").split(";") if s.strip()],
                    gold_page_numbers=[int(p) for p in row.get("gold_page_numbers", "").split(";") if p.strip().isdigit()],
                    gold_passage_quotes=[q.strip() for q in row.get("gold_passage_quotes", "").split(" | ") if q.strip()],
                    annotation_rationale=row.get("annotation_rationale", "").strip(),
                    annotation_status=AnnotationStatus(row.get("annotation_status", "PENDING_REVIEW").strip()),
                    difficulty=DifficultyLevel(row.get("difficulty", "MEDIUM").strip()),
                    tags=[t.strip() for t in row.get("tags", "").split(";") if t.strip()],
                    split=SplitType(row.get("split", "UNASSIGNED").strip()),
                    notes=row.get("notes", "").strip() or None,
                )
                records.append(rec)
            except Exception as exc:
                raise ValueError(
                    f"Failed to parse CSV row {row_no} in {path.name}: {exc}"
                ) from exc

    return records


# ── Query & Filter Helpers ────────────────────────────────────────────────────

def filter_records(
    records: Sequence[BenchmarkRecord],
    scheme: Optional[str] = None,
    status: Optional[AnnotationStatus | str] = None,
    category: Optional[DecisionCategory | str] = None,
    expected_category: Optional[DecisionCategory | str] = None,
    difficulty: Optional[DifficultyLevel | str] = None,
    split: Optional[SplitType | str] = None,
    tag: Optional[str] = None,
) -> list[BenchmarkRecord]:
    """
    Filter benchmark records by multi-field criteria.
    """
    filtered: list[BenchmarkRecord] = list(records)

    cat_target = category or expected_category

    if scheme:
        filtered = [r for r in filtered if r.scheme.lower() == scheme.lower()]
    if status:
        st_val = status.value if hasattr(status, "value") else str(status)
        filtered = [r for r in filtered if r.annotation_status.value == st_val]
    if cat_target:
        cat_val = cat_target.value if hasattr(cat_target, "value") else str(cat_target)
        filtered = [r for r in filtered if r.expected_category and r.expected_category.value == cat_val]
    if difficulty:
        diff_val = difficulty.value if hasattr(difficulty, "value") else str(difficulty)
        filtered = [r for r in filtered if r.difficulty.value == diff_val]
    if split:
        sp_val = split.value if hasattr(split, "value") else str(split)
        filtered = [r for r in filtered if r.split.value == sp_val]
    if tag:
        filtered = [r for r in filtered if tag in r.tags]

    return filtered


def get_dataset_summary(records: Sequence[BenchmarkRecord]) -> dict[str, Any]:
    """
    Compute structured aggregation metrics across a benchmark record set.
    """
    total = len(records)
    schemes = dict(Counter(r.scheme for r in records))
    categories = dict(Counter(r.expected_category.value if r.expected_category else "UNASSIGNED" for r in records))
    statuses = dict(Counter(r.annotation_status.value for r in records))
    difficulties = dict(Counter(r.difficulty.value for r in records))
    splits = dict(Counter(r.split.value for r in records))

    sources_set: set[str] = set()
    total_evidence_passages = 0
    records_with_evidence = 0

    for r in records:
        if r.gold_evidence:
            records_with_evidence += 1
            total_evidence_passages += len(r.gold_evidence)
            for ge in r.gold_evidence:
                sources_set.add(ge.source_id)

    return {
        "total_records": total,
        "schemes": schemes,
        "categories": categories,
        "statuses": statuses,
        "difficulties": difficulties,
        "splits": splits,
        "distinct_sources_referenced": len(sources_set),
        "total_evidence_passages": total_evidence_passages,
        "records_with_evidence": records_with_evidence,
        "records_without_evidence": total - records_with_evidence,
    }
