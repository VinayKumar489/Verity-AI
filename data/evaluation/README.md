# Verity AI – Gold Standard Benchmark Dataset

The Verity AI Evaluation Benchmark Dataset is a curated, empirical ground-truth evaluation corpus designed to rigorously assess hallucination detection, evidence-aware verification, temporal alignment, and multi-source conflict resolution against official Indian government schemes.

---

## 1. Dataset Overview

- **Total Claims:** 200 reviewed, evidence-grounded claims.
- **Canonical Schemes:** Exactly 40 claims per scheme across 5 schemes.
- **Decision Categories:** All 6 canonical D8 categories (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`).
- **File Formats:**
  - `benchmark_dataset.jsonl`: Canonical machine-readable JSON Lines format.
  - `benchmark_dataset.csv`: Companion flat-table format for human inspection in spreadsheets.

---

## 2. Scheme Distribution

| Scheme Name | Total Claims | Dev Split | Test Split | Primary Sources Referenced |
|:---|:---:|:---:|:---:|:---|
| **PM-KISAN** | 40 | 20 | 20 | `PMK_2020_GUIDELINES`, `PMK_CABINET_2019`, `PMK_CABINET_2026`, `PMK_HOME` |
| **Ayushman Bharat PM-JAY** | 40 | 20 | 20 | `PMJAY_CABINET_2024` |
| **PM Awas Yojana Urban** | 40 | 20 | 20 | `PMAYU_2021_GUIDELINES`, `PMAYU_2024_GUIDELINES`, `PMAYU_AMENDMENT_2023` |
| **PM Ujjwala Yojana** | 40 | 20 | 20 | `PMUY_FAQ`, `PMUY_2_GUIDANCE`, `PMUY_CABINET_2016`, `PMUY_SUBSIDY_2025` |
| **National Scholarship Portal - CSSS** | 40 | 20 | 20 | `CSSS_FAQ_2025_26`, `CSSS_GUIDELINES_2019`, `NSP_ALL_SCHEMES` |
| **Total** | **200** | **100** | **100** | **15 Ingested Documents** |

---

## 3. Decision Category Breakdown

- `SUPPORTED`: 101 claims (50.5%)
- `CONTRADICTED`: 58 claims (29.0%)
- `INSUFFICIENT_EVIDENCE`: 20 claims (10.0%)
- `PARTIALLY_SUPPORTED`: 12 claims (6.0%)
- `CONFLICTING_EVIDENCE`: 5 claims (2.5%)
- `TEMPORALLY_UNDETERMINED`: 4 claims (2.0%)

---

## 4. Evaluation Split Strategy (DEV / TEST)

Claims are partitioned into 100 `DEV` and 100 `TEST` records:
- **Provision-Based Grouping**: Individual provisions and policy topics are strictly assigned to either DEV or TEST to prevent claim-level information leakage.
- **DEV Partition (100 claims)**: Standard operational criteria, base benefit disbursements, income thresholds, family definitions, and digital portal requirements.
- **TEST Partition (100 claims)**: Disqualification exclusions, recent Cabinet continuations, cross-guideline divergences, version supersession, and temporal cutoff evaluations.

---

## 5. Schema Specification

Each line in `benchmark_dataset.jsonl` adheres to the `BenchmarkRecord` schema:

```json
{
  "case_id": "BENCH-PMK-001",
  "scheme": "PM-KISAN",
  "claim_text": "Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year payable in three equal installments of Rs. 2,000 every four months.",
  "reference_date": "2024-01-01",
  "expected_category": "SUPPORTED",
  "gold_evidence": [
    {
      "passage_id": "pmk_guidelines_p2_amount",
      "source_id": "PMK_2020_GUIDELINES",
      "doc_title": "PM-KISAN Revised Operational Guidelines (revised 29 March 2020)",
      "page_number": 2,
      "passage_quote": "The financial benefit of Rs. 6000/- per year is payable in three equal four-monthly installments of Rs. 2000/- each in a financial year (April-July, August-November and December-March).",
      "published_date": "2020-03-29",
      "effective_date": "2020-03-29",
      "relationship": "supports"
    }
  ],
  "gold_source_ids": ["PMK_2020_GUIDELINES"],
  "gold_page_numbers": [2],
  "gold_passage_quotes": ["The financial benefit of Rs. 6000/- per year is payable in three equal four-monthly installments of Rs. 2000/- each in a financial year (April-July, August-November and December-March)."],
  "annotation_rationale": "Verbatim match with PMK_2020_GUIDELINES paragraph 2.",
  "annotation_status": "REVIEWED",
  "difficulty": "EASY",
  "tags": ["benefit_amount", "installment_frequency"],
  "split": "DEV",
  "notes": null
}
```

---

## 6. Programmatic Usage

### Loading the Benchmark Dataset
```python
from verity.evaluation import load_benchmark_jsonl, get_dataset_summary

records = load_benchmark_jsonl("data/evaluation/benchmark_dataset.jsonl")
print(f"Loaded {len(records)} benchmark cases.")

summary = get_dataset_summary(records)
print("Schemes:", summary["schemes"])
print("Categories:", summary["categories"])
```

### Validating Benchmark Data
```python
from verity.evaluation import BenchmarkValidator, load_benchmark_jsonl

records = load_benchmark_jsonl("data/evaluation/benchmark_dataset.jsonl")
validator = BenchmarkValidator()
report = validator.validate(records)

print(report.summary_text())
assert report.is_valid is True
```

### Rebuilding the Dataset
```powershell
python scripts/build_benchmark_dataset.py
```

