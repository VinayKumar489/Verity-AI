# Verity AI — Step 9.2.7.1: Gold Benchmark Integrity Audit Report

**Date:** 2026-11-08  
**Audit Scope:** Read-only comprehensive integrity audit of the canonical gold standard benchmark dataset prior to full DEV evaluation execution.  
**Audited File:** `data/evaluation/benchmark_dataset.jsonl`  
**Report Location:** `docs/evaluation/STEP_9_2_7_1_GOLD_BENCHMARK_INTEGRITY_AUDIT.md`  
**Active Commit:** `5223518` (Working tree clean on benchmark data)

---

## 1. Executive Summary

A comprehensive, read-only audit of the Verity AI canonical gold standard benchmark dataset (`data/evaluation/benchmark_dataset.jsonl`) was conducted to verify dataset completeness, schema compliance, DEV/TEST split isolation, label distribution, temporal reference integrity, and Git provenance.

### Key Audit Findings:
1. **Dataset Completeness:** The dataset contains exactly **200 atomic benchmark claims**, precisely matching the documented specification (100 DEV cases and 100 TEST cases).
2. **Zero Duplicates & Schema Uniformity:** All 200 records possess unique `case_id`s, complete 15-key schemas, non-empty claims, valid ISO reference dates, verified gold categories, and detailed annotation rationales. The formal `BenchmarkValidator` passes with **0 errors and 0 warnings**.
3. **Perfect Scheme Balance:** Exactly **40 cases per scheme** across all 5 Indian government schemes (PM-KISAN, Ayushman Bharat PM-JAY, PMAY-U, PMUY, and NSP-CSSS), with exactly 20 cases per scheme in DEV and 20 cases per scheme in TEST.
4. **Complete Split Isolation:** The DEV (`001`–`020`) and TEST (`021`–`040`) ID spaces are strictly disjoint ($\text{DEV} \cap \text{TEST} = \emptyset$). Runner-level safeguards strictly block accidental TEST leakage via an explicit confirmation gate (`--allow-test`).
5. **Gold Label Distribution:** The dataset contains 101 `SUPPORTED`, 58 `CONTRADICTED`, 20 `INSUFFICIENT_EVIDENCE`, 12 `PARTIALLY_SUPPORTED`, 5 `CONFLICTING_EVIDENCE`, and 4 `TEMPORALLY_UNDETERMINED` cases.
   - All 5 `CONFLICTING_EVIDENCE` and all 4 `TEMPORALLY_UNDETERMINED` cases are intentionally assigned to the **TEST split** to evaluate complex multi-source and future-policy reasoning.
   - DEV contains 54 `SUPPORTED`, 31 `CONTRADICTED`, 6 `PARTIALLY_SUPPORTED`, and 9 `INSUFFICIENT_EVIDENCE`.
6. **Git Immutability:** Git history confirms `data/evaluation/benchmark_dataset.jsonl` has had **zero diffs** since its initial creation in commit `58bc926`. No cases or labels have drifted.
7. **Source Document Coverage:** All 14 unique gold source documents referenced across the 200 cases exist in `data/sources.csv` and the active FAISS index.

---

## 2. Dataset Statistics & Schema Integrity

### 2.1 Top-Level Metrics

| Metric | Benchmark Target | Actual Audited Value | Status |
|---|---|---|---|
| **Total Benchmark Records** | 200 | **200** | **Exact Match** |
| **Unique Case IDs** | 200 | **200** | **Exact Match (0 duplicates)** |
| **DEV Split Records** | 100 | **100** | **Exact Match** |
| **TEST Split Records** | 100 | **100** | **Exact Match** |
| **Participating Schemes** | 5 | **5** | **Exact Match** |
| **Cases per Scheme** | 40 | **40** | **Exact Match** |
| **Annotation Status** | 100% `REVIEWED` | **200 / 200 (100%)** | **Verified** |
| **Validator Errors** | 0 | **0** | **Passed** |
| **Validator Warnings** | 0 | **0** | **Passed** |

### 2.2 Schema Uniformity

Every record conforms strictly to the 15-field canonical schema defined in `verity/evaluation/benchmark_schema.py`:

```json
{
  "case_id": "str (format: BENCH-{SCHEME}-{001..040})",
  "scheme": "str (one of 5 canonical scheme names)",
  "claim_text": "str (non-empty atomic factual statement)",
  "reference_date": "str (ISO format: YYYY-MM-DD)",
  "expected_category": "str (one of 6 DecisionCategory values)",
  "gold_evidence": "list[dict] (passage metadata and quotes)",
  "gold_source_ids": "list[str] (source IDs matching data/sources.csv)",
  "gold_page_numbers": "list[int] (1-based page numbers)",
  "gold_passage_quotes": "list[str] (verbatim ground-truth text)",
  "annotation_rationale": "str (factual and evidentiary justification)",
  "annotation_status": "str ('REVIEWED')",
  "difficulty": "str ('EASY', 'MEDIUM', 'HARD')",
  "tags": "list[str] (domain taxonomy and semantic tags)",
  "split": "str ('DEV' or 'TEST')",
  "notes": "str | null"
}
```

- **Missing Fields:** 0
- **Extraneous Fields:** 0
- **Type Mismatches:** 0
- **Malformed Dates:** 0

---

## 3. Scheme-Wise Distribution

The 200 cases are distributed with mathematical symmetry across all 5 schemes and both evaluation splits:

| Scheme Name | Scheme Code | DEV Cases (001–020) | TEST Cases (021–040) | Total Cases | Share |
|---|---|---|---|---|---|
| **PM-KISAN** | `PMK` | 20 | 20 | 40 | 20.0% |
| **Ayushman Bharat PM-JAY** | `JAY` | 20 | 20 | 40 | 20.0% |
| **PM Awas Yojana Urban (PMAY-U)** | `PMA` | 20 | 20 | 40 | 20.0% |
| **PM Ujjwala Yojana (PMUY)** | `PMU` | 20 | 20 | 40 | 20.0% |
| **National Scholarship Portal — CSSS** | `CSS` | 20 | 20 | 40 | 20.0% |
| **Total** | — | **100** | **100** | **200** | **100.0%** |

---

## 4. Gold-Label Distribution

### 4.1 Overall Dataset vs. Documented Baseline

| Category | Documented Baseline | Actual Audited Count | Actual Percentage | DEV Split Count | TEST Split Count |
|---|---|---|---|---|---|
| **SUPPORTED** | 101 | **101** | 50.5% | 54 | 47 |
| **CONTRADICTED** | 58 | **58** | 29.0% | 31 | 27 |
| **INSUFFICIENT_EVIDENCE** | 20 | **20** | 10.0% | 9 | 11 |
| **PARTIALLY_SUPPORTED** | 12 | **12** | 6.0% | 6 | 6 |
| **CONFLICTING_EVIDENCE** | 5 | **5** | 2.5% | 0 | 5 |
| **TEMPORALLY_UNDETERMINED** | 4 | **4** | 2.0% | 0 | 4 |
| **Total** | **200** | **200** | **100.0%** | **100** | **100** |

### 4.2 Split-Specific Observations:
1. **DEV Split Category Coverage:** The 100 DEV cases focus strictly on the 4 canonical categories (`SUPPORTED`: 54, `CONTRADICTED`: 31, `INSUFFICIENT_EVIDENCE`: 9, `PARTIALLY_SUPPORTED`: 6).
2. **TEST Split Advanced Reasoning:** All 5 `CONFLICTING_EVIDENCE` cases and all 4 `TEMPORALLY_UNDETERMINED` cases reside exclusively in the held-out TEST partition. This preserves the virgin state of the advanced temporal and contradiction evaluation.

---

## 5. DEV/TEST Split Isolation & Runner Safeguards

### 5.1 ID Disjointness

- **DEV Case ID Pattern:** `BENCH-{SCHEME}-001` through `BENCH-{SCHEME}-020`
- **TEST Case ID Pattern:** `BENCH-{SCHEME}-021` through `BENCH-{SCHEME}-040`
- **Overlap:**
  $$\text{DEV\_IDs} \cap \text{TEST\_IDs} = \emptyset$$
- **Completeness:** Every integer from $001$ to $040$ is populated for every scheme prefix (`PMK`, `JAY`, `PMA`, `PMU`, `CSS`). There are no missing numbers or orphan IDs.

### 5.2 Runner Safeguards (`scripts/run_evaluation.py` & `verity/evaluation/eval_runner.py`)

1. **Default Split:** CLI defaults strictly to `--split dev`.
2. **Split Filter Enforcement:** `filter_records()` filters strictly on `r.split.value == "DEV"`.
3. **TEST Partition Protection Gate:**
   ```python
   # verity/evaluation/eval_runner.py: lines 89-94
   if self.config.split == SplitType.TEST and not self.config.allow_test:
       raise ValueError(
           "TEST partition evaluation is protected to prevent premature evaluation leakage. "
           "Explicit confirmation (--allow-test) is required to run the held-out TEST partition."
       )
   ```
   Executing `python scripts/run_evaluation.py --split test` immediately raises a `ValueError` unless `--allow-test` is explicitly supplied.
4. **Deterministic Sorting:** Records are sorted by `case_id` ascending prior to filtering, guaranteeing deterministic batching and resume deduplication.

---

## 6. Gold Label, Evidence, and Temporal Reference Integrity

### 6.1 Evidence Population Rules

- **SUPPORTED (101 cases):** 100% have valid `gold_evidence` (1–2 passages per claim).
- **CONTRADICTED (58 cases):** 100% have valid `gold_evidence` showing the refuting rule or quantity.
- **PARTIALLY_SUPPORTED (12 cases):** 100% have valid `gold_evidence` confirming the supported subclause while identifying the unsupported predicate.
- **CONFLICTING_EVIDENCE (5 cases):** 100% have valid `gold_evidence` citing divergent guideline versions (e.g. 2019 vs 2024).
- **TEMPORALLY_UNDETERMINED (4 cases):** 100% cite official continuation documents whose effective date is in the future relative to the reference date.
- **INSUFFICIENT_EVIDENCE (20 cases):** 100% have `len(gold_evidence) == 0`. These cases represent completely ungrounded or hallucinated claims where no evidence exists in the corpus.

### 6.2 Reference Date Distribution

All 200 records possess explicit, verified ISO reference dates:

| Reference Date | Case Count | Typical Context |
|---|---|---|
| `2019-08-01` | 1 | PM-KISAN initial rollout period |
| `2020-06-01` | 1 | PMUY 1.0 transition |
| `2022-01-01` | 21 | PM-JAY Operations Manual 2022 baseline |
| `2022-06-01` | 1 | Mid-year policy baseline |
| `2023-01-01` | 2 | Pre-PMAYU 2.0 evaluation date |
| `2023-06-01` | 1 | Mid-year policy baseline |
| `2024-01-01` | 69 | Core 2024 policy baseline across all schemes |
| `2024-10-01` | 54 | Post-Cabinet senior citizen expansion / PMAY-U 2.0 baseline |
| `2025-06-01` | 39 | CSSS Academic Year 2025-26 baseline |
| `2025-09-01` | 7 | PMUY targeted subsidy 2025-26 |
| `2026-08-15` | 4 | Future evaluation reference dates |
| **Total** | **200** | — |

---

## 7. Key Cases & Human-Review Candidates

While the benchmark is fully reviewed and locked, the audit identified key cases whose nuances are essential for automated evaluation interpretation:

### 7.1 Percentile and Numerical Cases (CSSS)
- **`BENCH-CSS-005` (DEV, SUPPORTED):**
  - Claim: *"To be eligible for CSSS, a student must be above the 80th percentile of successful candidates in their relevant stream in Class XII examination."*
  - Evidence: Page 1 specifies *"above 80th percentile"*, Page 3 specifies *"Top 20th percentile list"*.
  - Audit Note: As established in Step 9.2.6.3 and 9.2.6.4, Top 20% is mathematically complementary ($100 - 20 = 80$) and used as an administrative synonym. D2 deterministic consistency and C4 prompt instructions correctly handle both.
- **`BENCH-CSS-006` (DEV, CONTRADICTED):**
  - Claim: *"Any student scoring at least 33 percent passing marks in Class XII is unconditionally guaranteed a CSSS scholarship regardless of board percentile."*
  - Audit Note: Tests the critical boundary between percentage marks (33% passing) and percentile ranks (80th percentile merit cutoff). Gold label is strictly `CONTRADICTED`.

### 7.2 Multi-Predicate Partially Supported Cases
- **`BENCH-PMK-015` (DEV, PARTIALLY_SUPPORTED):**
  - Claim: *"PM-KISAN pays Rs. 6,000 per year directly to bank accounts, but requires state governments to fund 50 percent of each installment."*
  - Rationale: Benefit is Rs. 6,000, but funding is 100% Central Government (Central Sector Scheme), not 50% state-funded.
- **`BENCH-CSS-014` (DEV, PARTIALLY_SUPPORTED):**
  - Claim: *"CSSS awards 82,000 fresh scholarships annually, and provides free commercial pilot flight training in the United States."*
  - Rationale: 82,000 scholarships is supported; flight training is out of scope.

### 7.3 Cross-Edition Policy Divergence (TEST)
- **`BENCH-PMA-024` (TEST, CONFLICTING_EVIDENCE):**
  - Claim: *"The definition of Middle Income Group (MIG) under PMAY-U shifted between the 2021 and 2024 guidelines, narrowing from up to Rs. 18 lakh to a cap of Rs. 9 lakh."*
  - Rationale: 2021 guidelines recognized MIG-II up to Rs 18 lakh, while 2024 PMAY-U 2.0 caps MIG at Rs 9 lakh.
- **`BENCH-PMU-029` (TEST, CONFLICTING_EVIDENCE):**
  - Claim: *"Under PMUY, the initial scheme required beneficiaries to repay the cost of the stove and first refill through EMIs deducted from subsequent refill subsidies, whereas Ujjwala 2.0 provides them free of cost upfront."*
  - Rationale: PMUY 1.0 loan recovery vs. Ujjwala 2.0 upfront grant.

### 7.4 Temporal Disconnection Cases (TEST)
- **`BENCH-PMK-030` (TEST, TEMPORALLY_UNDETERMINED):**
  - Claim: *"The Union Cabinet approved the continuation of PM-KISAN up to 2030-31 with a financial outlay of Rs. 3.15 lakh crore."*
  - Reference Date: `2024-01-01`
  - Rationale: Cabinet decision occurred in 2026. As of reference date 2024-01-01, the event had not occurred.

---

## 8. Git History & Change Detection

1. **Commit Audit:**
   - Commit `58bc926`: `feat(evaluation): implement Step 9.1 gold standard benchmark dataset and validation framework`
   - Command: `git diff 58bc926 -- data/evaluation/benchmark_dataset.jsonl`
   - **Result:** **0 lines added, 0 lines deleted, 0 lines modified**.
2. **Immutability Confirmation:** The benchmark dataset has remained completely untouched since its authoring in Step 9.1. No labels, splits, or passages have experienced drift.
3. **Protected Status:** The TEST partition remains completely unexecuted and uncompromised.

---

## 9. Integrity Risks & Operational Safeguards

| Potential Risk | Severity | System Safeguard | Verification Status |
|---|---|---|---|
| **TEST Data Contamination** | High | CLI default `--split dev`; `allow_test` confirmation gate in runner | **Verified & Guarded** |
| **Duplicate Case IDs** | High | Unique ID constraint checked by `BenchmarkValidator` | **Verified (0 duplicates)** |
| **Missing Gold Sources** | High | Automated cross-reference against `data/sources.csv` | **Verified (All 14 present)** |
| **Rate Limit / Quota Abort** | Medium | Incremental JSONL caching, `--delay` throttling, `--resume` support | **Operationalized** |
| **Boundary Conflation** | Medium | Explicit `BoundaryOperator` in D2 consistency (Step 9.2.6.4) | **Resolved & Tested** |

---

## 10. Final Audit Verdict

$$\mathbf{VERDICT: \quad BENCHMARK\ IS\ FULLY\ VERIFIED\ AND\ READY\ FOR\ DEV\ EXECUTION}$$

The canonical benchmark dataset `data/evaluation/benchmark_dataset.jsonl` satisfies all integrity criteria:
- **Completeness:** 200/200 records present and valid.
- **Split Isolation:** 100 DEV cases and 100 TEST cases strictly partitioned.
- **Label Integrity:** 100% reviewed, schema-compliant, and grounded.
- **Reproducibility:** 100% identical to initial Git commit `58bc926`.

The benchmark is approved for execution of the 100-case DEV evaluation.

