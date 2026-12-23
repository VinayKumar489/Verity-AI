# Verity AI — Step 9.2.11.9: A4.1 Dual-Cohort Experiment Preparation and Preflight Report

**Status:** COMPLETE  
**Preflight Readiness Verdict:** **`NOT READY FOR CONTROLLED INFERENCE`**  
*(Reason: Evaluation architecture cannot currently separate the runtime retrieval target scheme from the immutable gold scheme without overwriting `record.scheme`. Minimal architectural update specified below).*  
**Author:** Senior Research Engineer & Independent Experimental Auditor  
**Date:** 2026-11-25  
**Audited Component:** Component A4.1 — Runtime Scheme Alias Normalization  
**Codebase Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`  

---

## 1. Implementation Verification (Pre-Experiment Audit)

Prior to cohort preparation, the current codebase was audited to verify the Step 9.2.11.8 implementation:

1. **Configuration Defaults**:
   - `RetrievalConfig.enable_runtime_scheme_alias_normalization` in `verity/config.py` (line 74) defaults to `True`.
   - `EvaluationRunConfig.enable_runtime_scheme_alias_normalization` in `verity/evaluation/eval_runner_schema.py` (line 308) defaults to `True`.
   - `EvidenceRetriever.__init__` in `verity/retrieval/retriever.py` (line 264) defaults to `True`.
2. **Matching Behavior Logic**:
   - In `EvidenceRetriever._is_same_scheme(meta_scheme, target_scheme, enable_alias_normalization=True)` (lines 304–330):
     - When `enable_alias_normalization=True`: Exact match (`m == t`), bidirectional substring matching (`m in t or t in m`), and hardcoded `aliases` dictionary lookups execute identically to production baseline.
     - When `enable_alias_normalization=False`: Only trimmed, case-insensitive exact string equality (`m == t`) executes. Substring matching and `aliases` lookups are completely bypassed.
     - Null/empty handling: `None`, `""`, and whitespace-only strings evaluate deterministically to `False` in both modes.
3. **Evaluation Runner Propagation**:
   - In `EvaluationRunner.service` (`eval_runner.py`, line 94): The condition checks `not self.config.enable_runtime_scheme_alias_normalization` and instantiates an explicit `EvidenceRetriever` passing `enable_runtime_scheme_alias_normalization=self.config.enable_runtime_scheme_alias_normalization`.
4. **Configuration Fingerprint & Resume Invariance**:
   - In `EvaluationRunner.get_configuration_fingerprint()` (`eval_runner.py`, lines 236, 261): When disabled, `"enable_runtime_scheme_alias_normalization": False` is injected into `semantic_fp`, altering `fingerprint_hash`.
   - Resume validation in `run_evaluation()` (line 939) strictly checks `fingerprint_hash` parity and rejects resuming an evaluation across mismatched settings.
5. **Zero Implementation Defects Discovered**: All 80 unit and regression tests in `tests/test_a4_1_scheme_alias.py`, `tests/test_a2_scheme_isolation.py`, `tests/test_a1_temporal_retrieval_ablation.py`, `tests/test_a3_phase_aware_contradiction.py`, and `tests/test_evaluation_runner.py` passed cleanly.

---

## 2. Canonical Cohort Validation (Cohort A)

Cohort A serves as the **Canonical Invariance Control**. It uses the original, immutable benchmark dataset:

- **File Path**: `data/evaluation/benchmark_dataset.jsonl`
- **Expected SHA-256**: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`
- **Actual SHA-256**: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`
- **Verification Status**: **100% BYTE-LEVEL INVARIANT**
- **DEV Partition Count**: Exactly 100 cases.
- **Canonical Scheme Distribution**:
  - `PM-KISAN`: 20 cases
  - `Ayushman Bharat PM-JAY`: 20 cases
  - `PM Awas Yojana Urban`: 20 cases
  - `PM Ujjwala Yojana`: 20 cases
  - `National Scholarship Portal - CSSS`: 20 cases

Cohort A verifies that under canonical, well-formed government scheme names, disabling runtime alias normalization produces zero regressions or side effects.

---

## 3. Derived Acronym Cohort Details (Cohort B)

Cohort B serves as the **Acronym Robustness Stress Test**. It measures whether the verification pipeline degrades when queries provide non-canonical, colloquial scheme acronyms rather than official long-form names.

### 3.1 Predefined Transformation Mapping

| Canonical Scheme (Gold Standard) | Derived Retrieval Identifier (Tested Variant) | Target Ministry / Domain |
|---|---|---|
| `PM-KISAN` | `PM Kisan` | Ministry of Agriculture & Farmers Welfare |
| `Ayushman Bharat PM-JAY` | `PM-JAY` | National Health Authority (MoHFW) |
| `PM Awas Yojana Urban` | `PMAY-U` | Ministry of Housing & Urban Affairs |
| `PM Ujjwala Yojana` | `PMUY` | Ministry of Petroleum & Natural Gas |
| `National Scholarship Portal - CSSS` | `CSSS` | Department of Higher Education (MoE) |

### 3.2 Generator Script Details
- **Script Path**: `scripts/generate_cohort_b_acronym.py`
- **Execution Mode**: Deterministic, offline, zero-inference generation from canonical DEV records.
- **Output File**: `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl`
- **Output SHA-256**: `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb`
- **Deterministic Record Structure**:
  ```json
  {
    "case_id": "BENCH-PMK-001",
    "scheme": "PM-KISAN",
    "canonical_scheme": "PM-KISAN",
    "retrieval_scheme": "PM Kisan",
    "claim_text": "Under PM-KISAN, eligible farmer families receive Rs 6,000 per year paid in three equal installments of Rs 2,000.",
    "reference_date": "2024-01-01",
    "expected_category": "SUPPORTED",
    "gold_evidence": [...],
    "gold_source_ids": ["src-pmk-01"],
    "gold_page_numbers": [3],
    "gold_passage_quotes": [...],
    "annotation_rationale": "Directly confirmed by official PM-KISAN operational guidelines paragraph 3.1.",
    "annotation_status": "VERIFIED",
    "difficulty": "EASY",
    "tags": ["benefit_amount", "disbursement_frequency"],
    "split": "DEV",
    "notes": null
  }
  ```

---

## 4. Record-Level Transformation Audit

A complete audit verified the 10 criteria specified in Section 5:

| Criterion | Requirement | Audit Result | Status |
|---|---|---|:---:|
| **1. Record Count** | Exactly 100 records | Exactly 100 records loaded | **PASS** |
| **2. Case IDs** | Exactly identical to canonical DEV | Exactly identical in identical order (`BENCH-CSS-001` to `BENCH-UY-020`) | **PASS** |
| **3. Claim Text** | Exactly identical to canonical DEV | 100 / 100 byte-identical | **PASS** |
| **4. Ground Truth Labels** | Exactly identical to canonical DEV | 100 / 100 `expected_category` matches | **PASS** |
| **5. Scheme Distribution** | Exactly 20 per scheme | Exactly 20 per scheme across all 5 programs | **PASS** |
| **6. Retrieval Transform** | Exactly one transformation per record | Exactly matches predefined Section 4 map | **PASS** |
| **7. Partition Parity** | No TEST records admitted | 100% DEV partition (`split == 'DEV'`) | **PASS** |
| **8. Duplicate Free** | No duplicate case IDs | 100 unique case IDs | **PASS** |
| **9. Metadata Integrity** | No missing/malformed scheme values | Zero `None` or empty strings in `scheme` or `retrieval_scheme` | **PASS** |
| **10. Determinism** | Deterministic across repeated generation | SHA-256 `a6f834bb...` reproduced across repeated runs | **PASS** |

### Record Slices by Scheme in Cohort B
- **PM-KISAN (`PM Kisan`)**: Cases `BENCH-PMK-001` through `BENCH-PMK-020` (20 cases).
- **Ayushman Bharat PM-JAY (`PM-JAY`)**: Cases `BENCH-PMJ-001` through `BENCH-PMJ-020` (20 cases).
- **PM Awas Yojana Urban (`PMAY-U`)**: Cases `BENCH-PMAY-001` through `BENCH-PMAY-020` (20 cases).
- **PM Ujjwala Yojana (`PMUY`)**: Cases `BENCH-UY-001` through `BENCH-UY-020` (20 cases).
- **National Scholarship Portal - CSSS (`CSSS`)**: Cases `BENCH-CSS-001` through `BENCH-CSS-020` (20 cases).

---

## 5. Checksum Ledger

```
[CANONICAL BENCHMARK ARTIFACTS]
Canonical Benchmark Dataset: data/evaluation/benchmark_dataset.jsonl
Canonical Benchmark SHA-256: 2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2

[DERIVED EXPERIMENTAL COHORT ARTIFACTS]
Cohort B Acronym Dataset:    data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl
Cohort B SHA-256:            a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb
Generation Script:           scripts/generate_cohort_b_acronym.py

[FROZEN INFRASTRUCTURE ARTIFACTS]
Corpus Vector Index:         data/vector_store/faiss.index (SHA-256: d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0)
Chunk Metadata Store:        data/vector_store/chunks.json (SHA-256: 0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd)
Sources Registry:            data/sources.csv (SHA-256: 355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34)
```

---

## 6. Four-Arm Experimental Configuration Plan

The planned evaluation will execute a $2 \times 2$ factorial matrix across Cohorts and Ablation Settings:

| Arm Identifier | Input Dataset | Target Scheme Ingress | Feature Flag (`enable_runtime_scheme_alias_normalization`) | Role & Hypothesis |
|---|---|---|:---:|---|
| **Arm 1 (Cohort A + A0)** | Canonical DEV | Canonical (`PM Awas Yojana Urban`, etc.) | `True` | **Control Reference Baseline**: Expected accuracy 61.00% (matches Step 9.2.11.3.4 reference). |
| **Arm 2 (Cohort A + A4.1)** | Canonical DEV | Canonical (`PM Awas Yojana Urban`, etc.) | `False` | **Canonical Invariance Control**: Expected 0 discordant pairs ($b=0, c=0$) because canonical inputs match on `m == t`. |
| **Arm 3 (Cohort B + A0)** | Cohort B DEV | Acronym (`PMAY-U`, `PM-JAY`, `PMUY`, etc.) | `True` | **Acronym Robustness Control**: Alias normalization maps acronyms to canonical chunk titles. Preserves accuracy ~61.00%. |
| **Arm 4 (Cohort B + A4.1)** | Cohort B DEV | Acronym (`PMAY-U`, `PM-JAY`, `PMUY`, etc.) | `False` | **Acronym Robustness Ablation**: Acronyms fail exact match against canonical chunk titles. Starves primary pool; reveals true causal impact. |

### Invariant Environment Parameters (All 4 Arms)
- **Model**: `qwen3:4b-instruct-2507-q4_K_M` via Ollama (`http://localhost:11434`)
- **Temperature**: `0.0`
- **Timeout**: `240.0s`, `max_retries`: `0`
- **Retrieval Top-K**: `3` (with MMR reranking)
- **Compact Schema**: `True`
- **Exclusion Precedence (D.0)**: `True`
- **Temporal Retrieval Filtering (D3)**: `True`
- **Scheme Isolation (A2)**: `True`
- **Phase-Aware Contradiction Handling (D4)**: `True`
- **FAISS Index & Chunks**: Canonical frozen files. Zero vector mutations.

---

## 7. Architectural Separation Blocker & Required Refactoring

### 7.1 The Blocker
Per Section 4 and Section 10 of the mandate:
> *"If the evaluation runner cannot separate the retrieval target scheme from the gold scheme, stop and report the required architectural change. Do not overwrite the gold scheme to make the experiment run."*
> *"If the evaluation architecture cannot distinguish retrieval target scheme from gold scheme, return NOT READY and explain the smallest required change."*

**Architectural Finding**:
1. `BenchmarkRecord` (`verity/evaluation/benchmark_schema.py`, lines 162–228) defines only:
   `scheme: str = Field(..., description="Canonical name of the Indian government scheme evaluated.")`
2. In `EvaluationRunner.evaluate_case()` (`verity/evaluation/eval_runner.py`, line 519):
   ```python
   claim_text = record.claim_text
   scheme = record.scheme
   reference_date = record.reference_date
   ...
   response: VerifyResponse = self.service.verify_answer(
       answer=claim_text,
       scheme=scheme,
       reference_date=reference_date,
       ...
   )
   ```
3. In `EvaluationResultRecord` (`verity/evaluation/eval_runner.py`, line 672):
   ```python
   return EvaluationResultRecord(
       case_id=record.case_id,
       split=record.split,
       scheme=record.scheme,
       ...
   )
   ```
4. If `BenchmarkRecord` does not support `retrieval_scheme`, any loaded JSONL ignores `retrieval_scheme`. Line 519 will continue to pass `record.scheme` (the canonical name), leaving Cohort B unable to test acronym retrieval without overwriting `record.scheme`.
5. Overwriting `record.scheme` is strictly forbidden because it destroys gold scheme parity and corrupts per-scheme evaluation slicing.

### 7.2 The Smallest Required Architectural Change

To cleanly decouple the runtime retrieval target scheme from the immutable gold scheme, two minor changes are required before benchmark execution can proceed:

#### Change 1: In `verity/evaluation/benchmark_schema.py`
Add optional field `retrieval_scheme` to `BenchmarkRecord`:
```python
    retrieval_scheme: Optional[str] = Field(
        default=None,
        description="Optional runtime retrieval target scheme override (e.g. acronym/colloquial variant for robustness evaluation). If None, defaults to canonical scheme.",
    )
```

#### Change 2: In `verity/evaluation/eval_runner.py`
Update line 519 in `EvaluationRunner.evaluate_case()`:
```python
    claim_text = record.claim_text
    scheme = record.retrieval_scheme or record.scheme
    reference_date = record.reference_date
```
*Note: `EvaluationResultRecord` retains `scheme=record.scheme` so all per-scheme metrics, confusion matrices, and gold standard reporting group by the immutable canonical scheme!*

---

## 8. Statistical Analysis Plan

When inference is commissioned, the evaluation will conduct paired analysis across both cohorts:

### 8.1 Contingency Matrix Construction
For both Cohort A ($A_0 \text{ vs } A_{4.1}$) and Cohort B ($A_0 \text{ vs } A_{4.1}$):
```
                Arm A4.1 Correct    Arm A4.1 Incorrect
Arm A0 Correct         a                    b (Regressions)
Arm A0 Incorrect       c (Rescues)          d
```
- Total evaluated: $N = a + b + c + d = 100$.
- Discordant pairs: $n_d = b + c$.

### 8.2 Statistical Significance
- **Primary Hypothesis Test**: Two-sided exact binomial test on discordant pairs ($b$ vs $c$):
  $$p = 2 \cdot \sum_{k=0}^{\min(b,c)} \binom{b+c}{k} 0.5^{b+c}$$
- **Decision Rule**: $p < 0.05$ indicates a statistically significant divergence in verification accuracy.
- **Hypothesis for Cohort A**: $b = 0, c = 0, p = 1.000$ (Invariance confirmed).
- **Hypothesis for Cohort B**: $b \gg c, p < 0.001$ (Causal efficacy of alias normalization confirmed under non-canonical ingress).

---

## 9. Known Limitations

1. **Synthetic Acronym Assignment**: Cohort B assigns exactly one canonical acronym per scheme. It does not model extreme typographical errors or complex multi-scheme conversational ambiguity.
2. **Query Prepending Confounder**: In `RetrievalQueryBuilder.build()`, prepending `"PMAY-U: "` vs `"PM Awas Yojana Urban: "` alters dense query embeddings slightly. This retrieval effect is an authentic reflection of production API usage.

---

## 10. Preflight Readiness Verdict

$$\mathbf{VERDICT: \quad NOT\ READY\ FOR\ CONTROLLED\ INFERENCE}$$

### Justification:
The preparation, validation, and generation of Cohort B is 100% complete and verified. However, as mandated by Section 4 and Section 10 of the audit instructions, because `BenchmarkRecord` and `eval_runner.py` currently read only `record.scheme` for retrieval, the evaluation architecture cannot yet pass the derived acronym to retrieval while keeping the gold scheme immutable.

Once the 2-line minimal architectural update in Section 7.2 is implemented and verified with tests, the pipeline will immediately be `READY FOR CONTROLLED INFERENCE`.

---

### Confirmation of Zero Inference
Zero model inference calls, zero Ollama calls, zero Gemini calls, and zero benchmark evaluation runs were executed during this step. Canonical benchmark dataset `data/evaluation/benchmark_dataset.jsonl` was NOT modified.

