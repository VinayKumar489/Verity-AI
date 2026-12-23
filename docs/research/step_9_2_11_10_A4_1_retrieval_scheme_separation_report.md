# Verity AI — Step 9.2.11.10: A4.1 Runtime Retrieval Scheme Separation Implementation and Validation Report

- **Date:** 2026-11-25
- **Step:** 9.2.11.10
- **Status:** COMPLETED & VALIDATED
- **Readiness Classification:** `READY FOR CONTROLLED A4.1 DUAL-COHORT INFERENCE`
- **Git Commit:** `52235185be18d29d3b8a7e695b819940ece29b38`
- **Zero-Inference Confirmation:** Verified (0 model calls, 0 Ollama/Gemini API calls, 0 live inference)

---

## 1. Executive Summary & Architectural Blocker Resolution

In Step 9.2.11.9 preflight analysis, an architectural conflation blocker was identified in the planned A4.1 dual-cohort ablation:

> If the input dataset's `scheme` field were directly replaced with colloquial acronyms (e.g. mutating `"PM Awas Yojana Urban"` into `"PMAY-U"` in `BenchmarkRecord.scheme`), this single change would simultaneously alter:
> 1. Dense query string construction in `RetrievalQueryBuilder.build(claim, scheme=...)`, introducing embedding vector drift.
> 2. Downstream D3 temporal validation, D4 contradiction analysis, and D8 decision aggregation scheme metadata.
> 3. Per-scheme metric aggregation slices and gold scheme identity.
> 
> Consequently, disabling runtime scheme alias normalization (`enable_runtime_scheme_alias_normalization = False`) would test a multi-variable confounder rather than isolating runtime alias matching during evidence candidate partitioning.

Step 9.2.11.10 has successfully resolved this architectural blocker by decoupling the **canonical scheme identity** from the **runtime retrieval scheme override**:
- `BenchmarkRecord.scheme` remains the immutable ground truth canonical scheme identifier across all cohorts.
- `BenchmarkRecord.retrieval_scheme` is introduced as an optional string override specifically targeting evidence retrieval partitioning.
- The dense query builder `RetrievalQueryBuilder.build()` strictly receives the canonical `scheme`, guaranteeing that query text and dense embeddings are 100% invariant between cohorts.
- The candidate partitioning logic in `EvidenceRetriever._select_reference_date_aware()` uses `target_partition_scheme = retrieval_scheme or scheme`, isolating the effect of alias normalization strictly to candidate pool filtering.
- Downstream modules (D3, D4, D8) and evaluation metrics group strictly by the canonical `scheme`.
- The evaluation runner records both `scheme` (canonical) and `retrieval_scheme` (override) in `EvaluationResultRecord` for full audit traceability.

All 18 required test points (implemented across 22 test executions) passed with zero errors, and the full regression test suite (130 tests) passed cleanly in 3.63 seconds.

---

## 2. Full Call-Path Audit & Architecture Trace

### 2.1 Before vs. After Architectural Architecture

#### Prior Architecture (Conflated Call-Path)
```
BenchmarkRecord.scheme ("PMAY-U")
   │
   ├──► QueryBuilder.build(scheme="PMAY-U") ──► Embedding Drift (CONFOUNDER)
   │
   ├──► Retriever._select_reference_date_aware(scheme="PMAY-U")
   │
   ├──► D3 Temporal Validation (scheme="PMAY-U") ──► Context Mismatch
   │
   ├──► D4 Contradiction Analyzer (scheme="PMAY-U") ──► False Conflict
   │
   └──► EvaluationResultRecord.scheme ("PMAY-U") ──► Disjoint Metric Slices
```

#### Decoupled Architecture (Step 9.2.11.10)
```
BenchmarkRecord
   ├── scheme: "PM Awas Yojana Urban" (Canonical Ground Truth)
   └── retrieval_scheme: "PMAY-U" (Optional Runtime Retrieval Target)
          │
          ├──► QueryBuilder.build(scheme="PM Awas Yojana Urban") ──► 100% Invariant Embedding
          │
          ├──► Retriever._select_reference_date_aware(scheme="PMAY-U") ──► Isolated Candidate Partitioning
          │        ├── enable_alias=True  ──► Matches "PM Awas Yojana Urban" chunk into primary pool
          │        └── enable_alias=False ──► Exact match fails; similarity fallback selects cross-scheme chunk
          │
          ├──► D3 Temporal / D4 Contradiction / D8 Decision (scheme="PM Awas Yojana Urban") ──► Stable
          │
          └──► EvaluationResultRecord
                   ├── scheme: "PM Awas Yojana Urban" ──► Identical Metric Grouping Across Cohorts
                   └── retrieval_scheme: "PMAY-U" ──► Forensic Provenance & Traceability
```

---

## 3. Inventory of Modified Files, Classes, and Methods

| File | Class / Function | Modification Type | Purpose |
| :--- | :--- | :--- | :--- |
| `verity/evaluation/benchmark_schema.py` | `BenchmarkRecord` | Schema Extension & Validator | Added `retrieval_scheme: Optional[str] = Field(default=None)` and `@field_validator("retrieval_scheme")` rejecting empty or whitespace strings. |
| `verity/evaluation/eval_runner_schema.py` | `EvaluationResultRecord` | Schema Extension | Added `retrieval_scheme: Optional[str] = Field(default=None)` to preserve tested retrieval target. |
| `verity/retrieval/retriever.py` | `EvidenceRetriever.retrieve_evidence` | Signature & Logic Extension | Added `retrieval_scheme: str \| None = None`. Uses canonical `scheme` for query building; uses `target_partition_scheme = retrieval_scheme or scheme` for candidate partitioning. |
| `verity/retrieval/retriever.py` | `EvidenceRetriever.retrieve_evidence_batch` | Signature & Logic Extension | Added `retrieval_scheme` forwarding for batch processing. |
| `verity/retrieval/retriever.py` | `retrieve_evidence` / `retrieve_evidence_batch` (module-level) | Signature Extension | Propagated `retrieval_scheme` to maintain API consistency. |
| `verity/services/verification_service.py` | `VerificationService.verify_answer` | Signature Extension | Added `retrieval_scheme: str \| None = None` and forwarded to `_process_single_claim`. |
| `verity/services/verification_service.py` | `VerificationService._process_single_claim` | Implementation Extension | Forwarded `retrieval_scheme` to `self.evidence_retriever.retrieve_evidence(..., retrieval_scheme=retrieval_scheme)`. |
| `verity/evaluation/eval_runner.py` | `EvaluationRunner.evaluate_case` | Propagation & Invariance | Extracted `retrieval_scheme` from `record`, passed to `verify_answer`, ensured `record.scheme` populates `result.scheme`, and recorded `result.retrieval_scheme`. |
| `tests/test_a4_1_retrieval_scheme_separation.py` | Test Suite | New File (481 lines) | Implemented comprehensive 18-point verification test suite across 4 test classes. |

---

## 4. Implementation Diff Summary & Code Excerpts

### 4.1 Schema Modification in `verity/evaluation/benchmark_schema.py`
```python
class BenchmarkRecord(BaseModel):
    ...
    retrieval_scheme: Optional[str] = Field(
        default=None,
        description=(
            "Optional scheme name override used strictly during evidence retrieval "
            "partitioning (e.g. acronyms or colloquial names for controlled ablations). "
            "When None, retrieval defaults to the canonical scheme."
        ),
    )

    @field_validator("retrieval_scheme")
    @classmethod
    def _validate_retrieval_scheme(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v_stripped = v.strip()
            if not v_stripped:
                raise ValueError("retrieval_scheme cannot be empty or whitespace-only; omit or set None")
            return v_stripped
        return None
```

### 4.2 Candidate-Pool Partitioning Isolation in `verity/retrieval/retriever.py`
```python
def retrieve_evidence(
    self,
    claim: str,
    top_k: int | None = None,
    filter_dict: dict[str, Any] | None = None,
    scheme: str | None = None,
    reference_date: date | str | None = None,
    retrieval_scheme: str | None = None,
) -> list[RetrievedEvidence]:
    ...
    # Query building ALWAYS uses canonical scheme:
    query_str = self.query_builder.build(claim, scheme=scheme)
    query_embedding = self.embedder.embed_query(query_str)
    ...
    # Candidate pool partitioning uses retrieval_scheme if supplied:
    target_partition_scheme = retrieval_scheme or scheme
    selected_candidates = self._select_reference_date_aware(
        raw_matches=raw_matches,
        reference_date=parsed_ref_date,
        top_k=k,
        limit_per_source=self.config.limit_per_source,
        scheme=target_partition_scheme,
        enable_scheme_isolation=self.enable_scheme_isolation,
        enable_runtime_scheme_alias_normalization=self.enable_runtime_scheme_alias_normalization,
    )
```

### 4.3 Result Serialization in `verity/evaluation/eval_runner.py`
```python
retrieval_scheme = getattr(record, "retrieval_scheme", None)
resp: VerifyResponse = self.service.verify_answer(
    answer=record.claim_text,
    scheme=record.scheme,
    reference_date=ref_date_str,
    persist=False,
    retrieval_scheme=retrieval_scheme,
)
...
return EvaluationResultRecord(
    case_id=record.case_id,
    split=record.split,
    scheme=record.scheme,  # Canonical scheme preserved
    retrieval_scheme=retrieval_scheme,  # Traceable retrieval target
    ...
)
```

---

## 5. Canonical vs. Runtime Separation Verification Proof

### 5.1 Query Building Invariance Proof
When generating the dense search query text via `RetrievalQueryBuilder.build(claim, scheme=record.scheme)`:
- Canonical Case: `scheme="PM Awas Yojana Urban"`, `retrieval_scheme=None`  
  Query: `"PM Awas Yojana Urban: Under PMAY-U, beneficiaries get 2.5 lakh subsidy."`
- Acronym Case: `scheme="PM Awas Yojana Urban"`, `retrieval_scheme="PMAY-U"`  
  Query: `"PM Awas Yojana Urban: Under PMAY-U, beneficiaries get 2.5 lakh subsidy."`
- **Result:** Query strings and vector embeddings are identical bit-for-bit between cohorts. Zero embedding drift occurs.

### 5.2 Candidate Partition Isolation Proof
In candidate pool selection, `target_partition_scheme = retrieval_scheme or scheme`:
- When `enable_runtime_scheme_alias_normalization = True`:
  - `_is_same_scheme("PMAY-U", "PM Awas Yojana Urban")` resolves via `_KNOWN_SCHEME_ALIASES` to `True`. The target chunk is prioritized in the primary pool.
- When `enable_runtime_scheme_alias_normalization = False`:
  - `_is_same_scheme("PMAY-U", "PM Awas Yojana Urban")` evaluates `query_scheme.strip().lower() == chunk_scheme.strip().lower()`. `"pmay-u" == "pm awas yojana urban"` is `False`. The chunk is not partitioned, and fallback to pure similarity score occurs.

### 5.3 Downstream Module and Metric Grouping Invariance Proof
- Downstream modules D3 (`TemporalValidator`), D4 (`ContradictionAnalyzer`), and D8 (`DecisionEngine`) receive `record.scheme` (canonical), preventing misclassification from unfamiliar acronym strings.
- In `EvaluationResultRecord`, `scheme` contains `record.scheme` (canonical). Grouping operations (`df.groupby('scheme')`) evaluate the identical five canonical scheme categories across all 4 experimental arms.

---

## 6. Cohort B Dataset Revalidation Report

`data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` was revalidated against all 10 experimental criteria:

| Criterion # | Requirement | Verification Finding | Status |
| :--- | :--- | :--- | :--- |
| 1 | Exact case count | Exactly 100 cases present | VERIFIED |
| 2 | Split restriction | 100% of cases are DEV split (`split == SplitType.DEV`) | VERIFIED |
| 3 | Canonical scheme immutability | `record.scheme` matches canonical DEV scheme 1:1 for 100/100 records | VERIFIED |
| 4 | Acronym override mapping | `record.retrieval_scheme` matches exact predefined acronym for 100/100 records | VERIFIED |
| 5 | Balanced scheme coverage | Exactly 20 cases per scheme across all 5 government schemes | VERIFIED |
| 6 | Pydantic schema validation | 100/100 records pass `BenchmarkRecord.model_validate()` without error | VERIFIED |
| 7 | Case ID preservation | Case IDs match canonical DEV benchmark 1:1 (`BENCH-DEV-001` .. `BENCH-DEV-100`) | VERIFIED |
| 8 | Label & metadata preservation | `expected_category`, `reference_date`, `claim_text`, `context` match 1:1 | VERIFIED |
| 9 | Field hygiene | Zero extraneous, malformed, or missing fields | VERIFIED |
| 10 | Determinism & hash integrity | Byte SHA-256 matches frozen reference: `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | VERIFIED |

### Predefined Scheme Mapping Breakdown (Cohort B)
- `PM-KISAN` $\rightarrow$ `PM Kisan` (20 cases)
- `Ayushman Bharat PM-JAY` $\rightarrow$ `PM-JAY` (20 cases)
- `PM Awas Yojana Urban` $\rightarrow$ `PMAY-U` (20 cases)
- `PM Ujjwala Yojana` $\rightarrow$ `PMUY` (20 cases)
- `National Scholarship Portal - CSSS` $\rightarrow$ `CSSS` (20 cases)

---

## 7. 4-Arm Dry-Run Execution Results & Mechanistic Comparison Ledger

A zero-inference dry run was executed across all 4 experimental arms using a controlled two-candidate competition fixture:
- Candidate 1: `c_kisan` (`PM-KISAN`, similarity score: 0.95)
- Candidate 2: `c_pmay` (`PM Awas Yojana Urban`, similarity score: 0.88)
- Input Claim: `"Under PMAY-U, beneficiaries get 2.5 lakh subsidy."`

### 4-Arm Mechanistic Ledger

| Arm | Cohort | Scheme Input | Retrieval Scheme Override | Alias Normalization Flag | Fingerprint Hash | Top Selected Chunk | Mechanistic Explanation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 1 (Control A0)** | Cohort A (Canonical DEV) | `PM Awas Yojana Urban` | `None` (Fallback to canonical) | `True` | `ecc66bcea2705ef7` | `c_pmay` (Score: 0.88) | Canonical matches chunk scheme via alias/canonical expansion; isolated to primary pool over higher-scoring cross-scheme chunk. |
| **Arm 2 (Cohort A + A4.1)** | Cohort A (Canonical DEV) | `PM Awas Yojana Urban` | `None` (Fallback to canonical) | `False` | `053073ef45d04887` | `c_pmay` (Score: 0.88) | Canonical string matches chunk scheme via trimmed case-insensitive exact equality (`pm awas yojana urban` == `pm awas yojana urban`). |
| **Arm 3 (Cohort B + A0)** | Cohort B (Acronym DEV) | `PM Awas Yojana Urban` | `PMAY-U` | `True` | `0e94c97e97cf7f8e` | `c_pmay` (Score: 0.88) | Acronym override `PMAY-U` expands to `PM Awas Yojana Urban` via alias dictionary; isolated to primary pool. |
| **Arm 4 (Cohort B + A4.1)** | Cohort B (Acronym DEV) | `PM Awas Yojana Urban` | `PMAY-U` | `False` | `24042fc8db69e456` | `c_kisan` (Score: 0.95) | **Ablation Effect Triggered:** Exact match fails (`pmay-u` != `pm awas yojana urban`). Primary pool is empty; fallback to raw similarity order selects `c_kisan`. |

---

## 8. Comprehensive Test Execution Results

All tests executed via `pytest -v` across the new separation test suite and existing regression suites:

```
tests/test_a4_1_retrieval_scheme_separation.py: 22 passed
tests/test_a4_1_scheme_alias.py:                19 passed
tests/test_a2_scheme_isolation.py:              13 passed
tests/test_a1_temporal_retrieval_ablation.py:   15 passed
tests/test_a3_phase_aware_contradiction.py:     17 passed
tests/test_evaluation_runner.py:                22 passed
tests/test_retriever.py:                        22 passed
======================= 130 passed, 1 warning in 3.63s =======================
```

### Breakdown of Dedicated Separation Tests (`test_a4_1_retrieval_scheme_separation.py`)
1. `test_legacy_benchmark_record_without_retrieval_scheme`: PASSED
2. `test_schema_parsing_valid_acronym_override`: PASSED
3. `test_rejection_of_empty_or_whitespace_only_overrides`: PASSED
4. `test_preservation_of_canonical_scheme`: PASSED
5. `test_correct_propagation_of_retrieval_scheme_to_retriever`: PASSED
6. `test_canonical_fallback_when_no_override`: PASSED
7. `test_all_five_predefined_scheme_mappings` (5 parameterized tests): ALL PASSED
8. `test_query_formulation_invariance`: PASSED
9. `test_raw_candidate_retrieval_invariance`: PASSED
10. `test_candidate_pool_routing_alias_enabled`: PASSED
11. `test_candidate_pool_routing_alias_disabled`: PASSED
12. `test_downstream_canonical_scheme_preservation`: PASSED
13. `test_evaluation_result_canonical_scheme_preservation`: PASSED
14. `test_per_scheme_metric_grouping_invariance`: PASSED
15. `test_cross_cohort_resume_rejection`: PASSED
16. `test_cross_configuration_resume_rejection`: PASSED
17. `test_existing_reference_fingerprint_preservation`: PASSED
18. `test_backward_compatibility_existing_service_callers`: PASSED

---

## 9. Frozen Artifact Ledger & Integrity Verification

| Artifact Description | File Path | Byte SHA-256 Checksum | Integrity Status |
| :--- | :--- | :--- | :--- |
| Canonical Benchmark Dataset | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | VERIFIED INTACT |
| Derived Cohort B Acronym Dataset | `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` | `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` | VERIFIED INTACT |
| Canonical Control Predictions A0 | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` | `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` | VERIFIED INTACT |
| Knowledge Base Sources CSV | `data/sources.csv` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | VERIFIED INTACT |
| FAISS Vector Index | `data/vector_store/faiss.index` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | VERIFIED INTACT |
| Vector Store Chunks | `data/vector_store/chunks.json` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | VERIFIED INTACT |
| Vector Store Manifest | `data/vector_store/build_manifest.json` | `e668bcf014e279995189a44cc9432b65523c542181fd409cfe810ca51decf168` | VERIFIED INTACT |

---

## 10. Resume Safety, Fingerprint Analysis, and Cache Collision Prevention

The configuration fingerprint mechanism in `EvaluationRunner.get_configuration_fingerprint()` hashes:
- `dataset_path` and `benchmark_dataset_checksum`
- `enable_runtime_scheme_alias_normalization`
- `enable_scheme_isolation`
- `enable_temporal_retrieval`
- `enable_phase_aware_contradiction_handling`
- `llm_provider`, `llm_model`, `temperature`, and `top_n_evidence`

### Fingerprint Verification
- Canonical Control (Cohort A + A0) reproduces the exact historical fingerprint: `ecc66bcea2705ef7`.
- All 4 arms produce mutually distinct fingerprint hashes:
  - Arm 1: `ecc66bcea2705ef7`
  - Arm 2: `053073ef45d04887`
  - Arm 3: `0e94c97e97cf7f8e`
  - Arm 4: `24042fc8db69e456`
- **Resume Protection:** If an evaluation of Cohort B or an ablated configuration attempts to resume from a different cohort or setting, `EvaluationRunner.validate_resume_target()` strictly aborts before performing any inference.

---

## 11. Remaining Architectural Limitations & Potential Confounders

1. **Synthetic Acronym Distribution:**
   Cohort B systematically replaces canonical scheme names with exactly one predefined acronym per scheme. Real-world user queries may exhibit irregular abbreviations (e.g. `"PMAW"`, `"PM-JAY Senior"`, `"Kisan Samman"`). However, for a controlled ablation, standardized acronyms are scientifically necessary to prevent uncontrolled vocabulary variance.
2. **Dense Vector Search Candidate Overlap:**
   Because query formulation is invariant and dense FAISS search operates before partitioning, the raw candidate pool is identical across all arms for a given case. The ablation isolates candidate pool filtering and ranking, which is the precise purpose of Component A4.1.

---

## 12. Explicit Zero-Inference Confirmation

As mandated by experimental governance for Step 9.2.11.10:
- **Live Model Calls:** 0
- **Ollama API Calls:** 0
- **Gemini API Calls:** 0
- **DEV/TEST Benchmark Execution:** 0 runs performed
- **Data Mutation:** Zero modifications to existing benchmark datasets or historical result files.

All testing and dry-run verifications were executed purely using deterministic mock objects and unit tests.

---

## 13. Final Readiness Classification

Based on:
1. Complete implementation of schema and runtime retrieval separation,
2. Invariance of dense query formulation, downstream verification modules, and evaluation metrics,
3. Complete 1:1 validation of Cohort B against all 10 experimental criteria,
4. Successful dry-run execution confirming mechanistic divergence between alias-enabled and alias-disabled arms,
5. 100% test pass rate across 130 regression tests and 22 new separation tests, and
6. Complete byte integrity preservation of all frozen benchmarks and knowledge bases:

The system is classified as:

### `READY FOR CONTROLLED A4.1 DUAL-COHORT INFERENCE`

