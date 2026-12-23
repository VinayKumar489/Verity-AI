# Verity AI — Step 9.2.7.2: Evaluation Runner and Resume Reliability Audit

**Date:** 2026-11-08  
**Author:** Antigravity AI Engineering  
**Scope:** Evaluation Runner (`verity/evaluation/eval_runner.py`), Runner Schema (`verity/evaluation/eval_runner_schema.py`), Evaluation Metrics (`verity/evaluation/metrics.py`), CLI Entrypoint (`scripts/run_evaluation.py`), and Test Suite (`tests/test_evaluation_runner.py`).  
**Status:** Audit Completed & Hardened — Zero Failures Across 1,052 Tests.

---

## 1. Executive Summary & Objective

Before running the full 100-case DEV benchmark evaluation, a comprehensive reliability audit of the evaluation harness was conducted. The primary objective was to guarantee that **every benchmark case is unambiguously classified as completed (`SUCCESS`), failed, skipped, or pending**, ensuring that no partial, unexecuted, or errored claims can ever be masqueraded as successful verification results.

### Key Audit Findings
1. **Critical Partial Execution Vulnerability Discovered in Historical Runs:**
   - In previous full DEV evaluations (`eval_dev_full_20261108_141100.jsonl`), **4 multi-claim cases** (`BENCH-CSS-006`, `BENCH-CSS-014`, `BENCH-CSS-020`, and `BENCH-JAY-008`) suffered unhandled subclaim failures (`predicted_category: null`, `evidence_count: 0`, matcher failures), yet were erroneously flagged at the case level as `execution_status = "SUCCESS"`.
   - In `BENCH-JAY-008` (immediately preceding `BENCH-JAY-009` where Groq's daily token quota was exhausted), Claim 0 succeeded while Claim 1 was aborted. The runner mapped the case to `CONTRADICTED` via `MULTI_CLAIM_UNANIMOUS` because it filtered out `None` values prior to checking agreement length.
2. **Resume Checkpoint Blindspot:**
   - The resume mechanism previously checked only `item.get("execution_status") == "SUCCESS"`. Because the aforementioned cases had false-positive `SUCCESS` statuses, the resume logic treated them as completed and skipped them, locking partial executions permanently into output datasets.
3. **Absence of Split Contamination Guards on Resume:**
   - Resuming an evaluation while pointing `--output` to an existing result file lacked validation to confirm the file matched the active `--split`. A user could resume a DEV run pointing to a TEST output file, silently mixing partitions and violating held-out split isolation.
4. **Clean Decoupling of Classification vs Coverage Metrics:**
   - Audit of `verity/evaluation/metrics.py` confirmed that multi-class classification accuracy, balanced accuracy, and macro-F1 strictly require both non-null `predicted_category` and non-null `expected_category`. Pipeline failures (`predicted_category: None`) are excluded from confusion matrices and reported exclusively under `CoverageReliabilityMetrics`.
5. **Architectural Hardening Implemented & Verified:**
   - Case-level success criteria enforced: a case can *only* be marked `SUCCESS` when **all** claims complete with non-null decisions, zero stage errors, and valid predicted categories.
   - Granular failure states added to `ExecutionStatus`: `TIMEOUT`, `STAGE_FAILED`, `PERSISTENCE_FAILED`.
   - Strict resume checkpoint validation: validates all subclaims, rejects split mismatches, logs fingerprint differences, and prunes stale failure duplicates.
   - Comprehensive unit test suite expanded from 27 to **32 passed tests**, with full regression passing **1,052 unit and integration tests (0 failures, 3 skipped)**.

---

## 2. Evaluation Runner Execution Lifecycle

The lifecycle spans from dataset loading through per-claim verification, prediction alignment, and serialized checkpoint persistence:

```mermaid
flowchart TD
    A["1. Load Canonical Benchmark<br/>(benchmark_dataset.jsonl)"] --> B["2. Deterministic Sort & Filter<br/>(by case_id, split, scheme, limit)"]
    B --> C["3. Resume Checkpoint Inspection<br/>(inspect out_file if --resume)"]
    C --> D{"Split Match &<br/>Integrity Check"}
    D -- Mismatch --> E["Abort with ValueError<br/>(Prevent Split Contamination)"]
    D -- Valid --> F["Prune Stale Failures / Partial Records<br/>Populate completed_case_ids"]
    F --> G["4. Incremental Case Execution Loop"]
    G --> H["Evaluate Case: C1 -> C2 -> C3 -> C4 -> D1-D8"]
    H --> I{"Did ALL subclaims<br/>succeed without error?"}
    I -- No (any claim failed) --> J["exec_status = Specific Failure Code<br/>(MATCHER_FAILED / TIMEOUT / QUOTA)<br/>predicted_category = None"]
    I -- Yes (all claims verified) --> K["Map Prediction (C1:1 / Best / Unanimous)<br/>exec_status = SUCCESS<br/>predicted_category = Final Verdict"]
    J --> L["Serialize JSONL Record<br/>& Immediate Flush"]
    K --> L
    L --> M{"Daily Quota Exhausted?"}
    M -- Yes --> N["Clean Batch Pause & Prompt --resume"]
    M -- No --> O["Loop Next Case"]
    O --> G
    L --> P["5. Output Run Manifest"]
```

### Execution Lifecycle Stages:
1. **Dataset Loading & Ordering:** Loaded records are sorted deterministically by `case_id` so that executions across machines and runs execute in identical order.
2. **Ground-Truth Isolation:** Only `claim_text`, `scheme`, and `reference_date` are forwarded to `VerificationService.verify_answer()`. `expected_category`, `gold_evidence`, `gold_source_ids`, and `annotation_rationale` are never passed into prompts, embeddings, or retrieval pipelines.
3. **Per-Claim Verification (C1–C5, D1–D8):** Each extracted claim undergoes classification, hybrid retrieval, LLM-based claim-evidence matching (C4), NLI, consistency, temporal, and source reliability scoring.
4. **D8 Overall Decision Aggregation:** `DecisionEngine.decide_overall()` synthesizes verdicts across claims.
5. **Prediction Alignment:** Maps pipeline claims back to the benchmark proposition using exact 1:1, dominant proposition string overlap, or unanimous consensus.
6. **Checkpointing & Persistence:** Each record is serialized as an atomic JSON line with an immediate OS file flush (`flush()`).

---

## 3. Investigation of Historical Failures & Root-Cause Analysis

### Historical Audit Findings (`eval_dev_full_20261108_141100.jsonl`)
An exhaustive scan of the 100 historical DEV evaluation results identified four cases where `execution_status` was recorded as `"SUCCESS"` despite severe intermediate claim failures:

| Case ID | Scheme | Extracted Claims | Subclaim Categories | Status in Output | Actual Execution Integrity |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `BENCH-CSS-006` | CSSS | 2 | `['CONTRADICTED', None]` | `SUCCESS` | **Partial Failure** (Claim 1 failed, 0 evidence) |
| `BENCH-CSS-014` | CSSS | 2 | `['CONFLICTING_EVIDENCE', None]` | `SUCCESS` | **Partial Failure** (Claim 1 failed, 0 evidence) |
| `BENCH-CSS-020` | CSSS | 4 | `['SUPPORTED', 'CONFLICTING', None, 'CONFLICTING']` | `SUCCESS` | **Partial Failure** (Claim 2 failed, 0 evidence) |
| `BENCH-JAY-008` | PM-JAY | 2 | `['CONTRADICTED', None]` | `SUCCESS` | **Partial Failure** (Claim 1 failed, 0 evidence) |
| `BENCH-JAY-009` | PM-JAY | 0 | `[]` | `QUOTA_EXHAUSTED` | **Clean Halt** (Groq daily TPD exhausted) |

### Detailed Analysis of Motivating Incident: `BENCH-JAY-008` & `BENCH-JAY-009`
In `BENCH-JAY-008`:
- **Input Claim:** "Under Ayushman Bharat PM-JAY, all senior citizens aged 70 years and above are eligible for health insurance coverage irrespective of their income."
- **Extracted Subclaims:**
  - Claim 0 (`c0`): "Senior citizens aged 70 years and above are eligible for health insurance coverage." $\to$ Verified as `CONTRADICTED` (based on age limit rules in corpus).
  - Claim 1 (`c1`): "Health insurance coverage applies irrespective of income." $\to$ LLM token limit/error occurred during processing; `evidence_count: 0`, `predicted_category: None`.
- **The Defect:**
  In `eval_runner.py`:
  ```python
  # Old Flawed Code in Case 3:
  non_null_cats = {d.predicted_category for d in extracted_details if d.predicted_category}
  if len(non_null_cats) == 1:
      unanimous_cat = list(non_null_cats)[0]
      return unanimous_cat, ClaimMappingStatus.MULTI_CLAIM_UNANIMOUS, ...
  ```
  Because Claim 1 was `None`, `non_null_cats` filtered it out, leaving only `{'CONTRADICTED'}`. The function declared `MULTI_CLAIM_UNANIMOUS`!
  Subsequently:
  ```python
  # Old Flawed Code in evaluate_case():
  elif predicted_cat is not None:
      exec_status = ExecutionStatus.SUCCESS
  ```
  `BENCH-JAY-008` was marked `SUCCESS` and recorded.
  Immediately on the next case (`BENCH-JAY-009`), Groq rejected the call with `Rate limit reached for model openai/gpt-oss-20b on tokens per day (TPD)`.
  When a resume was later triggered, `eval_runner.py` saw `BENCH-JAY-008` marked `SUCCESS`, added it to `completed_case_ids`, and skipped it forever!

---

## 4. Case-Level Execution Integrity Rules

Under the hardened architecture, an evaluation case is marked `ExecutionStatus.SUCCESS` **if and only if all of the following conditions are satisfied**:

1. **Extraction Completeness:** C1 extracted at least 1 valid claim from the input text (`response.status != "NO_CLAIMS_EXTRACTED"`).
2. **Subclaim Completeness:** For every extracted subclaim $c_i \in C$:
   - Stage status is normal (`status in ("SUCCESS", "VERIFIED", "COMPLETED")`).
   - `c_i.error_message is None`.
   - `c_i.final_decision is not None`.
   - `c_i.final_decision.category is not None` (a valid `DecisionCategory`).
3. **No Unhandled Stage Abortions:** No claim suffered `MATCHER_FAILED`, `MATCHER_INCOMPLETE`, `CLASSIFICATION_FAILED`, `RETRIEVAL_FAILED`, `QUOTA_EXHAUSTED`, `RATE_LIMITED`, or `TIMEOUT`.
4. **Valid Final Prediction:** `predicted_category` is resolved to a valid non-null `DecisionCategory`.
5. **No Mapping Ambiguity from Failures:** If subclaims failed, mapping is invalidated (`mapping_res.is_ambiguous = True`, `mapped_category = None`).

### Hardened Code in `evaluate_case()`:
```python
# Execution status determination
has_failed_claim = any(
    getattr(c, "status", "") in ("STAGE_FAILED", "MATCHER_FAILED", "MATCHER_INCOMPLETE", "ERROR")
    or getattr(c, "error_message", None) is not None
    or getattr(c, "final_decision", None) is None
    or getattr(getattr(c, "final_decision", None), "category", None) is None
    for c in response.claims
)

if response.status == "NO_CLAIMS_EXTRACTED":
    exec_status = ExecutionStatus.EXTRACTION_FAILED
    predicted_cat = None
elif has_failed_claim:
    # Execution integrity: partial sub-claim failure MUST NOT be marked SUCCESS
    predicted_cat = None
    if mapping_res:
        mapping_res.mapped_category = None
        mapping_res.is_ambiguous = True

    quota_err = any(
        any(phrase in (getattr(c, "error_message", "") or "").lower()
            for phrase in ("quota exhausted", "quota exceeded", "tokens per day", "tpd", "resource_exhausted"))
        for c in response.claims
    )
    rate_err = any(
        any(phrase in (getattr(c, "error_message", "") or "").lower()
            for phrase in ("rate limit", "per minute", "rpm", "tpm"))
        for c in response.claims
    )
    timeout_err = any(
        any(phrase in (getattr(c, "error_message", "") or "").lower()
            for phrase in ("timeout", "timed out", "readtimeout"))
        for c in response.claims
    )
    matcher_incomplete = any(
        getattr(c, "status", "") == "MATCHER_INCOMPLETE"
        or "MatcherIncompleteError" in (getattr(c, "error_message", "") or "")
        for c in response.claims
    )
    matcher_failed = any(
        getattr(c, "status", "") in ("MATCHER_FAILED", "MATCHER_ERROR")
        or "Matcher" in (getattr(c, "error_message", "") or "")
        for c in response.claims
    )
    classification_failed = any(
        "classification" in (getattr(c, "error_message", "") or "").lower()
        for c in response.claims
    )
    retrieval_failed = any(
        "retrieval" in (getattr(c, "error_message", "") or "").lower()
        for c in response.claims
    )

    if quota_err:
        exec_status = ExecutionStatus.QUOTA_EXHAUSTED
    elif rate_err:
        exec_status = ExecutionStatus.RATE_LIMITED
    elif timeout_err:
        exec_status = ExecutionStatus.TIMEOUT
    elif matcher_incomplete:
        exec_status = ExecutionStatus.MATCHER_INCOMPLETE
    elif matcher_failed:
        exec_status = ExecutionStatus.MATCHER_FAILED
    elif classification_failed:
        exec_status = ExecutionStatus.CLASSIFICATION_FAILED
    elif retrieval_failed:
        exec_status = ExecutionStatus.RETRIEVAL_FAILED
    else:
        exec_status = ExecutionStatus.STAGE_FAILED
elif predicted_cat is not None:
    exec_status = ExecutionStatus.SUCCESS
else:
    if mapping_res and mapping_res.mapping_status == ClaimMappingStatus.EXTRACTION_FAILURE:
        exec_status = ExecutionStatus.EXTRACTION_FAILED
    else:
        exec_status = ExecutionStatus.CLAIM_MAPPING_FAILED
```

---

## 5. Resume and Checkpoint Reliability

The resume system was audited against edge conditions, state corruption, and partial runs:

### 1. Verification of Completed Cases
- A record in an existing output file is only treated as completed if:
  1. `item.get("execution_status") == "SUCCESS"`
  2. `item.get("predicted_category") is not None`
  3. All claims in `item.get("extracted_claims", [])` have `c.get("predicted_category") is not None`.
- If an existing record fails any of these criteria (such as historical partial executions), it is **excluded from `completed_case_ids`** and will be re-evaluated.

### 2. Elimination of Stale Failure Duplicates
- When `--resume` initializes:
  ```python
  # Rewrite out_file with deduplicated successful records in order
  with open(out_file, "w", encoding="utf-8") as f:
      for s_line in successful_records_by_id.values():
          f.write(s_line + "\n")
  ```
  Any failure records (e.g., `QUOTA_EXHAUSTED`, `RATE_LIMITED`, `TIMEOUT`, `MATCHER_FAILED`) are pruned from `out_file` before resuming. When the re-evaluation of that case completes, the new result is cleanly appended.

### 3. Deduplication Idempotency
- If `out_file` contains multiple entries for the same `case_id` (e.g. from interrupted append operations), the latest record is tracked in `successful_records_by_id[cid] = line_str`. Only the latest valid record is preserved.

### 4. Malformed and Corrupted Line Resilience
- Corrupted JSON lines (e.g. from an abrupt process termination during a write) are caught in a `try...except` block, logged as a warning, and safely skipped without crashing the evaluation runner.

### 5. Historical Record Preservation
- When `--output` is omitted, the runner generates a unique timestamped file (`eval_dev_YYYYMMDD_HHMMSS.jsonl`). Existing files in `data/evaluation/results/` are never overwritten or clobbered.

---

## 6. Benchmark Split Isolation

Strict isolation between DEV and TEST partitions is enforced across three defensive layers:

```mermaid
flowchart LR
    subgraph Layer 1: CLI Guard
        A["--split test"] --> B{"--allow-test passed?"}
        B -- No --> C["Raise ValueError / Exit 1"]
        B -- Yes --> D["Proceed to Runner"]
    end
    subgraph Layer 2: Runner Split Filter
        D --> E["Filter Dataset by split"]
        E --> F["Only target split records selected"]
    end
    subgraph Layer 3: Resume Contamination Guard
        F --> G["Inspect out_file during --resume"]
        G --> H{"Record split == Run split?"}
        H -- Mismatch --> I["Raise ValueError<br/>(Abort Resume)"]
        H -- Match --> J["Safe Execution"]
    end
```

### Layer 3 Resume Guard Implementation:
```python
# Split boundary protection: ensure loaded record matches the target split
if self.config.split is not None:
    rec_split = item.get("split")
    if rec_split and rec_split != self.config.split.value:
        raise ValueError(
            f"Split mismatch on resume: output file {out_file} contains record '{cid}' "
            f"with split='{rec_split}', but active evaluation run is configured for "
            f"split='{self.config.split.value}'. Resume aborted to prevent cross-split contamination."
        )
```
This guarantees that running `python scripts/run_evaluation.py --split dev --resume --output eval_test.jsonl` will immediately abort rather than appending DEV evaluations to a TEST dataset.

---

## 7. Failure Classification & Decoupled Metrics

### Complete Execution Status Enumeration
`verity/evaluation/eval_runner_schema.py` defines the following distinct statuses:

| Status Code | Meaning | Triggers Retry on Resume? | Included in Accuracy? |
| :--- | :--- | :---: | :---: |
| `SUCCESS` | Pipeline verified all claims through D8 | No (Skipped) | **Yes** |
| `QUOTA_EXHAUSTED` | Daily LLM provider quota limit reached | **Yes** | No |
| `RATE_LIMITED` | Transient per-minute rate limit encountered | **Yes** | No |
| `TIMEOUT` | LLM HTTP generation exceeded request timeout | **Yes** | No |
| `MATCHER_FAILED` | C4 schema parsing / JSON formatting error | **Yes** | No |
| `MATCHER_INCOMPLETE` | C4 returned incomplete index coverage | **Yes** | No |
| `EXTRACTION_FAILED` | C1 extracted 0 claims from input answer | **Yes** | No |
| `CLASSIFICATION_FAILED` | C2 claim classification crashed | **Yes** | No |
| `RETRIEVAL_FAILED` | C3 vector / BM25 retrieval error | **Yes** | No |
| `STAGE_FAILED` | Intermediate verification stage unhandled error | **Yes** | No |
| `PERSISTENCE_FAILED` | Database write failed | **Yes** | No |
| `PIPELINE_ERROR` | Unhandled top-level exception | **Yes** | No |
| `CLAIM_MAPPING_FAILED` | Failed to map claims to benchmark proposition | **Yes** | No |

### Separation from Epistemic Abstentions
In `verity/evaluation/metrics.py`:
- `INSUFFICIENT_EVIDENCE` is a valid epistemic verdict produced by D8 when authoritative corpus documents lack adequate evidence. It is a substantive verification output (`predicted_category: "INSUFFICIENT_EVIDENCE"`), has `execution_status = "SUCCESS"`, and is evaluated against gold annotations in classification metrics.
- Conversely, execution failures (`MATCHER_FAILED`, `TIMEOUT`, `QUOTA_EXHAUSTED`, etc.) have `predicted_category = None`.
- In `compute_classification_metrics()`:
  ```python
  valid_records: list[tuple[str, str]] = []
  for r in records:
      if r.predicted_category is not None and r.expected_category is not None:
          valid_records.append((p_cat, e_cat))
  ```
  Failed cases are strictly excluded from accuracy, precision, recall, and confusion matrices.
- They are reported exclusively in `CoverageReliabilityMetrics`:
  - `failed_cases = count(status not in [SUCCESS, SKIPPED])`
  - `prediction_coverage = count(predicted_category is not None) / total_cases`
  This guarantees that **infrastructure errors never artificially penalize verification model accuracy**, and accuracy reflects true model performance on completed cases.

---

## 8. Unit Test Suite Verification

Five new unit tests were added to `tests/test_evaluation_runner.py` specifically testing all audited behaviors:

```python
# Newly added tests in tests/test_evaluation_runner.py:
1. test_multi_claim_partial_execution_not_marked_success
   # Verifies multi-claim partial execution sets MATCHER_FAILED, predicted_category=None, is_ambiguous=True.
2. test_resume_retries_partial_execution_case
   # Verifies resume detects historical partial records, does NOT skip them, and cleanly re-executes.
3. test_resume_split_protection_aborts_on_cross_split_file
   # Verifies ValueError is raised if a DEV run tries to resume a file containing TEST records.
4. test_resume_retries_timeout_and_corrupted_lines
   # Verifies TIMEOUT cases and corrupted JSON lines are retried / ignored safely on resume.
5. test_llm_timeout_exception_categorized_as_timeout
   # Verifies LLMTimeoutError sets ExecutionStatus.TIMEOUT and predicted_category=None.
```

### Test Suite Execution Results:
```text
pytest tests/test_evaluation_runner.py -v
======================== 32 passed, 1 warning in 3.94s ========================

pytest tests/ -q
================= 1052 passed, 3 skipped, 1 warning in 39.84s =================
```
Zero test failures, zero regressions across all 1,055 collected items.

---

## 9. Pre-100-DEV Run Readiness Checklist

| Requirement | Audit Verification | Status |
| :--- | :--- | :---: |
| **Ground-Truth Isolation** | Pipeline inputs strictly isolated to `claim_text`, `scheme`, `reference_date`. Gold labels attached only post-execution. | **VERIFIED** |
| **All-Claims Completion Rule** | Cases marked `SUCCESS` only when *all* subclaims succeed with valid predictions and zero errors. | **VERIFIED** |
| **Resume Cleanliness** | Partial and failed cases are re-executed. Deduplicated success entries preserved. Stale failures pruned. | **VERIFIED** |
| **Split Isolation** | Guard prevents executing TEST without `--allow-test`. Resume aborts on cross-split output files. | **VERIFIED** |
| **Quota Exhaustion Safety** | Immediate clean halt on daily quota exhaustion; state flushed to disk for clean `--resume`. | **VERIFIED** |
| **Granular Error Attribution** | Distinct statuses for `TIMEOUT`, `QUOTA_EXHAUSTED`, `RATE_LIMITED`, `MATCHER_FAILED`, etc. | **VERIFIED** |
| **Benchmark Dataset Protection** | `data/evaluation/benchmark_dataset.jsonl` verified read-only and unaltered. | **VERIFIED** |
| **Historical Results Protection** | Previous benchmark files in `data/evaluation/results/` verified unaltered. | **VERIFIED** |

---

## 10. Conclusion & Recommendation

The Verity AI evaluation harness is now fully hardened and verified against partial execution vulnerabilities, resume checkpoint leaks, and cross-split contamination. Every benchmark case execution is strictly accounted for.

**Recommendation:** Proceed to execute the full 100-case DEV benchmark evaluation with confidence in the integrity, reproducibility, and failure resilience of the evaluation harness.

