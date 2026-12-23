# Verity AI — Step 9.2.11.3.1: A₁ Temporal Retrieval Ablation Architecture Audit

**Role:** Senior ML Research Engineer & Experimental Methodology Auditor  
**Date:** November 15, 2026  
**Audited Subsystem:** Component A — Reference-Date-Aware Retrieval Candidate Filtering (`verity/retrieval/retriever.py`)  
**Reference Control ($A_0$):** Frozen Step 9.2.10.6 DEV Reference Pipeline (`ecc66bcea2705ef7`)  
**Target Partition:** Canonical 100-Case DEV Dataset (`split == 'DEV'`)  
**Evaluation Verdict:** **`TECHNICALLY ISOLATABLE AND SAFE TO EXECUTE VIA DEDICATED CONFIGURATION FLAG`**

---

## 1. Executive Summary & Audit Objective

The objective of Step 9.2.11.3.1 is to prepare a strictly controlled, reproducible component ablation of **Component A: Reference-Date-Aware Retrieval Filtering**. 

In Verity AI's verification pipeline, claims specify a temporal context (`reference_date`, e.g. `2022-01-01` for PMAY-U or `2024-01-01` for PM-KISAN). The retrieval layer uses this reference date during candidate selection to prioritize historically applicable passages over post-dated ("future") guidelines.

This audit:
1. Conducts an architectural inspection of `verity/retrieval/retriever.py`, specifically identifying the exact control flow where reference-date filtering alters candidate sets.
2. Formally defines the experimental intervention $A_1$, establishing strict isolation boundaries that ensure downstream temporal validation (D3) and contradiction analysis (D4) remain completely intact.
3. Investigates the cache reproducibility defect identified during the Step 9.2.11.2.3 forensic audit to ensure $A_1$ experimental execution is methodologically sound and auditable.
4. Constructs the official experiment design matrix and defines comprehensive metrics with explicit denominators.

---

## 2. Reference Configuration & Cryptographic Baselines

In accordance with strict reproducibility standards, the reference baseline and benchmark artifacts were audited for cryptographic immutability:

| Artifact Description | Path | Expected SHA-256 | Actual SHA-256 | Audit Status |
| :--- | :--- | :--- | :--- | :---: |
| **Canonical Benchmark** | `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **VERIFIED** |
| **$A_0$ Reference DEV Result** | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl` | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | **VERIFIED** |

### Execution Invariants
- **Target Partition:** DEV split only ($N = 100$ cases). Zero TEST partition access or leakage.
- **Reference Configuration Fingerprint:** `ecc66bcea2705ef7`
- **Underlying LLM:** Ollama `qwen3:4b-instruct-2507-q4_K_M` (Temperature: 0.0, Top-N: 3, Compact Schema: Enabled).
- **Dense Embedding Model:** `intfloat/multilingual-e5-small` (384-dimensional FAISS FlatIP index).

---

## 3. Retrieval Architecture Inspection: Control Flow & Temporal Partitioning

A line-by-line inspection of `verity/retrieval/retriever.py` was conducted to pinpoint where temporal filtering intervenes during retrieval.

### 3.1 Retrieval Pipeline Flow
When `EvidenceRetriever.retrieve_evidence` is called:
1. **Query Construction:** `RetrievalQueryBuilder.build(claim, scheme)` normalizes scheme acronyms and expands domain synonyms.
2. **Dense Vector Search:** The query is embedded via `self.embedder.embed_query(query)` and searched against the FAISS vector store.
3. **Candidate Pool Expansion:** If `reference_date is not None` or `scheme is not None`, the retriever expands the search window:
   ```python
   fetch_k = min(self.vector_store.size, max(k * 6, 25))
   raw_matches = self.vector_store.search(query_vec, top_k=fetch_k)
   ```
   For $k=3$, `fetch_k = 25` raw matches are retrieved from the index based purely on cosine similarity.
4. **Candidate Re-ranking & Selection:** The expanded candidate pool is passed to `_select_reference_date_aware(raw_matches, reference_date, top_k=k, scheme=scheme)`.

---

### 3.2 The Exact Point of Temporal Intervention: `_partition_temporal()`
Inside `_select_reference_date_aware` (lines 368–405 of `retriever.py`), candidates are split into two pools:
1. **Scheme Isolation Pass:** Candidates matching the target scheme are placed into `primary_pool`; other schemes are placed into `secondary_pool`.
2. **Temporal Partitioning Function:** Within each pool, candidates are partitioned into `applicable` vs. `future` via `_partition_temporal()`:
   ```python
   def _partition_temporal(matches: Sequence[VectorSearchResult]) -> tuple[list[VectorSearchResult], list[VectorSearchResult]]:
       app: list[VectorSearchResult] = []
       fut: list[VectorSearchResult] = []
       for m in matches:
           meta = m.metadata or {}
           eff_date = _parse(meta.get("effective_date"))
           pub_date = _parse(meta.get("published_date"))

           if ref_d is None:
               app.append(m)
           elif eff_date is not None:
               if eff_date <= ref_d:
                   app.append(m)
               else:
                   fut.append(m)
           elif pub_date is not None:
               if pub_date <= ref_d:
                   app.append(m)
               else:
                   fut.append(m)
           else:
               app.append(m)  # Undated portal passages treated as applicable
       return app, fut
   ```
3. **Four-Pass Candidate Selection Hierarchy:**
   - **Pass 1 (Applicable with Source Diversity):** Selects from `applicable` candidates respecting `limit_per_source = max(1, top_k // 2)` (for $k=3$, limit is 1 per source).
   - **Pass 2 (Applicable Relaxed Diversity):** If slots remain ($< top\_k$), selects remaining `applicable` candidates from the same source.
   - **Pass 3 (Future with Source Diversity):** If slots still remain, selects `future` candidates respecting source diversity.
   - **Pass 4 (Future Relaxed Diversity):** If slots still remain, selects remaining `future` candidates.

### 3.3 Architectural Impact
In $A_0$, any document published or effective *after* `reference_date` is demoted to Pass 3/4. Even if a post-dated document has a higher cosine similarity score than an older document, the older document takes precedence in Passes 1 and 2. 

For example, in PMAY-U claims evaluated as of `2022-01-01`:
- PMAY-U 1.0 Guidelines (`2021-01`) are placed in `applicable`.
- PMAY-U 2.0 Guidelines (`2024-09`) are placed in `future`.
- Consequently, PMAY-U 2.0 passages are filtered out unless PMAY-U 1.0 passages fail to fill the top-3 slots.

---

## 4. Formal Definition of Intervention $A_1$

### 4.1 Specification
- **$A_0$ (Reference Control):** Reference-date temporal candidate partitioning enabled (`_partition_temporal` active).
- **$A_1$ (Temporal Retrieval Ablation):** Reference-date temporal candidate partitioning disabled. All retrieved candidates are treated as contemporaneous/applicable during retrieval candidate selection.

### 4.2 Why Setting `reference_date = None` Is Prohibited
A naive implementation might attempt to ablate temporal retrieval by simply passing `reference_date=None` into `VerificationService.verify_answer`. **This is strictly prohibited because `reference_date` is a shared parameter across multiple independent subsystems:**
1. **D3 Temporal Validation:** Passing `reference_date=None` would disable `TemporalValidator.validate()`, preventing the system from detecting temporal status (`CURRENT`, `OUTDATED`, `SUPERSEDED`).
2. **D4 Contradiction Analysis:** Passing `reference_date=None` would disable `ContradictionAnalyzer.analyze()`, preventing phase-aware and temporal contradiction adjudication.
3. **D8 Final Decision Adjudication:** Passing `reference_date=None` would disable temporal recency weighting in `EvidenceAwareDecisionEngine.decide_claim`.

### 4.3 Clean Implementation via Dedicated Flag
To achieve strict single-variable isolation, a dedicated configuration flag must be introduced:
- In `verity/config.py`: Add `enable_temporal_retrieval_filtering: bool = True` to `RetrievalConfig` / `Settings`.
- In `verity/retrieval/retriever.py`: Add `enable_temporal_retrieval_filtering: bool = True` to `EvidenceRetriever.__init__` and forward it into `_select_reference_date_aware`.
- In `_select_reference_date_aware`: When `not self.enable_temporal_retrieval_filtering`, bypass `_partition_temporal()`:
  ```python
  if not self.enable_temporal_retrieval_filtering or ref_d is None:
      applicable = list(pool)
      future = []
  else:
      applicable, future = _partition_temporal(pool)
  ```
- In `verity/evaluation/eval_runner_schema.py` and `eval_runner.py`: Add `enable_temporal_retrieval_filtering: bool = True` to `EvaluationRunConfig`, forward it to `EvidenceRetriever`, and include it in `semantic_fp` when `False`.

### 4.4 Invariants Preserved Under $A_1$
The following subsystems remain **100% invariant**:
1. **Scheme Isolation:** Target scheme vs non-target scheme candidate prioritization (`primary_pool` vs `secondary_pool`) is completely unchanged.
2. **Query Normalization:** Acronym expansions in `RetrievalQueryBuilder.build` are completely unchanged.
3. **Candidate Pool Size:** `fetch_k = min(size, max(k*6, 25))` is completely unchanged.
4. **Source Diversity:** `limit_per_source = max(1, top_k // 2)` is completely unchanged.
5. **D3 Temporal Validation:** Validates retrieved passages against `reference_date` downstream.
6. **D4 Contradiction Analysis:** Evaluates cross-passage temporal supersession downstream.
7. **D8 Final Decision Engine:** Adjudicates final verdicts using all decision rules, including Step D.0.

---

## 5. Temporal Layer Separation Audit

The audit rigorously distinguishes the three distinct temporal mechanisms in Verity AI:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Stage C3: Retrieval-Time Temporal Filtering (Component A under test)   │
│ • Input: FAISS top-25 ANN raw matches + claim reference_date           │
│ • Action: Partitions candidates into applicable vs future guidelines   │
│ • Output: Selects top-3 passages prioritizing pre-reference documents  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Top-3 Evidence Passages
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage D3: Temporal Applicability Validation (Downstream, Invariant)    │
│ • Input: Retrieved evidence passage + claim reference_date             │
│ • Action: Compares document effective/published date against ref_date  │
│ • Output: Assigns TemporalStatus (CURRENT, HISTORICAL, SUPERSEDED)     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Temporal Signals
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage D4: Cross-Evidence Contradiction Analysis (Downstream, Invariant)│
│ • Input: Multi-passage NLI/Consistency + D3 Temporal Signals           │
│ • Action: Resolves apparent conflicts caused by policy phase evolution │
│ • Output: Suppresses false conflicts if older policy was superseded    │
└────────────────────────────────────────────────────────────────────────┘
```

> [!IMPORTANT]
> Under $A_1$, disabling retrieval-time temporal filtering means that post-dated ("future") guidelines can enter the top-3 retrieved evidence set if their cosine similarity is high. However, downstream stages (D3 and D4) retain full access to `reference_date`. This design tests whether downstream temporal reasoning (D3/D4) can independently handle post-dated evidence, or whether upstream retrieval-time filtering is essential to prevent false contradictions.

---

## 6. Cache and Reproducibility Forensic Audit

Following the discovery in Step 9.2.11.2.3 where `BENCH-PMK-013` diverged due to LLM matching variations between historical cache entries, an audit of the caching subsystem (`verity/llm/ollama_client.py`) was conducted.

### 6.1 Cache Key Construction
In `OllamaClient._make_cache_key`:
```python
payload = json.dumps(
    {"provider": self.provider, "model": self._model, "temperature": self._temperature, **kwargs},
    sort_keys=True,
    default=str,
)
return hashlib.sha256(payload.encode("utf-8")).hexdigest()
```
The cache key is computed over:
- `provider`: `"ollama"`
- `model`: `"qwen3:4b-instruct-2507-q4_K_M"`
- `temperature`: `0.0`
- `prompt`: The full prompt text string (including claim text and formatted evidence passages)
- `response_schema`: The JSON schema dict
- `system_instruction`: The system prompt string

### 6.2 Cache Serialization Audit
- Cache files in `cache/ollama/<sha256>.json` store:
  ```json
  {
    "key": "<sha256>",
    "result": { ... },
    "usage": { "prompt_eval_count": ..., "eval_count": ... }
  }
  ```
- **Findings:**
  1. The cache does **not** store the Git commit hash, evaluation timestamp, or caller module name.
  2. However, the cache key **does incorporate the complete formatted evidence text** (including start page and passage text).
  3. **Implication for $A_1$:** If $A_1$ retrieves a different set of chunks or a different chunk ordering for a claim, the resulting prompt string will differ, producing a new cache key that triggers live Ollama inference. If $A_1$ retrieves the exact same chunk set in the exact same order, the cache will hit deterministically, guaranteeing bit-for-bit reproducibility with prior evaluations.

---

## 7. Experiment Matrix & Operational Risk Assessment

The machine-readable experiment matrix was generated at [`research/reports/step_9_2_11_3_1_A1_experiment_matrix.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_3_1_A1_experiment_matrix.json).

### 7.1 Configuration Matrix

| Parameter / Dimension | Configuration $A_0$ (Reference Control) | Configuration $A_1$ (Temporal Retrieval Ablation) |
| :--- | :--- | :--- |
| **Experiment ID** | `A0_frozen_reference` | `A1_temporal_retrieval_ablation` |
| **Result Path** | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl` | `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_2_A1_temporal_retrieval.jsonl` |
| **Result SHA-256** | `84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3` | *To be determined upon execution* |
| **Benchmark Cases** | 100 DEV cases (`benchmark_dataset.jsonl`) | Exactly identical 100 DEV cases |
| **Model** | `qwen3:4b-instruct-2507-q4_K_M` | `qwen3:4b-instruct-2507-q4_K_M` |
| **Temperature** | `0.0` | `0.0` |
| **Top-N Evidence** | `3` | `3` |
| **Compact Schema** | `True` | `True` |
| **Temporal Retrieval Partitioning** | **`True` (Active)** | **`False` (Ablated)** |
| **Statutory Exclusion Precedence (D.0)** | `True` (Active) | `True` (Active) |
| **Downstream D3 Temporal Validation** | `True` (Active) | `True` (Active) |
| **Downstream D4 Contradiction Analysis**| `True` (Active) | `True` (Active) |

---

### 7.2 Operational Risks & Mitigation Controls

1. **Risk 1: Operational Inference Timeout on Ollama**
   - *Impact:* `BENCH-CSS-002` experienced a 242.7s timeout in Step 9.2.11.2 due to local daemon latency spikes.
   - *Control:* Enforce dual-denominator metric calculation ($N=100$ total benchmark cases vs. $N_{\text{completed}}$ successfully executed cases). Do not treat timeouts as classification errors or insufficient evidence.
2. **Risk 2: Contamination of Downstream D3/D4 Signals**
   - *Impact:* Accidentally disabling downstream temporal validation would invalidate the ablation.
   - *Control:* Implement the ablation strictly via `enable_temporal_retrieval_filtering` inside `EvidenceRetriever._select_reference_date_aware`, preserving `reference_date` forwarding to D3, D4, and D8.
3. **Risk 3: Test Split Leakage**
   - *Impact:* Evaluation on held-out test split would violate benchmark integrity.
   - *Control:* Assert `len(dev_records) == 100` and `r.split == SplitType.DEV` before runner execution.

---

## 8. Metric Definitions & Denominators

The $A_1$ evaluation will reconstruct the following metrics from raw JSONL output:

1. **Dual-Denominator Accuracy:**
   - Completed-Case Accuracy: $\text{Acc}_{\text{comp}} = \frac{\text{Correct Predictions}}{N_{\text{completed}}}$
   - Coverage-Adjusted Correct Yield: $\text{Yield} = \frac{\text{Correct Predictions}}{100}$
2. **Balanced Accuracy:** Active-class unweighted macro recall across valid predictions.
3. **Macro F1:**
   - Active-Class Macro F1 (4 classes: `SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`).
   - Six-Class Macro F1 (including `CONFLICTING_EVIDENCE` and `TEMPORALLY_UNDETERMINED`).
4. **Weighted Precision, Recall, and F1:** Weighted by gold label support.
5. **Class-Specific Precision & Recall:** Especially Supported Precision ($\frac{\text{TP}_{\text{SUP}}}{\text{Pred}_{\text{SUP}}}$) and Contradicted Recall ($\frac{\text{TP}_{\text{CON}}}{\text{Gold}_{\text{CON}}}$).
6. **Per-Scheme Accuracy Breakdown:** 20 cases per scheme across all 5 official welfare schemes.
7. **Temporal Applicability & Historical Retrieval Metrics:**
   - Post-Dated Document Retrieval Frequency: Count of cases where passages dated after `reference_date` enter the top-3.
   - Downstream D3 Future Detection Rate: Percentage of retrieved post-dated passages correctly flagged as `FUTURE` or `SUPERSEDED` by D3.
8. **Evidence Source Recall@3:** Calculated across the 91 DEV cases with explicit `gold_source_ids`.
9. **Paired Case Transition Dynamics:** Categorizing all 100 cases into `UNCHANGED_CORRECT`, `UNCHANGED_INCORRECT`, `REGRESSION`, `RESCUE`, and `CHANGED_INCORRECT`.

---

## 9. Official Audit Recommendation & Isolation Verdict

# `TECHNICALLY ISOLATABLE AND SAFE TO EXECUTE VIA DEDICATED FLAG`

### Justification:
1. **Clean Code Boundary:** The intervention point is cleanly isolated to lines 411–445 of `verity/retrieval/retriever.py` within `_select_reference_date_aware`. Introducing `enable_temporal_retrieval_filtering: bool = True` creates a pure single-variable toggle.
2. **Zero Inadvertent Side Effects:** Downstream D3 temporal validation, D4 contradiction analysis, and D8 decision adjudication will continue to receive the claim `reference_date`.
3. **Execution Safety:** The proposed ablation does not alter index structures, benchmark files, or prompts. It is completely safe to implement in Step 9.2.11.3.2.

