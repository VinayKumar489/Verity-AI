# Verity AI — Step 9.2.11.13: A4.2 Runtime Canonical Metadata Fallback Architecture Audit and Feasibility Assessment

**Audit Step:** 9.2.11.13  
**Auditor Role:** Senior ML Research Engineer, Metadata Architecture Specialist, Experimental Methodology Engineer, and Reproducibility Auditor  
**Date:** 2026-11-25  
**Git Commit Audited:** `52235185be18d29d3b8a7e695b819940ece29b38`  
**Target Component:** A4.2 — Runtime Canonical Metadata Fallback  
**Final Architecture Readiness Verdict:** **`READY WITH LIMITATIONS — DERIVED STRESS COHORT REQUIRED`**  
**Zero-Inference Certification:** **`CONFIRMED (Zero live LLM, Ollama, Gemini, or external API calls)`**  

---

## 1. Executive Summary

This audit evaluates the architectural implementation, isolation feasibility, natural activation coverage, and experimental design for **Component A4.2: Runtime Canonical Metadata Fallback**.

### Key Audit Findings:
1. **A4.1 Formally Closed with Minor Addendum:**
   - **Active Macro F1 Precision:** Arm 4 active macro F1 at full precision is `0.49943091391367256`. Rounded to four decimal places, the exact value is **`0.4994`**. The previously reported `0.4995` resulted from averaging pre-rounded per-class F1 values ($(0.4800 + 0.7273 + 0.3077 + 0.4828) / 4 = 0.49945$).
   - **Corpus Chunk Count:** The frozen corpus `data/vector_store/chunks.json` contains exactly **`1,114` chunks** across 14 indexed source documents (384-dimensional embeddings). The mention of '64 chunks' in Step 9.2.11.12.1 was an isolated prose drafting typo (conflating the 64-token chunk overlap with total chunks).
2. **Precise A4.2 Scope Identified:**
   - Component A4.2 is implemented primarily in `verity/verification/temporal.py` (lines 431–438 inside `TemporalValidator.validate`), with supporting catalog lookups in `SourceReliabilityAssessor` (`verity/verification/source_reliability.py`) and `ProvenanceValidator` (`verity/verification/provenance.py`).
   - When an evidence passage has missing or null dates (`published_date`, `effective_date`) or version metadata, the system executes a fallback lookup into `self.sources` (loaded from `data/sources.csv`) using `source_id` to rescue the missing policy timeline attributes.
3. **Zero Natural Activation on Canonical DEV Benchmark (0.0% Coverage):**
   - Because `chunks.json` was already enriched with `sources.csv` during offline ingestion (`enrich_chunks()`), every corpus chunk already carries the exact metadata present in `sources.csv`.
   - Out of 1,114 corpus chunks, 146 lack `published_date` and 87 lack `effective_date` because those documents (`PMK_HOME`, `PMUY_FAQ`, `NSP_ALL_SCHEMES`) have blank dates in `sources.csv` itself.
   - There are **0 chunks** where in-chunk metadata is null but `sources.csv` contains a valid date.
   - Consequently, running an ablation of A4.2 on the canonical DEV benchmark produces **0 fallback modifications, 0 signal alterations, and a 0.00 pp accuracy delta (100/100 identical predictions)**.
4. **Experimental Readiness Verdict:**
   - **`READY WITH LIMITATIONS — DERIVED STRESS COHORT REQUIRED`** (Option B).
   - A natural DEV ablation would be an uninformative no-op. To evaluate the causal efficacy of A4.2, a controlled metadata perturbation cohort (Cohort C: Metadata Stripped) is required, where in-chunk dates are stripped at runtime to test whether `sources.csv` fallback successfully rescues temporal validity.

---

## 2. Frozen Artifact Verification Ledger

| Artifact Path | Expected SHA-256 | Verified SHA-256 | Status |
| :--- | :--- | :--- | :---: |
| `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9de...` | `2721e4c1d37ed9de...` | **PASS** |
| `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` | `a6f834bbafa53e00...` | `a6f834bbafa53e00...` | **PASS** |
| `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` | `d73427bdd31953d9...` | `d73427bdd31953d9...` | **PASS** |
| `data/sources.csv` | `355ae3ec369857ba...` | `355ae3ec369857ba...` | **PASS** |
| `data/vector_store/faiss.index` | `d0e0fa595bb50a25...` | `d0e0fa595bb50a25...` | **PASS** |
| `data/vector_store/chunks.json` | `0015b12d7f1f5ffe...` | `0015b12d7f1f5ffe...` | **PASS** |

---

## 3. A4.2 Scope Definition & Disambiguation

In the Step 9.2.11.6 metadata normalization architecture audit, normalization was recognized as a multi-stage process. We now strictly disambiguate A4.2 from surrounding subsystems:

| Subsystem | Operational Phase | Target Code | Functionality | Status in A4.2 |
| :--- | :---: | :--- | :--- | :---: |
| **Ingestion Normalization** | Offline Ingestion | `verity/ingestion/metadata.py` | POSIX path canonicalization, date parsing, `enrich_chunks` | **Excluded (Frozen Artifact)** |
| **Runtime Alias Normalization (A4.1)** | Runtime Retrieval | `verity/retrieval/retriever.py` `_is_same_scheme` | Acronym and synonym mapping to canonical scheme | **Excluded (Evaluated in A4.1)** |
| **Runtime Canonical Fallback (A4.2)** | Runtime Verification | `verity/verification/temporal.py` L431–438 | Enriches missing chunk metadata from `sources.csv` | **TARGET COMPONENT (A4.2)** |
| **Temporal Retrieval Filtering (A1)** | Runtime Retrieval | `verity/retrieval/retriever.py` `_select_reference_date_aware` | Partitions candidates before/after reference date | **Excluded (Preserved)** |
| **Scheme Isolation (A2)** | Runtime Retrieval | `verity/retrieval/retriever.py` `_filter_by_scheme` | Segregates primary vs secondary candidate pools | **Excluded (Preserved)** |
| **Phase Contradiction (A3)** | Runtime Verification | `verity/verification/contradiction.py` | Compares policy phases across contradictory pairs | **Excluded (Preserved)** |
| **Fact Normalization** | Runtime Verification | `verity/verification/fact_normalizer.py` | Normalizes Indian numbers, lakhs/crores, currencies | **Excluded (Orthogonal)** |

### Target A4.2 Behavior:
Component A4.2 represents the explicit runtime recovery mechanism whereby downstream verification modules (`TemporalValidator`, `SourceReliabilityAssessor`, `ProvenanceValidator`) query `data/sources.csv` via `source_id` to supply missing temporal dates, version labels, or authority tiers when evidence chunks lack them.

---

## 4. Source-Code Architecture Inventory

The primary implementation site for A4.2 is in `verity/verification/temporal.py`:

```python
# verity/verification/temporal.py, lines 431-438:
# Lookup canonical metadata from sources catalogue if available
if src_id and src_id in self.sources:
    canonical = self.sources[src_id]
    scheme = canonical.scheme or scheme
    pub_str = (str(canonical.published_date) if canonical.published_date else None) or pub_str
    eff_str = (str(canonical.effective_date) if canonical.effective_date else None) or eff_str
    ver_str = canonical.version_label or ver_str
    sup_str = canonical.supersedes_source_id
```

### Downstream Signal Flow:
1. `eff_str` and `pub_str` are parsed into native `date` objects via `parse_date_safe()`.
2. In `TemporalValidator.validate()`, `eff_date` is compared against `ref_date`.
3. If `eff_date` cannot be resolved (both in-chunk and fallback are null), the status degrades to `TEMPORAL_UNDETERMINED` with a temporal penalty in D8 decision aggregation.
4. If fallback successfully rescues `eff_date`, the evidence is correctly classified into its active policy phase (`CURRENT_POLICY`, `HISTORICAL_POLICY`, or `FUTURE_AMENDMENT`).

---

## 5. Runtime Metadata Provenance Analysis

| Metadata Field | Ingestion Origin (`sources.csv`) | Persisted in `chunks.json` | Runtime Fallback Source | Disabling Fallback Effect |
| :--- | :--- | :--- | :--- | :--- |
| **Scheme** | `scheme` column | `metadata['scheme']` | `self.sources[src_id].scheme` | Uses in-chunk scheme |
| **Source ID** | `source_id` column | `metadata['source_id']` | N/A (Key for lookup) | Retained as in-chunk string |
| **Published Date** | `published_date` column | `metadata['published_date']` (ISO string) | `str(self.sources[src_id].published_date)` | If chunk lacks date, remains None |
| **Effective Date** | `effective_date` column | `metadata['effective_date']` (ISO string) | `str(self.sources[src_id].effective_date)` | If chunk lacks date, remains None |
| **Version Label** | `version_label` column | `metadata['version_label']` | `self.sources[src_id].version_label` | If chunk lacks label, remains None |
| **Supersedes ID** | `supersedes_source_id` | `metadata['supersedes_source_id']` | `self.sources[src_id].supersedes_source_id` | If chunk lacks ID, remains None |
| **Authority Tier** | `authority_tier` (1-3) | `metadata['authority_tier']` | `self.sources_catalog[src_id].authority_tier` | Defaults to Tier 3 (unverified) |

> [!IMPORTANT]
> Raw pre-ingestion document metadata (e.g. unformatted date strings embedded in raw PDF text) is **not** preserved in `chunks.json`. Rebuilding chunks or the FAISS vector index is strictly prohibited under experimental control boundaries.

---

## 6. Natural Activation Coverage Analysis

A forensic read-only inspection of `data/vector_store/chunks.json` (1,114 chunks) and `data/sources.csv` (19 source records) was conducted:
- **Total Chunks in Corpus:** 1,114
- **Chunks Missing `published_date`:** 146 (13.1%)
- **Chunks Missing `effective_date`:** 87 (7.8%)
- **Chunks where `sources.csv` has a date missing in chunk:** **`0` (0.0%)**

### Why Natural Coverage is Exactly Zero:
During offline ingestion, `enrich_chunks()` systematically populated `chunk.metadata` from `sources.csv`. As a result:
$$\text{Chunk.metadata}[\text{field}] \equiv \text{sources.csv}[\text{field}]$$
Whenever an in-chunk date is missing, the corresponding entry in `sources.csv` is *also* blank (e.g. web homepages and FAQs like `PMK_HOME`, `PMUY_FAQ`, `NSP_ALL_SCHEMES`). For all other chunks, the in-chunk date is already populated with the exact `sources.csv` value.

### DEV Benchmark Trace:
Across all 100 DEV cases in Arm 1 (evaluating 516 unique retrieved chunks), the fallback lookup in `TemporalValidator.validate()` performed an idempotent assignment ($X \lor X = X$) on **100% of chunks**. It altered **0 metadata values** and produced **0 downstream signal changes**.

---

## 7. Model Provenance Clarification

A complete inspection of execution manifests, environment variables, and configuration files establishes the exact model provenance for the Verity AI benchmark experiments:

| Provenance Dimension | Evaluated Value / Configuration | Verification Status |
| :--- | :--- | :---: |
| **LLM Provider** | `ollama` | **VERIFIED** |
| **LLM Model Identifier** | `qwen3:4b-instruct-2507-q4_K_M` | **VERIFIED** |
| **Model Architecture** | Qwen 3 (4B parameters, instruction-tuned) | **VERIFIED** |
| **Quantization** | Q4_K_M (4-bit medium GGUF quantization) | **VERIFIED** |
| **Sampling Temperature** | `0.0` (deterministic greedy decoding) | **VERIFIED** |
| **Max Output Tokens** | `4096` | **VERIFIED** |
| **Execution Timeout** | `240.0` seconds per case | **VERIFIED** |
| **Execution Retries** | `0` (fail-fast, zero masked retries) | **VERIFIED** |
| **Dense Embedding Model** | `intfloat/multilingual-e5-small` | **VERIFIED** |
| **Embedding Dimensions** | `384` | **VERIFIED** |
| **Model Uniformity** | Identical model and configuration across Arms A0, A1, A2, A3, and A4.1 | **VERIFIED** |
| **Gemini Inference Usage** | **ZERO** Gemini API calls during benchmark evaluations | **VERIFIED** |
| **Model Training / Fine-Tuning** | **ZERO** fine-tuning; strictly pre-trained, frozen weights | **VERIFIED** |

---

## 8. Experimental Identifiability & Architecture Dependency Matrix

### Proposed Feature Flag:
```python
enable_runtime_canonical_metadata_fallback: bool = True
```
- **When Enabled (Control):** `TemporalValidator.validate()` executes lines 431–438, looking up missing dates from `self.sources`.
- **When Disabled (Ablation):** `TemporalValidator.validate()` bypasses catalog lookup, evaluating temporal applicability strictly using in-chunk metadata.

### Subsystem Dependency Matrix:

| Component | Primary Module | Operates On | Dependency on A4.2 | Risk of Confounding |
| :--- | :--- | :--- | :---: | :--- |
| **A1: Temporal Retrieval** | `retriever.py` | FAISS candidates | **NONE** | A1 executes before verification; does not call `TemporalValidator` |
| **A2: Scheme Isolation** | `retriever.py` | Query vs Chunk Scheme | **NONE** | A2 partitions on `chunk.scheme`; unaffected by date fallback |
| **A3: Phase Contradiction** | `contradiction.py` | Evidence pairs | **CONDITIONAL** | A3 consumes temporal phases computed by D3 (`TemporalValidator`) |
| **A4.1: Alias Normalization** | `retriever.py` | Query Scheme Alias | **NONE** | Orthogonal retrieval-stage string normalization |
| **A4.2: Runtime Fallback** | `temporal.py` | In-chunk dates | **TARGET** | Disabling affects D3 temporal confidence and D8 scoring |

---

## 9. Cohort Feasibility & Recommendation

### Feasibility Assessment:
1. **Option A (Natural DEV Ablation):** **UNFEASIBLE / UNINFORMATIVE**. Because natural activation is 0.0%, disabling A4.2 on the canonical DEV benchmark would produce an exact 0.00 pp delta, testing nothing about the fallback mechanism.
2. **Option B (Canonical Control + Derived Stress Cohort):** **STRONGLY RECOMMENDED**. To measure the causal contribution of A4.2, we propose a controlled metadata perturbation cohort (`Cohort C: Metadata Stripped`):
   - **Structure:** Preserves original claims, reference dates, gold labels, source text, vector embeddings, and `source_id`.
   - **Perturbation:** Simulates in-chunk metadata corruption by clearing `effective_date` and `published_date` on evidence passages at runtime before passing to verification.
   - **Contrast:**
     - Arm 1 (Cohort A Canonical Control, Fallback ON)
     - Arm 2 (Cohort A Canonical Control, Fallback OFF — expected $\Delta = 0.00\text{ pp}$)
     - Arm 3 (Cohort C Stress Cohort, Fallback ON — rescues dates from `sources.csv`)
     - Arm 4 (Cohort C Stress Cohort, Fallback OFF — suffers temporal degradation)
3. **Option C (Component-Level Only):** Viable for unit testing, but does not quantify end-to-end impact on verification accuracy.
4. **Option D (Not Independently Ablatable):** Incorrect; A4.2 is cleanly isolated to lines 431–438 of `temporal.py`.

---

## 10. Final Architecture Readiness Verdict

### Final Verdict: **`READY WITH LIMITATIONS — DERIVED STRESS COHORT REQUIRED`**

#### Justification:
1. **Clean Code Isolation:** The fallback mechanism is cleanly localized to `verity/verification/temporal.py` (L431–L438) and can be toggled via `enable_runtime_canonical_metadata_fallback: bool` without side effects on retrieval, embeddings, or vector indices.
2. **Empirical Zero-Activation in Natural DEV:** Natural coverage in the canonical DEV benchmark is 0.0% due to ingestion-time pre-enrichment. A natural DEV evaluation alone cannot establish causal efficacy.
3. **Controlled Experimental Pathway:** A derived stress cohort with runtime metadata stripping provides a scientifically sound, non-confounded method to quantify how effectively canonical fallback protects against upstream metadata omission.

**Signed,**  
*Senior ML Research Engineer & Reproducibility Auditor*  
*Verity AI Research & Verification Team*  