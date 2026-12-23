# Verity AI — Step 9.2.11.6: A4 Metadata Normalization Ablation Architecture Audit

**Status:** COMPLETE  
**Audit Verdict:** `NOT READY` (for monolithic single-switch ablation; requires architectural modularization)  
**Author:** Senior Research Engineer & Independent Architecture Auditor  
**Date:** 2026-11-25  
**Target Component:** A4 — Metadata Normalization Pipeline  

---

## 1. Executive Summary

This architecture audit evaluates the feasibility, mechanics, and experimental validity of conducting an ablation study on **Component A4: Metadata Normalization** within the Verity AI government-scheme verification architecture.

### Key Audit Findings
1. **Bifurcated Normalization Architecture**: Normalization in Verity AI is fundamentally partitioned across two decoupled operational phases:
   - **Phase 1: Ingestion-Time Document & Source Metadata Normalization (`verity/ingestion/metadata.py`)**: Executes offline during document parsing and vector store generation. Normalizes POSIX paths, parses heterogeneous dates to ISO-8601 strings, extracts academic years, maps documents to canonical authority tiers in `sources.csv`, and serializes these into `chunks.json`.
   - **Phase 2: Runtime Retrieval & Verification Normalization (`verity/retrieval/retriever.py`, `verity/verification/temporal.py`, `verity/verification/fact_normalizer.py`, `verity/verification/contradiction.py`)**: Executes dynamically per query. Resolves scheme aliases (`_is_same_scheme`), parses ISO timestamps in date-aware filtering (`_select_reference_date_aware`), resolves canonical source fallbacks in temporal validation, and standardizes numerical/temporal claim predicates.
2. **The "Single-Switch" Confounder Fallacy**: Proposing a naive monolithic configuration flag (e.g., `enable_metadata_normalization: bool`) across the system is **architecturally flawed and scientifically invalid**.
   - If toggled at ingestion, it invalidates the canonical frozen FAISS vector store (`faiss.index`, SHA-256: `d0e0fa59...`) and chunks artifact (`chunks.json`, SHA-256: `0015b12d...`), requiring an index rebuild that fundamentally alters dense retrieval embeddings, chunk boundaries, and candidate pool distributions. This violates the core experimental tenet of single-variable isolation against frozen control $A_0$.
   - If toggled at runtime without ingestion changes, downstream modules that rely on strict ISO date structures (e.g., `date.fromisoformat(...)`) or source dictionary keys will crash with uncaught `ValueError` or `KeyError` exceptions, rather than measuring graceful degradation.
3. **Loss of Raw Provenance in Ingestion**: During `enrich_chunks()`, raw unparsed date strings from `sources.csv` are converted to parsed `date` objects and then written as ISO strings (`source.published_date.isoformat()`). The original raw text format from the source document or CSV is *not* retained in chunk metadata.
4. **Audit Verdict**: **`NOT READY`** for immediate monolithic execution. The ablation must be formally scoped as **A4-R: Runtime Scheme & Metadata Normalization Ablation** (preserving frozen vector store and chunks) or staged into orthogonal sub-experiments before execution can proceed.

---

## 2. Actual Implementation and Code References

The metadata normalization subsystem is distributed across five primary modules in `verity/`:

```
verity/
├── ingestion/
│   └── metadata.py          # Document path, authority tier, ISO date, academic year normalization
├── retrieval/
│   └── retriever.py         # Scheme alias normalization, date-aware candidate partitioning
├── verification/
│   ├── temporal.py          # Flexible multi-format date parsing, canonical source fallback
│   ├── fact_normalizer.py   # Numerical, monetary (lakhs/crores), unit, and temporal text parsing
│   ├── contradiction.py     # Contradiction timeline & phase-state comparison
│   ├── provenance.py        # D6 source linkage, SHA-256 integrity, freshness status
│   └── source_reliability.py# D5 authority tier and provenance completeness scoring
```

### Detailed Code Reference Inventory

| Component | File Path | Class / Function | Line Range | Functional Responsibility |
|---|---|---|---|---|
| **Ingestion Metadata** | `verity/ingestion/metadata.py` | `SourceMetadata` | L92–135 | Frozen dataclass defining canonical source record schema. |
| | | `_is_academic_year` | L139–153 | Regex detection for academic year strings (`YYYY-YY`, `YYYY-YYYY`). |
| | | `_parse_date` | L155–184 | Multi-pattern date parser (ISO, YYYY-MM, YYYY) with academic year rejection. |
| | | `_normalise_path` | L186–197 | Converts OS-specific separators (`\`) to forward slashes (`/`), strips whitespace. |
| | | `_relative_to_project` | L199–214 | Strips absolute directory prefixes to produce canonical relative repo paths. |
| | | `load_sources_csv` | L218–342 | Parses `data/sources.csv`, validates mandatory fields, canonicalizes authority tier. |
| | | `find_source` | L346–418 | Path-matching engine matching raw document file paths to canonical `sources.csv` records. |
| | | `enrich_chunks` | L421–470 | Injects normalized metadata attributes into `Chunk.metadata` prior to indexing. |
| **Retrieval Normalization** | `verity/retrieval/retriever.py` | `EvidenceResult` | L60–125 | Unpacks chunk metadata into normalized fields (`source_id`, `published_date`, etc.). |
| | | `EvidenceFilter` | L130–180 | Filters chunks on normalized metadata attributes (`scheme`, `authority_tier`). |
| | | `_is_same_scheme` | L303–322 | Bidirectional case-insensitive scheme matching with hardcoded alias dictionary. |
| | | `_select_reference_date_aware` | L354–463 | Parses ISO timestamps (`date.fromisoformat`) for temporal policy segregation. |
| **Temporal Parsing** | `verity/verification/temporal.py` | `parse_date_safe` | L107–156 | Robust date parser handling `date`, `datetime`, ISO, YYYY-MM, YYYY, DD-MM-YYYY, DD/MM/YYYY. |
| | | `PolicyVersionGraph` | L252–374 | Builds directed supersession graph from canonical `sources.csv` records. |
| | | `TemporalValidator.validate` | L411–495 | Validates temporal status; falls back to canonical `sources.csv` when chunk dates missing. |
| **Fact Normalization** | `verity/verification/fact_normalizer.py` | `FactNormalizer` | L30–280 | Normalizes Indian numbers (lakhs/crores), currencies, percentages, and dates in text. |
| **Contradiction Phase** | `verity/verification/contradiction.py` | `ContradictionAnalyzer._compare_evidence_pair` | L483–540 | Compares policy phases and temporal dates across conflicting evidence pairs. |
| **Provenance & Integrity** | `verity/verification/provenance.py` | `ProvenanceValidator` | L160–340 | Validates source linkage, file SHA-256 integrity, and document acquisition freshness. |
| **Source Reliability** | `verity/verification/source_reliability.py` | `SourceReliabilityAssessor` | L150–320 | Evaluates metadata completeness across 8 canonical provenance fields. |

---

## 3. Metadata Data-Flow Diagram

The following end-to-end flow illustrates how government document metadata enters, transforms, persists, and propagates through Verity AI during ingestion and runtime verification:

```mermaid
flowchart TD
    subgraph Ingestion_Time ["Phase 1: Ingestion-Time (Offline / Pre-Computed)"]
        CSV["Canonical Registry<br/>(data/sources.csv)"] -->|load_sources_csv| SM["SourceMetadata Objects<br/>- Canonical relative path<br/>- Parsed date objects<br/>- Authority Tier (1-3)<br/>- Academic year"]
        RAW_DOCS["Raw Scheme PDFs / Docs<br/>(data/documents/...)"] -->|Docling / PyMuPDF| CHUNKS_RAW["Raw Document Chunks<br/>(text, raw file_path, page_num)"]
        SM -->|find_source matching| ENRICH["enrich_chunks()"]
        CHUNKS_RAW --> ENRICH
        ENRICH -->|Serializes ISO dates, path, source_id| CHUNKS_JSON["Frozen Chunks Store<br/>(data/vector_store/chunks.json)"]
        CHUNKS_RAW -->|E5 Embedding| FAISS["Frozen FAISS Index<br/>(data/vector_store/faiss.index)"]
    end

    subgraph Runtime_Retrieval ["Phase 2: Runtime Retrieval (EvidenceRetriever)"]
        QUERY["Claim / Verification Query<br/>(target_scheme, reference_date)"]
        FAISS -->|Dense Vector Search (Top-K)| CANDIDATES["Candidate Chunks"]
        CHUNKS_JSON -->|Metadata Lookup| CANDIDATES
        QUERY -->|_is_same_scheme: Alias Normalization| SCHEME_FILTER["Scheme Isolation Partitioning"]
        CANDIDATES --> SCHEME_FILTER
        QUERY -->|_select_reference_date_aware: date.fromisoformat| DATE_FILTER["Temporal Applicability Partitioning"]
        SCHEME_FILTER --> DATE_FILTER
        DATE_FILTER --> RANKER["Evidence Ranker & MMR"]
        RANKER --> RETRIEVED["Retrieved EvidencePassages"]
    end

    subgraph Runtime_Verification ["Phase 3: Deep Verification Stages (D1–D8)"]
        RETRIEVED --> C4["C4: Claim-Evidence Matcher<br/>(Matches text & carries metadata)"]
        RETRIEVED --> D1["D1: NLI Premise-Hypothesis"]
        RETRIEVED --> D2["D2: Fact & Numerical Normalization<br/>(FactNormalizer)"]
        RETRIEVED --> D3["D3: Temporal Validation<br/>(parse_date_safe + canonical fallback)"]
        RETRIEVED --> D4["D4: Contradiction Analysis<br/>(Phase-aware temporal comparison)"]
        RETRIEVED --> D5["D5: Source Reliability<br/>(Authority tier, metadata completeness)"]
        RETRIEVED --> D6["D6: Provenance & Freshness<br/>(SHA-256 fingerprint, source linkage)"]
        
        D1 & D2 & D3 & D4 & D5 & D6 --> D7["D7: Verification Signal Aggregator"]
        D7 --> D8["D8: Evidence-Aware Decision Engine"]
        D8 --> FINAL["Final Verification Verdict & Traceable Provenance"]
    end
```

---

## 4. Normalization Behavior Inventory

Verity AI implements six distinct categories of metadata normalization:

### 4.1 Source Identity Normalization
- **Path Canonicalization**: `_normalise_path` converts backslashes to forward slashes, strips leading/trailing whitespace, and collapses redundant separators (`//`).
- **Relative Path Resolution**: `_relative_to_project` converts absolute host file paths into project-relative POSIX paths (e.g., `data/documents/pm_kisan/pm_kisan_guidelines.pdf`), ensuring platform-independent matching across Windows and Linux.
- **Source Linkage**: `find_source` performs two-stage lookup against `sources.csv`:
  1. Exact relative path match against `SourceMetadata.file_path`.
  2. Suffix overlap match (matching filename tail if directory structures differ slightly).
  3. Raises `UnmatchedDocumentError` or `AmbiguousMatchError` if unmatched or colliding.

### 4.2 Scheme Identity and Alias Normalization
- **Canonical Scheme Identification**: Stored in lowercase hyphenated or canonical form in `sources.csv` (e.g., `pm-kisan`, `pm-jay`, `pmay-u`, `pmuy`, `csss`).
- **Alias Resolution (`_is_same_scheme`)**:
  - Implements bidirectional case-insensitive substring matching (`metadata_scheme in target_scheme or target_scheme in metadata_scheme`).
  - Implements an alias expansion table covering standard acronyms:
    * `pm-kisan` $\leftrightarrow$ `pm kisan`, `pmkisan`, `pradhan mantri kisan`
    * `pm-jay` $\leftrightarrow$ `pmjay`, `ayushman bharat`, `pm-jay/ab`, `ab-pmjay`
    * `pmay-u` $\leftrightarrow$ `pmayu`, `pm awas yojana urban`, `pm awas urban`
    * `pmuy` $\leftrightarrow$ `pm ujjwala`, `ujjwala`, `pm ujjwala yojana`
    * `csss` $\leftrightarrow$ `scholarship`, `nsp`, `central sector scholarship scheme`

### 4.3 Publication, Effective, Amendment, and Reference-Date Normalization
- **Ingestion Date Parsing (`_parse_date`)**:
  - Accepts `YYYY-MM-DD` (ISO), `YYYY-MM` (normalized to first of month: `YYYY-MM-01`), and `YYYY` (normalized to `YYYY-01-01`).
  - Explicitly rejects academic year strings to avoid erroneous single-year conversion.
  - Leaves unparseable dates as `None`.
- **Runtime Date Parsing (`parse_date_safe`)**:
  - Accepts native `date`/`datetime`, ISO-8601 strings, Indian date formats (`DD-MM-YYYY`, `DD/MM/YYYY`), and 4-digit years.
  - Returns `None` on unparseable inputs without crashing.
- **Reference Date Normalization**:
  - Benchmark queries provide reference dates in ISO format (`YYYY-MM-DD`).
  - `_select_reference_date_aware` slices strings to 10 characters (`str(ref_date)[:10]`) and parses via `date.fromisoformat(...)`.

### 4.4 Academic Year Normalization
- Academic years in Indian government documentation follow financial/academic cycles (`2023-24`, `2024-2025`).
- `_is_academic_year` detects these via regex `r"^\d{4}\s*[-/]\s*(\d{2}|\d{4})$"`.
- When detected in `load_sources_csv`, `academic_year` is populated as a string attribute on `SourceMetadata`, preventing the date parser from mangling or dropping the calendar context.

### 4.5 Policy-Phase and Policy-Version Metadata
- **Version Labels**: Extracted from `sources.csv` column `version_label` (e.g., `v1.0`, `revised_2022`, `amendment_2023`).
- **Supersession Lineage**: Column `supersedes_source_id` records direct graph edges indicating which prior document is rendered obsolete by the current document.
- **Graph Construction**: `PolicyVersionGraph` in `temporal.py` builds directed acyclic supersession trees, validates cycle-freedom (`CircularSupersessionError`), and classifies documents into temporal policy phases (`HISTORICAL`, `SUPERSEDED`, `ACTIVE`, `FUTURE_AMENDMENT`).

### 4.6 Provenance and Traceability Preservation
- `enrich_chunks` injects 10 standardized fields into `Chunk.metadata`:
  `source_id`, `scheme`, `doc_title`, `published_date`, `effective_date`, `version_label`, `authority_tier`, `source_url`, `domain`, `supersedes_source_id`, and `academic_year`.
- Downstream modules carry these fields through `ClaimEvidenceMatch.metadata` and `EligibleEvidence` to ensure final decisions cite exact document paths, pages, and versions.

---

## 5. Raw vs. Normalized Metadata Preservation Analysis

A critical architectural inquiry is whether the ingestion pipeline retains raw metadata alongside normalized forms.

| Metadata Attribute | Raw Representation (Source) | Normalized Representation (`Chunk.metadata`) | Raw Preserved in Chunk? | Downstream Consequence |
|---|---|---|:---:|---|
| **File Path** | Host OS path (`D:\Verity AI\data\docs\...`) | Canonical relative POSIX path (`data/documents/...`) | **NO** | Raw host path discarded; all downstream modules see uniform POSIX paths. |
| **Published Date** | CSV text (e.g. `2019-02-01` or `2019`) | ISO-8601 string (`"2019-02-01"`) | **NO** | Converted to `date` then serialized back to ISO string. Original text formatting discarded. |
| **Effective Date** | CSV text (e.g. `2019-03-01`) | ISO-8601 string (`"2019-03-01"`) | **NO** | Converted to `date` then serialized back to ISO string. Original text formatting discarded. |
| **Authority Tier** | CSV string/int (`"1"`, `1`) | Integer enum (`1`) | **NO** | Coerced to integer; invalid tiers default to `0`. |
| **Scheme Name** | CSV string (e.g. `"PM-KISAN"`) | Lowercase string (`"pm-kisan"`) | **NO** | Case-normalized at ingestion. |
| **Page Number** | Chunker integer (`1`) | Unchanged integer (`1`) | **YES** | Exact integer preserved. |
| **Passage Text** | Extracted document text | Text stripped of extra whitespace | **PARTIAL**| Structural text normalization applied during chunking. |

### Architectural Implication
Because raw, unparsed date strings and raw file paths are **not** preserved inside `chunks.json`, any runtime component that attempts to inspect "raw" metadata will only observe the normalized representations stored in the vector store, unless it actively queries the canonical `data/sources.csv` file using `source_id`.

---

## 6. Failure Modes and Vulnerability Analysis

The audit identified five concrete failure modes where metadata normalization either succeeds or introduces systemic failure:

### 6.1 Source Identity Collapse & Path Collision
- **Location**: `verity/ingestion/metadata.py`, `find_source()`, lines 390–415.
- **Mechanism**: Suffix overlap matching matches `doc_path.name == src_path.name`.
- **Failure Condition**: If two distinct government guidelines in separate subdirectories have identical filenames (e.g., `guidelines.pdf` under `pm_kisan/` and `pmay_u/`), `find_source()` raises an `AmbiguousMatchError` or assigns the chunk to the wrong scheme.
- **Risk**: High if file naming conventions are not strictly scheme-prefixed.

### 6.2 Over-Permissive Scheme Equivalence (Alias Bleed)
- **Location**: `verity/retrieval/retriever.py`, `_is_same_scheme()`, lines 304–322.
- **Mechanism**:
  ```python
  if metadata_scheme == target_scheme or metadata_scheme in target_scheme or target_scheme in metadata_scheme:
      return True
  ```
- **Failure Condition**: Substring inclusion is non-specific. For example, if a target scheme is `"pm"` or `"urban"`, or if an alias entry is broad, candidate evidence from unrelated schemes containing the same substring will pass through the scheme isolation filter.
- **Current Safeguard**: Hardcoded aliases in `_is_same_scheme` are currently bounded to specific known schemes, but generalized substring matching presents an architectural hazard for newly added schemes.

### 6.3 Semantic Conflation of Publication Date vs. Effective Date
- **Location**: `verity/retrieval/retriever.py`, `_select_reference_date_aware()`, lines 405–415.
- **Mechanism**:
  ```python
  eff_str = m.get("effective_date") or m.get("published_date")
  ```
- **Failure Condition**: If an official policy guideline is published on `2024-01-15` but explicitly states an effective date of `2024-04-01`, a claim evaluated at reference date `2024-02-01` will mistakenly treat the policy as *active* if `effective_date` was omitted from metadata, relying instead on `published_date`.
- **Impact**: Distorts temporal validity and causes premature policy enforcement in verification.

### 6.4 Academic Year Date Dropping
- **Location**: `verity/ingestion/metadata.py`, `_parse_date()`, lines 162–165.
- **Mechanism**: When `_is_academic_year(date_str)` is true, `_parse_date` returns `None`.
- **Failure Condition**: If downstream temporal filters do not inspect `chunk.metadata.get("academic_year")`, the chunk lacks a valid date and is treated as undated. In `_select_reference_date_aware()`, undated chunks are assigned to the secondary pool or penalized during temporal scoring.

### 6.5 Downstream Type-Mismatch Crashes under Raw Metadata
- **Location**: `verity/retrieval/retriever.py`, line 417:
  ```python
  eff_date = date.fromisoformat(eff_str[:10])
  ```
- **Failure Condition**: `date.fromisoformat()` strictly requires ISO `YYYY-MM-DD` syntax. If raw, un-normalized dates (such as `"15th August 2021"`, `"01/04/2022"`, or `"August 2020"`) are injected into chunk metadata, `date.fromisoformat()` raises an unhandled `ValueError`, crashing the evaluation pipeline during retrieval.

---

## 7. A4 Experimental Isolation Design

### 7.1 The Monolithic Single-Switch Fallacy
A hypothetical ablation flag `enable_metadata_normalization = False` cannot be applied globally across the codebase for the following fundamental architectural reasons:

1. **Ingestion Coupling**: Ingestion normalization is baked into the immutable, pre-computed artifacts (`faiss.index` and `chunks.json`). Disabling ingestion normalization requires re-running ingestion and re-indexing the vector store. This changes vector embeddings, chunk boundaries, and retrieval rankings, violating experimental controls.
2. **Syntactic Fragility**: Disabling normalization at runtime while leaving ingestion intact causes syntax exceptions in modules expecting ISO dates or canonical dictionary keys.
3. **Conflation of Orthogonal Mechanisms**: Scheme alias resolution, date format parsing, and numerical/monetary text normalization are independent subsystems. Conflating them under a single switch obscures which component drives verification changes.

### 7.2 Feasible Modular Ablation Architecture (A4-R)
To achieve rigorous single-variable isolation without confounding vector retrieval, A4 must be scoped strictly as a **Runtime Metadata & Alias Normalization Ablation (A4-R)** operating on the frozen vector store:

```python
# Proposed Experimental Switch in EvaluationConfig / RetrievalConfig:
enable_runtime_scheme_alias_normalization: bool = True  # Arm A0: True, Arm A4: False
```

#### What Arm A4 (Intervention) Would Modify at Runtime:
1. **Scheme Alias Resolution**: `_is_same_scheme(meta_scheme, target_scheme)` strictly checks exact string equality (`meta_scheme.strip().lower() == target_scheme.strip().lower()`), disabling alias expansion (e.g., `pm-kisan` will *not* match `pmkisan` or `pradhan mantri kisan`).
2. **Canonical Source Fallback in D3**: In `verity/verification/temporal.py`, disable fallback to `sources.csv` for chunks where date metadata is missing, testing whether the system can verify claims relying solely on in-chunk metadata.
3. **Fact Normalizer Bypass**: In D2 (`FactNormalizer`), disable normalization of Indian currency units (lakhs/crores) to test raw lexical number matching.

---

## 8. Required Index and Data Preparation Analysis

| Strategy | Feasibility | Scientific Validity | Confounding Risk | Recommendation |
|---|:---:|:---:|:---:|---|
| **Full Ingestion & FAISS Rebuild** (Raw Chunks) | Low | **INVALID** | **EXTREME**: Changes chunk boundaries, FAISS index vectors, and candidate retrieval top-K, confounding retrieval quality with verification logic. | **REJECT** |
| **Chunk Metadata Striping** (Post-hoc mutation of `chunks.json`) | Medium | Questionable | **HIGH**: Modifies the canonical frozen artifact `chunks.json` (SHA-256: `0015b12d...`), violating artifact integrity. | **REJECT** |
| **Runtime Interception / Filter Bypass** (Frozen FAISS & Chunks) | **High** | **VALID** | **ZERO**: Preserves identical vector index, identical chunk contents, and identical retrieval candidates. Isolates matching and decision logic. | **RECOMMENDED** |

**Conclusion**: Any ablation that requires rebuilding `faiss.index` or mutating `chunks.json` is strictly rejected. Only runtime evaluation bypassing of alias/fallback logic provides valid causal inference.

---

## 9. Controlled Evaluation Protocol (A4-R Specification)

If an A4 ablation is commissioned, it must follow this frozen protocol:

### Experimental Arms
- **Control Arm $A_0$**: Current production baseline (`enable_runtime_scheme_alias_normalization=True`).
  - Prediction Artifact: `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`
  - SHA-256: `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`
  - Baseline Accuracy: **61.00%**, Balanced Accuracy: **64.49%**, Weighted F1: **0.6277**.
- **Intervention Arm $A_4$**: Runtime scheme alias and metadata fallback disabled (`enable_runtime_scheme_alias_normalization=False`).

### Invariant Environment Controls
- **Benchmark**: Canonical 100-case DEV benchmark (`data/evaluation/benchmark_dataset.jsonl`, SHA-256: `2721e4c1...`).
- **Vector Store**: Canonical `faiss.index` (SHA-256: `d0e0fa59...`) and `chunks.json` (SHA-256: `0015b12d...`).
- **LLM Settings**: Canonical frozen Ollama configuration (`qwen2.5:14b-instruct`, temperature `0.0`, seed `42`).
- **TEST Partition**: Zero access.

---

## 10. Proposed Metrics and Diagnostic Indicators

The evaluation must track the canonical Verity AI evaluation battery:

1. **Primary Performance Metrics**:
   - Categorical Accuracy ($N=100$).
   - Balanced Accuracy (macro average of per-class recall across active classes).
   - 3-class Active Macro F1 (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`).
   - 6-class Macro F1 and Weighted F1.
2. **Statistical Significance**:
   - McNemar's exact test / two-tailed binomial test on discordant prediction pairs ($b$ vs $c$).
3. **Retrieval & Metadata Diagnostics**:
   - **Scheme Filter Pass-Through Rate**: Fraction of top-20 retrieved candidates passing the scheme filter with and without alias expansion.
   - **Candidate Pool Contamination**: Frequency with which chunks from unrelated schemes enter the active verification window when alias normalization is bypassed or expanded.
   - **Fallback Invocation Rate**: Number of cases requiring canonical `sources.csv` metadata lookups when chunk metadata is unparsed or partial.

---

## 11. Risks and Confounders

1. **High Confounder Risk from Ingestion Rebuilding**: As detailed in Section 7, attempting to ablate ingestion normalization destroys experimental comparability.
2. **Silent Failure Mode via Lexical Mismatch**: If alias normalization is disabled, claims referring to `"PM Kisan"` against guidelines labeled `"pm-kisan"` will instantly drop all relevant evidence to the secondary or rejected tier, causing an artificial collapse into `INSUFFICIENT_EVIDENCE`.
3. **Coupling between Scheme Filter and MMR Ranker**: In `retriever.py`, the scheme filter directly partitions the candidate pool before MMR diversification. Altering alias matching directly modifies the inputs to MMR, partially confounding verification accuracy with retrieval recall.

---

## 12. Audit Acceptance Criteria

Before any code modification or experimental execution for A4 can be approved, the following criteria must be satisfied:

- [x] **Criterion 1 (Implementation Mapping)**: All metadata normalization call sites, classes, and helper functions are located with verified file paths and line ranges.
- [x] **Criterion 2 (Data-Flow Integrity)**: Complete data flow from source documents to final decision is mapped and documented.
- [x] **Criterion 3 (Failure Modes Enumerated)**: Concrete edge cases (path collisions, alias over-matching, date parsing failures) are identified with supporting code paths.
- [x] **Criterion 4 (Confounder Elimination)**: Monolithic single-switch design is evaluated and explicitly rejected to protect the frozen vector store.
- [ ] **Criterion 5 (Modular Switch Implementation)**: A modular, runtime-only configuration switch (`enable_runtime_scheme_alias_normalization`) has been designed and reviewed. *(Pending implementation approval)*
- [ ] **Criterion 6 (Pre-Flight Dry Run)**: Synthetic assertion verifying that turning off alias expansion does not cause unhandled runtime exceptions. *(Pending implementation approval)*

---

## 13. Final Audit Verdict

$$\mathbf{VERDICT: \quad NOT\ READY}$$

### Architectural Justification:
1. **No Existing Configuration Switch**: There is currently no `enable_metadata_normalization` or `enable_runtime_scheme_alias_normalization` flag in `RetrievalConfig`, `EvaluationConfig`, or `verity/config.py`.
2. **Monolithic Design is Experimentally Invalid**: A single global metadata normalization switch conflates pre-computed ingestion artifacts with runtime inference and causes unhandled runtime crashes in date parsing.
3. **Prerequisite Architectural Refactoring Required**: Before execution, the team must decide whether to ablate **(a) Scheme Alias Resolution** specifically, or **(b) D3 Canonical Source Metadata Fallback**. These must be decoupled into independent experimental switches.

---

## 14. Exact Recommended Next Step

The recommended path forward is:
1. **Scope Refinement**: Refine Step 9.2.11.6 to target **A4.1: Runtime Scheme Alias Normalization Ablation** (isolating `_is_same_scheme` alias lookup in `EvidenceRetriever`).
2. **Implementation Protocol**: Prepare an implementation plan that introduces `enable_runtime_scheme_alias_normalization: bool = True` in `RetrievalConfig` and `EvaluationConfig`.
3. **Execution**: Execute the controlled 100-case DEV benchmark under frozen Arm $A_0$ vs Arm $A_{4.1}$, comparing against canonical baseline `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`.

