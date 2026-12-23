# Verity AI — Step 9.2.11.7: A4.1 Runtime Scheme Alias Normalization Architecture Audit

**Status:** COMPLETE  
**Audit Verdict:** `READY WITH LIMITATIONS — BENCHMARK PRE-NORMALIZATION CONSTRAINTS IDENTIFIED`  
**Author:** Senior Research Engineer & Independent Architecture Auditor  
**Date:** 2026-11-25  
**Audited Component:** Component A4.1 — Runtime Scheme Alias Normalization (`_is_same_scheme`)  
**Target Codebase:** `d:\Verity AI` (Git Commit: `52235185be18d29d3b8a7e695b819940ece29b38`)  
**Target Benchmark:** Canonical DEV Benchmark ($N = 100$ cases, SHA-256: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`)  

---

## 1. Executive Summary

Following the recommendations of the Step 9.2.11.6 Metadata Normalization Architecture Audit, this audit investigates the feasibility, mechanistic behavior, failure modes, and experimental isolation design for **Component A4.1: Runtime Scheme Alias Normalization**.

Component A4.1 is implemented as a static helper method inside the evidence retrieval engine:
```
verity/retrieval/retriever.py :: EvidenceRetriever._is_same_scheme(meta_scheme, target_scheme)
```
Lines 304–322.

### Key Audit Findings

1. **Surgical Localization**: Unlike ingestion-time metadata transformations that are permanently baked into `chunks.json` and `faiss.index`, runtime scheme alias normalization is completely decoupled from vector embeddings, chunk text, and index construction. It executes purely as a runtime candidate-filtering predicate inside `EvidenceRetriever._select_reference_date_aware()`.
2. **Clean Runtime Experimental Isolation**: A proposed runtime boolean configuration flag, `enable_runtime_scheme_alias_normalization: bool = True`, can cleanly isolate this component without rebuilding the FAISS index, modifying chunk files, altering temporal filtering, or touching downstream decision logic (D1–D8).
3. **The Benchmark Pre-Normalization Discovery**:
   - An empirical census of all $N = 100$ DEV cases in `data/evaluation/benchmark_dataset.jsonl` and all 1,114 chunks in `data/vector_store/chunks.json` reveals that the ground-truth benchmark metadata (`record.scheme`) has **already been pre-normalized** into the exact 5 canonical strings found in chunk metadata:
     * `'PM-KISAN'`
     * `'Ayushman Bharat PM-JAY'`
     * `'PM Awas Yojana Urban'`
     * `'PM Ujjwala Yojana'`
     * `'National Scholarship Portal - CSSS'`
   - Because `record.scheme` is identical to `chunk.metadata['scheme']`, every canonical same-scheme candidate satisfies the strict equality check `m == t` (line 310).
   - Consequently, in standard DEV benchmark evaluation where `record.scheme` is passed directly, **the alias dictionary in `_is_same_scheme()` is hit exactly 0 times across all 100 cases**.
   - If evaluated purely on the canonical DEV benchmark with ground-truth scheme injection, disabling the alias dictionary will produce **0 discordant cases, 0 rank changes, and an uninformative null result**.
4. **Where Alias Normalization Actually Drives Causal Impact**:
   - Alias normalization is critical in production APIs and ad-hoc user queries where schemes are supplied as acronyms or informal variants (e.g., `"PMAY-U"`, `"PM-JAY"`, `"PMUY"`, `"CSSS"`, `"PM Kisan"`). Without alias normalization, queries using acronyms fail to match canonical long-form chunk titles, causing all relevant guideline chunks to be relegated to the secondary candidate pool.
5. **Architectural Vulnerabilities in Current Matching**:
   - **Bidirectional Substring Matching (`m in t or t in m`)**: Poses cross-scheme collision risks for short or shared keywords (e.g., `"pm"`, `"urban"`, `"scholarship"`).
   - **Generic Aliases**: The alias `"ujjwala"` conflates *PM Ujjwala Yojana* (LPG cylinders under MoPNG) with the unrelated *Ujjawala Scheme* (anti-trafficking under MoWCD). The alias `"scholarship"` in CSSS conflates Central Sector Scholarship with other state/central scholarships.
6. **Readiness Verdict**: **`READY WITH LIMITATIONS`**. The runtime switch design is sound and ready for implementation, but the experimental protocol must incorporate an alias-stressing evaluation cohort (or acronym-based scheme passing) to observe the true causal effect of the feature.

---

## 2. Actual Implementation and Code References

### 2.1 Target Function: `_is_same_scheme`
- **File**: `verity/retrieval/retriever.py`
- **Lines**: 303–322
- **Signature**:
  ```python
  @staticmethod
  def _is_same_scheme(meta_scheme: str | None, target_scheme: str | None) -> bool:
      """Determine whether chunk metadata scheme matches the target query scheme."""
      if not meta_scheme or not target_scheme:
          return False
      m = meta_scheme.strip().lower()
      t = target_scheme.strip().lower()
      if m == t or m in t or t in m:
          return True
      aliases = {
          "pm-kisan": ["pm kisan", "pmkisan"],
          "pm-jay": ["pmjay", "ayushman bharat"],
          "pmay-u": ["pmayu", "pm awas yojana urban", "pm awas urban"],
          "pmuy": ["pm ujjwala", "ujjwala"],
          "csss": ["scholarship", "nsp"],
      }
      for key, syns in aliases.items():
          if (key in m or any(s in m for s in syns)) and (key in t or any(s in t for s in syns)):
              return True
      return False
  ```

### 2.2 Direct Call Sites of `_is_same_scheme`

| Caller Module | File Path | Line Range | Calling Context |
|---|---|---|---|
| `EvidenceRetriever._select_reference_date_aware` | `verity/retrieval/retriever.py` | L370–371 | Partitions raw ANN candidates into `primary_pool` (same scheme) and `secondary_pool` (cross-scheme). |
| `audit_step_9_2_11_4_3.py` | `scripts/audit_step_9_2_11_4_3.py` | L176, L266, L300, L310 | Independent audit script verifying scheme isolation purity and cross-scheme candidate leakage. |
| `run_step_9_2_11_4_2_a2_eval.py` | `scripts/run_step_9_2_11_4_2_a2_eval.py` | L244 | A2 experiment script computing cross-scheme candidate intrusion rates. |
| `test_a2_scheme_isolation.py` | `tests/test_a2_scheme_isolation.py` | L192–199 | Unit tests asserting alias recognition across PM-KISAN, PM-JAY, PMAY-U, PMUY, CSSS. |

### 2.3 Upstream and Downstream Propagation Stack

| Stage | Module & File | Line Range | Function & Metadata Role |
|---|---|---|---|
| **Benchmark Input** | `verity/evaluation/eval_runner.py` | L514, L528 | Extracts `scheme = record.scheme` from benchmark JSONL and passes to `service.verify_answer()`. |
| **Service Entry** | `verity/services/verification_service.py` | L326, L610–618 | `verify_answer()` forwards `scheme` into `self.evidence_retriever.retrieve_evidence()`. |
| **Query Formulation** | `verity/retrieval/retriever.py` | L196–227 | `RetrievalQueryBuilder.build()` normalizes regex scheme acronyms and prepends `{scheme}: ` if absent. |
| **Candidate Retrieval** | `verity/retrieval/retriever.py` | L527–539 | Fetches top-25 ANN raw matches, calls `_select_reference_date_aware()`. |
| **Pool Partitioning** | `verity/retrieval/retriever.py` | L368–374 | Determines `target_scheme` (passed scheme or top-1 match); partitions candidates via `_is_same_scheme`. |
| **Ranked Passage Packing**| `verity/retrieval/retriever.py` | L544–547 | Converts selected candidates to `EvidenceResult`, preserving `scheme` in frozen metadata. |
| **Downstream Verification**| `verity/claims/matcher.py`<br/>`verity/verification/final_decision.py` | L129, L141<br/>L37–45 | Passes `EvidenceResult` to C4 matching and D1–D8 evaluation. D8 uses scheme metadata for citations. |

---

## 3. Scheme Alias Data-Flow Diagram

```mermaid
flowchart TD
    subgraph Query_Ingress ["1. Query Ingress"]
        BENCH["Benchmark Record / User API Query<br/>(claim_text, scheme, reference_date)"]
    end

    subgraph Retrieval_Stage ["2. C3 Evidence Retrieval Pipeline"]
        BENCH -->|record.scheme| RETRIEVER["EvidenceRetriever.retrieve_evidence()"]
        ANN["FAISS Index Vector Search"] -->|Raw Top-25 Matches| CANDIDATES["raw_matches: Sequence[VectorSearchResult]"]
        
        RETRIEVER --> SELECT["_select_reference_date_aware()"]
        CANDIDATES --> SELECT

        SELECT --> TARGET_CHECK{"Is target_scheme specified?"}
        TARGET_CHECK -->|Yes| TS_EXP["target_scheme = scheme"]
        TARGET_CHECK -->|No| TS_INF["target_scheme = raw_matches[0].metadata['scheme']"]

        TS_EXP & TS_INF --> MATCH_CALL["_is_same_scheme(chunk_scheme, target_scheme)"]
        
        subgraph Matching_Logic ["3. _is_same_scheme Internal Decision Flow"]
            MATCH_CALL --> NULL_CHECK{"meta_scheme or target_scheme is None?"}
            NULL_CHECK -->|Yes| RET_FALSE["Return False (Secondary Pool)"]
            NULL_CHECK -->|No| EXACT_CHECK{"m == t ?"}
            EXACT_CHECK -->|Yes| RET_TRUE["Return True (Primary Pool)"]
            EXACT_CHECK -->|No| SUB_CHECK{"m in t or t in m ?"}
            SUB_CHECK -->|Yes| RET_TRUE
            SUB_CHECK -->|No| ALIAS_CHECK{"Shared alias group in aliases dict?"}
            ALIAS_CHECK -->|Yes| RET_TRUE
            ALIAS_CHECK -->|No| RET_FALSE
        end

        RET_TRUE --> PRIMARY["primary_pool (Same Scheme Candidates)"]
        RET_FALSE --> SECONDARY["secondary_pool (Cross-Scheme Candidates)"]

        PRIMARY --> PASS1["Passes 1 & 2: Select Applicable Same-Scheme Chunks"]
        PASS1 --> SLOTS{"Slots remaining < top_k?"}
        SLOTS -->|Yes| SECONDARY_PASS["Passes 3 & 4 / Secondary Pool Fallback"]
        SLOTS -->|No| DIVERSE["Source-Diversified Candidates"]
        SECONDARY_PASS --> DIVERSE
    end

    subgraph Verification_Stage ["4. Downstream Verification Pipeline"]
        DIVERSE --> C4["C4: Claim-Evidence Matcher"]
        C4 --> D1_D7["D1–D7: Verification Modules"]
        D1_D7 --> D8["D8: Evidence-Aware Decision Engine"]
        D8 --> VERDICT["Final Verification Verdict"]
    end
```

---

## 4. Current Matching Behavior

The matching logic in `_is_same_scheme()` operates in four prioritized tiers:

1. **Null / Falsy Guard (Lines 306–307)**:
   ```python
   if not meta_scheme or not target_scheme:
       return False
   ```
   If either scheme is `None`, empty string, or whitespace, the function returns `False`. In `_select_reference_date_aware()`, un-schemed chunks are sent to the secondary pool.
2. **Exact Canonical Match (Line 310)**:
   ```python
   m = meta_scheme.strip().lower()
   t = target_scheme.strip().lower()
   if m == t:
       return True
   ```
   Matches case-insensitively when trimmed strings are identical.
3. **Bidirectional Substring Match (Line 310)**:
   ```python
   if m in t or t in m:
       return True
   ```
   Matches if either trimmed string is a proper substring of the other (e.g., `"pm-jay"` in `"ayushman bharat pm-jay"`).
4. **Hardcoded Alias Dictionary Expansion (Lines 312–322)**:
   ```python
   aliases = {
       "pm-kisan": ["pm kisan", "pmkisan"],
       "pm-jay": ["pmjay", "ayushman bharat"],
       "pmay-u": ["pmayu", "pm awas yojana urban", "pm awas urban"],
       "pmuy": ["pm ujjwala", "ujjwala"],
       "csss": ["scholarship", "nsp"],
   }
   for key, syns in aliases.items():
       if (key in m or any(s in m for s in syns)) and (key in t or any(s in t for s in syns)):
           return True
   ```
   If both `m` and `t` match either the key or any synonym in the same alias entry, the pair is deemed a match.

---

## 5. Concrete Failure Modes and Vulnerability Analysis

### 5.1 Risk 1: Bidirectional Substring Matching (`m in t or t in m`)
- **Code Path**: `retriever.py`, Line 310.
- **Vulnerability**: Substring checks are length-agnostic and boundary-agnostic.
- **Observed Behavior**:
  - For canonical schemes, no pairwise substring collision occurs across the current 5 schemes (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`).
- **Failure Mode**:
  - If a caller supplies a short target query scheme such as `"pm"` or `"urban"`, `t in m` returns `True` for *every* scheme containing that word (`"pm"` matches all four PM schemes; `"urban"` matches `PM Awas Yojana Urban`).
  - If a related scheme is added (e.g. `"PM Awas Yojana"`), `t in m` matches `"PM Awas Yojana Urban"`, preventing distinction between national rural (PMAY-G) and urban (PMAY-U) schemes.

### 5.2 Risk 2: Overly Generic Aliases Admitting Cross-Scheme Evidence
- **Code Path**: `retriever.py`, Lines 316–317 (`pmuy`: `["ujjwala"]`, `csss`: `["scholarship", "nsp"]`).
- **Failure Mode (Ujjwala)**:
  - In Indian governance, there are two distinct national schemes colloquially termed "Ujjwala":
    1. *Pradhan Mantri Ujjwala Yojana (PMUY)*: Under Ministry of Petroleum & Natural Gas (LPG connections).
    2. *Ujjawala Scheme*: Under Ministry of Women & Child Development (comprehensive scheme for prevention of trafficking and rescue/rehabilitation).
  - Mapping the bare token `"ujjwala"` to `pmuy` causes any document or query referencing the anti-trafficking scheme to match PMUY guidelines.
- **Failure Mode (Scholarship / NSP)**:
  - Mapping `"scholarship"` to `csss` causes any query or candidate document referring to general scholarship schemes (e.g., Pre-Matric, Post-Matric SC/ST, Merit-cum-Means) to be classified as CSSS.

### 5.3 Risk 3: Hyphenation, Whitespace, and Spelling Punctuation
- **Code Path**: `retriever.py`, Lines 308–309.
- **Behavior**: Only `.strip()` and `.lower()` are applied. Internal punctuation is unnormalized.
- **Failure Mode**:
  - `"pm_kisan"` (with underscore) fails `m == t`, fails substring checks against `"pm-kisan"`, and fails the `aliases` table (which only contains `"pm kisan"` and `"pmkisan"`).
  - Redundant internal whitespace (e.g., `"pm  kisan"`) fails matching.

### 5.4 Risk 4: Missing or Unknown Scheme Metadata
- **Code Path**: `retriever.py`, Lines 306–307 and Line 368.
- **Observed Behavior**:
  - If `meta_scheme` is missing (`None`), `_is_same_scheme` returns `False`. The chunk is cleanly pushed to `secondary_pool`.
  - If `scheme` is not passed to `_select_reference_date_aware()`, line 368 infers `target_scheme = (raw_matches[0].metadata or {}).get("scheme")`.
  - **The Inferred Target Scheme Trap**: If the top vector match (`raw_matches[0]`) happens to be an erroneous cross-scheme chunk, that wrong scheme becomes `target_scheme`, and genuine scheme chunks are pushed into `secondary_pool`.

### 5.5 Risk 5: Candidate Ordering vs. Eligibility
- **Code Path**: `retriever.py`, Lines 416–462.
- **Behavior**: Scheme matching governs **coarse eligibility pool assignment**, not cosine similarity scoring.
- **Mechanics**:
  - Candidate similarity scores are never modified by `_is_same_scheme`.
  - However, candidates in `primary_pool` are selected in Passes 1 & 2 before any candidate in `secondary_pool` is considered. If `primary_pool` contains at least `top_k` applicable candidates, `secondary_pool` candidates have **zero probability of retrieval**, regardless of their cosine similarity.

---

## 6. Runtime-Only Isolation Design

To conduct a controlled ablation of Component A4.1 without contaminating the frozen environment, the intervention must be restricted to a runtime switch.

### 6.1 Switch Declaration: `enable_runtime_scheme_alias_normalization`
The switch must be declared across the configuration hierarchy:

1. **`verity/config.py`** in `RetrievalConfig`:
   ```python
   class RetrievalConfig(BaseModel):
       top_k: int = 20
       bm25_weight: float = 0.4
       dense_weight: float = 0.6
       enable_temporal_retrieval_filtering: bool = True
       enable_scheme_isolation: bool = True
       enable_runtime_scheme_alias_normalization: bool = True  # A4.1 Switch
   ```
2. **`verity/evaluation/eval_runner_schema.py`** in `EvaluationRunConfig`:
   ```python
   enable_runtime_scheme_alias_normalization: bool = Field(
       default=True,
       description="Whether to expand scheme aliases and substrings during retrieval scheme isolation. Defaults to True for reference A0.",
   )
   ```
3. **`verity/retrieval/retriever.py`** in `EvidenceRetriever.__init__`:
   ```python
   def __init__(
       self,
       ...,
       enable_scheme_isolation: bool = True,
       enable_runtime_scheme_alias_normalization: bool = True,
   ) -> None:
       ...
       self.enable_runtime_scheme_alias_normalization = enable_runtime_scheme_alias_normalization
   ```

### 6.2 Target Behavior When Switch is Disabled (Arm A4.1)

In `EvidenceRetriever._is_same_scheme`:
```python
@staticmethod
def _is_same_scheme(
    meta_scheme: str | None,
    target_scheme: str | None,
    enable_alias_normalization: bool = True,
) -> bool:
    """Determine whether chunk metadata scheme matches the target query scheme."""
    if not meta_scheme or not target_scheme:
        return False
    m = meta_scheme.strip().lower()
    t = target_scheme.strip().lower()
    
    # Base canonical check: exact case-insensitive equality
    if m == t:
        return True
        
    # When alias normalization is disabled, do NOT expand aliases or substrings
    if not enable_alias_normalization:
        return False
        
    # Fallback substring matching
    if m in t or t in m:
        return True
        
    # Alias dictionary expansion
    aliases = {
        "pm-kisan": ["pm kisan", "pmkisan"],
        "pm-jay": ["pmjay", "ayushman bharat"],
        "pmay-u": ["pmayu", "pm awas yojana urban", "pm awas urban"],
        "pmuy": ["pm ujjwala", "ujjwala"],
        "csss": ["scholarship", "nsp"],
    }
    for key, syns in aliases.items():
        if (key in m or any(s in m for s in syns)) and (key in t or any(s in t for s in syns)):
            return True
    return False
```

### 6.3 Environmental Invariance
When `enable_runtime_scheme_alias_normalization` is set to `False`:
- **Ingestion Output**: Untouched.
- **Chunk Text & Metadata**: Identical (`chunks.json` SHA-256: `0015b12d...`).
- **Vector Embeddings & FAISS Index**: Identical (`faiss.index` SHA-256: `d0e0fa59...`).
- **Temporal Retrieval Filtering**: Remains active and identical (`enable_temporal_retrieval_filtering=True`).
- **Exclusion Precedence (D.0)**: Remains active and identical (`enable_exclusion_precedence=True`).
- **Phase-Aware Contradictions (D4)**: Remains active and identical (`enable_phase_aware_contradiction_handling=True`).
- **Decision Engine (D8)**: Logic remains unchanged.
- **Separate Index / Snapshot Required**: **NO**. The ablation is purely an in-memory boolean dispatch.

---

## 7. Required Configuration and Fingerprint Changes

To maintain strict artifact provenance, `eval_runner.py` must record the active state of `enable_runtime_scheme_alias_normalization`:

1. **In `EvaluationRunner.get_configuration_fingerprint()`**:
   ```python
   fp["enable_runtime_scheme_alias_normalization"] = self.config.enable_runtime_scheme_alias_normalization
   ```
2. **In `semantic_fp` Hash Construction**:
   ```python
   if not self.config.enable_runtime_scheme_alias_normalization:
       semantic_fp["enable_runtime_scheme_alias_normalization"] = False
   ```
3. **Execution Fingerprint Divergence**:
   - Arm $A_0$ Reference Fingerprint: `ecc66bcea2705ef7`
   - Arm $A_{4.1}$ Ablation Fingerprint: Will produce a deterministic, distinct 16-character hexadecimal hash reflecting `enable_runtime_scheme_alias_normalization: False`.

---

## 8. Controlled Experimental Protocol

### 8.1 The Benchmark Pre-Normalization Dilemma
As discovered in Section 1 and verified empirically:
- In `data/evaluation/benchmark_dataset.jsonl`, all 100 DEV cases already contain pre-normalized canonical strings:
  `'PM-KISAN'`, `'Ayushman Bharat PM-JAY'`, `'PM Awas Yojana Urban'`, `'PM Ujjwala Yojana'`, `'National Scholarship Portal - CSSS'`.
- In `data/vector_store/chunks.json`, all 1,114 chunks contain the exact same 5 canonical strings.
- Because `m == t` handles all 100 cases, running Arm A0 vs Arm A4.1 on canonical DEV where `scheme = record.scheme` will yield:
  $$\Delta \text{Accuracy} = 0.00\,\text{pp}, \quad \Delta \text{F1} = 0.0000, \quad b = 0, \quad c = 0$$
- This would be a **degenerate null experiment** if interpreted as measuring the value of alias normalization.

### 8.2 Recommended Dual-Cohort Experimental Protocol

To rigorously evaluate Component A4.1, the evaluation must execute two complementary cohorts:

#### Cohort 1: Canonical Control Invariance Test ($N = 100$ DEV Cases)
- **Input**: Ground-truth `record.scheme` passed directly.
- **Objective**: Verify that disabling alias normalization introduces **zero regressions or side effects** on canonical, well-formed scheme queries.
- **Expected Outcome**: Exactly 0 discordant predictions ($b = 0, c = 0$).

#### Cohort 2: Acronym & Alias Ingress Stress Test ($N = 100$ Replayed DEV Queries)
- **Input**: Replay the 100 DEV cases where `scheme` is passed using colloquial acronyms:
  * `PM-KISAN` $\rightarrow$ `"PM Kisan"`
  * `Ayushman Bharat PM-JAY` $\rightarrow$ `"PM-JAY"`
  * `PM Awas Yojana Urban` $\rightarrow$ `"PMAY-U"`
  * `PM Ujjwala Yojana` $\rightarrow$ `"PMUY"`
  * `National Scholarship Portal - CSSS` $\rightarrow$ `"CSSS"`
- **Objective**: Measure the causal effect of alias normalization when real-world acronyms are supplied.
- **Arm A0**: Alias normalization enabled (`enable_runtime_scheme_alias_normalization=True`).
- **Arm A4.1**: Alias normalization disabled (`enable_runtime_scheme_alias_normalization=False`).
- **Expected Outcome**: Large drop in retrieval recall and verification accuracy in Arm A4.1 due to primary pool starvation.

---

## 9. Proposed Metrics and Diagnostics

The evaluation report must capture metrics at two distinct granularities:

### 9.1 Retrieval-Level Diagnostics
1. **Primary Pool Size ($\mu, \sigma$)**: Average number of candidates qualifying for `primary_pool` per claim.
2. **Secondary Pool Penetration Rate**: Percentage of top-5 retrieved evidence passages originating from `secondary_pool`.
3. **Cross-Scheme Contamination Count**: Number of retrieved passages belonging to a different scheme than the target query scheme.
4. **Retrieval Jaccard Overlap**: Mean candidate overlap between Arm A0 and Arm A4.1 top-5 retrieved evidence:
   $$J(A_0, A_{4.1}) = \frac{|E_{A0} \cap E_{A4.1}|}{|E_{A0} \cup E_{A4.1}|}$$

### 9.2 Verification-Level Decision Metrics
1. **Categorical Accuracy ($N = 100$)**: Proportion of predictions matching gold label.
2. **Balanced Accuracy**: Unweighted macro-average of recall across active classes.
3. **Macro F1 (Active 3-Class & Full 6-Class)**.
4. **Weighted F1**.
5. **Discordant Pair Analysis**:
   - $b$: Cases correct in $A_0$ but failing in $A_{4.1}$ (regressions).
   - $c$: Cases failing in $A_0$ but correct in $A_{4.1}$ (rescues).
   - Exact two-sided binomial test $p$-value.
6. **False `INSUFFICIENT_EVIDENCE` Shift**: Number of cases transitioning to `INSUFFICIENT_EVIDENCE` due to evidence pool starvation.

---

## 10. Required Unit and Pre-Flight Tests

Before executing any benchmark inference, the following unit test suite must be implemented in `tests/test_a4_1_scheme_alias.py`:

1. **`test_exact_canonical_match`**: Assert `_is_same_scheme("PM-KISAN", "PM-KISAN")` returns `True` under both enabled and disabled modes.
2. **`test_case_and_whitespace_insensitivity`**: Assert `_is_same_scheme("  pm-kisan  ", "PM-KISAN")` returns `True` under both modes.
3. **`test_acronym_expansion_enabled`**: Assert `"PMAY-U"` matches `"PM Awas Yojana Urban"`, `"PM-JAY"` matches `"Ayushman Bharat PM-JAY"`, `"PMUY"` matches `"PM Ujjwala Yojana"`, `"CSSS"` matches `"National Scholarship Portal - CSSS"` when enabled.
4. **`test_acronym_expansion_disabled`**: Assert `"PMAY-U"` returns `False` against `"PM Awas Yojana Urban"` when disabled.
5. **`test_substring_matching_disabled`**: Assert `"pm"` returns `False` against `"pm-kisan"` when disabled.
6. **`test_null_and_empty_handling`**: Assert `None`, `""`, and `"   "` safely return `False` without exceptions in both modes.
7. **`test_cross_scheme_rejection`**: Assert no two distinct schemes in the 5 canonical schemes return `True` against each other in either mode.
8. **`test_retriever_initialization_dispatch`**: Assert `EvidenceRetriever` correctly passes the configuration flag to `_select_reference_date_aware()`.

---

## 11. Risks and Confounders

1. **The Pre-Normalized Benchmark Confounder**: As detailed in Section 8, evaluating exclusively on canonical DEV with pre-normalized `record.scheme` will mask the effect of alias normalization completely.
2. **Query Prepending Confounder (`RetrievalQueryBuilder.build`)**:
   In `retriever.py` line 225, `build()` prepends `{scheme}: ` to claim text if the scheme is not mentioned in the claim. If `scheme` is passed as an alias (e.g., `PMAY-U`), `build()` prepends `"PMAY-U: "`, which alters dense embedding vector similarity independently of `_is_same_scheme()`.
3. **Secondary Pool Fallback Mechanism**:
   When `primary_pool` has fewer than `top_k` passages, the retriever falls back to `secondary_pool`. In a small corpus, secondary passages may still contain the correct document if cosine similarity is high, partially buffering against verification failure.

---

## 12. Final Audit Acceptance & Verdict

### Acceptance Checklist
- [x] **Criterion 1 (Code Path Exactness)**: Target function identified at `verity/retrieval/retriever.py`, lines 303–322.
- [x] **Criterion 2 (Behavioral Scope)**: Behavior when disabled is explicitly defined as strict equality `m == t`.
- [x] **Criterion 3 (Independent Controllability)**: Confirmed runtime-only switch can isolate behavior without touching index or chunk data.
- [x] **Criterion 4 (Index Invariance)**: Frozen FAISS index and `chunks.json` remain 100% invariant.
- [x] **Criterion 5 (Null & Malformed Safety)**: Confirmed deterministic `False` return on `None` or empty strings.
- [x] **Criterion 6 (Scientific Validity)**: Benchmark pre-normalization bias identified, and dual-cohort protocol formulated to prevent degenerate null evaluation.
- [x] **Criterion 7 (Fingerprint Specifications)**: Configuration fingerprint modifications detailed.

$$\mathbf{VERDICT: \quad READY\ WITH\ LIMITATIONS}$$

### Limitations Summary:
1. **Configuration Switch Must Be Added**: The flag `enable_runtime_scheme_alias_normalization` must be introduced into `RetrievalConfig`, `EvaluationRunConfig`, and `EvidenceRetriever`.
2. **Dual-Cohort Protocol Required**: The evaluation must acknowledge that canonical DEV evaluation will show 0 impact due to benchmark pre-normalization; the causal efficacy of alias normalization must be demonstrated via an acronym-stressing evaluation cohort.

---

## 13. Exact Recommended Next Step

1. **Proceed to Step 9.2.11.7.2: Implementation of A4.1 Configuration Switch & Unit Verification**:
   - Implement `enable_runtime_scheme_alias_normalization: bool = True` in `RetrievalConfig`, `EvaluationRunConfig`, `EvidenceRetriever`, and `_is_same_scheme()`.
   - Update `eval_runner.py` configuration fingerprinting.
   - Execute the unit test suite `tests/test_a4_1_scheme_alias.py`.
2. **Execute Controlled Ablation Replay**:
   - Run Control Arm $A_0$ vs Ablation Arm $A_{4.1}$ under the dual-cohort protocol.

