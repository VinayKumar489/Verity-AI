# Verity AI — Step 9.2.9.1: Final Semantic Audit & Boundary Verification Report

**Audit Date**: 2026-11-09  
**Status**: COMPLETE — ALL AUDIT CRITERIA MET  
**Baseline Profile**: Ollama `qwen3:4b-instruct-2507-q4_K_M` | Top-5 Evidence | Full Schema (`330fa2f28970d526`)  
**Experimental Profile**: Ollama `qwen3:4b-instruct-2507-q4_K_M` | Top-3 Evidence | Compact Schema (`d3b78dd9f2b7bb31`)  
**Suite Test Results**: 1,079 passed, 3 skipped, 0 failed across full test suite  

---

## 1. Executive Summary

This audit examined the C4 Claim-Evidence Matching optimization and `CompactSchemaAdapter` implementation prior to authorizing the Top-3 experimental pilot on local Ollama inference. 

Particular attention was directed to:
1. **Strict versus Inclusive Percentile Boundaries**: Auditing whether mapping `Above 80th percentile (> 80)` vs `At least 80th percentile (>= 80)` to `CONTRADICTS` was logically justified.
2. **Reconstruction Integrity of `CompactSchemaAdapter`**: Ensuring `matched_details`, `missing_details`, and `conflicting_details` are deterministically derived from extracted facts without hallucinating support or distorting downstream `EvidenceRanker` utility scores.
3. **Regression Test Coverage & Fingerprint Isolation**: Verifying all 4 established semantic rules across 17 dedicated optimization tests and the full 1,079-test suite.

**Key Finding**:
The initial prototype incorrectly mapped strict-vs-inclusive boundary discrepancies to `CONTRADICTS`. An evidence statement establishing a weaker inclusive condition (`>= 80`) does **not** refute a claim specifying a strict condition (`> 80`); candidates strictly above the 80th percentile satisfy the `>= 80` rule. The evidence is partially supportive but insufficient to establish the strict exclusion of the boundary itself. 

The implementation in `verity/claims/matcher.py` has been updated to classify such boundary distinctions as **`PARTIALLY_SUPPORTS`**, aligning strictly with the four established semantic rules.

---

## 2. Investigation of Issue 1: Boundary Semantics

### The Flawed Assumption in Initial Prototype
In `CompactSchemaAdapter.adapt()`, any non-zero count of deterministic `MISMATCH` from `ConsistencyChecker` initially triggered an unconditional override to `CONTRADICTS`:
```python
elif final_rel in (MatchRelationship.SUPPORTS, MatchRelationship.PARTIALLY_SUPPORTS) and cons_res.mismatched_count > 0:
    final_rel = MatchRelationship.CONTRADICTS
```
When evaluating:
- **Claim**: *"Students must be above the 80th percentile."* (`BoundaryOperator.ABOVE`, `> 80`)
- **Evidence**: *"Students must be at least the 80th percentile in the examination."* (`BoundaryOperator.AT_LEAST`, `>= 80`)

`ConsistencyChecker` flags `ComparisonStatus.MISMATCH` with explanation:
> *"Boundary operator conflict: claim specifies ABOVE (> 80), but evidence specifies AT_LEAST (>= 80). At cutoff 80th percentile, strict (> 80) versus inclusive (>= 80) boundary conditions differ."*

Mapping this directly to `CONTRADICTS` is an error:
1. Genuine contradictions require mutually exclusive criteria (e.g. 80th vs 50th percentile), opposite tails (Top 20% vs Bottom 20%), conflicting streams (Science vs Commerce), or opposite policy polarities.
2. An evidence rule allowing candidates with $\ge 80$ directly admits students with $> 80$. It does not refute or disqualify them.
3. The discrepancy is purely that the evidence admits the boundary point ($80.0$), whereas the claim strictly excludes it. Thus, the evidence partially supports the claim, but differs on boundary qualification.

### Alignment with the 4 Established Verification Rules

| Rule | Description | Implementation Handling in `CompactSchemaAdapter` | Relationship Output |
| :--- | :--- | :--- | :--- |
| **Rule 1** | Top $X\%$ vs Above $(100 - X)$ percentile cutoff | Complementary quantile equivalence verified by comparator. Reconciles model false contradictions. | **`SUPPORTS`** |
| **Rule 2** | Top $X\%$ vs At least $(100 - X)$ cutoff | Boundary tie ambiguity flagged by comparator (`AMBIGUOUS`). Demotes false `SUPPORTS`. | **`PARTIALLY_SUPPORTS`** |
| **Rule 3** | Strict ($>$, $<$) vs Inclusive ($\ge$, $\le$) operators | Boundary distinction preserved without treating as outright contradiction. Cutoff agreement added to `matched_details`; operator distinction recorded in `missing_details`. | **`PARTIALLY_SUPPORTS`** |
| **Rule 4** | Opposite tails (Top vs Bottom) or Different populations (Science vs Commerce) | Hard factual contradiction verified by comparator (`genuine_conflicts`). Strictly overrides to `CONTRADICTS`. | **`CONTRADICTS`** |

---

## 3. Investigation of Issue 2: `CompactSchemaAdapter` Reconstruction Integrity

In compact schema mode, the LLM outputs only `relationship`, `confidence`, and `rationale`. `CompactSchemaAdapter` deterministically reconstructs `matched_details`, `conflicting_details`, and `missing_details` from `check_consistency(claim, evidence)`.

### Surgical Detail Population Strategy
1. **`matches` (ComparisonStatus.MATCH)**:
   - Populates `matched_details`: `f"{comp.comparison_type}: {comp.explanation}"`
2. **`strict_inclusive_mismatches` (Strict vs. Inclusive on identical cutoff/population/tail)**:
   - Populates `matched_details`: `f"{comp.comparison_type} Cutoff: Cutoff threshold at {cv:g}th percentile agrees"`
   - Populates `missing_details`: `f"{comp.comparison_type} Boundary Qualification: Claim specifies {c_op}, but evidence specifies {e_op}"`
   - Leaves `conflicting_details` empty so downstream stages do not interpret the match as an outright refutation.
3. **`genuine_conflicts` (Opposite tails, population conflicts, disparate numbers, polarity negations)**:
   - Populates `conflicting_details`: `f"{comp.comparison_type} Conflict: {comp.explanation}"`
4. **`ambiguous_comparisons` (Boundary ties, approximate percentiles)**:
   - Populates `missing_details`: `f"{comp.comparison_type} Ambiguity: {comp.explanation}"`
5. **`missing_comparisons` (Claim facts absent in evidence)**:
   - Populates `missing_details`: `f"Unaddressed fact: {claim_repr}"`

### Verification of Downstream `EvidenceRanker` Behavior
In `EvidenceRanker._compute_score_and_reasons`:
- For **`PARTIALLY_SUPPORTS`**:
  $$\text{s\_detail} = \max(0.0, \min(1.0, 0.40 + \text{matched\_count} \times 0.20 - \text{missing\_count} \times 0.15))$$
- With 1 matched cutoff and 1 boundary qualification detail:
  $$\text{s\_detail} = 0.40 + 0.20 - 0.15 = 0.45$$
- The composite ranking score is cleanly bounded in $[0.0, 1.0]$ (e.g. $0.40 - 0.75$), without NaN, score deflation, or ranking inversion.

---

## 4. Verification Test Matrix

All 8 targeted test cases specified in the audit directive were verified in [`tests/test_c4_optimization_profile.py`](file:///d:/Verity%20AI/tests/test_c4_optimization_profile.py):

| Test Case | Description | Expected Status | Result |
| :--- | :--- | :--- | :--- |
| **Case 1** | Above 80 vs. At least 80 (Demotes false `SUPPORTS`) | `PARTIALLY_SUPPORTS` | **PASS** |
| **Case 1b**| Above 80 vs. At least 80 (Reconciles false `CONTRADICTS`) | `PARTIALLY_SUPPORTS` | **PASS** |
| **Case 2** | Top 20% vs. Above 80th percentile (Reconciles false `CONTRADICTS`) | `SUPPORTS` | **PASS** |
| **Case 3** | Top 20% vs. At least 80th percentile (Boundary tie ambiguity) | `PARTIALLY_SUPPORTS` | **PASS** |
| **Case 4** | Opposite tails: Top 20% vs. Bottom 20% | `CONTRADICTS` | **PASS** |
| **Case 5** | Conflicting streams: Science vs. Commerce | `CONTRADICTS` | **PASS** |
| **Case 6** | Ambiguous comparison: Approximately 80th vs. Above 80th | `PARTIALLY_SUPPORTS` | **PASS** |
| **Case 7** | Detail reconstruction: Provenance strictly from extracted facts | Verified non-empty & typed | **PASS** |
| **Case 8** | Ranking score preservation: `EvidenceRanker` utility score | Valid score, no drift | **PASS** |

### Test Suite Execution Summary
- `tests/test_c4_optimization_profile.py`: **17 passed**
- `tests/test_semantic_numerical_equivalence.py`: **32 passed**
- Full project test suite: **1,079 passed, 3 skipped, 0 failed in 64.33s**

---

## 5. Experiment Isolation & Integrity Verification

1. **Benchmark Ground-Truth Dataset**:
   - Path: `data/evaluation/benchmark_dataset.jsonl`
   - Checksum: `2721e4c1d37ed9de` (**Verified Intact**)
2. **Canonical Groq Benchmark**:
   - Path: `data/evaluation/results/eval_dev_canonical_groq_20261108.jsonl`
   - Record count: 9 records (**Verified Intact**)
3. **Ollama Baseline Pilot**:
   - Path: `data/evaluation/results/eval_dev_ollama_pilot_20261108.jsonl`
   - Record count: 5 records (**Verified Intact**)
4. **Configuration Fingerprints**:
   - **Baseline Top-5 Fingerprint**: `330fa2f28970d526` (**Preserved Unchanged**)
   - **Experimental Top-3 Fingerprint**: `d3b78dd9f2b7bb31` (**Distinct & Enforced**)

---

## 6. Audit Recommendation

**Decision**: **GO**

The semantic boundary distinction is fully reconciled, mathematically sound, and rigorously verified. The experimental Top-3 profile (`d3b78dd9f2b7bb31`) is safe to execute on local Ollama inference under a separate output file without risking regression to the baseline or production pipeline.

