# Verity AI — Step 9.2.6.4: Boundary Semantics and Numerical Verification Audit Report

**Date:** 2026-11-08  
**Scope:** Comprehensive technical audit and refinement of numerical and percentile boundary semantics in Verity AI's C4 Claim-Evidence Matching and D2 Numerical Consistency Verification.  
**Report Location:** `docs/evaluation/STEP_9_2_6_4_BOUNDARY_SEMANTICS_AUDIT.md`  
**Git Working Tree:** `master`

---

## 1. Executive Summary

In Step 9.2.6.3, complementary percentile equivalence was introduced to resolve a universal LLM lexical blindspot where both Groq and Ollama falsely classified *"Top 20th percentile list"* as contradicting *"above the 80th percentile"*. While that change correctly enabled recognition of complementary percentiles ($100 - X$), the informal specification stated:
$$\text{Above } C \equiv \text{At least } C \equiv \ge C$$

This equivalence is **mathematically incorrect**:
- $\text{Above } C$ denotes strict inequality: $x > C$.
- $\text{At least } C$ denotes inclusive inequality: $x \ge C$.
- At the exact boundary point $x = C$, the truth values differ: $C \notin \{x : x > C\}$, but $C \in \{x : x \ge C\}$.

Step 9.2.6.4 audits this boundary condition, formalizes strict versus inclusive boundary operators across extraction, normalization, and consistency checking, and explicitly separates **strict mathematical verification** from **administrative policy equivalence**.

### Key Outcomes:
1. **Boundary Operator Architecture:** Added a formal `BoundaryOperator` enum (`ABOVE`, `AT_LEAST`, `BELOW`, `AT_MOST`, `EXACTLY`, `APPROXIMATELY`, `TOP_COHORT`, `BOTTOM_COHORT`) to [`verity/verification/fact_extractor.py`](file:///D:/Verity%20AI/verity/verification/fact_extractor.py).
2. **Non-Collapsing Normalization:** Updated [`verity/verification/fact_normalizer.py`](file:///D:/Verity%20AI/verity/verification/fact_normalizer.py) to preserve `boundary_operator` alongside `normalized_boundary_operator` and `normalized_cutoff`, ensuring strict ($>$) and inclusive ($\ge$) constraints are never conflated.
3. **Rigorous Consistency Comparison:** Updated [`verity/verification/consistency.py`](file:///D:/Verity%20AI/verity/verification/consistency.py) `_compare_percentile()` to evaluate:
   - Strict vs inclusive boundary mismatches ($> C$ vs $\ge C \implies \text{MISMATCH}$).
   - Reference population and stream conflicts (Science vs Commerce $\implies \text{MISMATCH}$).
   - Quantile cohort vs threshold tie ambiguity (Top $20\%$ vs $\ge 80 \implies \text{AMBIGUOUS}$).
   - Quantile cohort administrative equivalence (Top $20\%$ vs $> 80 \implies \text{MATCH}$ under continuous distribution and scheme guidelines).
   - Approximate relation guarding ($\approx C$ vs $= C \implies \text{AMBIGUOUS}$).
4. **Orthogonal Exclusion Guard Verification:** Verified that unrelated financial exclusions do not contradict academic eligibility claims, while directly relevant financial exclusion clauses strictly trigger `ComparisonStatus.MISMATCH` when the claim explicitly addresses that condition.
5. **Deterministic Test Verification:** Added 12 new deterministic test cases to [`tests/test_semantic_numerical_equivalence.py`](file:///D:/Verity%20AI/tests/test_semantic_numerical_equivalence.py) (32 total, all passing). The full repository test suite completed with **1,047 passed, 3 skipped, 0 failed in 37.17s**.

---

## 2. Root Cause Analysis of Boundary Conflation

### 2.1 The Mathematical Defect

In standard mathematical analysis:
- Let $S_{\text{strict}} = \{x \in \mathbb{R} : x > C\}$
- Let $S_{\text{inclusive}} = \{x \in \mathbb{R} : x \ge C\}$

The symmetric difference is non-empty:
$$S_{\text{inclusive}} \setminus S_{\text{strict}} = \{C\} \ne \emptyset$$

In a continuous probability distribution where $\mathbb{P}(X = C) = 0$, the measure of the boundary is zero. However, in **discrete examination distributions** with finite cohorts of candidates (e.g. state education boards with thousands of students scoring identical marks at integer boundaries), the number of candidates with score $x = C$ is strictly positive ($N_C > 0$).

Therefore:
- A rule stating *"students above the 80th percentile"* excludes candidates with score exactly equal to the 80th percentile.
- A rule stating *"students at least the 80th percentile"* includes candidates with score equal to the 80th percentile.
- Treating $\text{Above } C$ and $\text{At least } C$ as identical canonical representations loses the ability to detect boundary condition discrepancies.

### 2.2 Extraction and Normalization Flaws in Step 9.2.6.3

Auditing the Step 9.2.6.3 implementation revealed two specific defects:
1. `_PERCENTILE_ABOVE_PREFIX_RE` matched both `"above"` and `"at least"`, but unconditionally assigned `"direction": "ABOVE"`.
2. `FactNormalizer._normalize_percentile()` mapped any direction in `("ABOVE", "GREATER")` to `normalized_direction = "ABOVE"`, discarding whether the text was strict or inclusive.
3. As a result, `_compare_percentile()` saw identical cutoffs ($80.0$) and identical directions (`ABOVE`), incorrectly declaring `ComparisonStatus.MATCH` for $> 80$ vs $\ge 80$.

---

## 3. Mathematical & Boundary Semantics Specification

To resolve this defect, Verity AI now specifies and preserves 8 explicit relational boundary operators:

### 3.1 Relational Boundary Operators

| Operator | Mathematical Symbol | English Surface Forms | Boundary Semantics |
|---|---|---|---|
| `ABOVE` | $>$ | `above`, `over`, `greater than`, `exceeding` | Strictly greater than cutoff $C$; excludes $C$ |
| `AT_LEAST` | $\ge$ | `at least`, `minimum of`, `or above`, `and above`, `or more` | Greater than or equal to cutoff $C$; includes $C$ |
| `BELOW` | $<$ | `below`, `under`, `less than`, `fewer than` | Strictly less than cutoff $C$; excludes $C$ |
| `AT_MOST` | $\le$ | `at most`, `maximum of`, `or below`, `and below`, `or less` | Less than or equal to cutoff $C$; includes $C$ |
| `EXACTLY` | $=$ | `exactly`, `equal to`, standalone percentile rank | Exact equality with cutoff $C$ |
| `APPROXIMATELY` | $\approx$ | `approximately`, `about`, `around`, `roughly`, `nearly` | Approximate relation; not equated to exact equality |
| `TOP_COHORT` | $Q_{\text{top}}(X\%)$ | `Top X%`, `Top Xth percentile list`, `upper X%` | Upper quantile cohort of size $X\%$ |
| `BOTTOM_COHORT` | $Q_{\text{bottom}}(X\%)$ | `Bottom X%`, `Bottom Xth percentile list`, `lower X%` | Lower quantile cohort of size $X\%$ |

### 3.2 Quantile Cohort Transformations and Discrete Boundary Ties

When converting between a quantile cohort (e.g. Top $X\%$) and a cutoff threshold ($C = 100 - X$):

1. **Continuous / No-Tie Assumption:**
   In continuous distributions or under standard rank definitions:
   $$\text{Top } X\% \iff \text{Percentile Rank } P(x) > (100 - X)$$
   *(e.g., the top 20% of scores occupy strictly above the 80th percentile).*

2. **Discrete Score Distributions with Ties:**
   If multiple candidates tie at the exact score corresponding to the $(100 - X)\text{th}$ percentile cutoff:
   - Under strict $> C$, tied candidates at $C$ are excluded (cohort size $\le X\%$).
   - Under inclusive $\ge C$, all tied candidates at $C$ are included (cohort size may exceed $X\%$).
   - Therefore, without an explicit tie-breaking convention in the policy text, comparing a quantile cohort ($\text{Top } X\%$) against an inclusive boundary ($\ge C$) is **ambiguous** regarding boundary candidates.

3. **Administrative Policy Interpretation:**
   In administrative scheme guidelines (e.g. CSSS Frequently Asked Questions):
   - Page 1 states: *"Students who are above 80th percentile of successful candidates..."*
   - Page 3 states: *"Students who are in the Top 20th percentile list..."*
   Government drafters use these two phrasings interchangeably to describe the qualifying merit cohort. Therefore, in scheme qualifying guidelines, $\text{Top } 20\%$ is administratively equivalent to the $> 80\text{th percentile}$ cutoff.

---

## 4. Implementation Changes

### 4.1 Fact Extractor (`verity/verification/fact_extractor.py`)

1. **`BoundaryOperator` Enum:**
   Added formal enumeration capturing all 8 boundary operators.
2. **Regex Discrimination:**
   - Separated strict prefixes (`above`, `over`, `greater than`, `exceeding`) $\to$ `BoundaryOperator.ABOVE`.
   - Separated inclusive prefixes (`at least`, `minimum of`) $\to$ `BoundaryOperator.AT_LEAST`.
   - Expanded suffix regex to include `or more` $\to$ `BoundaryOperator.AT_LEAST`.
   - Separated strict lower prefixes (`below`, `under`, `less than`) $\to$ `BoundaryOperator.BELOW`.
   - Added inclusive lower prefixes (`at most`, `maximum of`) and suffixes (`or below`, `or less`) $\to$ `BoundaryOperator.AT_MOST`.
   - Added `_PERCENTILE_APPROX_RE` $\to$ `BoundaryOperator.APPROXIMATELY`.
3. **Cohort Context Extraction (`_detect_cohort_attributes`):**
   Scans surrounding context for reference population stream (`science`, `commerce`, `humanities`, `arts`, `vocational`) and examination level (`class xii`, `10+2`, `class x`).
4. **Metadata Preservation:**
   Propagates `boundary_operator`, `stream`, and `examination` into `Fact.metadata`.

### 4.2 Fact Normalizer (`verity/verification/fact_normalizer.py`)

Updated `_normalize_percentile()`:
- Derives `normalized_op`:
  - `TOP_COHORT` $\to$ cutoff $100 - X$, direction `ABOVE`, operator `TOP_COHORT`.
  - `BOTTOM_COHORT` $\to$ cutoff $X$, direction `BELOW`, operator `BOTTOM_COHORT`.
  - `ABOVE` $\to$ cutoff $X$, direction `ABOVE`, operator `ABOVE`.
  - `AT_LEAST` $\to$ cutoff $X$, direction `ABOVE`, operator `AT_LEAST`.
  - `BELOW` $\to$ cutoff $X$, direction `BELOW`, operator `BELOW`.
  - `AT_MOST` $\to$ cutoff $X$, direction `BELOW`, operator `AT_MOST`.
  - `APPROXIMATELY` $\to$ cutoff $X$, direction `APPROXIMATE`, operator `APPROXIMATELY`.
  - `EXACTLY` $\to$ cutoff $X$, direction `EXACT`, operator `EXACTLY`.
- Stores `normalized_boundary_operator` and `normalized_cutoff` in `metadata`.

### 4.3 Consistency Checker (`verity/verification/consistency.py`)

Restructured `_compare_percentile()` into a 4-stage decision tree:
1. **Reference Population Check:** Mismatched streams (e.g. Science vs Commerce) return `ComparisonStatus.MISMATCH`.
2. **Tail / Direction Check:** Opposing tails (upper vs lower) return `ComparisonStatus.MISMATCH`.
3. **Cutoff Threshold Check:** Different numerical cutoffs ($|cv - ev| > 0.1$) return `ComparisonStatus.MISMATCH`.
4. **Boundary Operator Evaluation (Equal Cutoffs):**
   - Identical operators $\implies `ComparisonStatus.MATCH`.
   - Approximate relation vs exact/inequality $\implies `ComparisonStatus.AMBIGUOUS`.
   - Top cohort vs `ABOVE` ($>$) $\implies `ComparisonStatus.MATCH` (standard quantile mapping & administrative synonym).
   - Top cohort vs `AT_LEAST` ($\ge$) $\implies `ComparisonStatus.AMBIGUOUS` (discrete boundary tie ambiguity).
   - Strict vs inclusive mismatch (`ABOVE` vs `AT_LEAST`, `BELOW` vs `AT_MOST`) $\implies `ComparisonStatus.MISMATCH`.
   - Exact vs inequality mismatch (`EXACTLY` vs `ABOVE`/`AT_LEAST`) $\implies `ComparisonStatus.MISMATCH`.

### 4.4 Claim-Evidence Matcher (`verity/claims/matcher.py`)

Updated `_MATCHER_SYSTEM_INSTRUCTION`:
- Clarified that strict inequalities ($>$) and inclusive inequalities ($\ge$) differ at the boundary value $C$.
- Explained that while administrative guidelines often designate the same qualifying cohort using complementary percentiles, boundary candidates require precise evaluation.

---

## 5. Review of Orthogonal Exclusion Handling (Task 4)

We conducted a dedicated audit of D2's polarity guard in `_compare_polarity()` to verify two critical properties:

### 5.1 Property A: Unrelated Financial Exclusions Do Not Refute Academic Claims
- **Claim:** *"To be eligible for CSSS, a student must be above the 80th percentile in Class XII."*
- **Evidence:** *"Students whose parental income exceeds 4.5 lakh per annum are not eligible."*
- **Execution:**
  - `has_exclusion_in_e`: `True` (contains keyword `"income"`).
  - `has_exclusion_in_c`: `False` (claim does not mention financial criteria).
  - Condition `has_exclusion_in_e and not has_exclusion_in_c` evaluates to `True`.
- **Verdict:** Returns `ComparisonStatus.AMBIGUOUS` with explanation:
  > *"Evidence negation 'not eligible' applies to specific condition (income) not addressed in the claim; cannot determine direct polarity conflict."*
- **Result:** **PASSED**. No false polarity mismatch is triggered.

### 5.2 Property B: Relevant Financial Exclusions Trigger True Polarity Mismatch
- **Claim:** *"Students whose parental income exceeds Rs 4.5 lakh are eligible for the scholarship."*
- **Evidence:** *"Students whose parental income exceeds Rs 4.5 lakh are not eligible."*
- **Execution:**
  - `has_exclusion_in_e`: `True` (contains `"income"`).
  - `has_exclusion_in_c`: `True` (contains `"income"`).
  - Condition `has_exclusion_in_e and not has_exclusion_in_c` evaluates to `False`.
  - Claim polarity `cp = True`, evidence polarity `ep = False`.
- **Verdict:** Returns `ComparisonStatus.MISMATCH` with explanation:
  > *"Polarity conflict for 'eligible': claim states 'eligible' (polarity=True), but evidence states 'not eligible' (polarity=False)."*
- **Result:** **PASSED**. Direct contradiction is accurately detected.

---

## 6. Deterministic Test Results (Task 3)

We implemented 12 deterministic test cases in `TestBoundarySemanticsAndNumericalVerification` in [`tests/test_semantic_numerical_equivalence.py`](file:///D:/Verity%20AI/tests/test_semantic_numerical_equivalence.py):

| Test Case | Claim Formulation | Evidence Formulation | Expected Status | Actual Status | Rationale |
|---|---|---|---|---|---|
| **1. Strict vs Inclusive (Above vs At Least)** | *"above the 80th percentile"* | *"at least the 80th percentile"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Strict ($> 80$) vs inclusive ($\ge 80$) boundary discrepancy |
| **2. Strict vs Strict (Above vs Above)** | *"above the 80th percentile"* | *"above the 80th percentile"* | `MATCH` | **PASSED (`MATCH`)** | Identical boundary operator ($> 80$ vs $> 80$) |
| **3. Inclusive vs Inclusive (At Least vs Or Above)** | *"at least the 80th percentile"* | *"80th percentile or above"* | `MATCH` | **PASSED (`MATCH`)** | Identical boundary operator ($\ge 80$ vs $\ge 80$) |
| **4. Strict vs Inclusive Lower (Below vs At Most)** | *"below the 20th percentile"* | *"at most the 20th percentile"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Strict ($< 20$) vs inclusive ($\le 20$) boundary discrepancy |
| **5. Top Cohort vs Above Cutoff** | *"top 20% of candidates"* | *"above the 80th percentile"* | `MATCH` | **PASSED (`MATCH`)** | Quantile cohort maps to $> 80$ under continuous/admin convention |
| **6. Top Cohort vs At Least Cutoff** | *"top 20% of candidates"* | *"at least the 80th percentile"* | `AMBIGUOUS` | **PASSED (`AMBIGUOUS`)** | Boundary tie ambiguity in discrete distribution |
| **7. Opposite Tails (Top vs Bottom)** | *"top 20% of students"* | *"bottom 20% of students"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Upper tail vs lower tail contradiction |
| **8. Percentage Marks vs Percentile Rank** | *"80% marks in exam"* | *"above 80th percentile"* | Incompatible | **PASSED (No Match)** | `PERCENTAGE` and `PERCENTILE` are disjoint fact types |
| **9. Reference Population Mismatch** | *"above 80th percentile in Science"* | *"above 80th percentile in Commerce"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Conflicting streams in reference population |
| **10. Equal Cutoff Different Operators** | *"at the 80th percentile"* (Exact) | *"above the 80th percentile"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Exact ($= 80$) vs inequality ($> 80$) conflict |
| **11. Approximate Relation** | *"approximately the 80th percentile"* | *"above the 80th percentile"* | `AMBIGUOUS` | **PASSED (`AMBIGUOUS`)** | Approximate expression cannot equate to strict boundary |
| **12. Relevant Financial Exclusion** | *"income exceeds 4.5 lakh are eligible"* | *"income exceeds 4.5 lakh are not eligible"* | `MISMATCH` | **PASSED (`MISMATCH`)** | Directly relevant polarity contradiction detected |

### Test Suite Execution:
```powershell
python -m pytest tests/test_semantic_numerical_equivalence.py -v
```
**Result:** **32 passed, 0 failed in 0.71s**.

---

## 7. Full Regression Testing (Task 5)

To ensure zero regressions across the codebase, the entire test suite was executed:

```powershell
python -m pytest tests/ -q
```

### Result:
```text
1047 passed, 3 skipped, 1 warning in 37.17s
```

- **Collected Items:** 1,050
- **Passed:** 1,047
- **Skipped:** 3 (embedder live download, NLI live download, Tavily external API)
- **Failed:** 0
- **Errors:** 0

All core verification modules passed cleanly:
- `test_consistency.py`: All standard currency, date, duration, quantity, polarity tests passed.
- `test_fact_extractor.py`: All 31 fact extraction unit tests passed.
- `test_fact_normalizer.py`: All 22 fact normalization unit tests passed.
- `test_final_decision.py`: All 23 D8 decision engine unit tests passed.
- `test_contradiction.py`: All 19 cross-evidence contradiction unit tests passed.
- `test_semantic_numerical_equivalence.py`: All 32 boundary and equivalence tests passed.

---

## 8. Limitations & Administrative Assumptions

1. **Informal Drafting in Government Schemes:** Official scheme documents frequently use colloquial language where drafters write *"above 80th percentile"* but administrative portal software implements $\ge 80$. Verity AI provides transparency by flagging strict vs inclusive discrepancies while recognizing administrative cohort equivalence for Top $X\%$ qualifying lists.
2. **Discrete Score Ties:** Without access to raw examination microdata or portal source code, whether candidate ties at the 80th percentile score are broken by age, application date, or admitted in full is unknowable from policy text alone. The system correctly labels these as `AMBIGUOUS` rather than asserting false certainty.
3. **Preservation of Benchmark Labels:** Gold benchmark labels in `data/evaluation/benchmark_dataset.jsonl` and existing result files (`eval_dev_full_20261108_141100.jsonl`, `eval_dev_ollama_pilot_20261108_opt.jsonl`) remain strictly read-only and unedited.

---

## 9. Git Status

```text
On branch master
Changes not staged for commit:
  modified:   verity/claims/matcher.py
  modified:   verity/verification/consistency.py
  modified:   verity/verification/fact_extractor.py
  modified:   verity/verification/fact_normalizer.py
  modified:   tests/test_semantic_numerical_equivalence.py

Untracked files:
  docs/evaluation/STEP_9_2_6_3_SEMANTIC_NUMERICAL_EQUIVALENCE.md
  docs/evaluation/STEP_9_2_6_4_BOUNDARY_SEMANTICS_AUDIT.md
```

Step 9.2.6.4 is complete. All boundary semantics have been audited, specified, implemented, and verified with zero test regressions.

