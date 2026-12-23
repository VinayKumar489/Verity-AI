# Verity AI — Step 9.2.11.5.1: A3 Phase-Aware Policy Contradiction Ablation Architecture Audit

**Status:** Completed  
**Role:** Senior ML Systems Engineer and Independent Experimental-Methodology Auditor  
**Date:** 2026-11-19  
**Evaluation Target:** Component A3 — Phase-Aware Policy Contradiction Handling in D4 (`ContradictionAnalyzer`)  
**Evaluation Split:** DEV Partition Only ($N=100$)  
**Verdict:** **`READY FOR CONTROLLED A3 ABLATION`**

---

## 1. Executive Summary

This architecture audit evaluates the experimental feasibility, mechanistic design, and causal isolation of **Component A3: Phase-Aware Policy Contradiction Handling** in Verity AI's D4 verification module (`verity.verification.contradiction.ContradictionAnalyzer`).

In public policy verification (specifically across long-lived Indian government schemes such as PM-KISAN, PM Ujjwala Yojana, and Central Sector Scholarship Scheme), schemes evolve across chronological phases (e.g., initial cabinet approvals, operational guidelines, version 2.0 expansions, revision circulars). Passages originating from different policy phases frequently contain surface factual divergences—such as initial vs. expanded beneficiary targets (e.g., PMUY 5 crore to 8 crore), installment vs. annual disbursement totals (e.g., PM-KISAN ₹2,000 per trimester vs. ₹6,000 per annum), or evolving academic eligibility timelines—that do **not** represent genuine logical or factual contradictions.

The D4 `ContradictionAnalyzer` implements a phase-awareness mechanism (`is_different_phase`) that classifies such chronological divergences as `ConflictType.POLICY_VERSION_CONFLICT` with `ConflictSeverity.LOW`. Downstream, the D8 `EvidenceAwareDecisionEngine` explicitly filters out `POLICY_VERSION_CONFLICT` when computing `has_unresolved_high_conflict`. If phase awareness is disabled, these cross-phase divergences escalate to `HIGH` severity (`NUMERICAL_CONFLICT`, `ELIGIBILITY_CONFLICT`, or `SOURCE_CONTENT_CONFLICT`), which forces D8 into catastrophic misclassification as `DecisionCategory.CONFLICTING_EVIDENCE`.

### Key Findings of the Audit
1. **Mechanistic Isolation:** Phase awareness is cleanly localized within `ContradictionAnalyzer._compare_evidence_pair` (lines 483–516 of [contradiction.py](file:///d:/Verity%20AI/verity/verification/contradiction.py#L483-L516)).
2. **Independence from Confounders:** The phase-awareness flag can be isolated from:
   - D3 temporal reference-date filtering and status validation (`VALID_AT_REFERENCE_DATE`, `SUPERSEDED`, `TEMPORAL_UNDETERMINED`).
   - Document-level supersession (`is_superseded_pair`), which tracks formal supersession metadata.
   - Retrieval candidate generation and scheme isolation (A1 and A2 components).
   - D8 decision aggregation logic.
3. **No Current Switch Exists:** Unlike `enable_temporal_retrieval_filtering` (A1) and `enable_scheme_isolation` (A2), there is currently no configuration flag gating phase awareness. A minimal, surgical switch `enable_phase_aware_contradiction_handling: bool = True` must be introduced.
4. **Empirical Cohort:** In the canonical 100-case DEV benchmark, exactly **25 cases** trigger `is_different_phase` across 218 conflict instances (CSSS: 3 cases, PM-KISAN: 8 cases, PMUY: 14 cases). In the canonical Arm A0 control, 12 of these 25 cases (48.0%) are correctly predicted. Disabling phase awareness is projected to trigger high-severity conflict false positives and degrade veracity classification.
5. **Final Verdict:** **`READY FOR CONTROLLED A3 ABLATION`**.

---

## 2. Architectural Deep-Dive into D4 Contradiction Analysis

### 2.1 Cross-Evidence Pair Comparison Workflow
Contradiction analysis occurs in `ContradictionAnalyzer.analyze` ([contradiction.py](file:///d:/Verity%20AI/verity/verification/contradiction.py#L216-L350)). For each claim and retrieved evidence set:
1. Normalizes evidence inputs (attaching D3 temporal results, source metadata, and facts).
2. Performs pairwise comparisons $\binom{K}{2}$ over top-$K$ retrieved evidence items ($K=3$ under canonical evaluation).
3. Invokes `_compare_evidence_pair(ev_a, ev_b, claim, ...)` across 4 distinct conflict modalities.

### 2.2 Phase-Awareness Implementation
In `ContradictionAnalyzer._compare_evidence_pair` (lines 483–516), phase awareness is computed as follows:

```python
# Check temporal policy phase evolution (different publication/effective dates, academic years, or version labels)
t_res_a = ev_a.get("temporal_result")
t_res_b = ev_b.get("temporal_result")
pub_a = str(ev_a.get("published_date") or getattr(t_res_a, "published_date", None) or "")[:4]
pub_b = str(ev_b.get("published_date") or getattr(t_res_b, "published_date", None) or "")[:4]
eff_a = str(ev_a.get("effective_date") or getattr(t_res_a, "effective_date", None) or "")[:4]
eff_b = str(ev_b.get("effective_date") or getattr(t_res_b, "effective_date", None) or "")[:4]
ay_a = str(ev_a.get("academic_year") or ev_a.get("metadata", {}).get("academic_year") or "")[:4]
ay_b = str(ev_b.get("academic_year") or ev_b.get("metadata", {}).get("academic_year") or "")[:4]
ver_a = str(ev_a.get("version_label") or getattr(t_res_a, "version_label", None) or "").lower()
ver_b = str(ev_b.get("version_label") or getattr(t_res_b, "version_label", None) or "").lower()

year_a = pub_a if pub_a.isdigit() else (eff_a if eff_a.isdigit() else (ay_a if ay_a.isdigit() else None))
year_b = pub_b if pub_b.isdigit() else (eff_b if eff_b.isdigit() else (ay_b if ay_b.isdigit() else None))
has_chronological_diff = bool(year_a and year_b and year_a != year_b)

is_different_phase = bool(
    src_id_a != src_id_b
    and (
        has_chronological_diff
        or (
            ver_a
            and ver_b
            and ver_a != ver_b
            and (
                "2.0" in ver_a or "2.0" in ver_b
                or "revised" in ver_a or "revised" in ver_b
                or "current" in ver_a or "current" in ver_b
                or "faq" in ver_a or "faq" in ver_b
                or "guideline" in ver_a or "guideline" in ver_b
            )
        )
    )
)
```

### 2.3 The Four Conflict Modalities
The Boolean `is_different_phase` governs severity and type assignment across all four conflict modalities in D4:

| Conflict Modality | Lines in `contradiction.py` | Behavior when `is_different_phase=True` | Behavior when `is_different_phase=False` (Fall-through if `both_valid_active=True`) |
| :--- | :--- | :--- | :--- |
| **A. Numerical Conflicts** | [L555-L575](file:///d:/Verity%20AI/verity/verification/contradiction.py#L555-L575) | `c_type = POLICY_VERSION_CONFLICT`<br>`sev = ConflictSeverity.LOW` | `c_type = NUMERICAL_CONFLICT`<br>`sev = ConflictSeverity.HIGH` |
| **B. Date Conflicts** | [L618-L630](file:///d:/Verity%20AI/verity/verification/contradiction.py#L618-L630) | `c_type = POLICY_VERSION_CONFLICT`<br>`sev = ConflictSeverity.LOW` | `c_type = DATE_CONFLICT`<br>`sev = ConflictSeverity.MEDIUM` |
| **C. Polarity / Eligibility** | [L664-L680](file:///d:/Verity%20AI/verity/verification/contradiction.py#L664-L680) | `c_type = POLICY_VERSION_CONFLICT`<br>`sev = ConflictSeverity.LOW` | `c_type = ELIGIBILITY_CONFLICT`<br>`sev = ConflictSeverity.HIGH` |
| **D. Cross-Passage NLI** | [L710-L730](file:///d:/Verity%20AI/verity/verification/contradiction.py#L710-L730) | `c_type = POLICY_VERSION_CONFLICT`<br>`sev = ConflictSeverity.LOW` | `c_type = SOURCE_CONTENT_CONFLICT`<br>`sev = ConflictSeverity.HIGH` |

### 2.4 Interaction with Downstream D8 Aggregation
In `EvidenceAwareDecisionEngine._synthesize_overall_decision` ([final_decision.py](file:///d:/Verity%20AI/verity/verification/final_decision.py#L583-L600)):
```python
if (
    cf.severity in (ConflictSeverity.HIGH, ConflictSeverity.HIGH.value)
    and cf.conflict_type != ConflictType.POLICY_VERSION_CONFLICT
    and len(cf.evidence_ids) >= 2
    and len(distinct_cf_sources) >= 2
):
    has_unresolved_high_conflict = True
    unresolved_conflicts.append(cf.explanation)
```
And in lines 693–696:
```python
if has_unresolved_high_conflict:
    cat = DecisionCategory.CONFLICTING_EVIDENCE
    reasons.append("Evidence contains unresolved high-severity contradictions between independent sources.")
```

**The Causal Mechanism:**
When `is_different_phase` is active, chronological scheme expansions are typed as `POLICY_VERSION_CONFLICT` (`LOW`), which bypasses `has_unresolved_high_conflict`. If `is_different_phase` is disabled, any pairwise difference between active sources escalates to `HIGH` severity (`NUMERICAL_CONFLICT`, `ELIGIBILITY_CONFLICT`, or `SOURCE_CONTENT_CONFLICT`). Consequently, D8 immediately aborts normal decision synthesis and forcibly emits `CONFLICTING_EVIDENCE`.

---

## 3. Confounder Analysis & Isolation Boundary

To ensure the A3 ablation isolates *only* phase awareness, we audit all adjacent subsystems:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        EVALUATION PIPELINE                             │
│                                                                        │
│  [Benchmark Claims]                                                    │
│         │                                                              │
│         ▼                                                              │
│  [Retriever (A1, A2)] ── (UNCHANGED: Top-3, Temporal=On, Scheme=On)   │
│         │                                                              │
│         ▼                                                              │
│  [D1 NLI + D2 Consistency + D3 Temporal Validator] ── (UNCHANGED)      │
│         │                                                              │
│         ▼                                                              │
│  [D4 ContradictionAnalyzer]                                            │
│         │                                                              │
│         ├── Document Supersession (is_superseded_pair) ─ (UNCHANGED)   │
│         ├── Context Comparability Filter              ─ (UNCHANGED)   │
│         │                                                              │
│         └── Phase Evolution (is_different_phase) ◀── [EXPERIMENTAL ARM]│
│                  Arm A0: enable_phase_aware = True                     │
│                  Arm A3: enable_phase_aware = False                    │
│         │                                                              │
│         ▼                                                              │
│  [D8 Decision Engine (A6)] ── (UNCHANGED: Exclusion Precedence=On)     │
│         │                                                              │
│         ▼                                                              │
│  [Predicted Category & Verification Output]                            │
└────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Confounder 1: Document Supersession vs. Phase Evolution
- **Mechanism:** `is_superseded_pair` (lines 476–481) checks whether one document formally supersedes another via `TemporalStatus.SUPERSEDED` or `supersedes_source_id`.
- **Audit Finding:** Document supersession is distinct from phase evolution. Many policy phases (e.g. PMUY 1.0 vs PMUY 2.0 guidelines, or PM-KISAN initial cabinet approval vs operational guidelines) do *not* carry explicit formal supersession headers in government gazettes; both documents remain formally active and valid at the reference date.
- **Isolation Rule:** The ablation switch must **only** bypass `is_different_phase`. `is_superseded_pair` must remain completely intact.

### 3.2 Confounder 2: D3 Temporal Validity at Reference Date
- **Mechanism:** D3 evaluates whether each evidence passage is valid at `reference_date` (e.g. `VALID_AT_REFERENCE_DATE`).
- **Audit Finding:** In all 25 phase-sensitive cases, the retrieved passages are *simultaneously valid* at the reference date under D3 (`both_valid_active=True`). Therefore, D3 does not filter out or mark these passages as expired.
- **Isolation Rule:** D3 must remain completely untouched.

### 3.3 Confounder 3: Context Comparability Filter
- **Mechanism:** `ContradictionAnalyzer._are_contexts_comparable` ([contradiction.py](file:///d:/Verity%20AI/verity/verification/contradiction.py#L380-L460)) checks whether two numbers refer to the same entity (e.g. comparing annual amount vs installment amount).
- **Audit Finding:** The context comparator attempts keyword heuristics, but due to textual variation across government PDFs, 218 numerical and date pairs across the 25 cases pass the comparability filter and reach line 483.
- **Isolation Rule:** The context filter must remain completely untouched.

### 3.4 Confounder 4: Single-Document vs. Multi-Document Pairs
- **Mechanism:** Line 500 requires `src_id_a != src_id_b`. Multiple passages extracted from the *same* document cannot trigger `is_different_phase`.
- **Audit Finding:** Phase evolution strictly applies to cross-document pairs within the same scheme.

---

## 4. Minimal Configuration Switch Design

A minimal configuration switch must be implemented across four components to enable clean experimental execution:

### 4.1 Switch Definition
```python
enable_phase_aware_contradiction_handling: bool = True
```

### 4.2 Code Modification Points
1. **`verity/verification/contradiction.py`**:
   - Add `enable_phase_aware_contradiction_handling: bool = True` to `ContradictionAnalyzer.__init__`.
   - In `_compare_evidence_pair`, gate `is_different_phase`:
     ```python
     if not self.enable_phase_aware_contradiction_handling:
         is_different_phase = False
     ```
2. **`verity/services/verification_service.py`**:
   - Support `contradiction_analyzer` injection or instantiate with `enable_phase_aware_contradiction_handling`.
3. **`verity/evaluation/eval_runner_schema.py`**:
   - Add `enable_phase_aware_contradiction_handling: bool = Field(default=True, ...)` to `EvaluationRunConfig`.
4. **`verity/evaluation/eval_runner.py`**:
   - In `_get_service()`, pass `enable_phase_aware_contradiction_handling` to `ContradictionAnalyzer`.
   - In `get_configuration_fingerprint()`, record `enable_phase_aware_contradiction_handling` in the semantic fingerprint hash.

### 4.3 Invariance Guarantees
- When `enable_phase_aware_contradiction_handling=True` (Arm A0), the system behavior is byte-for-byte and execution-for-execution identical to the canonical control.
- Retrieval, prompt generation, LLM inference, D1 NLI, D2 Consistency, D3 Temporal validation, and D8 decision logic are 100% invariant.

---

## 5. Empirical Analysis of the 25 Phase-Sensitive DEV Cases

Through comprehensive evaluation trace analysis of the canonical 100-case DEV benchmark, exactly **25 cases** activate `is_different_phase` (accounting for 218 conflict instances).

### 5.1 Scheme Distribution
- **PM Ujjwala Yojana (PMUY):** 14 cases (184 conflict instances, primarily numerical targets 5 Cr vs 8 Cr, and release dates).
- **PM-KISAN:** 8 cases (27 conflict instances, primarily ₹2,000 installment vs ₹6,000 annual totals).
- **Central Sector Scholarship Scheme (CSSS):** 3 cases (7 conflict instances, renewal dates and academic years).
- **PMAY-U & PM-JAY:** 0 cases (retrieved top-3 evidence either shares identical source IDs or has matching publication dates).

### 5.2 Complete 25-Case Inventory Table

| Case ID | Scheme | Gold Category | Arm A0 Predicted | A0 Match | Triggered Modalities | Conflict Instances | Phase Difference Characteristics |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `BENCH-CSS-007` | CSSS | `SUPPORTED` | `CONTRADICTED` | ❌ | Date | 3 | Guidelines vs NSP portal application deadlines |
| `BENCH-CSS-012` | CSSS | `SUPPORTED` | `PARTIALLY_SUPPORTED` | ❌ | Date | 1 | Academic year date evolution |
| `BENCH-CSS-013` | CSSS | `CONTRADICTED` | `SUPPORTED` | ❌ | Date | 3 | Renewal portal timelines across years |
| `BENCH-PMK-001` | PM-KISAN | `SUPPORTED` | `SUPPORTED` | ✅ | Numerical | 9 | Cabinet 2019 (₹2,000) vs Guidelines (₹6,000) |
| `BENCH-PMK-002` | PM-KISAN | `CONTRADICTED` | `CONTRADICTED` | ✅ | Numerical | 2 | Landholding limits vs universal coverage |
| `BENCH-PMK-007` | PM-KISAN | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | ❌ | Numerical | 1 | Exclusion criteria evolution |
| `BENCH-PMK-008` | PM-KISAN | `CONTRADICTED` | `CONTRADICTED` | ✅ | Polarity | 1 | Institutional landholder eligibility polarity |
| `BENCH-PMK-009` | PM-KISAN | `SUPPORTED` | `CONTRADICTED` | ❌ | Date | 1 | Effective cutoff date evolution |
| `BENCH-PMK-010` | PM-KISAN | `CONTRADICTED` | `CONTRADICTED` | ✅ | Numerical | 5 | Trimester payment amounts |
| `BENCH-PMK-014` | PM-KISAN | `PARTIALLY_SUPPORTED` | `PARTIALLY_SUPPORTED` | ✅ | Numerical | 2 | Aadhaar mandatory seeding timelines |
| `BENCH-PMK-015` | PM-KISAN | `PARTIALLY_SUPPORTED` | `PARTIALLY_SUPPORTED` | ✅ | Numerical | 4 | Pensioner income threshold limits |
| `BENCH-PMK-016` | PM-KISAN | `SUPPORTED` | `SUPPORTED` | ✅ | Polarity | 1 | Operational guideline revisions |
| `BENCH-PMU-003` | PMUY | `SUPPORTED` | `SUPPORTED` | ✅ | Numerical | 23 | 5 Crore (PMUY 1.0) vs 8 Crore (PMUY 2.0) |
| `BENCH-PMU-004` | PMUY | `CONTRADICTED` | `CONTRADICTED` | ✅ | Numerical | 13 | Target beneficiaries across phases |
| `BENCH-PMU-005` | PMUY | `SUPPORTED` | `PARTIALLY_SUPPORTED` | ❌ | Numerical | 92 | Financial outlay (₹8,000 Cr vs ₹12,800 Cr) |
| `BENCH-PMU-006` | PMUY | `SUPPORTED` | `PARTIALLY_SUPPORTED` | ❌ | Polarity | 1 | BPL ration card requirement updates |
| `BENCH-PMU-011` | PMUY | `SUPPORTED` | `CONTRADICTED` | ❌ | Date | 9 | Target expansion completion deadlines |
| `BENCH-PMU-012` | PMUY | `SUPPORTED` | `PARTIALLY_SUPPORTED` | ❌ | Numerical/Date | 3 | Release year and budget allocations |
| `BENCH-PMU-013` | PMUY | `SUPPORTED` | `CONTRADICTED` | ❌ | Date | 1 | Expansion timeline milestones |
| `BENCH-PMU-014` | PMUY | `CONTRADICTED` | `CONTRADICTED` | ✅ | Numerical | 2 | Connection subsidy unit values |
| `BENCH-PMU-015` | PMUY | `PARTIALLY_SUPPORTED` | `SUPPORTED` | ❌ | Numerical | 24 | EMI loan recovery thresholds |
| `BENCH-PMU-016` | PMUY | `SUPPORTED` | `SUPPORTED` | ✅ | Numerical | 13 | 14-point declaration requirements |
| `BENCH-PMU-018` | PMUY | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | ❌ | Numerical | 2 | PMUY 2.0 deposit-free cylinder terms |
| `BENCH-PMU-019` | PMUY | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | ✅ | Polarity | 1 | State-specific extension criteria |
| `BENCH-PMU-020` | PMUY | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | ❌ | Numerical | 1 | Migrant worker self-declaration rules |

### 5.3 Baseline Accuracy within Phase-Sensitive Cohort
- **Total Phase-Sensitive Cases:** 25
- **Correct in Arm A0:** 12 cases (48.0%)
- **Incorrect in Arm A0:** 13 cases (52.0%)
- **Hypothesis for Arm A3:** Disabling phase awareness will convert cases with genuine factual consistency across phases into false `CONFLICTING_EVIDENCE`, particularly threatening the 12 currently correct cases (`BENCH-PMK-001`, `BENCH-PMK-002`, `BENCH-PMK-008`, `BENCH-PMK-010`, `BENCH-PMK-014`, `BENCH-PMK-015`, `BENCH-PMK-016`, `BENCH-PMU-003`, `BENCH-PMU-004`, `BENCH-PMU-014`, `BENCH-PMU-016`, `BENCH-PMU-019`).

---

## 6. Experimental Protocol Definition

### 6.1 Experimental Arms

| Arm Parameter | Control Arm A0 | Intervention Arm A3 |
| :--- | :--- | :--- |
| **Description** | Phase-Aware Policy Contradiction Enabled | Phase-Aware Policy Contradiction Disabled |
| **`enable_phase_aware_contradiction_handling`** | `True` | `False` |
| **`enable_exclusion_precedence`** | `True` | `True` |
| **`enable_temporal_retrieval_filtering`** | `True` | `True` |
| **`enable_scheme_isolation`** | `True` | `True` |
| **`compact_schema`** | `True` | `True` |
| **`top_n_evidence`** | `3` | `3` |
| **LLM Model** | `qwen3:4b-instruct-2507-q4_K_M` | `qwen3:4b-instruct-2507-q4_K_M` |
| **LLM Temperature** | `0.0` | `0.0` |
| **Benchmark Partition** | DEV ($N=100$) | DEV ($N=100$) |

### 6.2 Canonical Input Artifacts and Verification Hashes
- **Benchmark Dataset:** `data/evaluation/benchmark_dataset.jsonl`  
  `SHA-256: 2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`
- **Canonical Control Arm A0 Results:** `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`  
  `SHA-256: d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b`
- **FAISS Index:** `data/index/corpus_faiss.index`  
  `SHA-256: d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0`
- **Chunks File:** `data/index/chunks.json`  
  `SHA-256: 0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd`
- **Sources File:** `data/index/sources.csv`  
  `SHA-256: 355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34`

### 6.3 Statistical Testing Plan
1. **Primary Metric:** Categorical Accuracy ($\Delta \text{Acc} = \text{Acc}_{\text{A3}} - \text{Acc}_{\text{A0}}$).
2. **Paired Hypothesis Tests:**
   - **McNemar's Test** with continuity correction:
     $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$
     where $b$ is cases correct in A0 but incorrect in A3, and $c$ is cases incorrect in A0 but correct in A3.
   - **Exact Two-Sided Binomial Test** on discordant pairs ($N_{\text{disc}} = b + c$).
   - **Newcombe 95% Confidence Interval** for paired difference in proportions.
3. **Secondary Metrics:** Balanced Accuracy, Six-Class Macro F1, Active Macro F1, Weighted F1, Conflicting Evidence False Positive Rate.

---

## 7. Audit Verdict & Feasibility Assessment

### Verdict: **`READY FOR CONTROLLED A3 ABLATION`**

### Feasibility Assessment Summary
- **Experimental Cleanliness:** High. The causal mechanism is mathematically and architecturally isolated within D4 line 499–516.
- **Confounder Risk:** Minimal. Adjacent modules (D1, D2, D3, D8, Retrieval) operate independently.
- **Safety Boundary:** Strict DEV-only execution ($N=100$). Zero access to TEST split.
- **Reversibility:** High. All modifications are controlled by a boolean flag defaulting to `True`.

The machine-readable protocol has been compiled to [step_9_2_11_5_1_A3_experiment_protocol.json](file:///d:/Verity%20AI/research/reports/step_9_2_11_5_1_A3_experiment_protocol.json).
Proceed to **Step 9.2.11.5.2** for implementation and benchmark execution.

