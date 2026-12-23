# Verity AI — Step 9.2.11.2.3: BENCH-PMK-013 Decision Replay Forensic Audit

**Audit Role:** Independent Senior ML Systems Auditor  
**Date:** November 14, 2026  
**Subject Case:** `BENCH-PMK-013` (Scheme: PM-KISAN, Gold: `CONTRADICTED`)  
**Investigated Artifacts:**
- Step 9.2.11.2.2 Replay Report: [`research/reports/step_9_2_11_2_2_A6_paired_decision_replay.md`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_paired_decision_replay.md)
- Step 9.2.11.2.2 Input Equality Audit: [`research/reports/step_9_2_11_2_2_A6_input_equality_audit.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_input_equality_audit.json)
- Step 9.2.11.2.2 Replay Metrics: [`research/reports/step_9_2_11_2_2_A6_decision_replay_metrics.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_2_A6_decision_replay_metrics.json)
- Reference Evaluation $A_0$: [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl)
- Ablation Evaluation $A_6$: [`data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl)
- Configuration A Replay JSONL: [`data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_enabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_enabled.jsonl)
- Configuration B Replay JSONL: [`data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_disabled.jsonl`](file:///d:/Verity%20AI/data/evaluation/results/eval_dev_ollama_69case_step_9_2_11_2_2_replay_d0_disabled.jsonl)
- Generated Audit Trace: [`research/reports/step_9_2_11_2_3_PMK013_execution_trace.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_3_PMK013_execution_trace.json)

**Official Audit Verdict:** **`D.0 EFFECT NOT DEMONSTRATED`**

---

## 1. Executive Summary & Audit Mandate

An independent forensic audit was conducted on case `BENCH-PMK-013` to resolve an apparent inconsistency identified in the Step 9.2.11.2.2 paired decision-layer replay:
1. **The Inconsistency:**
   - The Step 9.2.11.2.2 report certified 69 cases as having "identical upstream inputs" and identified `BENCH-PMK-013` as the **sole case** whose final prediction changed between Configuration A (D.0 enabled $\to$ `PARTIALLY_SUPPORTED`) and Configuration B (D.0 disabled $\to$ `CONTRADICTED`).
   - Simultaneously, the report documented that Step D.0 activated **only** on `BENCH-CSS-008` and `BENCH-JAY-004`.
   - The report suggested that `BENCH-PMK-013` shifted because Subclaim 0 "fell below the support threshold."
2. **The Forensic Question:** Was the transition of `BENCH-PMK-013` genuinely caused by the D.0 exclusion precedence mechanism, or was it caused by an upstream signal divergence or replay isolation defect?

### Core Findings
1. **Step D.0 Played Zero Role in `BENCH-PMK-013`:**
   - Exhaustive source code inspection of `verity/verification/final_decision.py` reveals that `enable_exclusion_precedence` is checked **exclusively** at line 683 (Step D.0):
     ```python
     if self.config.enable_exclusion_precedence and has_exclusion_rule_triggered:
     ```
   - Condition `has_exclusion_rule_triggered` was `False` in **both** $A_0$ and $A_6$ for both subclaims of `BENCH-PMK-013`. Step D.0 was never evaluated as active, never populated `DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED`, and never overrode any decision.
   - Step D.0 had **zero direct or indirect causal effect** on the transition of `BENCH-PMK-013`.
2. **Upstream Divergence in Stage C4 (Claim-Evidence Matching):**
   - In $A_0$, Stage C4 matching for Subclaim 0 evaluated chunk `74159f...` as `SUPPORTS` (confidence 0.98), populating `supp_ids` and causing Step D.4 (Direct Corroboration Dominance) to decide Subclaim 0 as **`SUPPORTED`**.
   - In $A_6$, Stage C4 matching for Subclaim 0 evaluated chunk `74159f...` as `NOT_RELEVANT`, leaving `supp_ids` empty and causing Step D.6 (Fallback to Insufficient Evidence) to decide Subclaim 0 as **`INSUFFICIENT_EVIDENCE`**.
   - This divergence was compounded by a small retrieval similarity score difference on chunk 0 ($0.9157$ in $A_0$ vs $0.8782$ in $A_6$).
3. **Downstream Multi-Claim Aggregation Shift:**
   - In $A_0$: Subclaim 0 (`SUPPORTED`) + Subclaim 1 (`CONTRADICTED`) $\to$ Aggregated as **`PARTIALLY_SUPPORTED`** (`n_supported > 0 and n_contradicted > 0`).
   - In $A_6$: Subclaim 0 (`INSUFFICIENT_EVIDENCE`) + Subclaim 1 (`CONTRADICTED`) $\to$ Aggregated as **`CONTRADICTED`** (`n_supported == 0 and n_contradicted > 0`).
4. **Reconciliation of the 69-Case Cohort:**
   - While `BENCH-PMK-013` had identical chunk hash sets in $A_0$ and $A_6$, it did **not** have identical upstream C4 matching signals.
   - Therefore, attributing the accuracy gain on the 69-case cohort ($62.32\% \to 63.77\%$) to disabling D.0 was an experimental attribution error. Removing `BENCH-PMK-013` from the causal evaluation reveals that disabling D.0 produced **0 classification changes** on genuinely identical upstream signals ($68/68$ invariant).
5. **Final Audit Verdict:** **`D.0 EFFECT NOT DEMONSTRATED`**.

---

## 2. Granular Reconstruction of `BENCH-PMK-013`

### 2.1 Case Metadata & Ground Truth
- **Case ID:** `BENCH-PMK-013`
- **Scheme:** `PM-KISAN`
- **Claim Text:** *"Under PM-KISAN, farmers are permitted to complete their mandatory e-KYC verification exclusively by physically submitting notarized paper affidavits to the district collector."*
- **Gold Category:** `CONTRADICTED`
- **Gold Rationale:** PM-KISAN e-KYC is conducted digitally via OTP on the portal, biometric authentication at CSCs, or face authentication on the mobile app. Physical submission of notarized paper affidavits to the district collector is false.

---

### 2.2 Step-by-Step Execution Reconstruction Table

| Pipeline Stage | Component | Configuration A ($A_0$, D.0 Enabled) | Configuration B ($A_6$, D.0 Disabled) | Divergence Point? |
| :--- | :--- | :--- | :--- | :---: |
| **Claim Extraction** | `ClaimExtractor` | Extracted 2 subclaims:<br>0: *"PM-KISAN allows farmers to complete mandatory e-KYC"*<br>1: *"exclusively by physically submitting notarized paper affidavits to the district collector"* | Extracted 2 subclaims:<br>0: *"PM-KISAN allows farmers to complete mandatory e-KYC"*<br>1: *"exclusively by physically submitting notarized paper affidavits to the district collector"* | **Identical** |
| **Evidence Retrieval** | `EvidenceRetriever` | **Subclaim 0 Chunks:**<br>1. `74159f...` (score 0.9157)<br>2. `52d4eb...` (score 0.3321)<br>3. `854f3b...` (score 0.3262)<br>**Subclaim 1 Chunks:**<br>1. `deb62e...` (score 0.3723)<br>2. `1817a4...` (score 0.3711)<br>3. `1a6859...` (score 0.3688) | **Subclaim 0 Chunks:**<br>1. `74159f...` (score 0.8782)<br>2. `52d4eb...` (score 0.3321)<br>3. `854f3b...` (score 0.3262)<br>**Subclaim 1 Chunks:**<br>1. `deb62e...` (score 0.3723)<br>2. `1817a4...` (score 0.3711)<br>3. `1a6859...` (score 0.3688) | Chunk IDs identical;<br>Chunk 0 score differs ($0.9157$ vs $0.8782$) |
| **Claim-Evidence Match** | `ClaimEvidenceMatcher` (C4) | **Subclaim 0:** Chunk 0 evaluated as `SUPPORTS` (confidence 0.98).<br>**Subclaim 1:** Chunk 0 evaluated as `CONTRADICTS`. | **Subclaim 0:** Chunk 0 evaluated as `NOT_RELEVANT` (confidence 0.0).<br>**Subclaim 1:** Chunk 0 evaluated as `CONTRADICTS`. | **CRITICAL DIVERGENCE** |
| **D.0 Exclusion Rule** | `EvidenceAwareDecisionEngine` | `has_exclusion_rule_triggered = False`<br>Step D.0 evaluated: **SKIPPED** | `has_exclusion_rule_triggered = False`<br>Step D.0 evaluated: **SKIPPED** | **Identical (Inactive in both)** |
| **Subclaim 0 Adjudication** | `decide_claim` | `supp_ids` populated from C4 match.<br>Executed **Step D.4** (Direct Corroboration).<br>Verdict: **`SUPPORTED`** (strength 0.78). | `supp_ids` empty, `contra_ids` empty.<br>Executed **Step D.6** (Fallback).<br>Verdict: **`INSUFFICIENT_EVIDENCE`** (strength 0.30). | **Diverged via Step D.4 vs D.6** |
| **Subclaim 1 Adjudication** | `decide_claim` | `contra_ids` populated from C4 refutation.<br>Executed **Step D.3** (Direct Refutation).<br>Verdict: **`CONTRADICTED`** (strength 0.95). | `contra_ids` populated from C4 refutation.<br>Executed **Step D.3** (Direct Refutation).<br>Verdict: **`CONTRADICTED`** (strength 0.95). | **Identical** |
| **D8 Answer Aggregation** | `decide_overall` | Rule: `n_supported > 0 and n_contradicted > 0`<br>Verdict: **`PARTIALLY_SUPPORTED`** | Rule: `n_supported == 0 and n_contradicted > 0`<br>Verdict: **`CONTRADICTED`** | **Diverged via Multi-Claim Rule** |
| **Benchmark Mapping** | `_map_claim_decision` | Status: `MULTI_CLAIM_SYNTHESIZED`<br>Mapped Category: **`PARTIALLY_SUPPORTED`** | Status: `MULTI_CLAIM_SYNTHESIZED`<br>Mapped Category: **`CONTRADICTED`** | **Diverged** |
| **Evaluation Correctness** | Metric Comparator | Gold: `CONTRADICTED`<br>Predicted: `PARTIALLY_SUPPORTED`<br>Result: **INCORRECT** | Gold: `CONTRADICTED`<br>Predicted: `CONTRADICTED`<br>Result: **CORRECT (Rescue)** | **Pseudo-Rescue** |

---

## 3. Code-Level Inspection of Step D.0 Telemetry & Control Flow

To eliminate the possibility of any hidden, indirect, or unlogged effect of D.0 on `BENCH-PMK-013`, the entire decision engine codebase was audited.

### 3.1 Step D.0 Implementation in `final_decision.py`
In `verity/verification/final_decision.py`, the configuration flag `enable_exclusion_precedence` appears at line 683:

```python
# 0. Condition-Specific Exclusion Precedence:
# If an official evidence passage establishes an explicit condition-specific disqualification or statutory exclusion
# that directly refutes the claim's asserted eligibility, condition, or entitlement:
# The specific statutory disqualification strictly dominates over any general affirmative background entitlement!
if self.config.enable_exclusion_precedence and has_exclusion_rule_triggered:
    cat = DecisionCategory.CONTRADICTED
    reasons.append(DecisionReason.OFFICIAL_EXCLUSION_RULE_TRIGGERED)
    if has_nli_contradiction:
        reasons.append(DecisionReason.DIRECT_NLI_CONTRADICTION)
    else:
        reasons.append(DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH)
    strength = 0.85
```

### 3.2 Setting of `has_exclusion_rule_triggered`
The flag `has_exclusion_rule_triggered` is initialized to `False` at line 603 and is mutated strictly at lines 645–651:

```python
# Check for explicit condition-specific exclusion rule trigger
for comp in getattr(cons, "comparisons", []):
    expl = getattr(comp, "explanation", "") or ""
    stat = getattr(comp, "status", None)
    if (
        stat == ComparisonStatus.MISMATCH
        and ("exclusion" in expl.lower() or "disqualif" in expl.lower() or "polarity conflict for" in expl.lower())
    ):
        has_exclusion_rule_triggered = True
        has_numerical_mismatch = True
        if ev.evidence_id not in contra_ids:
            contra_ids.append(ev.evidence_id)
        contradicting_sources.add(ev.source_id or ev.chunk_id)
```

### 3.3 Findings on D.0 Invariance
1. **No Trigger Condition Met:** For Subclaim 0 ("*PM-KISAN allows farmers to complete mandatory e-KYC*"), there were zero comparisons with status `MISMATCH` containing "exclusion", "disqualif", or "polarity conflict". Therefore, `has_exclusion_rule_triggered` evaluated to `False`.
2. **No Indirect Propagation:** The configuration flag `self.config.enable_exclusion_precedence` is never referenced anywhere else in `final_decision.py`, `VerificationService`, or `EvaluationRunner`. It does not affect evidence eligibility (D8.1), evidence ranking (C5), NLI inference (D1), consistency checking (D2), or multi-claim aggregation (`decide_overall`).
3. **Conclusion:** Disabling `enable_exclusion_precedence` had **zero functional effect** on the execution path of `BENCH-PMK-013`.

---

## 4. Causal Attribution & Root Cause Analysis

### 4.1 What Actually Caused the Shift in Subclaim 0?
Subclaim 0 shifted from `SUPPORTED` in $A_0$ to `INSUFFICIENT_EVIDENCE` in $A_6$.
- In $A_0$, Subclaim 0's decision reasons were:
  `['corroborated_by_official_source', 'numerical_and_rule_consistent', 'temporally_current']`.
  This exact combination is generated **only** by Step D.4 (Direct Corroboration Dominance) when `supp_ids` is non-empty and `contra_ids` is empty:
  ```python
  elif supp_ids and not contra_ids:
      cat = DecisionCategory.SUPPORTED
      reasons.append(DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE)
      if has_numerical_match:
          reasons.append(DecisionReason.NUMERICAL_AND_RULE_CONSISTENT)
      reasons.append(DecisionReason.TEMPORALLY_CURRENT)
  ```
- In $A_6$, Subclaim 0's decision reasons were:
  `['no_relevant_evidence']`.
  This is generated **only** by Step D.6 (Fallback to Insufficient Evidence) when `supp_ids`, `contra_ids`, and `partial_evidence_ids` are all empty:
  ```python
  else:
      cat = DecisionCategory.INSUFFICIENT_EVIDENCE
      reasons.append(DecisionReason.NO_RELEVANT_EVIDENCE)
  ```
- Because D1 NLI and D2 Consistency outputs are not persisted in the compact schema, the decision engine relied on fallback to the C4 `ClaimEvidenceMatch.relationship` (lines 653–660 of `final_decision.py`). In $A_0$, C4 returned `SUPPORTS` on chunk `74159f...`, populating `supp_ids`. In $A_6$, C4 returned `NOT_RELEVANT` on that same chunk, leaving `supp_ids` empty.

### 4.2 Why Did C4 Match Differ?
1. **Timestamp Provenance:** $A_0$ retained the result for `BENCH-PMK-013` from **2026-11-14T10:21:33 UTC** (Step 9.2.10.5), whereas $A_6$ executed fresh at **2026-11-14T14:34:50 UTC**.
2. **Retrieval Score Jitter:** The top chunk's similarity score differed slightly ($0.9157$ in $A_0$ vs $0.8782$ in $A_6$), reflecting index/query-builder updates between Step 9.2.10.5 and Step 9.2.10.6.
3. **LLM Inconsistency:** The local Ollama model (`qwen3:4b-instruct-2507-q4_K_M`), when evaluating the claim-evidence pair during live matching, classified chunk `74159f...` as `SUPPORTS` in the Step 9.2.10.5 run, but classified it as `NOT_RELEVANT` during the $A_6$ run.

---

## 5. Reconciliation of the Step 9.2.11.2.2 Cohort Report

The forensic audit formally reconciles the statements in the Step 9.2.11.2.2 replay report:

| Prior Report Statement | Forensic Audit Reconciliation |
| :--- | :--- |
| **"69 identical-input cases"** | **Partially Inaccurate.** The 69 cases had identical retrieved *chunk hash IDs*, but `BENCH-PMK-013` had divergent *C4 claim-evidence match outputs* and slightly different retrieval similarity scores ($0.9157$ vs $0.8782$). |
| **"68 identical predictions"** | **Accurate.** 68 cases were bit-for-bit invariant between $A_0$ and $A_6$. |
| **"One PMK-013 transition"** | **Accurate as an observation, but Inaccurate in causal attribution.** The transition occurred, but it was **not** caused by D.0. It was an upstream C4 matching artifact. |
| **"Only two reported D.0 activations"** | **Accurate.** D.0 activated only on `BENCH-CSS-008` and `BENCH-JAY-004`. Neither case changed prediction when D.0 was disabled. |

### True Causal Impact of Disabling D.0
When all cases with upstream variation are excluded:
- **Clean Paired Cases with Identical Upstream Signals:** 68 cases.
- **Classification Transitions Caused by D.0:** **0 cases (0.0%)**.
- **Accuracy Delta Directly Attributable to D.0:** **0.00%**.

> [!IMPORTANT]
> The reported accuracy improvement on the 69-case cohort ($62.32\% \to 63.77\%$) was entirely an illusion produced by the single pseudo-rescue of `BENCH-PMK-013`. In reality, the decision engine's behavior on clean inputs was **100% identical** with D.0 enabled versus disabled. D.0 is a latent safety safeguard that only alters decisions when statutory exclusion criteria conflict with affirmative entitlement text.

---

## 6. Documentation of the `BENCH-PMU-015` Mapping Defect

As required by Section 6 of the audit protocol, the separate evaluation harness mapping defect on `BENCH-PMU-015` is documented:
- **Claim:** *"Under PM Ujjwala Yojana, beneficiaries receive a deposit-free LPG connection with financial assistance of Rs. 1,600 and free refills up to 500 refills per year."*
- **Gold Label:** `PARTIALLY_SUPPORTED`
- **Engine Verification:**
  - Subclaim 0 (Deposit-free connection + Rs. 1,600 assistance) $\to$ `SUPPORTED` (strength 0.93).
  - Subclaim 1 (500 free refills per year) $\to$ `INSUFFICIENT_EVIDENCE` (strength 0.30).
  - Multi-Claim Aggregation (`decide_overall`) $\to$ **`PARTIALLY_SUPPORTED`** (strength 0.61).
- **Harness Projection Defect:**
  - In `verity/evaluation/eval_runner.py` (`_map_claim_decision`), Case 2 (`BEST_TEXT_MATCH`) compares the full claim string against extracted subclaims using token overlap and sequence ratio.
  - Subclaim 0 achieved a similarity score of **0.6883**, which exceeded the threshold ($0.65$) with a margin $> 0.15$ over Subclaim 1.
  - The evaluator designated Subclaim 0 as the "dominant proposition" and projected its single verdict (**`SUPPORTED`**) to the entire benchmark case, overriding the engine's synthesized verdict (**`PARTIALLY_SUPPORTED`**).
- **Independence from D.0:** This defect is localized entirely in `eval_runner.py` post-decision processing and has zero dependency on Step D.0.

---

## 7. Machine-Readable Audit Output Verification

The forensic trace artifact has been compiled and saved to:
[`research/reports/step_9_2_11_2_3_PMK013_execution_trace.json`](file:///d:/Verity%20AI/research/reports/step_9_2_11_2_3_PMK013_execution_trace.json)

It contains:
- Full JSON telemetry for both execution traces of `BENCH-PMK-013`.
- Exact chunk IDs, retrieval scores, subclaim texts, and C4 match evaluations.
- Step-by-step decision rules executed in both configurations.
- Audit verification that D.0 was never evaluated as active.

---

## 8. Final Audit Verdict

Based on code-level execution traces, telemetry reconstruction, and the proof of upstream C4 matching divergence, the official verdict is:

# `D.0 EFFECT NOT DEMONSTRATED`

### Summary of Verdict:
1. The transition of `BENCH-PMK-013` from `PARTIALLY_SUPPORTED` to `CONTRADICTED` was caused entirely by upstream C4 LLM claim-evidence matching divergence on Subclaim 0, not by disabling Step D.0.
2. Step D.0 did not activate on `BENCH-PMK-013` in either configuration.
3. The true causal impact of D.0 across genuinely identical upstream inputs is 0 prediction changes across 68 cases.
4. The paired replay in Step 9.2.11.2.2 suffered from incomplete upstream isolation due to historical file provenance mixing between Step 9.2.10.5 and Step 9.2.10.6.

