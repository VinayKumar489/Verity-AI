# Step 9.2.9.6 — Multi-Vertical Error Analysis Report
**Verity AI Evaluation Framework — Post-Audit Diagnostic Deep-Dive**

---

## Executive Summary

During Step 9.2.9.4 and its audit in Step 9.2.9.5, the 20-case paired DEV evaluation demonstrated outstanding classification parity between the Top-5 Full Schema baseline (accuracy 85.0%, completion 100%) and the Top-3 Compact Schema configuration (accuracy 85.0%, completion 100%, latency reduction 48.8%).

Both configurations agreed identically on all 20 cases (100% inter-configuration decision parity). Out of 20 DEV cases, 17 achieved exact alignment with canonical gold labels. Three cases exhibited classification disagreements, all following the identical error transition:
$$\text{Gold Standard: } \mathbf{SUPPORTED} \longrightarrow \text{Pipeline Decision: } \mathbf{PARTIALLY\_SUPPORTED}$$

This investigation performs a root-cause autopsy on each disagreement:
1. **`BENCH-JAY-003`** (*Ayushman Bharat PM-JAY*): C1 claim extraction hallucinated an exclusive constraint modifier (`"only"`), which D1 DeBERTa NLI and C4 correctly contradicted against universal scheme guidelines, leading D8 multi-claim synthesis to downgrade the answer.
2. **`BENCH-PMA-001`** (*PMAY-U*): D3 Temporal Validator over-flagged scheme implementation guidelines as temporally lapsed relative to the 2026 reference date, converting two sub-claims to `TEMPORALLY_UNDETERMINED` and triggering D8 multi-claim downgrade.
3. **`BENCH-PMK-001`** (*PM-KISAN*): C3 Retrieval sub-threshold scoring (0.31–0.37) on installment periodicity (`"every four months"`) generated `INSUFFICIENT_EVIDENCE`, while multi-source state top-up references produced `CONFLICTING_EVIDENCE` on installment sizing, causing D8 multi-claim synthesis downgrade.

---

## Diagnostic Methodology

Each case was analyzed using:
1. The canonical benchmark dataset entry (`data/evaluation/benchmark_dataset.jsonl`, SHA-256: `2721e4c1d37ed9de`).
2. The complete execution record from `eval_dev_ollama_20case_opt_top3.jsonl` (SHA-256: `ba90ec736c05eb81`).
3. Stage-level trace records across:
   - **C1**: Claim extraction and atomic decomposition.
   - **C2**: Claim classification and domain tagging.
   - **C3**: Vector retrieval, chunk ranking, and similarity threshold filtering.
   - **C4**: Compact schema LLM claim-evidence matching.
   - **D1–D7**: Intermediate diagnostic modules (NLI, consistency, temporal, contradiction, reliability, provenance, aggregation).
   - **D8**: Multi-claim answer-level synthesis rules.

---

## Detailed Case Autopsies

### 1. BENCH-JAY-003 (Ayushman Bharat PM-JAY)

#### Benchmark Metadata
- **Case ID:** `BENCH-JAY-003`
- **Scheme:** Ayushman Bharat PM-JAY
- **Canonical Claim:**
  > *"Senior citizens aged 70 and above whose families are already covered under AB PM-JAY receive an additional top-up cover of up to Rs. 5 lakh per year for themselves."*
- **Gold Category:** `SUPPORTED`
- **Predicted Category:** `PARTIALLY_SUPPORTED`
- **Mapping Status:** `MULTI_CLAIM_SYNTHESIZED`
- **Processing Time:** 559.94 seconds

#### C1 Atomic Decomposition
The C1 claim extractor decomposed the compound claim into 4 atomic sub-claims:
1. `ans-21fa986daab5a78d-c0`: *"Senior citizens aged 70 and above are eligible for an additional top-up cover under AB PM-JAY."* $\rightarrow$ **SUPPORTED**
2. `ans-21fa986daab5a78d-c1`: *"The additional top-up cover is provided for themselves."* $\rightarrow$ **SUPPORTED**
3. `ans-21fa986daab5a78d-c2`: *"The top-up cover is up to Rs. 5 lakh per year."* $\rightarrow$ **SUPPORTED**
4. `ans-21fa986daab5a78d-c3`: *"The top-up cover is only available if the family is already covered under AB PM-JAY."* $\rightarrow$ **CONTRADICTED**

#### Pipeline Stage Analysis
- **C1 Extractor Defect (Semantic Distortion via Restrictive Adverb Insertion):**
  The canonical input claim states: *"Senior citizens aged 70 and above whose families are already covered under AB PM-JAY receive an additional top-up cover..."* This is a conditional statement specifying what happens to this specific cohort. C1 distorted this condition into an **exclusive biconditional constraint**: *"The top-up cover is **only** available if the family is already covered..."*
- **C3 Retrieval & Evidence Ranking:**
  Retrieved canonical Cabinet release: *"Cabinet approves health coverage for all senior citizens aged 70+ under AB PM-JAY"* (Retrieval score: 0.8672).
- **C4 / D1 Decision on Sub-claim 3:**
  The Cabinet decision text explicitly states that senior citizens 70+ belonging to families *not* covered under AB PM-JAY also receive health cover of up to Rs. 5 lakh per year on a family basis, whereas those in covered families receive the additional top-up cover. Because Sub-claim 3 contained the restrictive adverb `"only"`, D1 DeBERTa NLI and C4 correctly evaluated Sub-claim 3 as **`CONTRADICTED`** against the broader evidence.
- **D8 Multi-Claim Synthesis:**
  The sub-claim breakdown was: **3 SUPPORTED, 1 CONTRADICTED**.
  Under D8 synthesis logic:
  $$\text{Supported} > 0 \land \text{Contradicted} > 0 \implies \mathbf{PARTIALLY\_SUPPORTED}$$
  The pipeline correctly and conservatively refused to mark an answer `SUPPORTED` when one of its extracted sub-claims was explicitly contradicted.

#### Classification Error Attribution
- **Primary Attribution:** C1 Atomic Claim Extractor (Prompting / LLM decomposition hallucination of the restrictive token `"only"`).
- **Pipeline Integrity:** D1, C4, and D8 operated with perfect mathematical consistency on the extracted claim text.

---

### 2. BENCH-PMA-001 (PMAY-U)

#### Benchmark Metadata
- **Case ID:** `BENCH-PMA-001`
- **Scheme:** Pradhan Mantri Awas Yojana - Urban (PMAY-U)
- **Canonical Claim:**
  > *"The Housing for All (Urban) Mission under PMAY-U consists of four distinct verticals: In-situ Slum Redevelopment, Credit Linked Subsidy Scheme, Affordable Housing in Partnership, and Beneficiary-led individual house construction or enhancement."*
- **Gold Category:** `SUPPORTED`
- **Predicted Category:** `PARTIALLY_SUPPORTED`
- **Mapping Status:** `MULTI_CLAIM_SYNTHESIZED`
- **Processing Time:** 637.24 seconds

#### C1 Atomic Decomposition
The C1 claim extractor decomposed the claim into 5 atomic sub-claims:
1. `ans-0fdef1737d0fef29-c0`: *"The Housing for All (Urban) Mission under PMAY-U consists of four distinct verticals"* $\rightarrow$ **TEMPORALLY_UNDETERMINED**
2. `ans-0fdef1737d0fef29-c1`: *"The four distinct verticals... are: In-situ Slum Redevelopment"* $\rightarrow$ **SUPPORTED**
3. `ans-0fdef1737d0fef29-c2`: *"The four distinct verticals... are: Credit Linked Subsidy Scheme"* $\rightarrow$ **SUPPORTED**
4. `ans-0fdef1737d0fef29-c3`: *"The four distinct verticals... are: Affordable Housing in Partnership"* $\rightarrow$ **TEMPORALLY_UNDETERMINED**
5. `ans-0fdef1737d0fef29-c4`: *"The four distinct verticals... are: Beneficiary-led individual house construction or enhancement"* $\rightarrow$ **SUPPORTED**

#### Pipeline Stage Analysis
- **C1 Extractor Behavior:**
  Clean syntactic decomposition into the mission vertical assertion plus four specific vertical assertions.
- **C3 Retrieval & Evidence Ranking:**
  Retrieved PMAY-U Scheme Guidelines and Cabinet approval documents confirming all four verticals (scores 0.85–0.91).
- **D3 Temporal Validator Over-Triggering:**
  The evaluation harness operates with `reference_date = 2026-03-31` (as specified in the benchmark record).
  The PMAY-U mission guidelines corpus specifies an initial mission period of 2015–2022, and subsequent Cabinet extensions through December 31, 2024.
  Because the reference date (2026) falls after December 2024, and the local index did not contain the PMAY-U 2.0 Cabinet resolution (launched August 2024 extending through 2029), the D3 Temporal Validator evaluated sub-claims 0 and 3 under the `temporal_future_policy_period` rule, marking them **`TEMPORALLY_UNDETERMINED`**.
- **D8 Multi-Claim Synthesis:**
  The sub-claim breakdown was: **3 SUPPORTED, 0 CONTRADICTED, 2 TEMPORALLY_UNDETERMINED**.
  Under D8 synthesis logic:
  $$\text{Supported} > 0 \land \text{Temporally Undetermined} > 0 \land \text{Contradicted} = 0 \implies \mathbf{PARTIALLY\_SUPPORTED}$$
  D8 conservatively downgraded the answer because two structural sub-claims could not be temporally verified as active at the 2026 reference horizon.

#### Classification Error Attribution
- **Primary Attribution:** D3 Temporal Validator policy date window expiry relative to the 2026 evaluation reference date, coupled with lack of indexed PMAY-U 2.0 continuation circulars in the static vector store.
- **Pipeline Integrity:** D8 synthesis rule strictly followed the formal specification for temporal uncertainty.

---

### 3. BENCH-PMK-001 (PM-KISAN)

#### Benchmark Metadata
- **Case ID:** `BENCH-PMK-001`
- **Scheme:** PM-KISAN
- **Canonical Claim:**
  > *"Under PM-KISAN, eligible landholder farmer families receive a financial benefit of Rs. 6,000 per year payable in three equal installments of Rs. 2,000 every four months."*
- **Gold Category:** `SUPPORTED`
- **Predicted Category:** `PARTIALLY_SUPPORTED`
- **Mapping Status:** `MULTI_CLAIM_SYNTHESIZED`
- **Processing Time:** 511.97 seconds

#### C1 Atomic Decomposition
The C1 claim extractor decomposed the claim into 4 atomic sub-claims:
1. `ans-796bac024b228afc-c0`: *"The PM-KISAN scheme provides a financial benefit of Rs. 6,000 per year."* $\rightarrow$ **SUPPORTED**
2. `ans-796bac024b228afc-c1`: *"The PM-KISAN scheme pays the financial benefit in three equal installments."* $\rightarrow$ **SUPPORTED**
3. `ans-796bac024b228afc-c2`: *"Each installment of the PM-KISAN scheme is Rs. 2,000."* $\rightarrow$ **CONFLICTING_EVIDENCE**
4. `ans-796bac024b228afc-c3`: *"The installments of the PM-KIS-AN scheme are paid every four months."* $\rightarrow$ **INSUFFICIENT_EVIDENCE**

#### Pipeline Stage Analysis
- **Sub-claim 2 (Installment amount Rs. 2,000):**
  The retrieval engine returned passages from multiple corpus documents:
  - Official PM-KISAN operational guidelines (confirming Rs. 2,000 per 4-month period).
  - State co-funded scheme documentation mentioning Rs. 4,000 and Rs. 10,000 total disbursements.
  D2 Consistency Checker and D4 Contradiction Analyzer detected cross-document variance in payment figures without sufficient disambiguation between central and state top-up components, assigning **`CONFLICTING_EVIDENCE`**.
- **Sub-claim 3 (Periodicity: "every four months"):**
  The top-3 retrieved passages for Sub-claim 3 scored 0.3733, 0.3144, and 0.3143 in semantic similarity against the embedding query. Because all 3 retrieved chunks fell substantially below the minimum local similarity threshold of 0.65, C3 returned low-confidence passages. C4 and D7 correctly determined that the retrieved passages did not establish the four-month periodicity explicitly, producing **`INSUFFICIENT_EVIDENCE`**.
- **D8 Multi-Claim Synthesis:**
  The sub-claim breakdown was: **2 SUPPORTED, 1 CONFLICTING_EVIDENCE, 1 INSUFFICIENT_EVIDENCE, 0 CONTRADICTED**.
  Under D8 multi-claim combination rules:
  $$\text{Supported} \ge 1 \land (\text{Conflicting} \ge 1 \lor \text{Insufficient} \ge 1) \implies \mathbf{PARTIALLY\_SUPPORTED}$$

#### Classification Error Attribution
- **Primary Attribution:** C3 Retrieval semantic gap on the exact clause *"every four months"* resulting in sub-0.40 similarity scores, combined with cross-document entity conflict on installment amounts.
- **Pipeline Integrity:** D8 synthesis accurately synthesized the heterogeneous sub-claim verdicts.

---

## Synthesis & Comparison Across All Three Errors

| Case ID | Vertical Scheme | Gold Label | Predicted | Sub-claim Breakdown | Root Cause Stage | Defect Mechanism |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **BENCH-JAY-003** | AB PM-JAY | SUPPORTED | PARTIALLY_SUPPORTED | 3 Supported, 1 Contradicted | **C1** Extractor | Hallucinated exclusive condition (`"only"`) |
| **BENCH-PMA-001** | PMAY-U | SUPPORTED | PARTIALLY_SUPPORTED | 3 Supported, 2 Temporal | **D3** Temporal | Policy guideline validity window expired relative to 2026 ref date |
| **BENCH-PMK-001** | PM-KISAN | SUPPORTED | PARTIALLY_SUPPORTED | 2 Supported, 1 Conflicting, 1 Insufficient | **C3** Retrieval | Periodicity query sub-threshold score (<0.40) & corpus top-up variance |

### Key Architectural Findings

1. **Conservative Safety Architecture:** In all three cases, the system **never hallucinated a false SUPPORTED decision**. When an extracted sub-claim encountered ambiguity, temporal doubt, or missing evidence, the system predictably degraded to `PARTIALLY_SUPPORTED`. This conservative failure profile is highly desirable in governmental and regulatory compliance fact-checking.
2. **Decomposition Fragility (C1):** In `BENCH-JAY-003`, the input claim was entirely factual, but C1's atomic rephrasing altered the logical quantification by inserting an exclusive constraint that did not exist in the source input.
3. **Temporal Policy Horizon Alignment (D3):** Benchmark cases set with future reference dates (e.g. 2026) require temporal validators to distinguish between expired scheme guidelines and active ongoing missions that have been reaffirmed by cabinet decisions.
4. **Dense Retrieval Query Paraphrasing (C3):** Retrieval queries on fine-grained procedural details like *"every four months"* require multi-query expansion or hybrid lexical-dense retrieval (BM25 + FAISS) to avoid dropping below the 0.65 similarity cutoff.

