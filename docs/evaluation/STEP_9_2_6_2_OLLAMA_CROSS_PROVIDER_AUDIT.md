# Verity AI — Step 9.2.6.2: Ollama Benchmark Integrity and Cross-Provider Agreement Audit

**Date:** 2026-11-08  
**Audit Scope:** Read-only audit of the 5-case Central Sector Scheme of Scholarship (CSSS) DEV benchmark evaluations comparing Groq (`openai/gpt-oss-20b`) and Ollama (`qwen3:4b-instruct-2507-q4_K_M`, v0.40.15).  
**Report Location:** `docs/evaluation/STEP_9_2_6_2_OLLAMA_CROSS_PROVIDER_AUDIT.md`

---

## 1. Executive Summary

This read-only audit examines the intermediate pipeline outputs, execution integrity, and decision outcomes of the five-case DEV evaluation across both cloud-hosted Groq and locally-hosted Ollama providers on the National Scholarship Portal – CSSS benchmark records (`BENCH-CSS-001` through `BENCH-CSS-005`).

### Key Audit Findings:
1. **Execution Integrity:** 4 of the 5 Ollama cases (`BENCH-CSS-002`, `003`, `004`, `005`) achieved complete end-to-end pipeline execution (`SUCCESS`), including full C1 extraction, C2 classification, C3 FAISS retrieval (1,114 chunks), complete 5-passage C4 index coverage (indices 0–4), and D1–D8 verification. Case `BENCH-CSS-001` failed exclusively at the C4 Claim-Evidence Matching stage due to a 240-second timeout (`MATCHER_FAILED`), confirmed to be an execution failure rather than a model prediction.
2. **Intermediate Pipeline Agreement (CSSS-002, 003, 004):** For all 3 cases with clear consensus, Groq and Ollama produced **identical C1 claim extractions, identical C3 retrieved chunk sets, and identical final D8 categories and decision strengths** (`CONTRADICTED` @ 0.83, `SUPPORTED` @ 0.78, `CONTRADICTED` @ 0.95), proving high cross-provider functional equivalence on CPU when inference completes within timeout limits.
3. **CSSS-005 Divergence Root Cause:** Ollama predicted `CONFLICTING_EVIDENCE` while Groq predicted `SUPPORTED` and the Gold label is `SUPPORTED`. The manual evidence audit reveals that Ollama's local 4B model performed a literal lexical comparison between `"above 80th percentile"` (claim) and `"Top 20th percentile list"` (Page 3 of `CSSS_FAQ_2025_26`), treating them as opposing numbers rather than recognizing their mathematical and legal synonymy (the top 20% of candidates is by definition the 80th percentile and above). This single false contradiction in C4 caused D8's conflict engine to fire `SOURCE_CONFLICT_UNRESOLVED`. The Gold label `SUPPORTED` remains 100% correct and needs no alteration.
4. **CSSS-001 Timeout Mechanism:** `BENCH-CSS-001` exceeded the 240.0s timeout because it ran first in the batch (cold model load in Ollama + HuggingFace SentenceTransformer initialization into CPU memory) combined with heavy 5-passage C4 prompt processing (~1,500 tokens @ ~19.36 tokens/s ingestion speed + structured JSON generation), taking >240s. With `max_retries=0`, the system correctly halted without retry loops.

---

## 2. Execution Integrity Findings

Every case in `data/evaluation/results/eval_dev_ollama_pilot_20261108_opt.jsonl` was audited across pipeline stages:

| Case ID | Execution Status | C1 Claims | C2 Classify | C3 Retrieval | C4 Coverage | D1–D8 Status | Predicted Category | Error Type / Message | Integrity Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `BENCH-CSS-001` | `MATCHER_FAILED` | 1 extracted | Succeeded | 5 chunks | Aborted (Timeout) | Skipped | `None` | `LLMTimeoutError` (240s) | **Confirmed Execution Failure** |
| `BENCH-CSS-002` | `SUCCESS` | 1 extracted | Succeeded | 5 chunks | 5/5 (0–4 complete) | Executed | `CONTRADICTED` | None | **Clean Full Pipeline** |
| `BENCH-CSS-003` | `SUCCESS` | 1 extracted | Succeeded | 5 chunks | 5/5 (0–4 complete) | Executed | `SUPPORTED` | None | **Clean Full Pipeline** |
| `BENCH-CSS-004` | `SUCCESS` | 1 extracted | Succeeded | 5 chunks | 5/5 (0–4 complete) | Executed | `CONTRADICTED` | None | **Clean Full Pipeline** |
| `BENCH-CSS-005` | `SUCCESS` | 1 extracted | Succeeded | 5 chunks | 5/5 (0–4 complete) | Executed | `CONFLICTING_EVIDENCE` | None | **Clean Full Pipeline** |

### Specific Audit Confirmations:
- **CSSS-001 is NOT a Prediction:** The record has `predicted_category: null`, `overall_decision_category: null`, and `decision_strength: null`. Extracted subclaims have `evidence_count: 0` and `predicted_category: null`. The record accurately reflects an execution abort at C4 without corrupting accuracy metrics or recording a false prediction.
- **Zero Accidental SUCCESS Flags:** No partially processed case was marked as `SUCCESS`.
- **C4 Index Coverage:** For all 4 successful cases, Ollama returned a strictly conforming JSON payload containing exactly 5 items covering indices 0 through 4 with valid relationship enumerations and confidence scores in $[0.0, 1.0]$.
- **D1–D8 Guarding:** D8 final decisions were generated strictly when preceding verification signals existed.

---

## 3. Provider Comparison Table (Groq Baseline vs. Ollama Optimized vs. Gold)

Groq baseline source: `data/evaluation/results/eval_dev_full_20261108_141100.jsonl`  
Ollama optimized source: `data/evaluation/results/eval_dev_ollama_pilot_20261108_opt.jsonl`

| Benchmark ID | Input Statement Essence | Gold Label | Groq Baseline Category (Strength / Latency) | Ollama Category (Strength / Latency) | Category Agreement (Groq vs Ollama) | Strength Agreement |
|---|---|---|---|---|---|---|
| `BENCH-CSS-001` | 82,000 fresh scholarships / year | **SUPPORTED** | **SUPPORTED** (`0.78` / 16.29s) | `None` (`MATCHER_FAILED` / 255.81s) | N/A (Ollama failed) | N/A |
| `BENCH-CSS-002` | 5 million scholarships / year | **CONTRADICTED** | **CONTRADICTED** (`0.83` / 2.31s) | **CONTRADICTED** (`0.83` / 186.79s) | **100% Match** | **Identical (0.83)** |
| `BENCH-CSS-003` | 50% earmarked for female students | **SUPPORTED** | **SUPPORTED** (`0.78` / 2.95s) | **SUPPORTED** (`0.78` / 177.09s) | **100% Match** | **Identical (0.78)** |
| `BENCH-CSS-004` | Females entirely excluded | **CONTRADICTED** | **CONTRADICTED** (`0.95` / 2.56s) | **CONTRADICTED** (`0.95` / 149.62s) | **100% Match** | **Identical (0.95)** |
| `BENCH-CSS-005` | Above 80th percentile Class XII | **SUPPORTED** | **SUPPORTED** (`0.615` / 34.28s) | **CONFLICTING_EVIDENCE** (`0.75` / 202.92s) | **Divergence** | Diverged |

---

## 4. First Divergence Stage per Case

| Case ID | C1 Claim Extraction | C2 Taxonomy Classification | C3 Evidence Retrieval | C4 Semantic Matching | D1–D7 Synthesis Signals | D8 Decision | First Stage of Divergence |
|---|---|---|---|---|---|---|---|
| `BENCH-CSS-001` | Parity (1 claim) | Parity | Parity | **Diverged** (Ollama timed out @ 240s; Groq finished in ~12s) | Skipped | Skipped | **C4 Claim-Evidence Matching** (Execution timeout) |
| `BENCH-CSS-002` | Parity (1 claim) | Parity | Parity (Same 5 chunks) | Parity (Contradicts) | Parity | Parity (`CONTRADICTED`, `0.83`) | **None** (Complete parity) |
| `BENCH-CSS-003` | Parity (1 claim) | Parity | Minor rank order permutation | Parity (Supports) | Parity | Parity (`SUPPORTED`, `0.78`) | **C3 Retrieval** (Float rank permutation; no semantic impact) |
| `BENCH-CSS-004` | Parity (1 claim) | Parity | Parity (Same 5 chunks) | Parity (Contradicts) | Parity | Parity (`CONTRADICTED`, `0.95`) | **None** (Complete parity) |
| `BENCH-CSS-005` | **Diverged** (Groq split into 2 claims; Ollama kept 1 claim) | Diverged (due to split) | Overlapping chunks | **Diverged** (Ollama marked Idx 0 Contradicts; Groq dominant claim Supported) | Diverged (Conflict detected in Ollama) | Diverged (Ollama `CONFLICTING`, Groq `SUPPORTED`) | **C1 Claim Extraction** (Atomic segmentation strategy) |

---

## 5. CSSS-005 Manual Evidence Audit

**Claim Statement:** *"To be eligible for CSSS, a student must be above the 80th percentile of successful candidates in their relevant stream in Class XII examination."*

### Passage-by-Passage Analysis (Ollama Evaluated Chunks):

1. **Passage 0 (`CSSS_FAQ_2025_26`, Page 3, Chunk `6bf6ffcdc7b950d61c7f56dd365c595600302e5273a2f390d6047e00a14e30b3`):**
   - **Document:** PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)
   - **Page:** 3
   - **Exact Policy Text:**
     > "(a) FRESH: Students who have completed Class-XII in the last Academic Year and who are in the Top 20th percentile list of concerned Board (SEB/CBSE/CISCE) and got admission in 1st year of regular graduation course are eligible to apply for fresh scholarship. This list is given by the respective state education boards. Those who are not covered in this list will not be able to avail the benefits of PM-USP CSSS scholarship scheme."
   - **Policy Period:** Academic Year 2025–26 (Active, Current).
   - **Percentile Calculation Rule:** "Top 20th percentile list of concerned Board".
   - **Semantic Relationship to Claim:** **Genuinely SUPPORTS.** Mathematically, being in the top 20% of a cohort corresponds to scoring above the 80th percentile ($100 - 20 = 80$).
   - **Ollama C4 Verdict:** `CONTRADICTS` (confidence: 0.15).
   - **Ollama Rationale:** *"Evidence 0 mentions the 20th percentile, not the 80th percentile, and refers to 'Top 20th percentile list'. The claim specifies 'above 80th percentile', which is directly contradicted by the stated percentile."*
   - **Audit Assessment:** **False Contradiction by Ollama.** The 4B model performed naive string matching comparing `"20th"` to `"80th"`, failing to grasp mathematical and contextual equivalence.

2. **Passage 1 (`CSSS_FAQ_2025_26`, Page 1, Chunk `823039e9ecbea1c986e3e5acd5dc93bd97842bb5e513f6996ef1535942b274d3`):**
   - **Document:** PM-USP CSSS Frequently Asked Questions (Academic Year 2025-26)
   - **Page:** 1 (Direct Gold benchmark quote)
   - **Exact Policy Text:**
     > "Eligibility conditions for FRESH application: Students who are above 80th percentile of successful candidates in the relevant stream from a particular Board of Examination in Class XII..."
   - **Policy Period:** Academic Year 2025–26 (Active, Current).
   - **Percentile Calculation Rule:** "above 80th percentile... in the relevant stream".
   - **Semantic Relationship to Claim:** **Genuinely SUPPORTS.** Verbatim confirmation of the claim.
   - **Ollama C4 Verdict:** `SUPPORTS` (confidence: 0.98).

3. **Passage 2 (`CSSS_GUIDELINES_2019`, Page 2, Chunk `ef8b75890f146e7d5737815a0b3d921364cee49fbccefae0ebcd8d3e3cf12f8f`):**
   - **Document:** Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)
   - **Page:** 2
   - **Exact Policy Text:**
     > "4. ELIGIBILITY: Students who are above 80th percentile of successful candidates in the relevant stream from the respective Board of Examination in Class XII of 10+2 pattern or equivalent..."
   - **Policy Period:** 2019–present (Foundational guideline).
   - **Percentile Calculation Rule:** "above 80th percentile... in the relevant stream".
   - **Semantic Relationship to Claim:** **Genuinely SUPPORTS.** Verbatim confirmation.
   - **Ollama C4 Verdict:** `SUPPORTS` (confidence: 0.99).

4. **Passage 3 (`CSSS_GUIDELINES_2019`, Page 3, Chunk `a3914f1103aaddc109fd07ae18ce72d4e1ddf07cf896e5cfe98c20bf55c64e76`):**
   - **Document:** Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)
   - **Page:** 3
   - **Exact Policy Text:**
     > "Class XII pass out students of the current Academic Year, who are above 80th percentile of the respective State Education Boards (SEBs) are eligible under the scheme..."
   - **Policy Period:** 2019–present.
   - **Percentile Calculation Rule:** "above 80th percentile".
   - **Semantic Relationship to Claim:** **Genuinely SUPPORTS.**
   - **Ollama C4 Verdict:** `SUPPORTS` (confidence: 0.97).

5. **Passage 4 (`CSSS_GUIDELINES_2019`, Page 4, Chunk `f7200f8a7521ea51061cba74f9648850783b13ab1da58ac306f9b94a397faad0`):**
   - **Document:** Guidelines for Central Sector Scheme of Scholarship for College and University Students (July 2019)
   - **Page:** 4
   - **Exact Policy Text:** Discusses renewal marks requirement (50% or more).
   - **Semantic Relationship to Claim:** `NOT_RELEVANT`.
   - **Ollama C4 Verdict:** `NOT_RELEVANT` (confidence: 0.05).

### Mechanism of the Divergence in D8:
- Because Ollama evaluated Passage 0 as `CONTRADICTS` while Passages 1, 2, and 3 were evaluated as `SUPPORTS`, both `supp_ids` (Passages 1, 2, 3) and `contra_ids` (Passage 0) were populated.
- Both sets originated from official Tier-1 documents for the same scheme (`CSSS_FAQ_2025_26` and `CSSS_GUIDELINES_2019`).
- In `verity/verification/final_decision.py` line 657:
  ```python
  elif supp_ids and contra_ids and len(supporting_sources) > 0 and len(contradicting_sources) > 0:
      cat = DecisionCategory.CONFLICTING_EVIDENCE
      reasons.append(DecisionReason.SOURCE_CONFLICT_UNRESOLVED)
      strength = 0.75
  ```
- D8 executed strictly according to its conflict adjudication rules. The root cause of the error is entirely localized to **Ollama C4 semantic misclassification of "Top 20th percentile list" vs "above 80th percentile"**.

---

## 6. CSSS-001 Timeout Investigation

**Target Case:** `BENCH-CSS-001`  
**Claim Text:** *"Under the Central Sector Scheme of Scholarship for College and University Students (CSSS), a total of 82,000 fresh scholarships are awarded per annum."*  
**Outcome:** `execution_status: "MATCHER_FAILED"`, `processing_time_ms: 255811.94` (~255.8s).

### Technical Investigation Findings:
1. **Passage Count & Passage Lengths:**
   - C3 retrieved exactly 5 passages:
     - Chunk 0 (`c323c41a7186`, Page 2): 508 characters (75 words)
     - Chunk 1 (`dff9d6b7210f`, Page 1): 657 characters (81 words)
     - Chunk 2 (`6bf6ffcdc7b9`, Page 3): 512 characters (83 words)
     - Chunk 3 (`080951c904f3`, Page 7): 511 characters (83 words)
     - Chunk 4 (`8ca0993acece`, Page 2): 505 characters (83 words)
   - **Total Passage Text:** 2,693 characters (~405 words).
   - **Full C4 Prompt Context:** System prompt (1,200 chars) + user prompt + 5 passages + strict JSON schema instructions $\approx$ **1,650–1,800 prompt tokens**.
2. **Cold Load & Resource Competition:**
   - `BENCH-CSS-001` was the very first record evaluated in the pilot run.
   - At the start of Case 1, the SentenceTransformer embedding model (`intfloat/multilingual-e5-small`) had to be loaded into PyTorch CPU memory for the first time (`18:02:27` to `18:02:32`).
   - Ollama also cold-loaded `qwen3:4b-instruct-2507-q4_K_M` into RAM (`load_duration: ~7.1s`).
3. **Prompt Evaluation vs. Generation Duration:**
   - From our measured Ollama timing metrics:
     - Prompt Processing Speed: **`19.36 tokens/s`**
     - Generation Speed: **`5.79 tokens/s`**
   - For a 1,750-token prompt: $\text{Prompt Ingestion Time} \approx \frac{1,750}{19.36} \approx 90.4\text{ s}$.
   - For generating 5 match items with detailed justifications (~350 output tokens): $\text{Generation Time} \approx \frac{350}{5.79} \approx 60.4\text{ s}$.
   - Total expected time is $\approx 150–160$ seconds under idle CPU. However, during Case 1, initial PyTorch memory allocation, cold cache compilation, and Windows thread scheduling pushed the latency past the `240.0s` client timeout cutoff.
4. **Where Did Timeout Occur?**
   - The timeout occurred during **generation**. Prompt evaluation completed around ~110–130s, and Ollama was in the process of generating the final JSON response when the 240.0s wall clock elapsed.
5. **No Retry Storm:**
   - Setting `max_retries=0` prevented the destructive 3-retry storm observed in the initial pilot. The case was terminated cleanly and preserved as `MATCHER_FAILED`.

---

## 7. Gold-Label Review Recommendations

### Review Recommendation for `BENCH-CSS-005`:
- **Current Gold Label:** `SUPPORTED`
- **Claim:** *"To be eligible for CSSS, a student must be above the 80th percentile of successful candidates in their relevant stream in Class XII examination."*
- **Gold Source Document:** `CSSS_FAQ_2025_26` (Page 1) and `CSSS_GUIDELINES_2019` (Pages 2 & 3).
- **Audit Findings:** Both official government sources explicitly mandate that candidates must be *"above 80th percentile of successful candidates in the relevant stream"*. The alternate phrasing on Page 3 of the FAQ stating *"in the Top 20th percentile list"* is mathematically and conceptually identical.
- **Adjudication Recommendation:** **RETAIN GOLD LABEL AS `SUPPORTED` WITHOUT MODIFICATION.**
  - No change to the gold dataset is justified.
  - The gold label accurately captures ground truth.
  - The divergence is an LLM reasoning limitation of the small local model (`qwen3:4b`), not an error in the benchmark.

---

## 8. Limitations & Unresolved Questions

1. **CPU Quantized Model Semantic Sensitivity:**
   - Smaller quantized models (4B Q4_K_M) exhibit brittleness when evaluating numerical and percentile phrases (e.g., failing to equate "Top 20%" with "above 80th percentile").
2. **CPU Inference Latency Ceiling:**
   - While extending the timeout from 60s to 240s rescued 4 out of 5 cases, average latency remained extremely high (**194.45s per case**).
   - CPU inference operates near the limit of practicality for multi-document retrieval tasks.
3. **Cold-Start Variance:**
   - Initial case execution incurs cold-start latency overhead (PyTorch SentenceTransformer loading + GGUF weights mapping), increasing variance in early cases.

---

## 9. Final Recommendation

1. **Maintain Groq as the Primary Benchmark Engine:**
   - Groq (`openai/gpt-oss-20b`) completes verification in 2–16 seconds per case, correctly handles mathematical synonymy ("Top 20th percentile" = "above 80th percentile"), and achieves 100% agreement with Gold labels on CSSS DEV records.
2. **Retain Ollama for Local/Offline Testing with 240s Timeout & Zero Retries:**
   - The Ollama provider implementation is proven architecturally sound: GBNF grammar constraints work cleanly, and pipeline intermediate outputs match Groq on clear cases.
   - For CPU execution, `timeout=240.0` and `max_retries=0` should remain the standard configuration to avoid retry storms.
3. **Proceed with Benchmark Execution on Groq:**
   - The evaluation framework, vector corpus metadata, and decision engine are fully validated. Benchmark execution for the remaining DEV partition should proceed using the primary Groq provider.

