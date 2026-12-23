# Verity AI — Phase 10.5.4: Targeted Knowledge Corpus Expansion and Controlled Performance Evaluation

**Status:** C5 CORPUS BUILT & VALIDATED; K1 EVALUATION BLOCKED AT SMOKE TEST BY HOST MEMORY PRESSURE  
**Phase:** 10.5.4  
**Date:** 2026-11-28  
**Final Authoritative Verdict:** `EXPANSION BLOCKED — HARDWARE OR SOURCE AVAILABILITY LIMITATION`

---

## Executive Summary

Phase 10.5.4 executed a targeted official policy knowledge corpus expansion (**C5**) prioritizing Ayushman Bharat PM-JAY and Pradhan Mantri Ujjwala Yojana (PMUY), reconciled historical Phase 10.5.2 metrics, produced an independent 500-claim TRAIN dataset specification, and attempted a controlled two-arm corpus expansion evaluation (**K0** vs **K1**) on the 100-claim canonical DEV benchmark.

Key outcomes:
1. **Official Policy Knowledge Coverage Audit & C5 Expansion (COMPLETED)**:
   - Reconciled all 19 registered sources in `data/sources.csv` against the 14 indexed documents (1,114 chunks) in frozen corpus C4, identifying exact root causes for all 5 unindexed sources (`PMJAY_OPERATION_MANUAL_2022` NHA SPA shell, `PMJAY_PORTAL` timeout, `PMAYU_GUIDELINES_INDEX` missing local file, `CSSS_MINISTRY_PAGE` SPA shell/missing file, and `PMAYU_AMENDMENT_2023` 3-page scanned image-only PDF with 0 extractable characters).
   - Acquired **11 verified official `.gov.in` documents** (8 for AB PM-JAY: 5 NHA guideline PDFs + 3 PIB releases; 3 for PMUY: `pmuy.gov.in/about.html` + 2 PIB releases).
   - Built and validated an independently versioned **C5 corpus** (`data/corpus_versions/C5/`) and **384-d FAISS vector store** (`data/vector_store_c5/`) containing **1,274 chunks** (1,114 preserved C4 chunks + 160 new C5 chunks). AB PM-JAY coverage increased from **9 chunks (0.81%)** to **150 chunks (11.77%)** (a 16.7x increase), and PMUY increased from **70 chunks** to **89 chunks**.
2. **Regression Testing (COMPLETED)**:
   - Executed **361 deterministic unit/regression tests** across ingestion, chunking, metadata, vector store, retrieval, temporal filtering, scheme isolation, C4 optimization profile, and provenance: **361 passed, 0 failed**.
3. **Hardware Preflight & K1 Smoke Test Blocker (HALTED PER SECTION 4)**:
   - Although Ollama storage migration to `D:\AI_Models\Ollama` resolved disk space constraints (`C:` 34.22 GB free, `D:` 69.49 GB free), host physical RAM (15.68 GB total) had only **2.66 GB** available at preflight and dropped to **0.89 GB available (94.3% used)** during the K1 synthetic smoke test (`ollama app.exe` = 3,765.8 MB, `llama-server.exe` = 3,169.8 MB).
   - Under this memory pressure, `claim_matcher.match` timed out after **240.0s** (`Ollama API call timed out`). In accordance with Section 4 (*"If memory pressure or disk availability becomes unsafe, stop the affected stage and report the blocker"*), the 100-case K1 DEV evaluation was safely halted at smoke test.
4. **Frozen Reference Integrity (100% PRESERVED)**:
   - All six frozen reference artifacts passed SHA-256 verification before and after execution. Zero TEST split access occurred.

---

## 1. Hardware Preflight and Observed Resource Blocker

| Metric | Measured Value |
|---|---|
| Processor / Backend | Intel Core i5-1235U / CPU |
| Total Physical RAM | 15.68 GB |
| Available RAM (Preflight Start) | 2.66 GB (17.0% free) |
| Available RAM (During K1 Smoke Test) | **0.89 GB (94.3% used)** |
| C: Free Storage | 34.22 GB / 244.93 GB |
| D: Free Storage | 69.49 GB / 230.16 GB |
| `OLLAMA_MODELS` | `D:\AI_Models\Ollama` |
| LLM Model | `qwen3:4b-instruct-2507-q4_K_M` (ID `0edcdef34593`) |
| Embedding Model | `intfloat/multilingual-e5-small` (384-d) |
| Synthetic Ollama Ping Test | PASSED (`11.20s` -> `READY`) |
| K1 Full-Pipeline Smoke Test | **FAILED** (`240.0s` timeout in `claim_matcher.match`) |

During the K1 smoke test, `claim_extraction` (57.6s), `claim_classification` (48.9s), and `embedder_load` (10.5s) succeeded, but `ollama app.exe` (3,765.8 MB) and `llama-server.exe` (3,169.8 MB) consumed 6.9 GB of RAM simultaneously alongside desktop processes, leaving 0.89 GB free and causing CPU inference to exceed the 240s timeout.

---

## 2. Frozen Reference Integrity Verification

All six frozen reference artifacts were verified bit-for-bit before and after Phase 10.5.4:
- `data/evaluation/benchmark_dataset.jsonl`: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` (MATCH)
- `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl`: `a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb` (MATCH)
- `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`: `d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b` (MATCH)
- `data/sources.csv`: `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` (MATCH)
- `data/vector_store/faiss.index`: `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` (MATCH)
- `data/vector_store/chunks.json`: `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` (MATCH)

---

## 3. Reconciled Phase 10.5.2 Metrics (Raw JSONL Source of Truth)

| Arm | Accuracy | Balanced Acc | Active Macro Prec | Active Macro Rec | Active Macro F1 | Weighted F1 | False SUP | False SUP on CON | McNemar p (vs O0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **O0 (K0 Reference)** | 61.00% | 64.49% | 0.5392 | 0.6449 | 0.5371 | 0.6228 | 2 | 1 | — |
| **O1 (C4 + OPT-2)** | 64.00% | 65.53% | 0.5612 | 0.6553 | 0.5646 | 0.6578 | 2 | 1 | 0.3750 |
| **O2 (C4 + OPT-3)** | 49.00% | 57.81% | 0.5277 | 0.5781 | 0.4562 | 0.5411 | 1 | 0 | 0.0042 |
| **O3 (Combined)** | 52.00% | 59.20% | 0.5614 | 0.5920 | 0.4898 | 0.5776 | 1 | 0 | 0.0636 |
| **K1 (C5 Corpus)** | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ABORTED_AT_SMOKE_TEST |

**Note on Fixed Six-Class Macro Metrics:** Because `CONFLICTING_EVIDENCE` and `TEMPORALLY_UNDETERMINED` have 0 gold examples in the canonical DEV benchmark, their precision, recall, and F1 are `0.0`, mathematically capping fixed six-class macro metrics at `4/6` of active macro metrics. O1 remains an experimental candidate (below the 67% balanced accuracy promotion threshold), and OPT-3 remains disabled for the tested configuration.

---

## 4. Official Policy Coverage Audit & C5 Expansion

### 4.1 Root Causes of C4 Unindexed Sources
1. `PMJAY_OPERATION_MANUAL_2022`: Missing local file; `nha.gov.in` URL returns a 3,843-byte React/SPA HTML shell instead of a PDF.
2. `PMJAY_PORTAL`: Missing local file; `pmjay.gov.in/resources/documents` timed out.
3. `PMAYU_GUIDELINES_INDEX`: Missing local HTML file.
4. `CSSS_MINISTRY_PAGE`: Missing local file; `education.gov.in` URL returns a 7,613-byte SPA shell.
5. `PMAYU_AMENDMENT_2023`: Local PDF exists (1,198,967 bytes, 3 pages), but is a scanned image-only PDF with 0 extractable text characters.

### 4.2 C4 vs C5 Corpus Comparison

| Welfare Scheme | C4 Chunks | New C5 Chunks | C5 Chunks | % of C5 Corpus |
|---|---:|---:|---:|---:|
| PM Awas Yojana Urban | 833 | 0 | 833 | 65.38% |
| Ayushman Bharat PM-JAY | 9 | **+141** | **150** | **11.77%** |
| PM-KISAN | 106 | 0 | 106 | 8.32% |
| National Scholarship Portal - CSSS | 96 | 0 | 96 | 7.54% |
| PM Ujjwala Yojana | 70 | **+19** | **89** | **6.99%** |
| **Total** | **1,114** | **+160** | **1,274** | **100.00%** |

All 160 new chunks were embedded using `intfloat/multilingual-e5-small` (384-d, L2-normalized, `batch_size=16`) into `data/vector_store_c5/faiss.index` and `chunks.json` with 100% vector-to-chunk alignment, 0 empty chunks, and 0 duplicate passages.

---

## 5. Independent 500-Claim TRAIN Dataset Specification

A complete specification is recorded in [step_10_5_4_train_500_dataset_specification.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_train_500_dataset_specification.json) (100 claims per scheme across all 5 schemes, 700 total labeled claims with DEV and TEST), incorporating human verification, exact/near-duplicate screening, policy-family overlap audits, and clear documentation that supervised TRAIN data aids traditional ML classifiers (B1–B4) rather than frozen pretrained LLM weights.

---

## 6. Deliverables Inventory

All 12 required Phase 10.5.4 deliverables have been generated and verified:
1. [step_10_5_4_knowledge_corpus_expansion_report.md](file:///d:/Verity%20AI/docs/research/step_10_5_4_knowledge_corpus_expansion_report.md)
2. [step_10_5_4_hardware_preflight.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_hardware_preflight.json)
3. [step_10_5_4_source_coverage_audit.csv](file:///d:/Verity%20AI/research/reports/step_10_5_4_source_coverage_audit.csv)
4. [step_10_5_4_new_source_manifest.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_new_source_manifest.json)
5. [step_10_5_4_corpus_comparison.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_corpus_comparison.json)
6. [step_10_5_4_authoritative_metrics.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_authoritative_metrics.json)
7. [step_10_5_4_comparative_metrics.csv](file:///d:/Verity%20AI/research/reports/step_10_5_4_comparative_metrics.csv)
8. [step_10_5_4_case_transition_ledger.csv](file:///d:/Verity%20AI/research/reports/step_10_5_4_case_transition_ledger.csv)
9. [step_10_5_4_train_500_dataset_specification.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_train_500_dataset_specification.json)
10. [step_10_5_4_integrity_manifest.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_integrity_manifest.json)
11. [step_10_5_4_statistical_comparisons.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_statistical_comparisons.json)
12. [step_10_5_4_resource_usage.json](file:///d:/Verity%20AI/research/reports/step_10_5_4_resource_usage.json)

---

## 7. Immediate Next Recommendation & Final Verdict

- **Immediate Next Research Action:** **Resolve a material hardware or data integrity blocker** — specifically, close background desktop applications (`ollama app.exe` GUI / browser / background updaters) or run Ollama headlessly (`ollama serve`) so at least 6–8 GB of physical RAM is free before executing the 100-case K1 DEV evaluation over the already-built C5 corpus.
- **Final Verdict:** `EXPANSION BLOCKED — HARDWARE OR SOURCE AVAILABILITY LIMITATION`

