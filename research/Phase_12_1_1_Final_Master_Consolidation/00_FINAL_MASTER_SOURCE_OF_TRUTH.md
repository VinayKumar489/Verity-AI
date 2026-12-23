# Verity AI — Final Master Source of Truth (Phase 12.1.1)

**Generated:** 2026-12-22  
**Status:** Authoritative Consolidated Reference & Final Architecture Freeze  
**Research Benchmark Profile:** `O0` (`ecc66bcea2705ef7`) — `LOCAL_C4`  
**Extended Application Profile:** `EXT-OFFICIAL-V1` (`EXTERNAL_OFFICIAL`, post-benchmark)  
**Frozen Corpus:** C4 (`19` registered sources, `14` indexed documents, `1,114` chunks, `384`-dim `intfloat/multilingual-e5-small`, FAISS `IndexFlatIP`)

## 1. Strict Architecture Separation
1. **Research Benchmark Architecture (`LOCAL_C4` / `O0`):** Evaluated on `N=100` DEV (`4` active classes) and `N=100` held-out TEST (`6` classes). Uses frozen C4 corpus, `qwen3:4b-instruct-2507-q4_K_M`, `intfloat/multilingual-e5-small`, and `cross-encoder/nli-deberta-v3-small`. **All benchmark metrics belong exclusively to this architecture.**
2. **Post-Benchmark Application Extensions (`Gemini`, `Tavily`, `EXT-OFFICIAL-V1`):** Added after Phase 10.7 benchmark freeze (Phases 11.6–11.8.13). Includes Hybrid AI Assistant (`Ollama` + `gemini-2.5-flash`), durable HTTP `202` background verification jobs, and optional `EXTERNAL_OFFICIAL` Tavily retrieval with authority-aware source independence and temporal uncertainty safeguards. **Never attributed to historical DEV/TEST metrics.**

## 2. Authoritative Seven-System Experimental Results

| System | DEV Acc | DEV BalAcc | DEV Macro F1 | DEV W-F1 | DEV False SUP | TEST Acc | TEST BalAcc | TEST Macro F1 | TEST W-F1 | TEST False SUP | TEST False SUP on CON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 Logistic Regression | 0.58 | 0.4508 | 0.4568 | 0.5643 | 19 | 0.55 | 0.3330 | 0.3307 | 0.5179 | 21 | 11 |
| B2 Decision Tree | 0.42 | 0.3905 | 0.3505 | 0.4295 | 10 | 0.51 | 0.3095 | 0.2888 | 0.4470 | 30 | 19 |
| B3 Random Forest | 0.61 | 0.4138 | 0.4460 | 0.5846 | 24 | 0.56 | 0.3529 | 0.3496 | 0.5186 | 23 | 15 |
| B4 Linear SVM | 0.62 | 0.4694 | 0.4756 | 0.5962 | 20 | 0.54 | 0.3280 | 0.3295 | 0.4945 | 27 | 16 |
| B5 Standalone Qwen3-4B | 0.37 | 0.3484 | 0.2261 | 0.2872 | 0 | 0.27 | 0.1614 | 0.0922 | 0.1657 | 0 | 0 |
| B6 Corrected Standard RAG | 0.57 | 0.4897 | 0.5064 | 0.6525 | 0 | 0.40 | 0.2888 | 0.2493 | 0.4198 | 4 | 0 |
| B7 Verity AI C4 (O0) | 0.61 | 0.6449 | 0.5371 | 0.6228 | 2 | 0.33 | 0.3137 | 0.2622 | 0.3307 | 2 | 2 |

## 3. Final Application Freeze Status (Phase 11.8.13)
- **Backend Regression Matrix:** `367 passed, 0 failed, 0 skipped` across `19` suites (`172.26s`).
- **Frontend Build:** `npx tsc --noEmit` (`exit 0`), `pnpm build` (`exit 0`, Next.js `16.4.6` Turbopack).
- **Frozen Reference Integrity:** `6/6` frozen reference artifact SHA-256 hashes verified (`all_frozen_ok = true`).
