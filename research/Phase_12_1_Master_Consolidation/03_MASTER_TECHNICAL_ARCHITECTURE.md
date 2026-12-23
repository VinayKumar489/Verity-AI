# 03 — Master Technical Architecture

## 1. Frontend (`Frontend/`)
- **Stack:** Next.js `16.4.6` (Turbopack), React `19.2.4`, TypeScript `5.7.3`, Tailwind CSS `4.x`, `pnpm` (`nodeLinker: hoisted`).
- **8 Modules:** Overview, Verify Answer (HTTP `202` background jobs + `localStorage` recovery), AI Assistant (Gemini Cloud / Qwen Local selector, structured JSON + Markdown fallback, expandable citations, conservative handoff deduplication), Verification History, Evidence Explorer, Government Sources, Analytics, Settings.

## 2. Backend (`verity/`)
- **Stack:** FastAPI, Pydantic v2, SQLAlchemy + PostgreSQL (`verification_runs`, `claims`, `evidence_records`, `verification_signals`, `provenance_records`, `external_search_logs`).
- **Core Services & Coordinators:**
  - `VerificationService` (`verity/services/verification_service.py`): Orchestrates `C1–C4` and `D0–D8`.
  - `AssistantService` (`verity/services/assistant_service.py`): Hybrid QA (`A1–A7`), multi-intent detection, adaptive planning, subtopic diversity, neighboring-chunk boundary expansion, policy version overlay (`v11.7.6`), PII pre-cloud guard.
  - `verity/api/concurrency.py`: Shared single-worker inference lock (`HTTP 429` contention guard).
  - `verity/api/verify_jobs.py`: Durable disk-backed HTTP `202` background job manager (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`, `INTERRUPTED`).

## 3. Canonical Verification Pipeline (`O0`, `ecc66bcea2705ef7`)
- **C1 (`verity/claims/extractor.py`):** Atomic factual claim extraction.
- **C2 (`verity/claims/classifier.py`):** Claim type classification (batch LLM call; graceful degradation with warning if unavailable).
- **C3 (`verity/retrieval/retriever.py`, `vector_store.py`):** Dense FAISS `IndexFlatIP` top-3 retrieval with scheme isolation and temporal filtering (`intfloat/multilingual-e5-small`, 384-dim).
- **C4 (`verity/claims/matcher.py`):** Compact schema evidence matching via `qwen3:4b-instruct-2507-q4_K_M`.
- **D0–D8 (`verity/verification/`):** NLI (`nli.py`, `cross-encoder/nli-deberta-v3-small`), fact extraction/normalization (`fact_extractor.py`, `fact_normalizer.py`), numerical consistency (`consistency.py`), temporal validation (`temporal.py`), contradiction detection (`contradiction.py`), source reliability (`source_reliability.py`), provenance (`provenance.py`), signal aggregation (`signal_aggregator.py`), and final decision (`final_decision.py`).
