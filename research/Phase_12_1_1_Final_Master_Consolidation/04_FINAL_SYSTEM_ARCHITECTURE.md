# 04 — Final System Architecture

Verity AI is organized into seven verified layers:
1. **Frontend (`Frontend/`):** Next.js `16.4.6` (React 19, TypeScript `5.7.3`, Tailwind CSS 4, shadcn/ui) with 8 views: Overview, Verify Answer, AI Assistant, Verification History, Evidence Explorer, Government Sources, Analytics, and Settings.
2. **Backend API (`verity/api/`):** FastAPI with shared single-worker CPU inference lock (`concurrency.py`), durable disk-backed HTTP `202` background verification jobs (`verify_jobs.py`), progress polling, and `LOCAL_C4` / `EXTERNAL_OFFICIAL` request validation (`scheme_validation.py`).
3. **Services (`verity/services/`):** `VerificationService` (`C1–C4`, `D0–D8`), `AssistantService` (`A1–A7` hybrid Qwen/Gemini QA), `ExternalPolicyEvidenceService`, and `VerificationPersistenceCoordinator`.
4. **Local Knowledge Base (`data/vector_store/`):** Frozen C4 FAISS `IndexFlatIP` (`1,114` chunks, `384`-d `intfloat/multilingual-e5-small`, `14` documents, `19` sources).
5. **External Knowledge Retrieval (`verity/search/`):** Opt-in Tavily discovery, `gov.in`/`nic.in` allowlisting, DNS SSRF checks, `25 MiB` streaming HTML/PDF acquisition (`DocumentAcquirer`), distinctive-token scheme/state filtering, immutable `dataclasses.replace` provenance stamping, and authority-aware source independence (`EXT-OFFICIAL-V1`).
6. **Verification Pipeline (`verity/claims/`, `verity/retrieval/`, `verity/verification/`):** `C1` extraction → `C2` classification → `C3` retrieval → `C4` matching → `D1` NLI (`cross-encoder/nli-deberta-v3-small`) → `D2` numerical consistency → `D3` temporal → `D4` contradiction → `D5` reliability → `D6` provenance → `D7` synthesis → `D8` final 6-class decision.
7. **Database (`verity/db/`):** PostgreSQL with SQLAlchemy 2.0 + Alembic across 6 core tables (`verification_runs`, `claims`, `evidence_records`, `verification_signals`, `provenance_records`, `external_search_logs`).
