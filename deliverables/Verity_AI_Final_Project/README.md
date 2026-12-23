# Verity AI — Evidence-Grounded Welfare Policy Verification

**Verity AI** is an experimental, evidence-grounded, and temporally aware government welfare policy verification framework covering five Indian government welfare schemes (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, and `National Scholarship Portal - CSSS`).

## Technology Stack & Hybrid Architecture
- **Frontend:** Next.js `16.4.6`, React `19.2.4`, TypeScript `5.7.3`, Tailwind CSS `4.x` (`pnpm` with `nodeLinker: hoisted`)
- **Backend:** FastAPI, Pydantic v2, SQLAlchemy + PostgreSQL, durable HTTP `202` background verification job manager (`cache/verify_jobs/`)
- **Claim Verification (`O0` Canonical):** Ollama (`qwen3:4b-instruct-2507-q4_K_M`, ID `0edcdef34593`, fingerprint `ecc66bcea2705ef7`), `intfloat/multilingual-e5-small` (384-dim), FAISS `IndexFlatIP` (`1,114`-chunk C4 corpus), NLI (`cross-encoder/nli-deberta-v3-small`)
- **AI Assistant (Hybrid Providers):**
  - **Qwen Local (`ollama`, backend default):** Offline capable, CPU-only (`qwen3:4b-instruct-2507-q4_K_M`).
  - **Gemini Cloud (`gemini`, selectable experimental option):** `gemini-2.5-flash` with structured JSON output, assistant-only policy version overlay (`v11.7.6`), and PII pre-cloud guard.

## Secure Configuration & Startup (Loopback-Only)
1. Configure `GEMINI_API_KEY` in the backend `.env` file (never expose keys in `Frontend/` or logs).
2. Ensure PostgreSQL and Ollama (`OLLAMA_MODELS=D:\AI_Models\Ollama`) are running.
3. Start: `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1`
4. Open `http://localhost:3000` (API at `http://127.0.0.1:8000`).
5. Diagnostics: `powershell -ExecutionPolicy Bypass -File scripts\check_verity_ai.ps1`
6. Stop: `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`

## Assistant & Background Verification Workflow
- **8 Integrated Modules:** Overview, Verify Answer, **AI Assistant** (selectable Gemini Cloud / Qwen Local, structured sections & citations, `NOT_YET_VERIFIED` status, conservative handoff deduplication), Verification History, Evidence Explorer, Government Sources, Analytics, Settings.
- **Background Verification (`POST /api/v1/verify/jobs`):** Submits verification asynchronously (`202 Accepted`), polls stage/claim progress across navigation and page refreshes, recovers completed reports from disk/PostgreSQL, and preserves single-worker concurrency (`POST /api/v1/verify` remains available synchronously).

## Demonstration Procedure & Known Limitations
- **Live Demo:** Use Gemini Cloud (or Qwen Local offline) in AI Assistant for PM-KISAN eligibility, then run a concise 1-claim verification in **Verify Answer** (`~3.4` min uncached) and inspect saved 10-claim run `9d909c52-c52b-4165-b9f7-04431ae90d59` in **Verification History** (see `research/reports/step_11_7_6_final_demonstration_guide.md`).
- **Known Limitations:** Gemini Cloud can return transient `503 UNAVAILABLE` during peak demand (explicit Retry / Switch to Qwen Local controls provided); CPU-only multi-claim verification takes several minutes; in-flight jobs cannot resume mid-claim if the backend restarts (`INTERRUPTED`).
- **Research Context:** On the 100-claim held-out TEST benchmark, canonical Verity AI `O0` achieved **33.00% accuracy** (`61.00%` on DEV). Gemini assistant enhancements do not alter historical `O0` accuracy. Always consult official government portals before making welfare decisions.
