# Verity AI — Final Technical Architecture (Phase 11.6.5)

- **Frontend:** Next.js `16.4.6` (React 19, TypeScript, Tailwind CSS) at `http://127.0.0.1:3000` with 8 integrated modules (Overview, Verify Answer, AI Assistant, Verification History, Evidence Explorer, Government Sources, Analytics, Settings).
- **Backend:** FastAPI single-worker (`uvicorn --workers 1`) at `http://127.0.0.1:8000` with shared `asyncio.Lock` (`verity/api/concurrency.py`) coordinating `POST /api/v1/verify` and `POST /api/v1/assistant/generate`.
- **AI & Retrieval Stack:** Local Ollama (`qwen3:4b-instruct-2507-q4_K_M`, `0edcdef34593`), `intfloat/multilingual-e5-small` (384-dim), Frozen C4 FAISS (`1,114` chunks), `cross-encoder/nli-deberta-v3-small`, canonical `O0` (`ecc66bcea2705ef7`), PostgreSQL persistence.
