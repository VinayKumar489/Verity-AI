# Step 11.7.6 — Final Demonstration Guide

1. **Startup:** Start PostgreSQL, Ollama (`ollama serve`), FastAPI backend (`uvicorn verity.api.main:app --host 127.0.0.1 --port 8000`), and Next.js frontend (`pnpm start` or `pnpm dev` in `Frontend/`).
2. **Overview & Settings:** Show separation between **Claim Verification (Canonical O0, `ecc66bcea2705ef7`, Frozen C4 1,114 chunks)** and **AI Assistant Hybrid Providers (Gemini Cloud vs Qwen Local)**.
3. **Live AI Assistant Demo:** Select **Gemini Cloud** (or **Qwen Local** offline), choose `PM-KISAN`, and ask `"Who is eligible to receive benefits under the PM-KISAN scheme?"`. Highlight structured sections, inline `[i]` badges, expandable official citations, and `Not Yet Verified` status.
4. **Live Background Verification Demo (Concise Single Claim):** Click **Verify Answer** (or submit a concise 1-claim statement such as `"Under PM-KISAN, eligible farmer families receive Rs. 6,000 per year in three equal instalments."` with `2024-06-01`). Show HTTP `202` job submission, real stage polling, refresh recovery, and PostgreSQL persistence (~3.4 minutes uncached).
5. **Historical Multi-Claim Walkthrough:** Open saved run `9d909c52-c52b-4165-b9f7-04431ae90d59` in **Verification History** to demonstrate a 10-claim breakdown (`PARTIALLY_SUPPORTED`, `0.77` avg strength) without waiting 23 minutes live.
