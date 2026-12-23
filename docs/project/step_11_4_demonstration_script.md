# Step 11.4 — Demonstration and Viva Script

## 1. Opening & Problem Statement (1–2 min)
- **Problem:** LLMs frequently hallucinate or cite outdated eligibility rules when answering citizen queries about Indian government welfare schemes.
- **Solution:** **Verity AI** — an experimental evidence-grounded, temporally aware claim verification framework covering 5 schemes (`PM-KISAN`, `PM-JAY`, `PMAY-U`, `PMUY`, `CSSS`).

## 2. Architecture & UI Walkthrough (2 min)
- Show **Overview** (`http://localhost:3000`): live FastAPI status, PostgreSQL health, persisted run count, and 1,114-chunk C4 corpus.
- Show **Government Sources** (5 schemes, 19 registered sources, 14 indexed documents) and **AI Assistant** (honestly marked deferred/unavailable).

## 3. Recommended Exam-Safe Walkthrough: Workflow B (Saved Verification)
- Open **Verification History** and select saved run `e40c670f-c76e-4896-b137-7d90079e8d91` (*"Under PM-KISAN, eligible farmer families receive financial benefit support of Rs. 6,000 per year."*).
- Clearly state this is a **previously completed verification** (`SUPPORTED`, `decision_strength: 0.75`, `441.12s` live CPU duration).
- Open **Evidence Explorer** to show the retrieved official `pib.gov.in` and `pmkisan.gov.in` excerpts and source links.

## 4. Optional Workflow A (Live Verification — If Time Permits)
- Close heavy background apps. In **Verify Answer**, select `PM-KISAN`, enter a fresh single-condition claim, submit, show the elapsed timer (`mm:ss`) and single-worker concurrency guard, and explain that CPU-only `qwen3:4b-instruct-2507-q4_K_M` takes several minutes (~7 min).

## 5. Research Evaluation & Honest Findings (2 min)
- Open **Analytics** and cite the audited Phase 10.7 held-out TEST results (`N=100`): **B7 Verity AI C4 = 33.0% accuracy** (`31.37%` balanced accuracy, `0.2622` macro F1), **B5 Standalone Qwen3 = 27.0%**, **B6 Standard RAG = 40.0%**, **B3 Random Forest = 56.0%**.
- Emphasize: 90%+ targets were not achieved; Verity AI did not outperform all baselines; `B7` vs `B5` (`+6 pp`) was not statistically significant. Discuss CPU memory constraints, the 3-phase decoupled batch architecture (`scripts/run_step_10_5_4_2_decoupled.py`), and future work (stronger hardware/models, expanded curated corpus).
