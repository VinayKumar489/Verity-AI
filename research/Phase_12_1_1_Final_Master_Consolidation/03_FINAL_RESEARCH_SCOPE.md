# 03 — Final Research Scope, Gaps, Methodology, and Applications

- **Research Scope (Frozen Benchmark):** `5` Indian Central welfare schemes, `1,114`-chunk C4 corpus, `N=100` DEV (`4` classes), `N=100` TEST (`6` classes), local `qwen3:4b-instruct-2507-q4_K_M` CPU inference.
- **Application Scope (Post-Benchmark):** Full-stack Next.js + FastAPI + PostgreSQL app, Hybrid AI Assistant (`Ollama` default + `gemini-2.5-flash` opt-in), durable HTTP `202` background verification jobs, and opt-in `EXTERNAL_OFFICIAL` Tavily official-domain verification (`EXT-OFFICIAL-V1`).
- **Identified Research Gaps:** (1) High false-`SUPPORTED` rates (`21–30` on TEST) in surface TF-IDF classifiers; (2) Cross-scheme and temporal leakage in naive RAG; (3) Lack of explicit numerical-boundary and source-authority safeguards in small-LLM verification.
- **Methodology:** Deterministic corpus ingestion (`B1–B6`), frozen split evaluation (`DEV` for ablations/tuning, `TEST` strictly held out until Phase 10.6), exact McNemar + Newcombe Method 10 paired CIs, and isolated post-benchmark engineering phases (`11.1–11.8.13`).
- **Practical Applications:** Citizen welfare eligibility self-check, policy-desk verification assistant, and auditable provenance reporting for e-governance portals.
