# 18 — Final Application Case Studies

## Case Study 1: Pradhan Mantri MUDRA Yojana (Tarun Category Boundaries)
Claim: *"The Tarun category covers loans above ₹5 lakh and up to ₹10 lakh under Pradhan Mantri MUDRA Yojana."*
1. **Run 1 (`job-5e2c58e40e18`, Phase 11.8.7):** Incorrectly routed to `LOCAL_C4` (`query_scheme="OTHER"`), retrieved PMAY-U & PM-JAY (`₹5 lakh` health cover) & PMUY (`Rs 12,000 cr`) -> **`PARTIALLY_SUPPORTED`** (`382.1s`).
2. **Run 2 (`job-a89d270a6838`, Phase 11.8.9/11.8.10):** Correctly routed to `EXTERNAL_OFFICIAL` (`msme.maharashtra.gov.in`), but `copy(DecisionConfig)` mutation raised `FrozenInstanceError` -> **`Unknown Verdict`** (`final_decision=null`, `440.2s`, populated `cache/ollama`).
3. **Run 3 (`job-57d51ac71bf8`, Phase 11.8.12):** Live `EXTERNAL_OFFICIAL` succeeded -> **`SUPPORTED` (`0.85`, `32.94s` with warmed LLM cache)**. Audit identified same-authority S3WaaS mirror bonus and unconditional `temporally_current`.
4. **Final Corrected Replay (Phase 11.8.13 Deterministic Replay):** **`SUPPORTED` (`0.70`)**, `1` independent publishing authority (`Commissionerate of MSME, Maharashtra`), temporal uncertainty disclosed. *(Deterministic replay, not a new live run.)*

## Case Study 2: PM Vishwakarma, NTR Bharosa, and Fictional Scheme Abstention (Phase 11.8.5 Live)
- **PM Vishwakarma (`CENTRAL`, Gemini):** Acquired 21.45 MB official PDF (`25 MiB` cap), `3` citations, grounded eligibility + prior credit-scheme exception.
- **NTR Bharosa Pension Scheme (`STATE`, Andhra Pradesh, Qwen3-4B):** Acquired AP government signed memo PDF (`sspensions.ap.gov.in`), zero `FrozenInstanceError`.
- **National Blue Mango Student Welfare Scheme XZQ847 (`CENTRAL`):** Rejected `5/5` Tavily candidates in `0.483s`, `INSUFFICIENT_EVIDENCE`, `0` LLM calls.
