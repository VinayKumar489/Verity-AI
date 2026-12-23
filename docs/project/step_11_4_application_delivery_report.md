# Step 11.4 — Application Delivery Report

## Verdict

**`LOCAL APPLICATION READY WITH PENDING MANUAL BROWSER VALIDATION`**

## Delivery Summary

1. **Startup, Diagnostics & Shutdown Automation:** Created and verified [scripts/start_verity_ai.ps1](file:///d:/Verity%20AI/scripts/start_verity_ai.ps1), [scripts/check_verity_ai.ps1](file:///d:/Verity%20AI/scripts/check_verity_ai.ps1), and [scripts/stop_verity_ai.ps1](file:///d:/Verity%20AI/scripts/stop_verity_ai.ps1). Services bind strictly to loopback (`127.0.0.1:8000` and `127.0.0.1:3000` / `http://localhost:3000`) with single-worker Uvicorn (`--workers 1`) and local Ollama overrides (`qwen3:4b-instruct-2507-q4_K_M`, `480.0s` timeout, `DATABASE__PERSIST_RUNS=true`).
2. **Saved & Live Demonstration Readiness:** Verified saved run `e40c670f-c76e-4896-b137-7d90079e8d91` in PostgreSQL for fast saved-result walkthroughs, and documented the live verification workflow (noting ~`441s` CPU inference latency).
3. **Offline B4 Research Supplement:** Generated [13_B4_Linear_SVM_Supplement/](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/13_B4_Linear_SVM_Supplement/) (`fig13_b4_linear_svm_roc_pr.{png,pdf,svg}`, `b4_roc_pr_summary.csv`, `b4_supplement_metadata.json`) from saved `decision_function` margins (`N=91`, micro ROC-AUC `0.8228`, micro AP `0.6192`) and updated [FIGURE_CATALOG.csv](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/FIGURE_CATALOG.csv).
4. **Pending User Action:** Complete interactive browser checks using [step_11_4_manual_browser_validation_checklist.md](file:///d:/Verity%20AI/docs/project/step_11_4_manual_browser_validation_checklist.md) and capture demonstration screenshots.
5. **Frozen Research Artifacts:** All 6 frozen historical reference hashes remain intact (`all_frozen_ok: true`).
