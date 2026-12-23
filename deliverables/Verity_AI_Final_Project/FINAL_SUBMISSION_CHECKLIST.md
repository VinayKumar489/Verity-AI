# Verity AI — Final Project Submission Checklist

## 1. Application & Launcher Readiness
- [x] `scripts/start_verity_ai.ps1`, `scripts/stop_verity_ai.ps1`, `scripts/check_verity_ai.ps1` created and verified
- [x] Frontend Next.js `16.4.6` production build (`pnpm build`) and `tsc --noEmit` passing (`0` errors)
- [x] `207` backend, assistant, hybrid-provider, and background-job regression tests passing (`0` failed, `0` skipped)
- [x] Hybrid AI Assistant (Gemini Cloud `gemini-2.5-flash` + Qwen Local `qwen3:4b-instruct-2507-q4_K_M`) with structured rendering, policy version overlay (`v11.7.6`), and conservative handoff deduplication validated
- [x] Durable HTTP `202 Accepted` background verification jobs (`POST /api/v1/verify/jobs`), frontend job recovery, and PostgreSQL persistence validated (`job-7e9664ed4f22` -> `68ac05fa-d117-42bd-973c-d33999986b8d`)
- [ ] **PENDING USER ACTION:** Complete manual browser walkthrough using [step_11_7_4_manual_browser_validation_checklist.md](file:///d:/Verity%20AI/research/reports/step_11_7_4_manual_browser_validation_checklist.md) and capture demonstration screenshots

## 2. Research & Documentation Package
- [x] Master research package preserved at [research/Verity_AI_Research_Evaluation/](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/)
- [x] B4 Linear SVM (`decision_function`) ROC/PR supplement added in [13_B4_Linear_SVM_Supplement/](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/13_B4_Linear_SVM_Supplement/)
- [x] All 6 frozen historical reference hashes verified intact (`all_frozen_ok = true`, `O0` fingerprint `ecc66bcea2705ef7`)
- [x] Phase 11.7.6 Closure, Background Job Architecture, Policy Overlay, Known Limitations, and Demonstration Guide completed in `research/reports/`

## 3. Distribution & Backup Exclusions
When creating a submission archive, **exclude**: `Frontend/node_modules/`, `Frontend/.next/`, `.venv/`, `__pycache__/`, `logs/`, `.env`, `cache/`, and third-party model weights (`D:\AI_Models\Ollama`). Include source code, `pyproject.toml`, `Frontend/package.json`, `Frontend/pnpm-lock.yaml`, `configs/default.yaml`, `docs/project/`, `scripts/`, and `research/Verity_AI_Research_Evaluation/`.
