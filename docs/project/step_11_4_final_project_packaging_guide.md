# Step 11.4 — Final Project Packaging & Backup Guide

## Delivery Structure
- **Project Index & Checklist:** [deliverables/Verity_AI_Final_Project/](file:///d:/Verity%20AI/deliverables/Verity_AI_Final_Project/) (`README.md`, `FINAL_SUBMISSION_CHECKLIST.md`).
- **Launcher Scripts:** [scripts/start_verity_ai.ps1](file:///d:/Verity%20AI/scripts/start_verity_ai.ps1), [scripts/stop_verity_ai.ps1](file:///d:/Verity%20AI/scripts/stop_verity_ai.ps1), [scripts/check_verity_ai.ps1](file:///d:/Verity%20AI/scripts/check_verity_ai.ps1).
- **Documentation:** `docs/project/step_11_1_*.md` through `step_11_4_*.md`.
- **Master Research Package:** [research/Verity_AI_Research_Evaluation/](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/) (including `13_B4_Linear_SVM_Supplement/`).

## Safe Archive & Backup Checklist
- **Include:** `verity/`, `Frontend/app/`, `Frontend/components/`, `Frontend/lib/`, `Frontend/public/`, `Frontend/package.json`, `Frontend/pnpm-lock.yaml`, `Frontend/pnpm-workspace.yaml`, `Frontend/.env.example`, `configs/default.yaml`, `pyproject.toml`, `scripts/`, `tests/`, `docs/`, `research/Verity_AI_Research_Evaluation/`, `data/sources.csv`, `data/evaluation/benchmark_dataset.jsonl`, `data/vector_store/`, `deliverables/`.
- **Exclude:** `Frontend/node_modules/`, `Frontend/.next/`, `.venv/`, `__pycache__/`, `logs/`, `.env` (secrets), `cache/`, and third-party model weights (`D:\AI_Models\Ollama`).
- **Database Backup:** Use `pg_dump` locally without committing credentials or private user records.
