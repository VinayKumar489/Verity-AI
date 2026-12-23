# Step 11.1 — Research Package Closure Check

## Scope

Bounded offline verification of [research/Verity_AI_Research_Evaluation/](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/) and the six frozen historical reference artifacts. No new model training, inference, or figure regeneration was performed.

## Verification Results

1. **Frozen Reference Hashes (`all_frozen_ok: true`):**
   - `data/evaluation/benchmark_dataset.jsonl` (`2721e4c1d37e...`) — Match: `True`
   - `data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl` (`a6f834bbafa5...`) — Match: `True`
   - `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl` (`d73427bdd319...`) — Match: `True`
   - `data/sources.csv` (`355ae3ec3698...`) — Match: `True`
   - `data/vector_store/faiss.index` (`d0e0fa595bb5...`) — Match: `True`
   - `data/vector_store/chunks.json` (`0015b12d7f1f...`) — Match: `True`
2. **File & Figure Inventory:**
   - Total files in `research/Verity_AI_Research_Evaluation/`: `157`
   - Rendered figures: `56` PNG, `28` PDF, `28` SVG (`28` unique figures).
3. **PNG DPI Check (via Pillow `Image.info.get('dpi')`):**
   - `44` PNG files at `(299.9994, 299.9994)` (~300 DPI).
   - `12` PNG files at `(599.9988, 599.9988)` (~600 DPI).
4. **Linear SVM (`B4`) Score Type Check:**
   - Inspected [eval_test_step_10_6_B4_linear_svm.jsonl](file:///d:/Verity%20AI/data/evaluation/results/eval_test_step_10_6_B4_linear_svm.jsonl): `score_type` is `"decision_function"` across 4 classes (`CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `PARTIALLY_SUPPORTED`, `SUPPORTED`). ROC/PR curves for B4 therefore use raw LinearSVC decision margins rather than calibrated probabilities.
