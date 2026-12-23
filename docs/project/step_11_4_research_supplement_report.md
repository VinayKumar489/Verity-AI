# Step 11.4 — Offline B4 Linear SVM Research Supplement Report

## Scope
Generated without retraining or model inference using the saved `decision_function` margins in [eval_test_step_10_6_B4_linear_svm.jsonl](file:///d:/Verity%20AI/data/evaluation/results/eval_test_step_10_6_B4_linear_svm.jsonl).

## Results (`N=91` Common 4-Class TEST Subset)
- **Evaluated Subset:** `91` of `100` TEST claims belonging to the `4` DEV-trained classes (`CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `PARTIALLY_SUPPORTED`, `SUPPORTED`). The remaining `9` TEST claims (`CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`) have no trained LinearSVC class and are excluded from OvR scoring.
- **Micro-Averaged ROC-AUC (`N=91`):** `0.8228`
- **Micro-Averaged Average Precision (`N=91`):** `0.6192`
- **Qualification:** Uncalibrated `LinearSVC` decision margins are valid for ranking-based ROC and Precision-Recall curves, but are **not** calibrated probabilities.

## Generated Artifacts
- [fig13_b4_linear_svm_roc_pr.png](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/13_B4_Linear_SVM_Supplement/fig13_b4_linear_svm_roc_pr.png) (plus `.pdf` and `.svg`)
- [b4_roc_pr_summary.csv](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/13_B4_Linear_SVM_Supplement/b4_roc_pr_summary.csv)
- [b4_supplement_metadata.json](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/13_B4_Linear_SVM_Supplement/b4_supplement_metadata.json)
- Updated [FIGURE_CATALOG.csv](file:///d:/Verity%20AI/research/Verity_AI_Research_Evaluation/FIGURE_CATALOG.csv) (`FIG-13`).
