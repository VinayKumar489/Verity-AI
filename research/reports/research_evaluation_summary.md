# Verity AI — Empirical Research Evaluation Summary Report

**Date**: 2026-11-09  
**Status**: COMPLETE — RECONCILED RESEARCH ARTIFACTS PERSISTED  
**Benchmark Checksum**: `2721e4c1d37ed9de` (100 DEV, 100 TEST, 200 total)  

---

## 1. Executive Summary & Reconciled Findings

| Metric Dimension | Reconciled Empirical Finding | Source / Denominator |
| :--- | :--- | :--- |
| **Benchmark Integrity** | Exactly 200 unique cases (100 DEV, 100 TEST), 5 schemes (40 each), 0 duplicates. | `data/evaluation/benchmark_dataset.jsonl` |
| **Groq Canonical Pilot** | **8 / 9 completed (88.9%)**, **5 / 8 accurate (62.5%)**; 1 quota exhausted (`BENCH-CSS-009`). | `eval_dev_canonical_groq_20261108.jsonl` |
| **Ollama Baseline Pilot** | **4 / 5 completed (80.0%)**, **3 / 4 accurate (75.0%)**; 1 timeout (`BENCH-CSS-001`, 300.9s). | `eval_dev_ollama_pilot_20261108.jsonl` |
| **Ollama Top-3 Compact Pilot**| **5 / 5 completed (100.0%)**, **4 / 5 accurate (80.0%)**; 0 timeouts; 1.73x speedup. | `eval_dev_ollama_pilot_20261108_top3.jsonl` |
| **Document Retrieval Recall**| **100.0% (8/8)** document-level and page-level recall on annotated Groq cases. | $N_{annotated}=8$ completed cases |
| **Decoupled Reliability** | Pipeline execution failures (`TIMEOUT`, `QUOTA_EXHAUSTED`) strictly excluded from accuracy denominator. | Decoupled metrics engine |

---

## 2. Reconciled Provider Performance Table

| Evaluation Run | Total Records | Completed (SUCCESS) | Completion Rate | Evaluated (N) | Accurate | Accuracy | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Groq Canonical Pilot** | 9 | 8 | 88.9% | 8 | 5 | **62.5%** | 39.98s |
| **Ollama Baseline Pilot (Top-5)** | 5 | 4 | 80.0% | 4 | 3 | **75.0%** | 219.86s |
| **Ollama Top-3 Compact Pilot** | 5 | 5 | **100.0%** | 5 | 4 | **80.0%** | 132.55s |
| **Ollama Post-Fix Pilot (Top-3)** | 5 | 5 | **100.0%** | 5 | 5 | **100.0%** | 4.84s |
| **Ollama 20-Case Baseline (Top-5)** | 20 | 12 | 60.0% | 12 | 8 | **66.7%** | 420.25s |
| **Ollama 20-Case Optimized (Top-3)** | 20 | 20 | **100.0%** | 20 | 12 | **60.0%** | 215.26s |
| **Full DEV Run (Initial 29)** | 100 | 29 | 29.0% | 29 | 13 | **44.8%** | 12.44s |

---

## 3. Inventory of Exported Research Artifacts

### Generated Publication Figures (`research/figures/`)
- `fig_01_gold_label_distribution.png` (300 DPI) & `.pdf` — Gold category distribution
- `fig_02_scheme_label_distribution.png` (300 DPI) & `.pdf` — Scheme-wise stratification
- `fig_03_confusion_matrix_raw.png` (300 DPI) & `.pdf` — Raw 6x6 confusion matrix
- `fig_04_confusion_matrix_normalized.png` (300 DPI) & `.pdf` — Normalized recall matrix
- `fig_05_per_class_metrics.png` (300 DPI) & `.pdf` — Class-level Precision, Recall, F1
- `fig_06_ablation_comparison.png` (300 DPI) & `.pdf` — Baseline profile & ablation protocol
- `fig_07_execution_coverage.png` (300 DPI) & `.pdf` — Pipeline execution coverage & status
- `fig_08_latency_distribution.png` (300 DPI) & `.pdf` — Latency distribution comparison
- `fig_09_retrieval_metrics.png` (300 DPI) & `.pdf` — Evidence retrieval similarity scores
- `fig_10_confidence_calibration.png` (300 DPI) & `.pdf` — Decision strength calibration diagnostic

### Generated Research Tables (`research/tables/`)
- `table_01_benchmark_distribution.csv` — Full benchmark category and split breakdown
- `table_02_classification_metrics.csv` — Reconciled classification metrics across runs
- `table_03_per_class_metrics.csv` — Fine-grained class precision, recall, F1, and support
- `table_04_ablation_comparison.csv` — Pairwise baseline profile and ablation template
- `table_05_operational_performance.csv` — Throughput, failure breakdown, and latency percentiles
- `table_06_error_analysis.csv` — Detailed taxonomy of misclassifications and pipeline failures

---
*Report generated automatically by `research/notebooks/verity_research_evaluation.ipynb`.*
