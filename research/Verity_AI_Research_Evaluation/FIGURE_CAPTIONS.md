# Figure Captions

### FIG-01: DEV vs TEST Verdict Class Distribution
- **Split:** DEV & TEST (N=200 (100 DEV + 100 TEST))
- **Caption:** Verdict class distribution across DEV (N=100, 4 active classes) and held-out TEST (N=100, 6 active classes).
- **Limitations:** DEV lacks CONFLICTING_EVIDENCE and TEMPORALLY_UNDETERMINED gold examples.

### FIG-02: TEST Scheme-by-Verdict Distribution
- **Split:** TEST (N=100 TEST)
- **Caption:** Distribution of the 100 held-out TEST claims across 5 Indian welfare schemes and 6 verdict classes.
- **Limitations:** Each scheme has 20 TEST claims.

### FIG-03: Claim Length Distribution
- **Split:** DEV & TEST (N=200)
- **Caption:** Word-count distribution of canonical DEV and TEST claims.
- **Limitations:** Length does not measure semantic complexity.

### FIG-04: Held-Out TEST Seven-System Performance Comparison
- **Split:** TEST (N=100 TEST per system (700 total))
- **Caption:** Seven-system held-out TEST performance (N=100) relative to the aspirational 90% engineering target.
- **Limitations:** None of the evaluated systems reached the aspirational 90% target.

### FIG-05: TEST Model-Metric Heatmap
- **Split:** TEST (N=100 TEST per system)
- **Caption:** Summary heatmap of accuracy, balanced accuracy, macro/weighted F1, MCC, and Cohen's kappa on TEST.
- **Limitations:** MCC and Kappa can differ in scale from [0,1] accuracy metrics.

### FIG-06: Combined TEST Confusion Matrices (B1-B7)
- **Split:** TEST (700 TEST records)
- **Caption:** Six-class confusion matrices for B1-B7 on held-out TEST (N=100 per system).
- **Limitations:** Rows = gold verdict; Columns = predicted verdict.

### CM-TEST-B1: TEST Confusion Matrix (B1)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B1 (Logistic Regression) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B2: TEST Confusion Matrix (B2)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B2 (Decision Tree) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B3: TEST Confusion Matrix (B3)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B3 (Random Forest) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B4: TEST Confusion Matrix (B4)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B4 (Linear SVM) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B5: TEST Confusion Matrix (B5)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B5 (Standalone Qwen3-4B) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B6: TEST Confusion Matrix (B6)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B6 (Standard Dense RAG (C4)) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-TEST-B7: TEST Confusion Matrix (B7)
- **Split:** TEST (N=100)
- **Caption:** Confusion matrix for B7 (Verity AI C4 (O0)) on TEST (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B1: DEV Confusion Matrix (B1)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B1 (Logistic Regression) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B2: DEV Confusion Matrix (B2)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B2 (Decision Tree) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B3: DEV Confusion Matrix (B3)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B3 (Random Forest) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B4: DEV Confusion Matrix (B4)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B4 (Linear SVM) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B5: DEV Confusion Matrix (B5)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B5 (Standalone Qwen3-4B) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B6: DEV Confusion Matrix (B6)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B6 (Standard Dense RAG (C4)) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### CM-DEV-B7: DEV Confusion Matrix (B7)
- **Split:** DEV (N=100)
- **Caption:** Confusion matrix for B7 (Verity AI C4 (O0)) on DEV (N=100).
- **Limitations:** Absent gold classes in DEV marked N/A for row-normalized recall.

### FIG-CORR-TEST: TEST Binary Correctness Correlation Matrix
- **Split:** TEST (N=100)
- **Caption:** Pairwise phi correlation of case-level correctness on TEST (N=100).
- **Limitations:** Correlation measures association, not causal dependence.

### FIG-CORR-DEV: DEV Binary Correctness Correlation Matrix
- **Split:** DEV (N=100)
- **Caption:** Pairwise phi correlation of case-level correctness on DEV (N=100).
- **Limitations:** Correlation measures association, not causal dependence.

### FIG-07: TEST False SUPPORTED Error Comparison
- **Split:** TEST (N=100 (53 non-SUPPORTED, 27 CONTRADICTED))
- **Caption:** False SUPPORTED error counts across all 7 systems on held-out TEST (N=100).
- **Limitations:** Low false SUPPORTED counts do not independently prove real-world safety.

### FIG-08: TEST Statistical Forest Plot (Newcombe 95% CIs)
- **Split:** TEST (N=100 paired claims)
- **Caption:** Primary (P1, P2) and BH-FDR secondary paired accuracy comparisons on held-out TEST (N=100).
- **Limitations:** Non-significant P1/P2 differences do not imply statistical equivalence.

### FIG-09: DEV vs TEST Accuracy Comparison
- **Split:** DEV & TEST (N=100 DEV, N=100 TEST)
- **Caption:** Comparison of DEV accuracy (240s LLM timeout; pooled OOF for B1-B4) vs TEST accuracy (480s timeout; full-DEV fit for B1-B4).
- **Limitations:** DEV has 4 gold classes; TEST has 6 gold classes.

### FIG-10: 4-Class ROC and Precision-Recall Curves (B1-B3)
- **Split:** TEST (4-class subset, N=91) (N=91 TEST (excludes 9 TEST claims in classes absent from DEV))
- **Caption:** Micro-averaged ROC and PR curves for probability-outputting classifiers (B1-B3) over the 91 TEST claims belonging to the 4 DEV-trained classes.
- **Limitations:** B4 (LinearSVM decision_function) and hard-label LLMs B5-B7 excluded; 2 absent classes cannot be scored.

### FIG-11: Optimization & C5 Corpus Expansion Comparison
- **Split:** DEV (N=100 DEV)
- **Caption:** Comparison of frozen O0 against exploratory O1-O3 and C5 corpus expansion K1 on DEV (N=100).
- **Limitations:** K1 used 480s timeout vs 240s for O0-O3.

### FIG-12: Three-Phase Memory-Efficient Decoupled Architecture
- **Split:** Architecture (N/A (System Diagram))
- **Caption:** Three-phase decoupled execution architecture isolating Ollama and PyTorch/FAISS memory lifetimes.
- **Limitations:** Equivalence validated on deterministic mocked fixtures.