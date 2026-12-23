# Verity AI — Publication-Ready Research Tables

## Table 1: Held-Out TEST Seven-System Comparative Performance (N=100)

| system | name | accuracy | error_rate | balanced_accuracy | active_macro_precision | active_macro_recall | active_macro_f1 | fixed6_macro_f1 | weighted_f1 | mcc | cohens_kappa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | Logistic Regression | 0.55 | 0.45 | 0.333 | 0.3335 | 0.333 | 0.3307 | 0.3307 | 0.5179 | 0.3025 | 0.2979 |
| B2 | Decision Tree | 0.51 | 0.49 | 0.3095 | 0.3386 | 0.3095 | 0.2888 | 0.2888 | 0.447 | 0.2453 | 0.2226 |
| B3 | Random Forest | 0.56 | 0.44 | 0.3529 | 0.3534 | 0.3529 | 0.3496 | 0.3496 | 0.5186 | 0.3132 | 0.3043 |
| B4 | Linear SVM | 0.54 | 0.46 | 0.328 | 0.3457 | 0.328 | 0.3295 | 0.3295 | 0.4945 | 0.2722 | 0.2596 |
| B5 | Standalone Qwen3-4B | 0.27 | 0.73 | 0.1614 | 0.2194 | 0.1614 | 0.0922 | 0.0922 | 0.1657 | 0.0721 | 0.047 |
| B6 | Standard Dense RAG (C4) | 0.4 | 0.6 | 0.2888 | 0.2774 | 0.2888 | 0.2493 | 0.2493 | 0.4198 | 0.2504 | 0.2323 |
| B7 | Verity AI C4 (O0) | 0.33 | 0.67 | 0.3137 | 0.3168 | 0.3137 | 0.2622 | 0.2622 | 0.3307 | 0.1717 | 0.153 |

## Table 2: DEV Seven-System Comparative Performance (N=100)

| system | name | accuracy | error_rate | balanced_accuracy | active_macro_precision | active_macro_recall | active_macro_f1 | fixed6_macro_f1 | weighted_f1 | mcc | cohens_kappa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | Logistic Regression | 0.58 | 0.42 | 0.4508 | 0.5255 | 0.4508 | 0.4568 | 0.3045 | 0.5643 | 0.2701 | 0.2679 |
| B2 | Decision Tree | 0.42 | 0.58 | 0.3905 | 0.3563 | 0.3905 | 0.3505 | 0.2337 | 0.4295 | 0.1473 | 0.1374 |
| B3 | Random Forest | 0.61 | 0.39 | 0.4138 | 0.6464 | 0.4138 | 0.446 | 0.2973 | 0.5846 | 0.2965 | 0.2872 |
| B4 | Linear SVM | 0.62 | 0.38 | 0.4694 | 0.5469 | 0.4694 | 0.4756 | 0.317 | 0.5962 | 0.3299 | 0.3241 |
| B5 | Standalone Qwen3-4B | 0.37 | 0.63 | 0.3484 | 0.3803 | 0.3484 | 0.2261 | 0.1508 | 0.2872 | 0.2201 | 0.1569 |
| B6 | Standard Dense RAG (C4) | 0.57 | 0.43 | 0.4897 | 0.5924 | 0.4897 | 0.5064 | 0.3376 | 0.6525 | 0.4715 | 0.4275 |
| B7 | Verity AI C4 (O0) | 0.61 | 0.39 | 0.6449 | 0.5392 | 0.6449 | 0.5371 | 0.358 | 0.6228 | 0.4814 | 0.4463 |

## Table 3: TEST Verification Reliability & False Affirmations

| System | False SUP | False SUP on CON | FAR (non-SUP) | FAR (CON) | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 21 | 11 | 0.3962 | 0.4074 | 9 |
| B2 | 30 | 19 | 0.566 | 0.7037 | 20 |
| B3 | 23 | 15 | 0.434 | 0.5556 | 10 |
| B4 | 27 | 16 | 0.5094 | 0.5926 | 8 |
| B5 | 0 | 0 | 0.0 | 0.0 | 2 |
| B6 | 4 | 0 | 0.0755 | 0.0 | 14 |
| B7 | 2 | 2 | 0.0377 | 0.0741 | 17 |