# Metric Definitions

- **Accuracy:** $(TP_{total}) / N$.
- **Balanced Accuracy:** Mean recall across gold-supported classes (equals Active Macro Recall).
- **Active Macro F1:** Mean F1 across classes with $\ge 1$ gold example (4 in DEV, 6 in TEST).
- **Fixed 6-Class Macro F1:** Mean F1 across all 6 taxonomy classes (0.0 for absent gold classes).
- **MCC / Cohen's Kappa:** Standard multiclass scikit-learn formulations.
- **Zero-division:** Undefined precision/recall/F1 when denominator is 0 is set to `0.0`.
