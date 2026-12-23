"""scripts/comparative_utils.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Shared comparative evaluation schemas, metric reconstruction, and statistical utilities.

Used across Phase 10 comparative baselines:
- Group A: B1 (Logistic Regression), B2 (Decision Tree), B3 (Random Forest), B4 (Linear SVM)
- Group B: B5 (Standalone Qwen3-4B), B6 (Standard RAG), B7 (Proposed Verity AI C4)
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

# Authoritative Label Space
LABEL_ORDER: List[str] = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

# Classes with non-zero support in DEV ground truth
ACTIVE_CLASSES: List[str] = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
]


# ── Shared Result Schema ───────────────────────────────────────────────────────

@dataclass
class ComparativeEvaluationRecord:
    """Standardized result schema for all comparative baseline predictions."""
    baseline_id: str
    baseline_name: str
    case_id: str
    split: str
    scheme: str
    reference_date: Optional[str]
    input_claim: str
    gold_verdict: Optional[str]
    predicted_verdict: str
    execution_status: str  # "SUCCESS", "PARSE_ERROR", "TIMEOUT", "EXECUTION_ERROR"
    fold_id: Optional[str] = None
    model_configuration_fingerprint: Optional[str] = None
    feature_configuration_fingerprint: Optional[str] = None
    prompt_fingerprint: Optional[str] = None
    raw_response: Optional[str] = None
    retrieved_evidence_ids: List[str] = field(default_factory=list)
    retrieval_scores: List[float] = field(default_factory=list)
    processing_time_ms: float = 0.0
    error_message: Optional[str] = None
    retrieval_query: Optional[str] = None
    retrieved_sources: List[str] = field(default_factory=list)
    cache_status: str = "LIVE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Output Parser for LLM & RAG Responses ─────────────────────────────────────

def parse_llm_verdict_response(raw_text: str) -> Tuple[str, str, str]:
    """
    Parse a raw LLM response string into (verdict, rationale, execution_status).

    Follows a deterministic multi-stage parsing policy:
    1. Parse JSON block (or markdown ```json ... ```) and extract "verdict".
    2. Normalize verdict string (trimmed, uppercase, underscore-normalized).
    3. If JSON fails or verdict not recognized, scan for exact label tokens.
    4. If no valid label found, returns ("EXECUTION_ERROR", raw_text, "PARSE_ERROR").
    """
    if not raw_text or not raw_text.strip():
        return "EXECUTION_ERROR", "", "EMPTY_RESPONSE"

    cleaned = raw_text.strip()
    
    # Try direct or fenced JSON extraction
    json_candidate = None
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced_match:
        json_candidate = fenced_match.group(1)
    else:
        brace_match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
        if brace_match:
            json_candidate = brace_match.group(0)

    if json_candidate:
        try:
            data = json.loads(json_candidate)
            if isinstance(data, dict):
                raw_verdict = str(data.get("verdict", "")).strip().upper()
                rationale = str(data.get("rationale", "")).strip()
                norm_verdict = _normalize_verdict_token(raw_verdict)
                if norm_verdict in LABEL_ORDER:
                    return norm_verdict, rationale, "SUCCESS"
        except Exception:
            pass

    # Regex token scanning fallback with negation and conflict protection
    # Scan for all distinct labels appearing in text
    found_labels: List[str] = []
    for label in LABEL_ORDER:
        # Match exact word boundary
        pattern = rf"\b{label}\b"
        matches = list(re.finditer(pattern, cleaned, re.IGNORECASE))
        if not matches:
            continue
        
        # Check if every occurrence is negated
        all_negated = True
        for m in matches:
            start_pos = max(0, m.start() - 25)
            preceding_window = cleaned[start_pos:m.start()].lower()
            # Check for common negation constructs immediately preceding label
            is_negated = bool(re.search(r"\b(?:not|never|cannot be|is not|was not|isn't|aren't|without|no longer)\s+$", preceding_window))
            if not is_negated:
                all_negated = False
                break
        
        if not all_negated:
            found_labels.append(label)

    # Exactly one non-negated candidate verdict found -> rescue
    if len(found_labels) == 1:
        return found_labels[0], cleaned, "SUCCESS_REGEX_RESCUE"
    elif len(found_labels) > 1:
        # Ambiguous: multiple conflicting verdicts mentioned
        return "EXECUTION_ERROR", cleaned, "AMBIGUOUS_REGEX_MATCH"

    return "EXECUTION_ERROR", cleaned, "PARSE_ERROR"


def _normalize_verdict_token(token: str) -> str:
    """Normalize potential formatting variations in LLM outputs."""
    token = token.replace("-", "_").replace(" ", "_")
    if token == "PARTIAL_SUPPORT":
        return "PARTIALLY_SUPPORTED"
    if token == "INSUFFICIENT":
        return "INSUFFICIENT_EVIDENCE"
    if token == "CONFLICTING":
        return "CONFLICTING_EVIDENCE"
    if token == "TEMPORAL_UNDETERMINED" or token == "UNDETERMINED":
        return "TEMPORALLY_UNDETERMINED"
    return token


# ── Authoritative Metric Reconstruction ───────────────────────────────────────

def compute_comparative_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    schemes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute full authoritative multi-metric evaluation suite.

    Accepts ground truth labels and predicted labels across all classes.
    Calculates dual macro F1 (Active 4-class and Fixed 6-class), balanced accuracy,
    safety metrics (Supported Precision, Contradicted Recall), full 6x6 confusion matrix,
    and scheme-wise accuracy breakdown.
    """
    assert len(y_true) == len(y_pred), "y_true and y_pred must have identical length"
    n_total = len(y_true)

    # Convert to standard arrays
    yt = np.array(y_true)
    yp = np.array(y_pred)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

    # Active 4-Class Metrics (classes with gold support on DEV)
    prec_act, rec_act, f1_act, _ = precision_recall_fscore_support(
        yt, yp, labels=ACTIVE_CLASSES, zero_division=0
    )
    active_macro_precision = float(np.mean(prec_act))
    active_macro_recall = float(np.mean(rec_act))
    active_macro_f1 = float(np.mean(f1_act))

    # Fixed 6-Class Metrics (including unrepresented CONFLICTING and TEMPORALLY_UNDETERMINED)
    prec_all, rec_all, f1_all, supp_all = precision_recall_fscore_support(
        yt, yp, labels=LABEL_ORDER, zero_division=0
    )
    fixed_6class_macro_precision = float(np.mean(prec_all))
    fixed_6class_macro_recall = float(np.mean(rec_all))
    fixed_6class_macro_f1 = float(np.mean(f1_all))

    # Confusion matrix
    cm = confusion_matrix(yt, yp, labels=LABEL_ORDER)

    # Class-level metrics dictionary
    class_metrics = {}
    for i, label in enumerate(LABEL_ORDER):
        class_metrics[label] = {
            "precision": float(prec_all[i]),
            "recall": float(rec_all[i]),
            "f1": float(f1_all[i]),
            "support": int(supp_all[i]),
        }

    # Safety Metrics
    supp_idx = LABEL_ORDER.index("SUPPORTED")
    cont_idx = LABEL_ORDER.index("CONTRADICTED")
    conf_idx = LABEL_ORDER.index("CONFLICTING_EVIDENCE")

    supported_precision = float(prec_all[supp_idx])
    contradicted_recall = float(rec_all[cont_idx])
    
    # False supported: predicted SUPPORTED when ground truth is NOT SUPPORTED
    false_supported_count = int(np.sum((yp == "SUPPORTED") & (yt != "SUPPORTED")))
    # False conflicting: predicted CONFLICTING_EVIDENCE when ground truth is NOT CONFLICTING
    false_conflicting_count = int(np.sum((yp == "CONFLICTING_EVIDENCE") & (yt != "CONFLICTING_EVIDENCE")))

    # Scheme-wise accuracy
    scheme_accuracy = {}
    if schemes is not None and len(schemes) == n_total:
        unique_schemes = sorted(list(set(schemes)))
        for s in unique_schemes:
            mask = np.array(schemes) == s
            if np.sum(mask) > 0:
                scheme_accuracy[s] = float(accuracy_score(yt[mask], yp[mask]))

    return {
        "total_claims": n_total,
        "correct_claims": int(np.sum(yt == yp)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "active_macro_precision": active_macro_precision,
        "active_macro_recall": active_macro_recall,
        "active_macro_f1": active_macro_f1,
        "fixed_6class_macro_precision": fixed_6class_macro_precision,
        "fixed_6class_macro_recall": fixed_6class_macro_recall,
        "fixed_6class_macro_f1": fixed_6class_macro_f1,
        "macro_precision": active_macro_precision,
        "macro_recall": active_macro_recall,
        "weighted_f1": weighted_f1,
        "supported_precision": supported_precision,
        "contradicted_recall": contradicted_recall,
        "false_supported_count": false_supported_count,
        "false_conflicting_count": false_conflicting_count,
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics,
        "scheme_accuracy": scheme_accuracy,
    }


# ── Statistical Testing Framework ─────────────────────────────────────────────

def compute_paired_mcnemar_comparison(
    y_true: Sequence[str],
    y_pred_control: Sequence[str],
    y_pred_treatment: Sequence[str],
) -> Dict[str, Any]:
    """
    Compute exact paired McNemar test, Newcombe paired difference CI,
    and Clopper-Pearson discordance bound.

    Parameters
    ----------
    y_true : Ground truth labels.
    y_pred_control : Control predictions (e.g. B6 Standard RAG or B5 Standalone LLM).
    y_pred_treatment : Proposed treatment predictions (e.g. B7 Verity AI).
    """
    assert len(y_true) == len(y_pred_control) == len(y_pred_treatment)
    n = len(y_true)

    # Correctness indicators
    c_ctrl = np.array(y_pred_control) == np.array(y_true)
    c_trt = np.array(y_pred_treatment) == np.array(y_true)

    # Contingency matrix
    n11 = int(np.sum(c_trt & c_ctrl))    # Both correct
    n10 = int(np.sum(c_trt & ~c_ctrl))   # Treatment correct, Control wrong (rescuing)
    n01 = int(np.sum(~c_trt & c_ctrl))   # Treatment wrong, Control correct (regressing)
    n00 = int(np.sum(~c_trt & ~c_ctrl))  # Both wrong

    discordant = n10 + n01
    if discordant == 0:
        p_two = 1.0
        p_one = 1.0
    else:
        p_two = float(binomtest(n10, n=discordant, p=0.5, alternative="two-sided").pvalue)
        p_one = float(binomtest(n10, n=discordant, p=0.5, alternative="greater").pvalue)

    p1 = (n11 + n10) / n  # Treatment accuracy
    p2 = (n11 + n01) / n  # Control accuracy
    diff = p1 - p2        # Treatment minus Control

    # Newcombe Method 10 paired difference interval
    z = 1.959963984540054
    l1 = (2 * n * p1 + z**2 - z * math.sqrt(z**2 + 4 * n * p1 * (1 - p1))) / (2 * (n + z**2))
    u1 = (2 * n * p1 + z**2 + z * math.sqrt(z**2 + 4 * n * p1 * (1 - p1))) / (2 * (n + z**2))
    l2 = (2 * n * p2 + z**2 - z * math.sqrt(z**2 + 4 * n * p2 * (1 - p2))) / (2 * (n + z**2))
    u2 = (2 * n * p2 + z**2 + z * math.sqrt(z**2 + 4 * n * p2 * (1 - p2))) / (2 * (n + z**2))

    denom = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = (n11 * n00 - n10 * n01) / denom if denom > 0 else 0.0

    delta_lower = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    delta_upper = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))

    # Clopper-Pearson exact binomial bound on discordance
    res_cp = binomtest(discordant, n=n)
    cp_ci = res_cp.proportion_ci(confidence_level=0.95, method="exact")
    conservative_bound = [-float(cp_ci.high), float(cp_ci.high)]

    return {
        "contingency_matrix": {
            "both_correct_n11": n11,
            "treatment_only_correct_n10": n10,
            "control_only_correct_n01": n01,
            "both_wrong_n00": n00,
            "total_discordant": discordant,
        },
        "accuracy_treatment": float(p1),
        "accuracy_control": float(p2),
        "observed_accuracy_diff": float(diff),
        "mcnemar_exact_two_sided_p": p_two,
        "mcnemar_exact_one_sided_p": p_one,
        "newcombe_paired_95_ci": [float(delta_lower), float(delta_upper)],
        "discordance_rate": float(discordant / n),
        "clopper_pearson_discordance_95_ci": [float(cp_ci.low), float(cp_ci.high)],
        "conservative_signed_diff_95_ci": conservative_bound,
    }


def benjamini_hochberg_correction(p_values: Sequence[float], alpha: float = 0.05) -> List[Tuple[float, float, bool]]:
    """
    Benjamini-Hochberg False Discovery Rate (FDR) procedure.
    Returns list of (raw_p, adjusted_p, is_significant) matching original order.
    """
    m = len(p_values)
    if m == 0:
        return []

    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    adjusted_p = np.zeros(m)
    min_adj = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        adj = min(1.0, sorted_p[i] * m / rank)
        min_adj = min(min_adj, adj)
        adjusted_p[i] = min_adj

    # Restore original order
    orig_adjusted = np.zeros(m)
    orig_adjusted[sorted_indices] = adjusted_p
    is_sig = orig_adjusted <= alpha

    return [(float(p_values[i]), float(orig_adjusted[i]), bool(is_sig[i])) for i in range(m)]


def holm_bonferroni_correction(p_values: Sequence[float], alpha: float = 0.05) -> List[Tuple[float, float, bool]]:
    """
    Holm-Bonferroni step-down Family-Wise Error Rate (FWER) procedure.
    Returns list of (raw_p, adjusted_p, is_significant) matching original order.
    """
    m = len(p_values)
    if m == 0:
        return []

    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    adjusted_p = np.zeros(m)
    max_adj = 0.0
    for i in range(m):
        rank_multiplier = m - i
        adj = min(1.0, sorted_p[i] * rank_multiplier)
        max_adj = max(max_adj, adj)
        adjusted_p[i] = max_adj

    orig_adjusted = np.zeros(m)
    orig_adjusted[sorted_indices] = adjusted_p
    is_sig = orig_adjusted <= alpha

    return [(float(p_values[i]), float(orig_adjusted[i]), bool(is_sig[i])) for i in range(m)]

