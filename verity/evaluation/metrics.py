"""
verity/evaluation/metrics.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Evaluation Metrics Engine for Verity AI.

Implements rigorous, decoupled evaluation of:
1. Classification Metrics (Accuracy, Macro/Weighted Precision/Recall/F1, Balanced Accuracy, 6x6 Confusion Matrix).
2. Coverage & Execution Reliability Metrics (Decoupling execution errors from epistemic predictions).
3. Abstention & Selective Prediction Metrics (Evidence-supported vs. uncertainty categories).
4. Claim-Level vs. Answer-Level Evaluation (Decomposition, mapping strategies, and multi-claim synthesis).
5. Performance & Latency Distribution Metrics (Mean, median, P90, P95, min, max).
6. Scheme-wise Stratified Breakdowns.
7. Statistical Confidence Intervals (Bootstrap resampling with sample-size guards).

Zero-Division Policy:
- When True Positives + False Positives == 0, Precision is 0.0.
- When True Positives + False Negatives == 0 (zero support), Recall is 0.0.
- When Precision + Recall == 0, F1 is 0.0.
- All zero-division occurrences are strictly documented and deterministic.
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner_schema import (
    ClaimMappingStatus,
    EvaluationResultRecord,
    ExecutionStatus,
)
from verity.verification.final_decision import DecisionCategory

logger = logging.getLogger(__name__)

# Canonical order of all six D8 decision categories
CANONICAL_CATEGORIES: list[str] = [
    DecisionCategory.SUPPORTED.value,
    DecisionCategory.CONTRADICTED.value,
    DecisionCategory.PARTIALLY_SUPPORTED.value,
    DecisionCategory.INSUFFICIENT_EVIDENCE.value,
    DecisionCategory.CONFLICTING_EVIDENCE.value,
    DecisionCategory.TEMPORALLY_UNDETERMINED.value,
]

# Reporting Groups for Decision Categories:
# Group A: Substantive verdicts (active epistemic consensus)
SUBSTANTIVE_CATEGORIES: set[str] = {
    DecisionCategory.SUPPORTED.value,
    DecisionCategory.CONTRADICTED.value,
    DecisionCategory.PARTIALLY_SUPPORTED.value,
}

# Group B: Insufficient evidence (true epistemic abstention due to lack of evidence)
INSUFFICIENT_EVIDENCE_CATEGORY: str = DecisionCategory.INSUFFICIENT_EVIDENCE.value

# Group C: Conflicting evidence (corpus discrepancy, not an abstention)
CONFLICTING_EVIDENCE_CATEGORY: str = DecisionCategory.CONFLICTING_EVIDENCE.value

# Group D: Temporal uncertainty (timeframe mismatch or policy transition)
TEMPORALLY_UNDETERMINED_CATEGORY: str = DecisionCategory.TEMPORALLY_UNDETERMINED.value

# Backwards compatibility alias
DECISIVE_CATEGORIES: set[str] = SUBSTANTIVE_CATEGORIES
ABSTENTION_CATEGORIES: set[str] = {
    DecisionCategory.INSUFFICIENT_EVIDENCE.value,
    DecisionCategory.CONFLICTING_EVIDENCE.value,
    DecisionCategory.TEMPORALLY_UNDETERMINED.value,
}


# ── Structured Metric Data Models ─────────────────────────────────────────────

@dataclass(frozen=True)
class PerCategoryMetrics:
    """Class-level precision, recall, F1, support, and error counts."""

    category: str
    support: int
    predicted_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float


@dataclass(frozen=True)
class ClassificationMetrics:
    """Multi-class classification evaluation across all six D8 decision categories."""

    total_evaluated: int
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_category: dict[str, PerCategoryMetrics]
    confusion_matrix: list[list[int]]
    categories: list[str] = field(default_factory=lambda: list(CANONICAL_CATEGORIES))
    bootstrap_ci: dict[str, Any] | None = None
    statistical_advisory: str | None = None
    single_class_warning: str | None = None
    weighted_metric_notes: str | None = None
    balanced_accuracy_definition: str = "Unweighted mean of recall across active classes with ground-truth support > 0."


@dataclass(frozen=True)
class CoverageReliabilityMetrics:
    """Operational execution completion and pipeline reliability tracking."""

    total_selected_cases: int
    total_executed_cases: int
    successful_completions: int
    failed_cases: int
    skipped_cases: int
    eligible_selected_cases: int
    prediction_coverage: float
    execution_completion_rate: float
    status_distribution: dict[str, int]
    failure_breakdown: dict[str, int]
    denominators: dict[str, str]


@dataclass(frozen=True)
class AbstentionMetrics:
    """
    Detailed analysis of selective prediction, substantive verdicts, epistemic abstention,
    evidence conflicts, and temporal uncertainty.
    """

    total_predictions: int
    substantive_count: int
    substantive_rate: float
    insufficient_evidence_count: int
    insufficient_evidence_rate: float
    conflicting_evidence_count: int
    conflicting_evidence_rate: float
    temporal_uncertainty_count: int
    temporal_uncertainty_rate: float
    selective_prediction_coverage: float
    selective_prediction_accuracy: float | None
    category_distribution: dict[str, int]
    category_percentages: dict[str, float]
    definitions: dict[str, str] = field(default_factory=dict)

    @property
    def decisive_count(self) -> int:
        return self.substantive_count

    @property
    def decisive_rate(self) -> float:
        return self.substantive_rate

    @property
    def abstention_count(self) -> int:
        return self.insufficient_evidence_count

    @property
    def abstention_rate(self) -> float:
        return self.insufficient_evidence_rate

    @property
    def accuracy_on_decisive(self) -> float | None:
        return self.selective_prediction_accuracy


@dataclass(frozen=True)
class ClaimLevelMetrics:
    """Tracking of claim decomposition, mapping strategies, and sub-claim counts."""

    total_records_evaluated: int
    mapping_strategy_distribution: dict[str, int]
    mapping_strategy_percentages: dict[str, float]
    ambiguous_mapping_count: int
    total_extracted_claims_count: int
    average_extracted_claims_per_case: float
    methodological_note: str = (
        "Claim-level ground-truth annotations are not separately provided in the benchmark dataset; "
        "individual sub-claim predictions reflect pipeline intermediate decomposition."
    )


@dataclass(frozen=True)
class LatencyPercentiles:
    """Distribution percentiles of end-to-end pipeline execution latencies."""

    count: int
    mean_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class PerformanceMetrics:
    """Pipeline performance, latency percentiles, and provider instrumentation."""

    latency: LatencyPercentiles | None
    mean_llm_calls_per_case: float | None = None
    total_retries_detected: int | None = None
    rate_limit_occurrences: int | None = None
    model_provider_distribution: dict[str, int] = field(default_factory=dict)
    instrumentation_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SchemeMetrics:
    """Stratified verification performance metrics for a specific government scheme."""

    scheme: str
    total_cases: int
    completed_cases: int
    correct_predictions: int
    prediction_coverage: float
    accuracy: float | None
    macro_f1: float | None
    sample_size_warning: str | None
    predicted_distribution: dict[str, int]
    expected_distribution: dict[str, int]
    status_counts: dict[str, int]


@dataclass(frozen=True)
class EvaluationSummaryReport:
    """Complete aggregated evaluation report across all analysis dimensions."""

    run_id: str | None
    evaluation_timestamp: str
    git_commit: str
    dataset_split: str | None
    configuration_fingerprint: dict[str, Any]
    classification_metrics: ClassificationMetrics
    coverage_metrics: CoverageReliabilityMetrics
    abstention_metrics: AbstentionMetrics
    claim_level_metrics: ClaimLevelMetrics
    performance_metrics: PerformanceMetrics
    scheme_metrics: dict[str, SchemeMetrics]
    pilot_disagreement_audit: list[dict[str, Any]] = field(default_factory=list)
    known_limitations: list[str] = field(default_factory=list)


# ── Metrics Calculation Engine ────────────────────────────────────────────────

class EvaluationMetricsCalculator:
    """
    Computes decoupled classification, coverage, performance, and stratified metrics
    from a collection of EvaluationResultRecord objects.
    """

    def __init__(
        self,
        bootstrap_resamples: int = 1000,
        random_seed: int = 42,
        min_bootstrap_samples: int = 30,
    ) -> None:
        self.bootstrap_resamples = bootstrap_resamples
        self.random_seed = random_seed
        self.min_bootstrap_samples = min_bootstrap_samples

    # ── Phase 2: Classification Metrics ───────────────────────────────────────

    def compute_classification_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> ClassificationMetrics:
        """
        Compute multi-class classification metrics across the 6 canonical D8 categories.

        Only records with both a valid predicted category and a valid expected (gold)
        category are included in classification metric calculations. Pipeline failures
        are excluded from this matrix and reported separately in coverage metrics.
        """
        valid_records: list[tuple[str, str]] = []
        for r in records:
            if r.predicted_category is not None and r.expected_category is not None:
                p_cat = (
                    r.predicted_category.value
                    if hasattr(r.predicted_category, "value")
                    else str(r.predicted_category)
                )
                e_cat = (
                    r.expected_category.value
                    if hasattr(r.expected_category, "value")
                    else str(r.expected_category)
                )
                valid_records.append((e_cat, p_cat))

        total_eval = len(valid_records)
        num_classes = len(CANONICAL_CATEGORIES)
        cat_to_idx = {c: i for i, c in enumerate(CANONICAL_CATEGORIES)}

        # Initialize 6x6 confusion matrix (rows = gold, cols = predicted)
        conf_matrix = [[0] * num_classes for _ in range(num_classes)]

        for gold_cat, pred_cat in valid_records:
            g_idx = cat_to_idx.get(gold_cat)
            p_idx = cat_to_idx.get(pred_cat)
            if g_idx is not None and p_idx is not None:
                conf_matrix[g_idx][p_idx] += 1

        # Per-category metrics calculation
        per_category: dict[str, PerCategoryMetrics] = {}
        precisions: list[float] = []
        recalls: list[float] = []
        f1s: list[float] = []
        supports: list[int] = []

        total_tp = 0

        for i, cat_name in enumerate(CANONICAL_CATEGORIES):
            tp = conf_matrix[i][i]
            total_tp += tp
            support = sum(conf_matrix[i][j] for j in range(num_classes))
            pred_count = sum(conf_matrix[j][i] for j in range(num_classes))
            fp = pred_count - tp
            fn = support - tp

            # Documented zero-division policy: 0.0 when denominator is 0
            prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
            rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
            f1 = round((2.0 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0

            per_category[cat_name] = PerCategoryMetrics(
                category=cat_name,
                support=support,
                predicted_count=pred_count,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                precision=prec,
                recall=rec,
                f1_score=f1,
            )

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)
            supports.append(support)

        # Macro averages (unweighted average over all 6 canonical categories)
        macro_prec = round(sum(precisions) / num_classes, 4)
        macro_rec = round(sum(recalls) / num_classes, 4)
        macro_f1 = round(sum(f1s) / num_classes, 4)

        # Overall accuracy
        overall_acc = round(total_tp / total_eval, 4) if total_eval > 0 else 0.0

        # Balanced accuracy (average of recall for categories with support > 0)
        supported_recalls = [r for r, s in zip(recalls, supports) if s > 0]
        balanced_acc = (
            round(sum(supported_recalls) / len(supported_recalls), 4)
            if supported_recalls
            else 0.0
        )

        # Weighted averages (weighted by class support)
        if total_eval > 0:
            weighted_prec = round(sum(p * s for p, s in zip(precisions, supports)) / total_eval, 4)
            weighted_rec = round(sum(r * s for r, s in zip(recalls, supports)) / total_eval, 4)
            weighted_f1 = round(sum(f * s for f, s in zip(f1s, supports)) / total_eval, 4)
        else:
            weighted_prec = 0.0
            weighted_rec = 0.0
            weighted_f1 = 0.0

        # Single-class and class-imbalance audit warnings
        single_class_warning: str | None = None
        weighted_notes: str | None = None
        supported_cats = [c for c, s in zip(CANONICAL_CATEGORIES, supports) if s > 0]
        if len(supported_cats) == 1:
            single_class_warning = (
                f"Single-class dataset representation warning: Evaluated gold annotations contain only 1 distinct category "
                f"('{supported_cats[0]}'). Macro-recall ({macro_rec:.4f}), balanced accuracy ({balanced_acc:.4f}), and weighted precision ({weighted_prec:.4f}) "
                "are heavily influenced by this single-class support and do not reflect multi-class discriminative performance across the six D8 categories."
            )
            weighted_notes = (
                f"Weighted precision ({weighted_prec:.4f}) reflects support-weighting where 100% of gold support belongs to '{supported_cats[0]}'. "
                f"It indicates that {weighted_prec:.1%} of pipeline predictions for this category were correct, but does not measure precision on unrepresented categories."
            )
        elif 0 < len(supported_cats) < num_classes:
            unrep = [c for c, s in zip(CANONICAL_CATEGORIES, supports) if s == 0]
            weighted_notes = (
                f"Evaluated slice contains {len(supported_cats)} of 6 categories in ground truth. "
                f"Unrepresented gold categories in this slice: {', '.join(unrep)}."
            )

        # Bootstrap Confidence Intervals (Guarded by sample size threshold)
        bootstrap_ci, advisory = self._compute_bootstrap_ci(valid_records)

        return ClassificationMetrics(
            total_evaluated=total_eval,
            accuracy=overall_acc,
            balanced_accuracy=balanced_acc,
            macro_precision=macro_prec,
            macro_recall=macro_rec,
            macro_f1=macro_f1,
            weighted_precision=weighted_prec,
            weighted_recall=weighted_rec,
            weighted_f1=weighted_f1,
            per_category=per_category,
            confusion_matrix=conf_matrix,
            categories=list(CANONICAL_CATEGORIES),
            bootstrap_ci=bootstrap_ci,
            statistical_advisory=advisory,
            single_class_warning=single_class_warning,
            weighted_metric_notes=weighted_notes,
            balanced_accuracy_definition="Unweighted mean of recall across active classes with ground-truth support > 0.",
        )

    def _compute_bootstrap_ci(
        self,
        pairs: list[tuple[str, str]],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Compute 95% bootstrap confidence intervals if sample size is sufficient."""
        n = len(pairs)
        if n < self.min_bootstrap_samples:
            advisory = (
                f"Sample size (N={n}) is below minimum threshold (N={self.min_bootstrap_samples}) "
                "for stable asymptotic bootstrap confidence intervals. Point estimates reflect "
                "sample observed proportions only."
            )
            return None, advisory

        rng = random.Random(self.random_seed)
        boot_accs: list[float] = []
        boot_f1s: list[float] = []

        cat_to_idx = {c: i for i, c in enumerate(CANONICAL_CATEGORIES)}
        num_classes = len(CANONICAL_CATEGORIES)

        for _ in range(self.bootstrap_resamples):
            sample = [rng.choice(pairs) for _ in range(n)]

            cm = [[0] * num_classes for _ in range(num_classes)]
            for g, p in sample:
                gi = cat_to_idx.get(g)
                pi = cat_to_idx.get(p)
                if gi is not None and pi is not None:
                    cm[gi][pi] += 1

            tp_tot = sum(cm[i][i] for i in range(num_classes))
            boot_accs.append(tp_tot / n)

            f1s = []
            for i in range(num_classes):
                tp = cm[i][i]
                fp = sum(cm[j][i] for j in range(num_classes)) - tp
                fn = sum(cm[i][j] for j in range(num_classes)) - tp
                p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                r_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1_c = (2 * p_c * r_c) / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
                f1s.append(f1_c)
            boot_f1s.append(sum(f1s) / num_classes)

        boot_accs.sort()
        boot_f1s.sort()

        low_idx = int(0.025 * self.bootstrap_resamples)
        high_idx = int(0.975 * self.bootstrap_resamples)

        obs_tp = sum(1 for g, p in pairs if g == p)
        obs_acc = round(obs_tp / n, 4) if n > 0 else 0.0

        ci = {
            "resamples": self.bootstrap_resamples,
            "confidence_level": 0.95,
            "random_seed": self.random_seed,
            "accuracy": {
                "point_estimate": obs_acc,
                "ci_lower": round(boot_accs[low_idx], 4),
                "ci_upper": round(boot_accs[high_idx], 4),
            },
            "macro_f1": {
                "point_estimate": round(sum(boot_f1s) / len(boot_f1s), 4),
                "ci_lower": round(boot_f1s[low_idx], 4),
                "ci_upper": round(boot_f1s[high_idx], 4),
            },
        }
        return ci, None

    # ── Phase 3: Coverage & Execution Reliability Metrics ─────────────────────

    def compute_coverage_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
        total_selected: int | None = None,
    ) -> CoverageReliabilityMetrics:
        """
        Compute execution completion, failure breakdowns, and prediction coverage.
        """
        total_rec = len(records)
        sel_count = total_selected if total_selected is not None else total_rec

        status_dist: dict[str, int] = {st.value: 0 for st in ExecutionStatus}
        failure_dist: dict[str, int] = {}

        succ_count = 0
        failed_count = 0
        skipped_count = 0

        for r in records:
            st_val = r.execution_status.value if hasattr(r.execution_status, "value") else str(r.execution_status)
            status_dist[st_val] = status_dist.get(st_val, 0) + 1

            if st_val == ExecutionStatus.SUCCESS.value:
                succ_count += 1
            elif st_val == ExecutionStatus.SKIPPED.value:
                skipped_count += 1
            else:
                failed_count += 1
                failure_dist[st_val] = failure_dist.get(st_val, 0) + 1

        eligible_selected = max(0, sel_count - skipped_count)
        pred_cov = (
            round(succ_count / eligible_selected, 4)
            if eligible_selected > 0
            else 0.0
        )
        exec_rate = (
            round(total_rec / eligible_selected, 4)
            if eligible_selected > 0
            else 0.0
        )

        denominators = {
            "prediction_coverage": f"successful_D8_predictions ({succ_count}) / eligible_selected_cases ({eligible_selected})",
            "execution_completion_rate": f"total_executed_cases ({total_rec}) / eligible_selected_cases ({eligible_selected})",
            "failure_rate": f"failed_cases ({failed_count}) / eligible_selected_cases ({eligible_selected})",
        }

        return CoverageReliabilityMetrics(
            total_selected_cases=sel_count,
            total_executed_cases=total_rec,
            successful_completions=succ_count,
            failed_cases=failed_count,
            skipped_cases=skipped_count,
            eligible_selected_cases=eligible_selected,
            prediction_coverage=pred_cov,
            execution_completion_rate=exec_rate,
            status_distribution=status_dist,
            failure_breakdown=failure_dist,
            denominators=denominators,
        )

    # ── Phase 4: Abstention & Selective Prediction Metrics ────────────────────

    def compute_abstention_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> AbstentionMetrics:
        """
        Analyze distribution of substantive verdicts, epistemic abstention,
        evidence conflicts, and temporal uncertainty.
        """
        valid_predictions = [r for r in records if r.predicted_category is not None]
        n_pred = len(valid_predictions)

        cat_dist: dict[str, int] = {c: 0 for c in CANONICAL_CATEGORIES}
        substantive_count = 0
        insufficient_count = 0
        conflict_count = 0
        temporal_count = 0
        substantive_correct = 0

        for r in valid_predictions:
            c_val = (
                r.predicted_category.value
                if hasattr(r.predicted_category, "value")
                else str(r.predicted_category)
            )
            cat_dist[c_val] = cat_dist.get(c_val, 0) + 1

            if c_val in SUBSTANTIVE_CATEGORIES:
                substantive_count += 1
                if r.expected_category is not None:
                    g_val = (
                        r.expected_category.value
                        if hasattr(r.expected_category, "value")
                        else str(r.expected_category)
                    )
                    if c_val == g_val:
                        substantive_correct += 1
            elif c_val == INSUFFICIENT_EVIDENCE_CATEGORY:
                insufficient_count += 1
            elif c_val == CONFLICTING_EVIDENCE_CATEGORY:
                conflict_count += 1
            elif c_val == TEMPORALLY_UNDETERMINED_CATEGORY:
                temporal_count += 1

        sub_rate = round(substantive_count / n_pred, 4) if n_pred > 0 else 0.0
        ins_rate = round(insufficient_count / n_pred, 4) if n_pred > 0 else 0.0
        cnf_rate = round(conflict_count / n_pred, 4) if n_pred > 0 else 0.0
        tmp_rate = round(temporal_count / n_pred, 4) if n_pred > 0 else 0.0

        sel_acc = (
            round(substantive_correct / substantive_count, 4)
            if substantive_count > 0
            else None
        )

        cat_pcts = {
            k: round(v / n_pred, 4) if n_pred > 0 else 0.0
            for k, v in cat_dist.items()
        }

        definitions = {
            "group_a_substantive": "SUPPORTED, CONTRADICTED, PARTIALLY_SUPPORTED: Active epistemic consensus.",
            "group_b_insufficient_evidence": "INSUFFICIENT_EVIDENCE: Epistemic abstention due to lack of verifiable evidence passages in the corpus.",
            "group_c_conflicting_evidence": "CONFLICTING_EVIDENCE: Explicit discrepancy or unresolved contradiction across authoritative sources (not an abstention).",
            "group_d_temporal_uncertainty": "TEMPORALLY_UNDETERMINED: Reference timeframe discrepancy or policy version transition.",
            "group_e_operational_failures": "Execution status errors (API failures, schema mismatches, timeouts); tracked in coverage metrics, never as D8 categories.",
            "selective_prediction_coverage": "Proportion of completed predictions that produced a substantive verdict (Substantive / Total Predictions).",
            "selective_prediction_accuracy": "Accuracy evaluated exclusively on the substantive subset (Substantive Correct / Substantive Count).",
        }

        return AbstentionMetrics(
            total_predictions=n_pred,
            substantive_count=substantive_count,
            substantive_rate=sub_rate,
            insufficient_evidence_count=insufficient_count,
            insufficient_evidence_rate=ins_rate,
            conflicting_evidence_count=conflict_count,
            conflicting_evidence_rate=cnf_rate,
            temporal_uncertainty_count=temporal_count,
            temporal_uncertainty_rate=tmp_rate,
            selective_prediction_coverage=sub_rate,
            selective_prediction_accuracy=sel_acc,
            category_distribution=cat_dist,
            category_percentages=cat_pcts,
            definitions=definitions,
        )

    # ── Phase 5: Claim-Level & Mapping Metrics ────────────────────────────────

    def compute_claim_level_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> ClaimLevelMetrics:
        """
        Evaluate claim decomposition counts, mapping strategies, and ambiguity rates.
        """
        n_rec = len(records)
        strategy_dist: dict[str, int] = {st.value: 0 for st in ClaimMappingStatus}
        ambiguous_count = 0
        total_claims = 0

        for r in records:
            st_val = (
                r.claim_mapping_status.value
                if hasattr(r.claim_mapping_status, "value")
                else str(r.claim_mapping_status)
            )
            strategy_dist[st_val] = strategy_dist.get(st_val, 0) + 1
            if r.is_ambiguous_mapping:
                ambiguous_count += 1
            total_claims += len(r.extracted_claims)

        strategy_pcts = {
            k: round(v / n_rec, 4) if n_rec > 0 else 0.0
            for k, v in strategy_dist.items()
        }
        avg_claims = round(total_claims / n_rec, 2) if n_rec > 0 else 0.0

        return ClaimLevelMetrics(
            total_records_evaluated=n_rec,
            mapping_strategy_distribution=strategy_dist,
            mapping_strategy_percentages=strategy_pcts,
            ambiguous_mapping_count=ambiguous_count,
            total_extracted_claims_count=total_claims,
            average_extracted_claims_per_case=avg_claims,
        )

    # ── Phase 6: Performance & Latency Metrics ────────────────────────────────

    def compute_performance_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> PerformanceMetrics:
        """
        Calculate latency distribution and record provider/model telemetry.
        """
        latencies = [
            r.processing_time_ms
            for r in records
            if r.processing_time_ms is not None and r.processing_time_ms > 0
        ]

        latency_percentiles: LatencyPercentiles | None = None
        if latencies:
            latencies.sort()
            n = len(latencies)
            mean_lat = round(sum(latencies) / n, 2)
            med_lat = round(latencies[n // 2] if n % 2 != 0 else (latencies[n // 2 - 1] + latencies[n // 2]) / 2, 2)
            p90_lat = round(latencies[int(math.ceil(0.90 * n)) - 1], 2)
            p95_lat = round(latencies[int(math.ceil(0.95 * n)) - 1], 2)
            min_lat = round(latencies[0], 2)
            max_lat = round(latencies[-1], 2)

            latency_percentiles = LatencyPercentiles(
                count=n,
                mean_ms=mean_lat,
                median_ms=med_lat,
                p90_ms=p90_lat,
                p95_ms=p95_lat,
                min_ms=min_lat,
                max_ms=max_lat,
            )

        # Provider distribution
        prov_dist: dict[str, int] = {}
        for r in records:
            fp = r.configuration_fingerprint or {}
            prov = fp.get("llm_provider", "unknown")
            model = fp.get("llm_model", "unknown")
            key = f"{prov}:{model}"
            prov_dist[key] = prov_dist.get(key, 0) + 1

        notes = [
            "Per-request token usage and cost accounting require future live API telemetry capture.",
            "Latencies reflect end-to-end CPU execution including sentence-transformers embedding and CrossEncoder NLI.",
        ]

        return PerformanceMetrics(
            latency=latency_percentiles,
            model_provider_distribution=prov_dist,
            instrumentation_notes=notes,
        )

    # ── Phase 7: Scheme-wise Stratified Breakdowns ────────────────────────────

    def compute_scheme_metrics(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> dict[str, SchemeMetrics]:
        """
        Compute stratified metrics for each canonical scheme represented in records.
        """
        by_scheme: dict[str, list[EvaluationResultRecord]] = {}
        for r in records:
            s = r.scheme or "Unknown"
            by_scheme.setdefault(s, []).append(r)

        scheme_results: dict[str, SchemeMetrics] = {}
        for s_name, s_records in sorted(by_scheme.items()):
            n_tot = len(s_records)
            completed = [r for r in s_records if r.execution_status == ExecutionStatus.SUCCESS]
            n_comp = len(completed)
            cov = round(n_comp / n_tot, 4) if n_tot > 0 else 0.0

            st_counts: dict[str, int] = {}
            pred_dist: dict[str, int] = {}
            exp_dist: dict[str, int] = {}
            correct_count = 0

            for r in s_records:
                st = r.execution_status.value if hasattr(r.execution_status, "value") else str(r.execution_status)
                st_counts[st] = st_counts.get(st, 0) + 1

                if r.predicted_category is not None:
                    p = r.predicted_category.value if hasattr(r.predicted_category, "value") else str(r.predicted_category)
                    pred_dist[p] = pred_dist.get(p, 0) + 1
                if r.expected_category is not None:
                    e = r.expected_category.value if hasattr(r.expected_category, "value") else str(r.expected_category)
                    exp_dist[e] = exp_dist.get(e, 0) + 1

                if r.predicted_category is not None and r.expected_category is not None:
                    p_str = r.predicted_category.value if hasattr(r.predicted_category, "value") else str(r.predicted_category)
                    e_str = r.expected_category.value if hasattr(r.expected_category, "value") else str(r.expected_category)
                    if p_str == e_str:
                        correct_count += 1

            # Accuracy and Macro-F1 on completed cases
            acc = round(correct_count / n_comp, 4) if n_comp > 0 else None
            macro_f1 = None
            sample_warning: str | None = None

            if n_tot < 5:
                # Suppress macro metrics for small or single-case sample sizes
                sample_warning = (
                    f"Sample size (N={n_tot}) is too small for meaningful statistical performance estimation; "
                    "macro-F1 is suppressed."
                )
            elif n_comp > 0:
                cm = self.compute_classification_metrics(completed)
                macro_f1 = cm.macro_f1

            scheme_results[s_name] = SchemeMetrics(
                scheme=s_name,
                total_cases=n_tot,
                completed_cases=n_comp,
                correct_predictions=correct_count,
                prediction_coverage=cov,
                accuracy=acc,
                macro_f1=macro_f1,
                sample_size_warning=sample_warning,
                predicted_distribution=pred_dist,
                expected_distribution=exp_dist,
                status_counts=st_counts,
            )

        return scheme_results

    # ── Master Report Aggregator ──────────────────────────────────────────────

    def compute_disagreement_audit(
        self,
        records: Sequence[EvaluationResultRecord],
    ) -> list[dict[str, Any]]:
        """
        Identify cases where predicted and expected categories disagree and assemble
        detailed diagnostic inspection summaries.
        """
        audit_items: list[dict[str, Any]] = []
        for r in records:
            if r.execution_status != ExecutionStatus.SUCCESS:
                continue
            p_cat = (
                r.predicted_category.value
                if hasattr(r.predicted_category, "value")
                else str(r.predicted_category) if r.predicted_category is not None else None
            )
            e_cat = (
                r.expected_category.value
                if hasattr(r.expected_category, "value")
                else str(r.expected_category) if r.expected_category is not None else None
            )
            if p_cat is not None and e_cat is not None and p_cat != e_cat:
                extracted = []
                for c in r.extracted_claims:
                    extracted.append({
                        "claim_id": c.claim_id,
                        "claim_text": c.claim_text,
                        "predicted_category": (
                            c.predicted_category.value
                            if hasattr(c.predicted_category, "value")
                            else str(c.predicted_category)
                        ),
                        "decision_strength": c.decision_strength,
                        "evidence_count": c.evidence_count,
                        "decision_reasons": c.decision_reasons,
                    })

                audit_items.append({
                    "case_id": r.case_id,
                    "scheme": r.scheme,
                    "input_claim": r.input_claim,
                    "expected_category": e_cat,
                    "predicted_category": p_cat,
                    "overall_decision_category": (
                        r.overall_decision_category.value
                        if hasattr(r.overall_decision_category, "value")
                        else str(r.overall_decision_category) if r.overall_decision_category is not None else None
                    ),
                    "decision_strength": r.decision_strength,
                    "claim_mapping_status": (
                        r.claim_mapping_status.value
                        if hasattr(r.claim_mapping_status, "value")
                        else str(r.claim_mapping_status)
                    ),
                    "is_ambiguous_mapping": r.is_ambiguous_mapping,
                    "extracted_claims": extracted,
                    "retrieved_sources": sorted(list(set(r.retrieved_source_ids))),
                    "decision_reasons": r.decision_reasons,
                    "processing_time_ms": r.processing_time_ms,
                })

        return audit_items

    def generate_summary_report(
        self,
        records: Sequence[EvaluationResultRecord],
        run_id: str | None = None,
        split: str | None = None,
        total_selected: int | None = None,
    ) -> EvaluationSummaryReport:
        """
        Assemble the complete EvaluationSummaryReport integrating all evaluation phases.
        """
        first_rec = records[0] if records else None
        ts = first_rec.evaluation_timestamp if first_rec else ""
        git_hash = first_rec.git_commit if first_rec else "unknown"
        cfg_fp = first_rec.configuration_fingerprint if first_rec else {}
        split_val = split or (first_rec.split.value if first_rec and hasattr(first_rec.split, "value") else None)

        class_metrics = self.compute_classification_metrics(records)
        cov_metrics = self.compute_coverage_metrics(records, total_selected=total_selected)
        abs_metrics = self.compute_abstention_metrics(records)
        claim_metrics = self.compute_claim_level_metrics(records)
        perf_metrics = self.compute_performance_metrics(records)
        scheme_metrics = self.compute_scheme_metrics(records)
        disagreement_audit = self.compute_disagreement_audit(records)

        limitations = [
            "Decision strength scores reflect rule-based signal weightings, not calibrated posterior probabilities.",
            "Evaluations with small sample sizes (N < 30) exhibit high statistical variance.",
            "Gold benchmark annotations reflect answer-level ground truth; sub-claims reflect C1 extraction.",
        ]

        return EvaluationSummaryReport(
            run_id=run_id,
            evaluation_timestamp=ts,
            git_commit=git_hash,
            dataset_split=split_val,
            configuration_fingerprint=cfg_fp,
            classification_metrics=class_metrics,
            coverage_metrics=cov_metrics,
            abstention_metrics=abs_metrics,
            claim_level_metrics=claim_metrics,
            performance_metrics=perf_metrics,
            scheme_metrics=scheme_metrics,
            pilot_disagreement_audit=disagreement_audit,
            known_limitations=limitations,
        )

