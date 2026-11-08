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

DECISIVE_CATEGORIES: set[str] = {
    DecisionCategory.SUPPORTED.value,
    DecisionCategory.CONTRADICTED.value,
    DecisionCategory.PARTIALLY_SUPPORTED.value,
}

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
    """Analysis of selective prediction, evidence coverage, and epistemic uncertainty."""

    total_predictions: int
    decisive_count: int
    decisive_rate: float
    abstention_count: int
    abstention_rate: float
    accuracy_on_decisive: float | None
    category_distribution: dict[str, int]
    category_percentages: dict[str, float]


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
    prediction_coverage: float
    accuracy: float | None
    macro_f1: float | None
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

        ci = {
            "resamples": self.bootstrap_resamples,
            "confidence_level": 0.95,
            "random_seed": self.random_seed,
            "accuracy": {
                "ci_lower": round(boot_accs[low_idx], 4),
                "ci_upper": round(boot_accs[high_idx], 4),
            },
            "macro_f1": {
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
        Analyze distribution of evidence-supported vs epistemic abstention decisions.
        """
        valid_predictions = [r for r in records if r.predicted_category is not None]
        n_pred = len(valid_predictions)

        cat_dist: dict[str, int] = {c: 0 for c in CANONICAL_CATEGORIES}
        decisive_count = 0
        abstention_count = 0
        decisive_correct = 0

        for r in valid_predictions:
            c_val = (
                r.predicted_category.value
                if hasattr(r.predicted_category, "value")
                else str(r.predicted_category)
            )
            cat_dist[c_val] = cat_dist.get(c_val, 0) + 1

            if c_val in DECISIVE_CATEGORIES:
                decisive_count += 1
                if r.expected_category is not None:
                    g_val = (
                        r.expected_category.value
                        if hasattr(r.expected_category, "value")
                        else str(r.expected_category)
                    )
                    if c_val == g_val:
                        decisive_correct += 1
            elif c_val in ABSTENTION_CATEGORIES:
                abstention_count += 1

        dec_rate = round(decisive_count / n_pred, 4) if n_pred > 0 else 0.0
        abs_rate = round(abstention_count / n_pred, 4) if n_pred > 0 else 0.0
        acc_dec = (
            round(decisive_correct / decisive_count, 4)
            if decisive_count > 0
            else None
        )

        cat_pcts = {
            k: round(v / n_pred, 4) if n_pred > 0 else 0.0
            for k, v in cat_dist.items()
        }

        return AbstentionMetrics(
            total_predictions=n_pred,
            decisive_count=decisive_count,
            decisive_rate=dec_rate,
            abstention_count=abstention_count,
            abstention_rate=abs_rate,
            accuracy_on_decisive=acc_dec,
            category_distribution=cat_dist,
            category_percentages=cat_pcts,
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
            for r in s_records:
                st = r.execution_status.value if hasattr(r.execution_status, "value") else str(r.execution_status)
                st_counts[st] = st_counts.get(st, 0) + 1

            # Accuracy on completed cases
            acc = None
            macro_f1 = None
            if n_comp > 0:
                cm = self.compute_classification_metrics(completed)
                acc = cm.accuracy
                macro_f1 = cm.macro_f1

            scheme_results[s_name] = SchemeMetrics(
                scheme=s_name,
                total_cases=n_tot,
                completed_cases=n_comp,
                prediction_coverage=cov,
                accuracy=acc,
                macro_f1=macro_f1,
                status_counts=st_counts,
            )

        return scheme_results

    # ── Master Report Aggregator ──────────────────────────────────────────────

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
            known_limitations=limitations,
        )

