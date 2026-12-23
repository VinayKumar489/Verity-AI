import json
import hashlib
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.evaluation.metrics import EvaluationMetricsCalculator

def main():
    output_path = Path("data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl")
    metrics_json_path = Path("research/tables/step_9_2_10_6_metrics.json")
    dataset_path = Path("data/evaluation/benchmark_dataset.jsonl")
    baseline_path = Path("data/evaluation/results/eval_dev_ollama_100case_full_20261110.jsonl")
    step4_path = Path("data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl")
    step5_path = Path("data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl")

    # 1. Verify all checksums
    with open(dataset_path, "rb") as f:
        bench_sha = hashlib.sha256(f.read()).hexdigest()
    assert bench_sha == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"

    with open(baseline_path, "rb") as f:
        base_sha = hashlib.sha256(f.read()).hexdigest()
    assert base_sha == "415a372068627d9f22e6972d50d4c2177d087fd8ba785d18e97aeee3394c8cf7"

    with open(step4_path, "rb") as f:
        step4_sha = hashlib.sha256(f.read()).hexdigest()
    assert step4_sha == "2f3480ba14977ae112606d0ec66af8216c06e3ee9e1832721aaf2ccb954ea580"

    with open(step5_path, "rb") as f:
        step5_sha = hashlib.sha256(f.read()).hexdigest()
    assert step5_sha == "18cf9bcd499a0679f7af8a2ea9a756f1f01eaffbec94108be475a8ac30235c43"

    with open(output_path, "rb") as f:
        out_sha = hashlib.sha256(f.read()).hexdigest()

    from verity.evaluation.eval_runner import EvaluationRunner
    from verity.evaluation.eval_runner_schema import EvaluationRunConfig

    config = EvaluationRunConfig(dataset_path=dataset_path, output_path=output_path)
    runner = EvaluationRunner(config)
    eval_records = runner.load_results(output_path)
    assert len(eval_records) == 100

    calc = EvaluationMetricsCalculator()
    summary_report = calc.generate_summary_report(eval_records)
    cls_m = summary_report.classification_metrics

    active_gold_cats = [cat for cat, m in cls_m.per_category.items() if m.support > 0]
    active_f1s = [cls_m.per_category[cat].f1_score for cat in active_gold_cats]
    macro_f1_active = sum(active_f1s) / len(active_f1s) if active_f1s else 0.0

    correct_predictions = sum(1 for r in eval_records if r.predicted_category == r.expected_category)

    print("=" * 80)
    print("STEP 9.2.10.6 METRICS SUMMARY (100 FULL DEV CASES)")
    print("=" * 80)
    print(f"Total Cases:                {cls_m.total_evaluated}")
    print(f"Correct Predictions:        {correct_predictions}")
    print(f"Accuracy:                   {cls_m.accuracy * 100:.2f}%")
    print(f"Balanced Accuracy:          {cls_m.balanced_accuracy * 100:.2f}%")
    print(f"Active Macro F1:            {macro_f1_active:.4f}")
    print(f"All-Class Macro F1:         {cls_m.macro_f1:.4f}")
    print(f"Weighted Precision:         {cls_m.weighted_precision:.4f}")
    print(f"Weighted Recall:            {cls_m.weighted_recall:.4f}")
    print(f"Weighted F1:                {cls_m.weighted_f1:.4f}")

    print("\n--- 6x6 CONFUSION MATRIX (Row=Gold, Col=Pred) ---")
    categories = [
        "SUPPORTED",
        "CONTRADICTED",
        "PARTIALLY_SUPPORTED",
        "INSUFFICIENT_EVIDENCE",
        "CONFLICTING_EVIDENCE",
        "TEMPORALLY_UNDETERMINED",
    ]
    lbl_header = "Gold \\ Pred"
    print(f"{lbl_header:<24} " + " ".join(f"{c[:6]:>6}" for c in categories))
    cat_to_idx = {c: i for i, c in enumerate(cls_m.categories)}
    for row_cat in categories:
        r_i = cat_to_idx.get(row_cat)
        if r_i is not None and r_i < len(cls_m.confusion_matrix):
            row_str = " ".join(f"{cls_m.confusion_matrix[r_i][cat_to_idx[c]]:>6}" for c in categories)
            print(f"{row_cat:<24} {row_str}")

    print("\n--- PER-CLASS METRICS ---")
    print(f"{'Class':<24} | {'Prec':<8} | {'Recall':<8} | {'F1':<8} | {'Support':<8}")
    print("-" * 65)
    for lbl, cm in sorted(cls_m.per_category.items()):
        print(f"{lbl:<24} | {cm.precision:<8.4f} | {cm.recall:<8.4f} | {cm.f1_score:<8.4f} | {cm.support:<8}")

    print("\n--- SCHEME-LEVEL METRICS ---")
    for scheme_name, sm in sorted(summary_report.scheme_metrics.items()):
        acc = sm.correct_predictions / sm.total_cases if sm.total_cases > 0 else 0.0
        print(f"  {scheme_name:<32} | Total: {sm.total_cases:>2} | Correct: {sm.correct_predictions:>2} | Acc: {acc*100:.2f}%")

    metrics_dict = {
        "step": "9.2.10.6",
        "description": "Condition-Specific Exclusion Precedence and Multi-Passage Complementary Aggregation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_file": "eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl",
        "output_sha256": out_sha,
        "total_cases": cls_m.total_evaluated,
        "correct_predictions": correct_predictions,
        "accuracy": round(cls_m.accuracy, 4),
        "balanced_accuracy": round(cls_m.balanced_accuracy, 4),
        "macro_f1_all": round(cls_m.macro_f1, 4),
        "macro_f1_active": round(macro_f1_active, 4),
        "weighted_precision": round(cls_m.weighted_precision, 4),
        "weighted_recall": round(cls_m.weighted_recall, 4),
        "weighted_f1": round(cls_m.weighted_f1, 4),
        "confusion_matrix": cls_m.confusion_matrix,
        "per_class_metrics": {
            lbl: {
                "precision": round(cm.precision, 4),
                "recall": round(cm.recall, 4),
                "f1_score": round(cm.f1_score, 4),
                "support": cm.support,
            }
            for lbl, cm in cls_m.per_category.items()
        },
        "scheme_metrics": {
            s: {
                "total_cases": sm.total_cases,
                "correct_predictions": sm.correct_predictions,
                "accuracy": round(sm.correct_predictions / sm.total_cases, 4) if sm.total_cases else 0.0,
            }
            for s, sm in summary_report.scheme_metrics.items()
        },
        "historical_comparison": {
            "step_9_2_10_2_baseline": {
                "accuracy": 0.4700,
                "balanced_accuracy": 0.5095,
                "macro_f1_active": 0.4324,
                "weighted_f1": 0.5019,
                "correct_predictions": 47,
            },
            "step_9_2_10_4_phase": {
                "accuracy": 0.4900,
                "balanced_accuracy": 0.5257,
                "macro_f1_active": 0.4431,
                "weighted_f1": 0.5186,
                "correct_predictions": 49,
            },
            "step_9_2_10_5_metadata": {
                "accuracy": 0.5300,
                "balanced_accuracy": 0.5975,
                "macro_f1_active": 0.4758,
                "weighted_f1": 0.5420,
                "correct_predictions": 53,
            },
            "step_9_2_10_6_exclusion_multipassage": {
                "accuracy": round(cls_m.accuracy, 4),
                "balanced_accuracy": round(cls_m.balanced_accuracy, 4),
                "macro_f1_active": round(macro_f1_active, 4),
                "weighted_f1": round(cls_m.weighted_f1, 4),
                "correct_predictions": correct_predictions,
            }
        }
    }

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    print(f"\nMetrics written to: {metrics_json_path}")

if __name__ == "__main__":
    main()
