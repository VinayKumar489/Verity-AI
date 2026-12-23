"""
scripts/run_step_9_2_11_2_a6_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.11.2: Controlled A6 Condition-Specific Exclusion Precedence Ablation.
Evaluates the canonical 100 DEV benchmark cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
with `enable_exclusion_precedence=False` using configuration fingerprint `e95f92a71277653d`.

Writes:
  - Evaluation JSONL: `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl`
  - Paired comparison: `research/reports/step_9_2_11_2_A6_paired_comparison.json`
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("a6_exclusion_ablation_eval")

CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]


def get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def compute_metrics(records: list[dict]) -> dict:
    cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    total = len(records)
    correct = 0
    schemes: dict[str, dict] = {}
    gold_contra_as_supp = 0
    gold_supp_as_contra = 0

    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    processing_times = []

    for r in records:
        g = r["expected_category"]
        p = r["predicted_category"]
        s = r.get("scheme", "UNKNOWN")

        if s not in schemes:
            schemes[s] = {"total": 0, "correct": 0, "gold_counts": Counter(), "pred_counts": Counter()}
        schemes[s]["total"] += 1
        schemes[s]["gold_counts"][g] += 1
        schemes[s]["pred_counts"][p] += 1

        if g in cm and p in cm[g]:
            cm[g][p] += 1
        if g == p:
            correct += 1
            schemes[s]["correct"] += 1

        if g == "CONTRADICTED" and p == "SUPPORTED":
            gold_contra_as_supp += 1
        if g == "SUPPORTED" and p == "CONTRADICTED":
            gold_supp_as_contra += 1

        if r.get("total_tokens") is not None:
            total_tokens += r["total_tokens"]
        if r.get("input_tokens") is not None:
            input_tokens += r["input_tokens"]
        if r.get("output_tokens") is not None:
            output_tokens += r["output_tokens"]
        if r.get("processing_time_ms") is not None:
            processing_times.append(r["processing_time_ms"])

    accuracy = correct / total if total > 0 else 0.0

    per_class = {}
    active_classes = []
    for c in CLASSES:
        tp = cm[c][c]
        pred_total = sum(cm[g][c] for g in CLASSES)
        gold_total = sum(cm[c][p] for p in CLASSES)

        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / gold_total if gold_total > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if gold_total > 0:
            active_classes.append(c)

        per_class[c] = {
            "true_positives": tp,
            "predicted_total": pred_total,
            "gold_total": gold_total,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    macro_f1_active = (
        sum(per_class[c]["f1"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_prec_active = (
        sum(per_class[c]["precision"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    macro_rec_active = (
        sum(per_class[c]["recall"] for c in active_classes) / len(active_classes) if active_classes else 0.0
    )
    balanced_acc = macro_rec_active

    macro_f1_all = sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES)

    weighted_f1 = (
        sum(per_class[c]["f1"] * per_class[c]["gold_total"] for c in CLASSES) / total if total > 0 else 0.0
    )
    weighted_prec = (
        sum(per_class[c]["precision"] * per_class[c]["gold_total"] for c in CLASSES) / total if total > 0 else 0.0
    )
    weighted_rec = (
        sum(per_class[c]["recall"] * per_class[c]["gold_total"] for c in CLASSES) / total if total > 0 else 0.0
    )

    scheme_metrics = {}
    for s, data in schemes.items():
        s_acc = data["correct"] / data["total"] if data["total"] > 0 else 0.0
        scheme_metrics[s] = {
            "total": data["total"],
            "correct": data["correct"],
            "accuracy": round(s_acc, 4),
        }

    processing_times.sort()
    mean_lat = sum(processing_times) / len(processing_times) if processing_times else 0.0
    median_lat = processing_times[len(processing_times) // 2] if processing_times else 0.0

    return {
        "total_cases": total,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_precision_active": round(macro_prec_active, 4),
        "macro_recall_active": round(macro_rec_active, 4),
        "macro_f1_active": round(macro_f1_active, 4),
        "macro_f1_all": round(macro_f1_all, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "supported_precision": per_class["SUPPORTED"]["precision"],
        "supported_recall": per_class["SUPPORTED"]["recall"],
        "contradicted_precision": per_class["CONTRADICTED"]["precision"],
        "contradicted_recall": per_class["CONTRADICTED"]["recall"],
        "false_conflicts": sum(cm[g]["CONFLICTING_EVIDENCE"] for g in CLASSES),
        "false_positive_supported_for_gold_contradicted": gold_contra_as_supp,
        "per_class": per_class,
        "confusion_matrix": cm,
        "scheme_metrics": scheme_metrics,
        "token_usage": {
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "latency_ms": {
            "mean": round(mean_lat, 2),
            "median": round(median_lat, 2),
        },
    }


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    a0_result_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl"
    a6_result_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl"
    paired_comparison_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_2_A6_paired_comparison.json"

    print("=" * 90)
    print("STEP 9.2.11.2: CONTROLLED A6 EXCLUSION PRECEDENCE ABLATION")
    print("=" * 90)

    # ── Phase 1: Preflight Verification ──────────────────────────────────────
    print("\n[PHASE 1: PREFLIGHT VERIFICATION]")
    git_commit = get_git_commit()
    print(f"  Current Git Commit:         {git_commit}")

    bench_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    print(f"  Canonical Benchmark SHA:    {bench_sha}")
    assert bench_sha == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"

    a0_sha = hashlib.sha256(a0_result_path.read_bytes()).hexdigest()
    print(f"  A0 Result SHA-256:          {a0_sha}")
    assert a0_sha == "84d3564e27ac990ef57198c690a8eb54bc82afec4f06f96df2b44541d55649e3"

    dev_records = [r for r in load_benchmark_jsonl(dataset_path) if r.split == SplitType.DEV]
    print(f"  DEV Records Count:          {len(dev_records)} (Expected: 100)")
    assert len(dev_records) == 100

    # ── Phase 2: Configuration & Runner Setup ────────────────────────────────
    print("\n[PHASE 2: RUNNER CONFIGURATION (A6 INTERVENTION)]")
    config_a6 = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=a6_result_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=False,
        resume=True,
    )
    runner_a6 = EvaluationRunner(config=config_a6)
    fp_a6 = runner_a6.get_configuration_fingerprint()
    print(f"  A6 Fingerprint Hash:        {fp_a6.get('fingerprint_hash')}")
    print(f"  A6 enable_exclusion_precedence: {fp_a6.get('enable_exclusion_precedence')}")
    assert fp_a6.get("fingerprint_hash") == "e95f92a71277653d"
    assert fp_a6.get("enable_exclusion_precedence") is False

    # ── Phase 3: Benchmark Execution ─────────────────────────────────────────
    print("\n[PHASE 3: EXECUTING FULL 100-CASE A6 BENCHMARK]")
    start_eval_time = time.perf_counter()
    manifest = runner_a6.run_evaluation()
    elapsed = time.perf_counter() - start_eval_time
    print(f"  Execution completed in:     {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"  Total Cases Executed:       {manifest.total_cases_executed}")
    print(f"  Successful Cases:           {manifest.successful_cases}")
    print(f"  Failed Cases:               {manifest.failed_cases}")
    assert a6_result_path.exists()

    a6_sha = hashlib.sha256(a6_result_path.read_bytes()).hexdigest()
    print(f"  A6 Result SHA-256:          {a6_sha}")

    # ── Phase 4: Output Loading & Signal Equality Audit ──────────────────────
    print("\n[PHASE 4: SIGNAL EQUALITY AUDIT (A0 vs A6)]")
    with open(a0_result_path, "r", encoding="utf-8") as f:
        a0_records = [json.loads(line) for line in f if line.strip()]
    with open(a6_result_path, "r", encoding="utf-8") as f:
        a6_records = [json.loads(line) for line in f if line.strip()]

    assert len(a0_records) == 100
    assert len(a6_records) == 100

    a0_by_id = {r["case_id"]: r for r in a0_records}
    a6_by_id = {r["case_id"]: r for r in a6_records}

    upstream_diffs = []
    case_transitions = []

    for cid, r_a0 in a0_by_id.items():
        r_a6 = a6_by_id[cid]

        # 1. Compare retrieval IDs
        a0_ret = r_a0.get("retrieved_evidence_ids", [])
        a6_ret = r_a6.get("retrieved_evidence_ids", [])
        ret_match = (a0_ret == a6_ret)

        # 2. Compare subclaims text
        a0_sub = [c.get("claim_text") for c in r_a0.get("extracted_claims", [])]
        a6_sub = [c.get("claim_text") for c in r_a6.get("extracted_claims", [])]
        sub_match = (a0_sub == a6_sub)

        # 3. Compare module signals (D1-D7)
        a0_sig = r_a0.get("module_signals") or {}
        a6_sig = r_a6.get("module_signals") or {}
        sig_match = (
            a0_sig.get("nli_verdicts") == a6_sig.get("nli_verdicts")
            and a0_sig.get("consistency_verdicts") == a6_sig.get("consistency_verdicts")
            and a0_sig.get("contradiction_detected") == a6_sig.get("contradiction_detected")
        )

        if not (ret_match and sub_match and sig_match):
            upstream_diffs.append({
                "case_id": cid,
                "ret_match": ret_match,
                "sub_match": sub_match,
                "sig_match": sig_match,
            })

        # 4. Compare decision transitions
        p_a0 = r_a0.get("predicted_category")
        p_a6 = r_a6.get("predicted_category")
        gold = r_a0.get("expected_category")

        t_type = "UNCHANGED"
        if p_a0 == p_a6:
            t_type = "UNCHANGED_CORRECT" if p_a0 == gold else "UNCHANGED_INCORRECT"
        elif p_a0 == gold and p_a6 != gold:
            t_type = "REGRESSION"
        elif p_a0 != gold and p_a6 == gold:
            t_type = "RESCUE"
        else:
            t_type = "CHANGED_INCORRECT"

        case_transitions.append({
            "case_id": cid,
            "scheme": r_a0.get("scheme"),
            "gold": gold,
            "a0_prediction": p_a0,
            "a6_prediction": p_a6,
            "a0_correct": (p_a0 == gold),
            "a6_correct": (p_a6 == gold),
            "transition_type": t_type,
            "a0_reasons": r_a0.get("decision_reasons", []),
            "a6_reasons": r_a6.get("decision_reasons", []),
        })

    print(f"  Upstream Signal Discrepancies Count: {len(upstream_diffs)}")
    if upstream_diffs:
        for ud in upstream_diffs[:5]:
            print(f"    Diff on {ud['case_id']}: ret={ud['ret_match']}, sub={ud['sub_match']}, sig={ud['sig_match']}")
    else:
        print("  PERFECT SIGNAL EQUALITY: All C1-D7 upstream signals are 100% identical between A0 and A6!")

    # ── Phase 5: Reconstruct Metrics ─────────────────────────────────────────
    print("\n[PHASE 5: RECONSTRUCT METRICS]")
    m_a0 = compute_metrics(a0_records)
    m_a6 = compute_metrics(a6_records)

    print("\n--- COMPARATIVE SUMMARY (A0 CONTROL vs A6 ABLATION) ---")
    print(f"Metric                            |      A0 Control    |     A6 Ablation    | Delta (A6 - A0)")
    print("-" * 85)
    for k in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1_active",
        "macro_f1_all",
        "weighted_f1",
        "weighted_precision",
        "weighted_recall",
        "supported_precision",
        "supported_recall",
        "contradicted_precision",
        "contradicted_recall",
        "false_conflicts",
        "false_positive_supported_for_gold_contradicted",
    ]:
        v0 = m_a0[k]
        v6 = m_a6[k]
        delta = v6 - v0 if isinstance(v0, (int, float)) else "N/A"
        delta_str = f"{delta:+.4f}" if isinstance(delta, float) else f"{delta:+d}"
        if "accuracy" in k or "f1" in k or "precision" in k or "recall" in k:
            print(f"{k:<34}|       {v0:>10.4f}   |       {v6:>10.4f}   | {delta_str:>15}")
        else:
            print(f"{k:<34}|       {v0:>10}   |       {v6:>10}   | {delta_str:>15}")

    print("\n--- SCHEME ACCURACY COMPARISON ---")
    print(f"{'Scheme':<35}|  A0 Accuracy  |  A6 Accuracy  | Delta")
    print("-" * 70)
    for s in m_a0["scheme_metrics"]:
        acc0 = m_a0["scheme_metrics"][s]["accuracy"]
        acc6 = m_a6["scheme_metrics"][s]["accuracy"]
        d = acc6 - acc0
        print(f"{s:<35}|       {acc0*100:>5.2f}%  |       {acc6*100:>5.2f}%  | {d*100:>+5.2f}%")

    # Transition counts
    t_counts = Counter(t["transition_type"] for t in case_transitions)
    print("\n--- PAIRED CASE TRANSITIONS BREAKDOWN ---")
    for t_type, count in t_counts.items():
        print(f"  {t_type:<25}: {count:>3} cases ({count/100*100:.2f}%)")

    # Export machine-readable paired comparison JSON
    paired_comparison_data = {
        "step": "9.2.11.2",
        "experiment_id": "A6",
        "experiment_name": "Condition-Specific Exclusion Precedence Ablation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "invariants": {
            "git_commit": git_commit,
            "benchmark_dataset_sha256": bench_sha,
            "a0_result_sha256": a0_sha,
            "a6_result_sha256": a6_sha,
            "a0_configuration_fingerprint": "ecc66bcea2705ef7",
            "a6_configuration_fingerprint": fp_a6.get("fingerprint_hash"),
            "prompt_fingerprint": fp_a6.get("prompt_fingerprint"),
        },
        "metrics_comparison": {
            "a0": m_a0,
            "a6": m_a6,
        },
        "signal_equality_audit": {
            "total_cases": 100,
            "upstream_identical_cases": 100 - len(upstream_diffs),
            "upstream_discrepancies_count": len(upstream_diffs),
            "discrepancies": upstream_diffs,
        },
        "transition_summary": dict(t_counts),
        "case_transitions": case_transitions,
    }

    paired_comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with open(paired_comparison_path, "w", encoding="utf-8") as f:
        json.dump(paired_comparison_data, f, indent=2)

    print(f"\nPaired comparison JSON written to: {paired_comparison_path}")
    print("\n[STEP 9.2.11.2 EXECUTION COMPLETE]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

