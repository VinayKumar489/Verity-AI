"""
scripts/run_step_9_2_11_3_2_a1_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.11.3.2: Controlled A1 Temporal Retrieval Ablation Execution.
Evaluates the canonical 100 DEV benchmark cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
with `enable_temporal_retrieval_filtering=False` using configuration fingerprint `20753965a186e5ac`.

Writes:
  - Evaluation JSONL: `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_2_A1_temporal_retrieval.jsonl`
  - Paired comparison: `research/reports/step_9_2_11_3_2_A1_paired_comparison.json`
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
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("a1_temporal_ablation_eval")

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


def compute_source_recall(records: list[dict], benchmark_cases: dict[str, dict], sources_csv_path: Path, top_k: int = 3) -> dict:
    import csv

    src_map: dict[str, str] = {}
    rev_map: dict[str, str] = {}
    if sources_csv_path.exists():
        with open(sources_csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                src_map[row["source_id"]] = row["title"]
                rev_map[row["title"]] = row["source_id"]

    evaluated_cases = 0
    hits = 0
    per_case_recall = []

    for r in records:
        cid = r["case_id"]
        bench_case = benchmark_cases.get(cid, {})
        gold_sources = set(bench_case.get("gold_source_ids") or [])
        gold_titles = {e.get("doc_title") for e in (bench_case.get("gold_evidence") or []) if e.get("doc_title")}
        for gs in list(gold_sources):
            if gs in src_map:
                gold_titles.add(src_map[gs])
        gold_identifiers = gold_sources.union(gold_titles)

        if not gold_identifiers:
            continue

        ret_sources = r.get("retrieved_source_ids", [])[:top_k]
        ret_identifiers = set(ret_sources)
        for rs in ret_sources:
            if rs in rev_map:
                ret_identifiers.add(rev_map[rs])

        overlap = gold_identifiers.intersection(ret_identifiers)
        case_recall = 1.0 if overlap else 0.0
        per_case_recall.append(case_recall)
        evaluated_cases += 1
        if overlap:
            hits += 1

    mean_recall = sum(per_case_recall) / evaluated_cases if evaluated_cases > 0 else 0.0
    hit_rate = hits / evaluated_cases if evaluated_cases > 0 else 0.0

    return {
        "annotated_cases": evaluated_cases,
        "hits": hits,
        "any_hit_rate": round(hit_rate, 4),
        "mean_source_recall_at_k": round(mean_recall, 4),
    }


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    a0_result_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_6_remediated.jsonl"
    a1_result_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_11_3_2_A1_temporal_retrieval.jsonl"
    paired_comparison_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_3_2_A1_paired_comparison.json"

    print("=" * 90)
    print("STEP 9.2.11.3.2: CONTROLLED A1 TEMPORAL RETRIEVAL ABLATION")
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

    bench_by_id = {r.case_id: r.model_dump() for r in dev_records}

    # ── Phase 2: Configuration & Runner Setup ────────────────────────────────
    print("\n[PHASE 2: RUNNER CONFIGURATION (A1 INTERVENTION)]")
    config_a1 = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=a1_result_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=True,
        enable_temporal_retrieval_filtering=False,
        resume=True,
    )
    runner_a1 = EvaluationRunner(config=config_a1)
    fp_a1 = runner_a1.get_configuration_fingerprint()
    print(f"  A1 Fingerprint Hash:        {fp_a1.get('fingerprint_hash')}")
    print(f"  A1 enable_temporal_retrieval_filtering: {fp_a1.get('enable_temporal_retrieval_filtering')}")
    print(f"  A1 enable_exclusion_precedence:         {fp_a1.get('enable_exclusion_precedence')}")
    assert fp_a1.get("fingerprint_hash") == "20753965a186e5ac"
    assert fp_a1.get("enable_temporal_retrieval_filtering") is False
    assert fp_a1.get("enable_exclusion_precedence") is True

    # ── Phase 3: Benchmark Execution ─────────────────────────────────────────
    print("\n[PHASE 3: EXECUTING FULL 100-CASE A1 BENCHMARK]")
    start_eval_time = time.perf_counter()
    manifest = runner_a1.run_evaluation()
    elapsed = time.perf_counter() - start_eval_time
    print(f"  Execution completed in:     {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"  Total Cases Executed:       {manifest.total_cases_executed}")
    print(f"  Successful Cases:           {manifest.successful_cases}")
    print(f"  Failed Cases:               {manifest.failed_cases}")
    assert a1_result_path.exists()

    a1_sha = hashlib.sha256(a1_result_path.read_bytes()).hexdigest()
    print(f"  A1 Result File SHA-256:     {a1_sha}")

    # ── Phase 4: Analysis & Paired Comparison ────────────────────────────────
    print("\n[PHASE 4: METRICS & PAIRED ANALYSIS]")
    with open(a0_result_path, "r", encoding="utf-8") as f:
        a0_records = [json.loads(line) for line in f if line.strip()]

    with open(a1_result_path, "r", encoding="utf-8") as f:
        a1_records = [json.loads(line) for line in f if line.strip()]

    print(f"  A0 records: {len(a0_records)} | A1 records: {len(a1_records)}")
    assert len(a0_records) == 100
    assert len(a1_records) == 100

    metrics_a0 = compute_metrics(a0_records)
    metrics_a1 = compute_metrics(a1_records)

    sources_csv_path = PROJECT_ROOT / "data" / "sources.csv"
    source_recall_a0 = compute_source_recall(a0_records, bench_by_id, sources_csv_path, top_k=3)
    source_recall_a1 = compute_source_recall(a1_records, bench_by_id, sources_csv_path, top_k=3)

    a0_by_id = {r["case_id"]: r for r in a0_records}
    a1_by_id = {r["case_id"]: r for r in a1_records}

    # Transition Categories
    unchanged_correct = []
    unchanged_incorrect = []
    regressions = []
    rescues = []
    changed_incorrect = []

    retrieval_differences = []
    pmayu_2024_retrievals_a0 = []
    pmayu_2024_retrievals_a1 = []

    for cid in bench_by_id:
        r0 = a0_by_id[cid]
        r1 = a1_by_id[cid]

        gold = r0["expected_category"]
        p0 = r0["predicted_category"]
        p1 = r1["predicted_category"]

        # Check retrieval differences
        ev0_chunks = r0.get("retrieved_evidence_ids", [])
        ev1_chunks = r1.get("retrieved_evidence_ids", [])
        ev0_sources = r0.get("retrieved_source_ids", [])
        ev1_sources = r1.get("retrieved_source_ids", [])

        if ev0_chunks != ev1_chunks:
            retrieval_differences.append({
                "case_id": cid,
                "scheme": r0.get("scheme"),
                "a0_chunks": ev0_chunks,
                "a1_chunks": ev1_chunks,
                "a0_sources": ev0_sources,
                "a1_sources": ev1_sources,
                "p0": p0,
                "p1": p1,
                "gold": gold,
            })

        # Track PMAY-U 2024 specifically
        if any("2024" in str(s) or "PMAYU_2024" in str(s) for s in ev0_sources):
            pmayu_2024_retrievals_a0.append(cid)
        if any("2024" in str(s) or "PMAYU_2024" in str(s) for s in ev1_sources):
            pmayu_2024_retrievals_a1.append(cid)

        # Transition classification
        if p0 == gold and p1 == gold:
            unchanged_correct.append(cid)
        elif p0 != gold and p1 != gold:
            if p0 == p1:
                unchanged_incorrect.append({"case_id": cid, "gold": gold, "pred": p0})
            else:
                changed_incorrect.append({"case_id": cid, "gold": gold, "p0": p0, "p1": p1})
        elif p0 == gold and p1 != gold:
            regressions.append({"case_id": cid, "gold": gold, "p0": p0, "p1": p1, "scheme": r0.get("scheme")})
        elif p0 != gold and p1 == gold:
            rescues.append({"case_id": cid, "gold": gold, "p0": p0, "p1": p1, "scheme": r0.get("scheme")})

    print("\n--- RESULTS SUMMARY ---")
    print(f"Accuracy:              A0 = {metrics_a0['accuracy']:.4f} ({metrics_a0['correct_predictions']}/100) | A1 = {metrics_a1['accuracy']:.4f} ({metrics_a1['correct_predictions']}/100) (Delta: {metrics_a1['accuracy'] - metrics_a0['accuracy']:+.4f})")
    print(f"Balanced Accuracy:     A0 = {metrics_a0['balanced_accuracy']:.4f} | A1 = {metrics_a1['balanced_accuracy']:.4f} (Delta: {metrics_a1['balanced_accuracy'] - metrics_a0['balanced_accuracy']:+.4f})")
    print(f"Active Macro F1:       A0 = {metrics_a0['macro_f1_active']:.4f} | A1 = {metrics_a1['macro_f1_active']:.4f} (Delta: {metrics_a1['macro_f1_active'] - metrics_a0['macro_f1_active']:+.4f})")
    print(f"All-class Macro F1:    A0 = {metrics_a0['macro_f1_all']:.4f} | A1 = {metrics_a1['macro_f1_all']:.4f} (Delta: {metrics_a1['macro_f1_all'] - metrics_a0['macro_f1_all']:+.4f})")
    print(f"Weighted F1:           A0 = {metrics_a0['weighted_f1']:.4f} | A1 = {metrics_a1['weighted_f1']:.4f} (Delta: {metrics_a1['weighted_f1'] - metrics_a0['weighted_f1']:+.4f})")
    print(f"Supported Precision:   A0 = {metrics_a0['supported_precision']:.4f} | A1 = {metrics_a1['supported_precision']:.4f}")
    print(f"Contradicted Recall:   A0 = {metrics_a0['contradicted_recall']:.4f} | A1 = {metrics_a1['contradicted_recall']:.4f}")
    print(f"Source Recall@3 (91):  A0 = {source_recall_a0['mean_source_recall_at_k']:.4f} (hit {source_recall_a0['any_hit_rate']:.4f}) | A1 = {source_recall_a1['mean_source_recall_at_k']:.4f} (hit {source_recall_a1['any_hit_rate']:.4f})")
    print(f"Retrieval Changes:     {len(retrieval_differences)}/100 cases")
    print(f"PMAYU-2024 retrieved:  A0 = {len(pmayu_2024_retrievals_a0)}/20 | A1 = {len(pmayu_2024_retrievals_a1)}/20")
    print(f"Transitions:           Unchanged Correct: {len(unchanged_correct)}, Unchanged Incorrect: {len(unchanged_incorrect)}, Regressions: {len(regressions)}, Rescues: {len(rescues)}, Changed Incorrect: {len(changed_incorrect)}")

    comparison_data = {
        "metadata": {
            "experiment": "Step 9.2.11.3.2: Controlled A1 Temporal Retrieval Ablation",
            "git_commit": git_commit,
            "benchmark_dataset_sha256": bench_sha,
            "a0_result_sha256": a0_sha,
            "a1_result_sha256": a1_sha,
            "a0_fingerprint_hash": "ecc66bcea2705ef7",
            "a1_fingerprint_hash": fp_a1.get("fingerprint_hash"),
            "model": "qwen3:4b-instruct-2507-q4_K_M",
            "temperature": 0.0,
            "top_n_evidence": 3,
            "compact_schema": True,
            "enable_exclusion_precedence": True,
            "a0_enable_temporal_retrieval_filtering": True,
            "a1_enable_temporal_retrieval_filtering": False,
        },
        "metrics": {
            "a0": metrics_a0,
            "a1": metrics_a1,
            "source_recall_at_3": {
                "a0": source_recall_a0,
                "a1": source_recall_a1,
            },
        },
        "retrieval_audit": {
            "cases_with_retrieval_differences_count": len(retrieval_differences),
            "cases_with_retrieval_differences": retrieval_differences,
            "pmayu_2024_retrieval_counts": {
                "a0_count": len(pmayu_2024_retrievals_a0),
                "a0_cases": pmayu_2024_retrievals_a0,
                "a1_count": len(pmayu_2024_retrievals_a1),
                "a1_cases": pmayu_2024_retrievals_a1,
            },
        },
        "transitions": {
            "unchanged_correct_count": len(unchanged_correct),
            "unchanged_correct": unchanged_correct,
            "unchanged_incorrect_count": len(unchanged_incorrect),
            "unchanged_incorrect": unchanged_incorrect,
            "regressions_count": len(regressions),
            "regressions": regressions,
            "rescues_count": len(rescues),
            "rescues": rescues,
            "changed_incorrect_count": len(changed_incorrect),
            "changed_incorrect": changed_incorrect,
        },
    }

    with open(paired_comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)
    print(f"\nSaved paired comparison data to: {paired_comparison_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
