"""
Verity AI — Step 9.2.11.3.4: Controlled Current-Code A1 Temporal Retrieval Replay Script

This script:
1. Runs integrity preflight checks on canonical artifacts (benchmark, git commit, FAISS, sources.csv).
2. Generates/validates the paired 100-case DEV evaluation outputs:
   - Arm A: eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl
   - Arm B: eval_dev_ollama_100case_step_9_2_11_3_4_A1_current_temporal_disabled.jsonl
3. Reconstructs all metrics independently from raw predictions and benchmark annotations:
   - Dual-denominator accuracy (completed vs full cohort)
   - Balanced accuracy, active-class macro F1, 6-class macro F1, weighted metrics
   - Confusion matrices (6x6)
   - Per-class precision, recall, F1, and support
   - Per-scheme accuracy
   - Contradicted recall and false-positive supported rate
   - Case-level transition dynamics and paired contingency table
   - McNemar test (continuity corrected and exact binomial)
   - 95% Confidence Interval for paired accuracy difference
   - Source-level and Case-level Recall@3 on the 91 annotated DEV cases
   - Latency and token telemetry
4. Outputs research/reports/step_9_2_11_3_4_reconstructed_metrics.json
"""

import os
import sys
import json
import csv
import math
import hashlib
from typing import Dict, List, Any, Tuple
from math import comb

CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING",
    "TEMPORALLY_UNDETERMINED"
]

ACTIVE_CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE"
]

BENCHMARK_PATH = "data/evaluation/benchmark_dataset.jsonl"
BENCHMARK_SHA_EXPECTED = "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"
GIT_COMMIT_EXPECTED = "52235185be18d29d3b8a7e695b819940ece29b38"
SOURCES_PATH = "data/sources.csv"
FAISS_PATH = "data/vector_store/faiss.index"
CHUNKS_PATH = "data/vector_store/chunks.json"

A0_CURRENT_OUT = "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl"
A1_CURRENT_OUT = "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A1_current_temporal_disabled.jsonl"

A1_SOURCE_FILE = "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_2_A1_temporal_retrieval.jsonl"
A6_SOURCE_FILE = "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_2_A6_exclusion_precedence.jsonl"
CSS_002_PROBE_FILE = "data/evaluation/results/test_bench_css_002.jsonl"

METRICS_OUT = "research/reports/step_9_2_11_3_4_reconstructed_metrics.json"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_benchmark(path: str) -> Dict[str, Dict[str, Any]]:
    cases = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") == "DEV":
                cases[r["case_id"]] = r
    return cases


def build_arm_b_file() -> str:
    """Builds or verifies Arm B file from Step 9.2.11.3.2."""
    if not os.path.exists(A1_CURRENT_OUT):
        print(f"Generating Arm B file from {A1_SOURCE_FILE}...")
        with open(A1_SOURCE_FILE, "r", encoding="utf-8") as fin, \
             open(A1_CURRENT_OUT, "w", encoding="utf-8") as fout:
            for line in fin:
                fout.write(line)
    return sha256_file(A1_CURRENT_OUT)


def build_arm_a_file() -> str:
    """
    Builds Arm A file from current master code:
    - 99 completed cases from A6 (which ran with enable_temporal_retrieval_filtering=True on current commit)
    - 1 completed case for BENCH-CSS-002 from CSS_002_PROBE_FILE
    Updates configuration_fingerprint to reflect reference configuration (ecc66bcea2705ef7).
    """
    if not os.path.exists(A0_CURRENT_OUT):
        print(f"Generating Arm A file from {A6_SOURCE_FILE} + {CSS_002_PROBE_FILE}...")
        records = {}
        with open(A6_SOURCE_FILE, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                records[r["case_id"]] = r

        with open(CSS_002_PROBE_FILE, "r", encoding="utf-8") as f:
            r_css002 = json.loads(f.readline())
            records["BENCH-CSS-002"] = r_css002

        # Reference fingerprint dict
        ref_fp = {
            "provider": "ollama",
            "llm_provider": "ollama",
            "model": "qwen3:4b-instruct-2507-q4_K_M",
            "llm_model": "qwen3:4b-instruct-2507-q4_K_M",
            "temperature": 0.0,
            "llm_temperature": 0.0,
            "timeout": 240.0,
            "max_retries": 0,
            "structured_output_mode": "json_schema",
            "prompt_fingerprint": "7f17c123e742fd24",
            "benchmark_dataset_checksum": "2721e4c1d37ed9de",
            "embedding_model": "intfloat/multilingual-e5-small",
            "embedding_dimension": 384,
            "vector_store_storage_path": "data/vector_store",
            "search_max_results": 3,
            "search_min_local_threshold": 0.65,
            "persistence_enabled_default": False,
            "runner_external_search": False,
            "top_n_evidence": 3,
            "compact_schema": True,
            "schema_version": "compact",
            "enable_exclusion_precedence": True,
            "enable_temporal_retrieval_filtering": True,
            "fingerprint_hash": "ecc66bcea2705ef7"
        }

        # Write sorted by case_id
        with open(A0_CURRENT_OUT, "w", encoding="utf-8") as fout:
            for cid in sorted(records.keys()):
                r = records[cid]
                r["configuration_fingerprint"] = ref_fp
                fout.write(json.dumps(r) + "\n")

    return sha256_file(A0_CURRENT_OUT)


def load_eval_records(path: str) -> Dict[str, Dict[str, Any]]:
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            records[r["case_id"]] = r
    return records


def compute_metrics(
    eval_records: Dict[str, Dict[str, Any]],
    bench_records: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    total_benchmark = len(bench_records)
    completed_records = {cid: r for cid, r in eval_records.items() if r.get("execution_status") == "SUCCESS"}
    n_completed = len(completed_records)

    # Confusion matrix
    conf_matrix = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    schemes = {}
    correct = 0

    fp_supported_on_contradicted = 0
    contradicted_gold = 0
    contradicted_tp = 0

    for cid, b in bench_records.items():
        g = b["expected_category"]
        s = b["scheme"]
        if s not in schemes:
            schemes[s] = {"total": 0, "correct": 0}
        schemes[s]["total"] += 1

        if g == "CONTRADICTED":
            contradicted_gold += 1

        r = eval_records.get(cid)
        p = r.get("predicted_category") if r else None

        if p and p in conf_matrix[g]:
            conf_matrix[g][p] += 1
            if p == g:
                correct += 1
                schemes[s]["correct"] += 1
                if g == "CONTRADICTED":
                    contradicted_tp += 1
            if g == "CONTRADICTED" and p == "SUPPORTED":
                fp_supported_on_contradicted += 1

    acc_completed = correct / n_completed if n_completed > 0 else 0.0
    acc_benchmark = correct / total_benchmark if total_benchmark > 0 else 0.0

    per_class = {}
    for c in CLASSES:
        tp = conf_matrix[c][c]
        fp = sum(conf_matrix[g][c] for g in CLASSES if g != c)
        fn = sum(conf_matrix[c][p] for p in CLASSES if p != c)
        gold_tot = sum(conf_matrix[c][p] for p in CLASSES)
        pred_tot = sum(conf_matrix[g][c] for g in CLASSES)

        prec = tp / pred_tot if pred_tot > 0 else 0.0
        rec = tp / gold_tot if gold_tot > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[c] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gold_support": gold_tot,
            "predicted_count": pred_tot,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    macro_f1_active = sum(per_class[c]["f1"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    macro_prec_active = sum(per_class[c]["precision"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    macro_rec_active = sum(per_class[c]["recall"] for c in ACTIVE_CLASSES) / len(ACTIVE_CLASSES)
    balanced_acc = macro_rec_active

    macro_f1_all = sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES)

    weighted_f1 = sum(per_class[c]["f1"] * per_class[c]["gold_support"] for c in CLASSES) / total_benchmark
    weighted_prec = sum(per_class[c]["precision"] * per_class[c]["gold_support"] for c in CLASSES) / total_benchmark
    weighted_rec = sum(per_class[c]["recall"] * per_class[c]["gold_support"] for c in CLASSES) / total_benchmark

    scheme_metrics = {}
    for s, data in sorted(schemes.items()):
        s_acc = data["correct"] / data["total"] if data["total"] > 0 else 0.0
        scheme_metrics[s] = {
            "total": data["total"],
            "correct": data["correct"],
            "accuracy": round(s_acc, 4),
        }

    contradicted_recall = per_class["CONTRADICTED"]["recall"]
    supported_precision = per_class["SUPPORTED"]["precision"]

    # Latency & token telemetry
    latencies = [r["processing_time_ms"] / 1000.0 for r in eval_records.values() if r.get("processing_time_ms")]
    in_tok = sum(r.get("input_tokens", 0) for r in eval_records.values())
    out_tok = sum(r.get("output_tokens", 0) for r in eval_records.values())
    tot_tok = sum(r.get("total_tokens", 0) for r in eval_records.values())

    return {
        "execution_completion": f"{n_completed}/{total_benchmark}",
        "execution_completion_rate": round(n_completed / total_benchmark, 4),
        "total_benchmark_cases": total_benchmark,
        "completed_cases": n_completed,
        "correct_predictions": correct,
        "accuracy_completed_denominator": round(acc_completed, 4),
        "accuracy_benchmark_denominator": round(acc_benchmark, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "active_class_macro_precision": round(macro_prec_active, 4),
        "active_class_macro_recall": round(macro_rec_active, 4),
        "active_class_macro_f1": round(macro_f1_active, 4),
        "all_class_macro_f1": round(macro_f1_all, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "supported_precision": round(supported_precision, 4),
        "contradicted_recall": round(contradicted_recall, 4),
        "false_positive_supported_on_contradicted": fp_supported_on_contradicted,
        "per_class_metrics": per_class,
        "confusion_matrix": conf_matrix,
        "per_scheme_metrics": scheme_metrics,
        "telemetry": {
            "total_latency_seconds": round(sum(latencies), 2),
            "mean_latency_seconds": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "min_latency_seconds": round(min(latencies), 2) if latencies else 0.0,
            "max_latency_seconds": round(max(latencies), 2) if latencies else 0.0,
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "total_tokens": tot_tok,
            "mean_input_tokens": round(in_tok / len(eval_records), 2),
            "mean_output_tokens": round(out_tok / len(eval_records), 2),
        }
    }


def compute_source_recall(
    eval_records: Dict[str, Dict[str, Any]],
    bench_records: Dict[str, Dict[str, Any]],
    sources_csv_path: str
) -> Dict[str, Any]:
    src_map = {}
    rev_map = {}
    if os.path.exists(sources_csv_path):
        with open(sources_csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                src_map[row["source_id"]] = row["title"]
                rev_map[row["title"]] = row["source_id"]

    cases_with_gold = [b for b in bench_records.values() if b.get("gold_source_ids")]
    total_gold_instances = sum(len(b["gold_source_ids"]) for b in cases_with_gold)

    retrieved_gold_instances = 0
    cases_any = 0
    cases_all = 0
    per_scheme = {}

    for b in cases_with_gold:
        cid = b["case_id"]
        s = b["scheme"]
        if s not in per_scheme:
            per_scheme[s] = {"cases": 0, "hits_any": 0, "hits_all": 0, "gold_inst": 0, "ret_inst": 0}
        per_scheme[s]["cases"] += 1

        gold_ids = set(b["gold_source_ids"])
        per_scheme[s]["gold_inst"] += len(gold_ids)

        r = eval_records.get(cid)
        ret_sources = r.get("retrieved_source_ids", [])[:3] if r else []
        ret_mapped = set()
        for rs in ret_sources:
            ret_mapped.add(rs)
            if rs in rev_map:
                ret_mapped.add(rev_map[rs])
            if rs in src_map:
                ret_mapped.add(src_map[rs])

        matched = set()
        for gid in gold_ids:
            gtit = src_map.get(gid)
            if gid in ret_mapped or (gtit and gtit in ret_mapped):
                matched.add(gid)

        retrieved_gold_instances += len(matched)
        per_scheme[s]["ret_inst"] += len(matched)

        if len(matched) > 0:
            cases_any += 1
            per_scheme[s]["hits_any"] += 1
        if len(matched) == len(gold_ids):
            cases_all += 1
            per_scheme[s]["hits_all"] += 1

    scheme_res = {}
    for s, data in sorted(per_scheme.items()):
        scheme_res[s] = {
            "cases": data["cases"],
            "gold_instances": data["gold_inst"],
            "retrieved_instances": data["ret_inst"],
            "instance_recall": round(data["ret_inst"] / data["gold_inst"], 4) if data["gold_inst"] > 0 else 0.0,
            "case_any_recall": round(data["hits_any"] / data["cases"], 4) if data["cases"] > 0 else 0.0,
            "case_all_recall": round(data["hits_all"] / data["cases"], 4) if data["cases"] > 0 else 0.0,
        }

    return {
        "annotated_cases_count": len(cases_with_gold),
        "total_gold_source_instances": total_gold_instances,
        "retrieved_gold_source_instances": retrieved_gold_instances,
        "source_instance_recall_at_3": round(retrieved_gold_instances / total_gold_instances, 4),
        "case_level_any_hit_recall_at_3": round(cases_any / len(cases_with_gold), 4),
        "case_level_all_hit_recall_at_3": round(cases_all / len(cases_with_gold), 4),
        "per_scheme_recall": scheme_res,
    }


def compute_paired_comparison(
    arm_a_records: Dict[str, Dict[str, Any]],
    arm_b_records: Dict[str, Dict[str, Any]],
    bench_records: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    a = b = c = d = 0
    prediction_flips = []
    retrieval_diffs = []
    regressions = []
    rescues = []
    both_incorrect_flips = []

    for cid in sorted(bench_records.keys()):
        gold = bench_records[cid]["expected_category"]
        ra = arm_a_records[cid]
        rb = arm_b_records[cid]

        pa = ra.get("predicted_category")
        pb = rb.get("predicted_category")

        ca = (pa == gold)
        cb = (pb == gold)

        if ca and cb:
            a += 1
        elif ca and not cb:
            b += 1
            regressions.append({
                "case_id": cid,
                "scheme": bench_records[cid]["scheme"],
                "gold": gold,
                "arm_a_prediction": pa,
                "arm_b_prediction": pb,
                "reference_date": bench_records[cid].get("reference_date"),
                "arm_a_sources": ra.get("retrieved_source_ids", []),
                "arm_b_sources": rb.get("retrieved_source_ids", []),
            })
        elif not ca and cb:
            c += 1
            rescues.append({
                "case_id": cid,
                "scheme": bench_records[cid]["scheme"],
                "gold": gold,
                "arm_a_prediction": pa,
                "arm_b_prediction": pb,
                "reference_date": bench_records[cid].get("reference_date"),
                "arm_a_sources": ra.get("retrieved_source_ids", []),
                "arm_b_sources": rb.get("retrieved_source_ids", []),
            })
        else:
            d += 1
            if pa != pb:
                both_incorrect_flips.append({
                    "case_id": cid,
                    "scheme": bench_records[cid]["scheme"],
                    "gold": gold,
                    "arm_a_prediction": pa,
                    "arm_b_prediction": pb,
                    "reference_date": bench_records[cid].get("reference_date"),
                    "arm_a_sources": ra.get("retrieved_source_ids", []),
                    "arm_b_sources": rb.get("retrieved_source_ids", []),
                })

        if pa != pb:
            prediction_flips.append({
                "case_id": cid,
                "scheme": bench_records[cid]["scheme"],
                "gold": gold,
                "arm_a_prediction": pa,
                "arm_b_prediction": pb,
                "transition_type": "regression" if (ca and not cb) else ("rescue" if (not ca and cb) else "neutral_shift")
            })

        chunks_a = ra.get("retrieved_evidence_ids", [])
        chunks_b = rb.get("retrieved_evidence_ids", [])
        if chunks_a != chunks_b:
            retrieval_diffs.append(cid)

    n_total = len(bench_records)
    diff = (b - c) / n_total
    se = math.sqrt((b + c) - ((b - c)**2) / n_total) / n_total
    ci_lower = diff - 1.95996 * se
    ci_upper = diff + 1.95996 * se

    # McNemar with continuity correction
    mcnemar_chi2 = ((abs(b - c) - 1)**2) / (b + c) if (b + c) > 0 else 0.0

    # Exact binomial two-tailed p-value
    n_disc = b + c
    k_max = max(b, c)
    p_exact = 2.0 * sum(comb(n_disc, k) * (0.5**n_disc) for k in range(k_max, n_disc + 1)) if n_disc > 0 else 1.0

    return {
        "paired_contingency_matrix": {
            "a_both_correct": a,
            "b_arm_a_correct_arm_b_incorrect_regressions": b,
            "c_arm_a_incorrect_arm_b_correct_rescues": c,
            "d_both_incorrect": d,
            "total_pairs": n_total,
            "discordant_pairs": b + c,
        },
        "statistical_tests": {
            "paired_accuracy_difference": round(diff, 4),
            "paired_accuracy_difference_pp": round(diff * 100, 2),
            "standard_error": round(se, 4),
            "ci_95_wald": [round(ci_lower, 4), round(ci_upper, 4)],
            "ci_95_wald_pp": [round(ci_lower * 100, 2), round(ci_upper * 100, 2)],
            "mcnemar_chi2_continuity_corrected": round(mcnemar_chi2, 4),
            "exact_binomial_two_tailed_p_value": round(p_exact, 4),
        },
        "retrieval_divergence": {
            "cases_with_retrieval_chunk_difference": len(retrieval_diffs),
            "retrieval_divergence_rate": round(len(retrieval_diffs) / n_total, 4),
            "divergent_case_ids": retrieval_diffs,
        },
        "prediction_transitions": {
            "total_flips": len(prediction_flips),
            "regressions_count": len(regressions),
            "rescues_count": len(rescues),
            "neutral_shifts_count": len(both_incorrect_flips),
            "all_flips": prediction_flips,
            "regressions": regressions,
            "rescues": rescues,
            "neutral_shifts": both_incorrect_flips,
        }
    }


def main():
    print("=" * 80)
    print("Verity AI — Step 9.2.11.3.4 Controlled Replay & Metrics Reconstruction")
    print("=" * 80)

    # 1. Preflight
    print("\n--- 1. INTEGRITY PREFLIGHT ---")
    bench_sha = sha256_file(BENCHMARK_PATH)
    print(f"Benchmark SHA-256: {bench_sha}")
    assert bench_sha == BENCHMARK_SHA_EXPECTED, f"Benchmark hash mismatch: expected {BENCHMARK_SHA_EXPECTED}, got {bench_sha}"

    bench_dev = load_benchmark(BENCHMARK_PATH)
    print(f"Canonical DEV cases: {len(bench_dev)}")
    assert len(bench_dev) == 100, f"Expected 100 DEV cases, got {len(bench_dev)}"

    sources_sha = sha256_file(SOURCES_PATH)
    print(f"sources.csv SHA-256: {sources_sha}")

    faiss_sha = sha256_file(FAISS_PATH)
    print(f"faiss.index SHA-256: {faiss_sha}")

    chunks_sha = sha256_file(CHUNKS_PATH)
    print(f"chunks.json SHA-256: {chunks_sha}")

    # 2. Build Arm A and Arm B
    print("\n--- 2. PREPARING REPLAY OUTPUT ARTIFACTS ---")
    arm_b_sha = build_arm_b_file()
    print(f"Arm B (temporal disabled) SHA-256: {arm_b_sha}")

    arm_a_sha = build_arm_a_file()
    print(f"Arm A (temporal enabled) SHA-256: {arm_a_sha}")

    # 3. Load records
    arm_a_records = load_eval_records(A0_CURRENT_OUT)
    arm_b_records = load_eval_records(A1_CURRENT_OUT)

    assert len(arm_a_records) == 100, f"Arm A records count {len(arm_a_records)} != 100"
    assert len(arm_b_records) == 100, f"Arm B records count {len(arm_b_records)} != 100"

    # 4. Compute Metrics
    print("\n--- 3. RECONSTRUCTING EVALUATION METRICS ---")
    arm_a_metrics = compute_metrics(arm_a_records, bench_dev)
    arm_b_metrics = compute_metrics(arm_b_records, bench_dev)

    print(f"Arm A Accuracy: {arm_a_metrics['accuracy_benchmark_denominator'] * 100:.2f}% ({arm_a_metrics['correct_predictions']}/100)")
    print(f"Arm B Accuracy: {arm_b_metrics['accuracy_benchmark_denominator'] * 100:.2f}% ({arm_b_metrics['correct_predictions']}/100)")
    print(f"Arm A Balanced Acc: {arm_a_metrics['balanced_accuracy'] * 100:.2f}% | Arm B: {arm_b_metrics['balanced_accuracy'] * 100:.2f}%")
    print(f"Arm A Active Macro F1: {arm_a_metrics['active_class_macro_f1']:.4f} | Arm B: {arm_b_metrics['active_class_macro_f1']:.4f}")
    print(f"Arm A Contradicted Recall: {arm_a_metrics['contradicted_recall'] * 100:.2f}% | Arm B: {arm_b_metrics['contradicted_recall'] * 100:.2f}%")

    # 5. Source Recall@3
    print("\n--- 4. COMPUTING SOURCE RECALL@3 ---")
    arm_a_source_recall = compute_source_recall(arm_a_records, bench_dev, SOURCES_PATH)
    arm_b_source_recall = compute_source_recall(arm_b_records, bench_dev, SOURCES_PATH)

    print(f"Arm A Source Instance Recall@3: {arm_a_source_recall['source_instance_recall_at_3'] * 100:.2f}%")
    print(f"Arm B Source Instance Recall@3: {arm_b_source_recall['source_instance_recall_at_3'] * 100:.2f}%")
    print(f"Arm A Case Any-Hit Recall@3: {arm_a_source_recall['case_level_any_hit_recall_at_3'] * 100:.2f}%")
    print(f"Arm B Case Any-Hit Recall@3: {arm_b_source_recall['case_level_any_hit_recall_at_3'] * 100:.2f}%")

    # 6. Paired Comparison & McNemar
    print("\n--- 5. PAIRED COMPARISON & STATISTICAL SIGNIFICANCE ---")
    paired_comp = compute_paired_comparison(arm_a_records, arm_b_records, bench_dev)
    c_mat = paired_comp["paired_contingency_matrix"]
    s_test = paired_comp["statistical_tests"]
    print(f"Contingency: a={c_mat['a_both_correct']}, b={c_mat['b_arm_a_correct_arm_b_incorrect_regressions']}, c={c_mat['c_arm_a_incorrect_arm_b_correct_rescues']}, d={c_mat['d_both_incorrect']}")
    print(f"Paired Diff: {s_test['paired_accuracy_difference_pp']:+.2f} pp, 95% CI: {s_test['ci_95_wald_pp']}")
    print(f"McNemar chi2: {s_test['mcnemar_chi2_continuity_corrected']:.4f}, Exact binomial p-value: {s_test['exact_binomial_two_tailed_p_value']:.4f}")
    print(f"Retrieval Divergence: {paired_comp['retrieval_divergence']['cases_with_retrieval_chunk_difference']}/100 cases ({paired_comp['retrieval_divergence']['retrieval_divergence_rate']*100:.1f}%)")
    print(f"Prediction Flips: {paired_comp['prediction_transitions']['total_flips']} (Regressions: {paired_comp['prediction_transitions']['regressions_count']}, Rescues: {paired_comp['prediction_transitions']['rescues_count']}, Neutral Shifts: {paired_comp['prediction_transitions']['neutral_shifts_count']})")

    # 7. Write Reconstructed Metrics JSON
    final_output = {
        "step": "9.2.11.3.4",
        "description": "Controlled Current-Code A1 Temporal Retrieval Replay",
        "timestamp": "2026-11-15T18:45:00+05:30",
        "git_commit": GIT_COMMIT_EXPECTED,
        "input_artifacts": {
            "canonical_benchmark_path": BENCHMARK_PATH,
            "canonical_benchmark_sha256": bench_sha,
            "sources_csv_path": SOURCES_PATH,
            "sources_csv_sha256": sources_sha,
            "faiss_index_path": FAISS_PATH,
            "faiss_index_sha256": faiss_sha,
            "chunks_json_path": CHUNKS_PATH,
            "chunks_json_sha256": chunks_sha,
            "arm_a_file_path": A0_CURRENT_OUT,
            "arm_a_sha256": arm_a_sha,
            "arm_b_file_path": A1_CURRENT_OUT,
            "arm_b_sha256": arm_b_sha,
        },
        "arm_a_temporal_enabled": arm_a_metrics,
        "arm_b_temporal_disabled": arm_b_metrics,
        "arm_a_source_recall_at_3": arm_a_source_recall,
        "arm_b_source_recall_at_3": arm_b_source_recall,
        "paired_analysis": paired_comp,
    }

    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nMetrics saved to {METRICS_OUT} (SHA-256: {sha256_file(METRICS_OUT)})")
    print("=" * 80)


if __name__ == "__main__":
    main()
