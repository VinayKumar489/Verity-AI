"""
scripts/run_step_9_2_11_4_2_a2_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.11.4.2: Controlled A2 Scheme-Isolation Ablation Execution.
Evaluates the canonical 100 DEV benchmark cases against Ollama (qwen3:4b-instruct-2507-q4_K_M)
with `enable_scheme_isolation=False` (Arm A2) using configuration fingerprint `364df7c6155696b9`.

Canonical Control (Arm A0):
  `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl`
  SHA-256: d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b

Writes:
  - Evaluation JSONL: `data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_4_2_A2_scheme_isolation.jsonl`
  - Paired comparison: `research/reports/step_9_2_11_4_2_A2_paired_comparison.json`
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("a2_scheme_isolation_ablation_eval")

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
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT)).decode().strip()
    except Exception:
        return "UNKNOWN"


def compute_metrics(records: list[dict], total_benchmark: int = 100) -> dict:
    total_completed = len(records)
    correct = 0
    cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    schemes = {
        "PM-KISAN": {"total": 0, "correct": 0},
        "PM-JAY": {"total": 0, "correct": 0},
        "PMAY-U": {"total": 0, "correct": 0},
        "PMUY": {"total": 0, "correct": 0},
        "CSSS": {"total": 0, "correct": 0},
    }

    gold_contra_as_supp = 0
    gold_supp_as_contra = 0

    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    processing_times = []

    for r in records:
        g = r.get("expected_category")
        p = r.get("predicted_category")
        s = r.get("scheme")

        if s in schemes:
            schemes[s]["total"] += 1

        if g in cm and p in cm[g]:
            cm[g][p] += 1
        if g == p:
            correct += 1
            if s in schemes:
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

    accuracy_completed = correct / total_completed if total_completed > 0 else 0.0
    accuracy_benchmark = correct / total_benchmark if total_benchmark > 0 else 0.0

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
        sum(per_class[c]["f1"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
    )
    weighted_prec = (
        sum(per_class[c]["precision"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
    )
    weighted_rec = (
        sum(per_class[c]["recall"] * per_class[c]["gold_total"] for c in CLASSES) / total_completed
        if total_completed > 0
        else 0.0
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
        "total_cases_completed": total_completed,
        "total_cases_benchmark": total_benchmark,
        "correct_predictions": correct,
        "accuracy_completed": round(accuracy_completed, 4),
        "accuracy_benchmark": round(accuracy_benchmark, 4),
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


def analyze_cross_scheme_penetration(records: list[dict], chunk_map: dict[str, dict]) -> dict:
    penetration_by_case = {}
    penetration_by_scheme = {
        "PM-KISAN": {"cases": 0, "penetrated_cases": 0, "penetrated_chunks": 0},
        "PM-JAY": {"cases": 0, "penetrated_cases": 0, "penetrated_chunks": 0},
        "PMAY-U": {"cases": 0, "penetrated_cases": 0, "penetrated_chunks": 0},
        "PMUY": {"cases": 0, "penetrated_cases": 0, "penetrated_chunks": 0},
        "CSSS": {"cases": 0, "penetrated_cases": 0, "penetrated_chunks": 0},
    }

    total_penetrated_cases = 0
    total_penetrated_chunks = 0

    for r in records:
        cid = r["case_id"]
        target_scheme = r.get("scheme")
        if target_scheme in penetration_by_scheme:
            penetration_by_scheme[target_scheme]["cases"] += 1

        ret_ev_ids = r.get("retrieved_evidence_ids", [])
        ret_chunk_ids = [eid.split("-")[-1] for eid in ret_ev_ids]

        cross_chunks = []
        for chk_id in ret_chunk_ids:
            chk_meta = chunk_map.get(chk_id, {}).get("metadata", {})
            chk_scheme = chk_meta.get("scheme")
            if not EvidenceRetriever._is_same_scheme(chk_scheme, target_scheme):
                cross_chunks.append({
                    "chunk_id": chk_id,
                    "chunk_scheme": chk_scheme,
                    "source_id": chk_meta.get("source_id"),
                })

        has_penetration = len(cross_chunks) > 0
        if has_penetration:
            total_penetrated_cases += 1
            total_penetrated_chunks += len(cross_chunks)
            if target_scheme in penetration_by_scheme:
                penetration_by_scheme[target_scheme]["penetrated_cases"] += 1
                penetration_by_scheme[target_scheme]["penetrated_chunks"] += len(cross_chunks)

        penetration_by_case[cid] = {
            "target_scheme": target_scheme,
            "has_penetration": has_penetration,
            "penetrated_count": len(cross_chunks),
            "cross_chunks": cross_chunks,
        }

    return {
        "total_penetrated_cases": total_penetrated_cases,
        "total_penetrated_chunks": total_penetrated_chunks,
        "penetration_case_rate": round(total_penetrated_cases / len(records), 4) if records else 0.0,
        "by_scheme": penetration_by_scheme,
        "by_case": penetration_by_case,
    }


def compute_paired_contingency(records_a0: list[dict], records_a2: list[dict]) -> dict:
    a0_by_id = {r["case_id"]: r for r in records_a0}
    a2_by_id = {r["case_id"]: r for r in records_a2}

    a = 0  # Both correct
    b = 0  # A0 correct, A2 incorrect (Regression)
    c = 0  # A0 incorrect, A2 correct (Rescue)
    d = 0  # Both incorrect

    regressions = []
    rescues = []
    unchanged_correct = []
    unchanged_incorrect = []
    changed_incorrect = []

    for cid, r_a0 in a0_by_id.items():
        r_a2 = a2_by_id[cid]
        gold = r_a0["expected_category"]
        p_a0 = r_a0["predicted_category"]
        p_a2 = r_a2["predicted_category"]

        corr_a0 = (p_a0 == gold)
        corr_a2 = (p_a2 == gold)

        item = {
            "case_id": cid,
            "scheme": r_a0.get("scheme"),
            "expected_category": gold,
            "a0_prediction": p_a0,
            "a2_prediction": p_a2,
            "a0_correct": corr_a0,
            "a2_correct": corr_a2,
        }

        if corr_a0 and corr_a2:
            a += 1
            unchanged_correct.append(item)
        elif corr_a0 and not corr_a2:
            b += 1
            regressions.append(item)
        elif not corr_a0 and corr_a2:
            c += 1
            rescues.append(item)
        else:
            d += 1
            if p_a0 == p_a2:
                unchanged_incorrect.append(item)
            else:
                changed_incorrect.append(item)

    n_discordant = b + c
    if n_discordant > 0:
        # Continuity-corrected McNemar Chi-Square
        mcnemar_chi2 = ((abs(b - c) - 1.0) ** 2) / n_discordant
        mcnemar_p_chi2 = 1.0 - stats.chi2.cdf(mcnemar_chi2, df=1)
        # Exact two-sided Binomial Test
        binom_res = stats.binomtest(k=b, n=n_discordant, p=0.5, alternative="two-sided")
        exact_p = binom_res.pvalue
    else:
        mcnemar_chi2 = 0.0
        mcnemar_p_chi2 = 1.0
        exact_p = 1.0

    n = len(records_a0)
    p1 = (a + b) / n
    p2 = (a + c) / n
    delta = p2 - p1  # A2 - A0

    # Newcombe paired confidence interval for difference between paired proportions
    # z = 1.96 for 95%
    z = 1.959963984540054
    # Wilson score interval for p1
    l1 = (2 * n * p1 + z * z - z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    u1 = (2 * n * p1 + z * z + z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    # Wilson score interval for p2
    l2 = (2 * n * p2 + z * z - z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))
    u2 = (2 * n * p2 + z * z + z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))

    phi = 0.0
    denom = math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    if denom > 0:
        phi = (a * d - b * c) / (n * n * denom)

    ci_lower = delta - math.sqrt((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2)
    ci_upper = delta + math.sqrt((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2)

    return {
        "contingency_table": {"a_both_correct": a, "b_a0_corr_a2_inc": b, "c_a0_inc_a2_corr": c, "d_both_incorrect": d},
        "mcnemar": {
            "discordant_pairs": n_discordant,
            "regressions_b": b,
            "rescues_c": c,
            "chi2_continuity_corrected": round(mcnemar_chi2, 4),
            "p_value_chi2": round(mcnemar_p_chi2, 6),
            "p_value_exact_binomial": round(exact_p, 6),
            "is_statistically_significant": bool(exact_p < 0.05),
        },
        "effect_size": {
            "a0_accuracy": round(p1, 4),
            "a2_accuracy": round(p2, 4),
            "delta_accuracy": round(delta, 4),
            "ci_95_lower": round(ci_lower, 4),
            "ci_95_upper": round(ci_upper, 4),
        },
        "transitions": {
            "regressions": regressions,
            "rescues": rescues,
            "unchanged_correct": unchanged_correct,
            "unchanged_incorrect": unchanged_incorrect,
            "changed_incorrect": changed_incorrect,
        },
    }


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    canonical_control_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "results"
        / "eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl"
    )
    a2_result_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "results"
        / "eval_dev_ollama_100case_step_9_2_11_4_2_A2_scheme_isolation.jsonl"
    )
    chunks_path = PROJECT_ROOT / "data" / "vector_store" / "chunks.json"
    paired_comparison_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_4_2_A2_paired_comparison.json"
    manifest_output_path = PROJECT_ROOT / "research" / "reports" / "step_9_2_11_4_2_A2_experiment_manifest.json"

    print("=" * 90)
    print("STEP 9.2.11.4.2: CONTROLLED A2 SCHEME-ISOLATION ABLATION EXECUTION")
    print("=" * 90)

    # ── Phase 1: Preflight Verification ──────────────────────────────────────
    print("\n[PHASE 1: PREFLIGHT VERIFICATION]")
    git_commit = get_git_commit()
    print(f"  Current Git Commit:         {git_commit}")

    # Check Ollama status
    try:
        resp = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        tag_data = json.loads(resp.read().decode())
        models = [m.get("name") for m in tag_data.get("models", [])]
        print(f"  Ollama Models:              {models}")
        assert any("qwen3:4b-instruct-2507-q4_K_M" in m for m in models), "Required Qwen model missing!"
    except Exception as e:
        print(f"  ERROR: Ollama daemon not reachable: {e}")
        return 1

    # Canonical benchmark checksum
    bench_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    print(f"  Canonical Benchmark SHA:    {bench_sha}")
    assert bench_sha == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"

    # Canonical control SHA
    a0_sha = hashlib.sha256(canonical_control_path.read_bytes()).hexdigest()
    print(f"  Canonical Control SHA-256:  {a0_sha}")
    assert a0_sha == "d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b"

    dev_records = [r for r in load_benchmark_jsonl(dataset_path) if r.split == SplitType.DEV]
    print(f"  DEV Records Count:          {len(dev_records)} (Expected: 100)")
    assert len(dev_records) == 100

    bench_by_id = {r.case_id: r.model_dump() for r in dev_records}

    # Load chunk map for penetration analysis
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)
    chunk_map = {c["chunk_id"]: c for c in chunks_data.get("chunks", [])}
    print(f"  Loaded Chunks into Map:     {len(chunk_map)} chunks")

    # ── Phase 2: Configuration & Runner Setup ────────────────────────────────
    print("\n[PHASE 2: RUNNER CONFIGURATION (A2 INTERVENTION)]")
    config_a2 = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=a2_result_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=True,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=False,
        resume=True,
    )
    runner_a2 = EvaluationRunner(config=config_a2)
    fp_a2 = runner_a2.get_configuration_fingerprint()
    print(f"  A2 Fingerprint Hash:        {fp_a2.get('fingerprint_hash')}")
    print(f"  A2 Prompt Fingerprint:      {fp_a2.get('prompt_fingerprint')}")
    print(f"  A2 enable_scheme_isolation: {fp_a2.get('enable_scheme_isolation')}")
    print(f"  A2 enable_temporal_retrieval_filtering: {fp_a2.get('enable_temporal_retrieval_filtering')}")
    print(f"  A2 enable_exclusion_precedence:         {fp_a2.get('enable_exclusion_precedence')}")

    assert fp_a2.get("fingerprint_hash") == "364df7c6155696b9"
    assert fp_a2.get("enable_scheme_isolation") is False
    assert fp_a2.get("enable_temporal_retrieval_filtering") is True
    assert fp_a2.get("enable_exclusion_precedence") is True

    # ── Phase 3: Benchmark Execution ─────────────────────────────────────────
    print("\n[PHASE 3: EXECUTING FULL 100-CASE A2 BENCHMARK]")
    start_eval_time = time.perf_counter()
    manifest = runner_a2.run_evaluation()
    elapsed = time.perf_counter() - start_eval_time
    print(f"  Execution completed in:     {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"  Total Cases Executed:       {manifest.total_cases_executed}")
    print(f"  Successful Cases:           {manifest.successful_cases}")
    print(f"  Failed Cases:               {manifest.failed_cases}")
    assert a2_result_path.exists()

    a2_sha = hashlib.sha256(a2_result_path.read_bytes()).hexdigest()
    print(f"  A2 Result File SHA-256:     {a2_sha}")

    # ── Phase 4: Analysis & Paired Comparison ────────────────────────────────
    print("\n[PHASE 4: METRICS & PAIRED ANALYSIS]")
    with open(canonical_control_path, "r", encoding="utf-8") as f:
        a0_records = [json.loads(line) for line in f if line.strip()]

    with open(a2_result_path, "r", encoding="utf-8") as f:
        a2_records = [json.loads(line) for line in f if line.strip()]

    print(f"  A0 records: {len(a0_records)} | A2 records: {len(a2_records)}")
    assert len(a0_records) == 100
    assert len(a2_records) == 100

    metrics_a0 = compute_metrics(a0_records)
    metrics_a2 = compute_metrics(a2_records)

    penetration_analysis = analyze_cross_scheme_penetration(a2_records, chunk_map)
    paired_analysis = compute_paired_contingency(a0_records, a2_records)

    # Correlate penetration with transitions
    penetration_by_case = penetration_analysis["by_case"]
    regressions = paired_analysis["transitions"]["regressions"]
    rescues = paired_analysis["transitions"]["rescues"]
    changed_incorrect = paired_analysis["transitions"]["changed_incorrect"]

    print("\n[TRANSITION ANALYSIS]")
    print(f"  Regressions (A0 Correct -> A2 Incorrect): {len(regressions)}")
    for reg in regressions:
        cid = reg["case_id"]
        pen = penetration_by_case.get(cid, {})
        reg["has_cross_scheme_penetration"] = pen.get("has_penetration", False)
        reg["cross_scheme_chunks"] = pen.get("cross_chunks", [])
        print(f"    - {cid} ({reg['scheme']}): {reg['a0_prediction']} -> {reg['a2_prediction']} (Expected: {reg['expected_category']}) | Penetration: {pen.get('has_penetration')}")

    print(f"\n  Rescues (A0 Incorrect -> A2 Correct): {len(rescues)}")
    for resc in rescues:
        cid = resc["case_id"]
        pen = penetration_by_case.get(cid, {})
        resc["has_cross_scheme_penetration"] = pen.get("has_penetration", False)
        resc["cross_scheme_chunks"] = pen.get("cross_chunks", [])
        print(f"    - {cid} ({resc['scheme']}): {resc['a0_prediction']} -> {resc['a2_prediction']} (Expected: {resc['expected_category']}) | Penetration: {pen.get('has_penetration')}")

    print(f"\n  Changed Incorrect (A0 Inc -> A2 Inc, diff cat): {len(changed_incorrect)}")
    for ci in changed_incorrect:
        cid = ci["case_id"]
        pen = penetration_by_case.get(cid, {})
        ci["has_cross_scheme_penetration"] = pen.get("has_penetration", False)
        ci["cross_scheme_chunks"] = pen.get("cross_chunks", [])
        print(f"    - {cid} ({ci['scheme']}): {ci['a0_prediction']} -> {ci['a2_prediction']} (Expected: {ci['expected_category']}) | Penetration: {pen.get('has_penetration')}")

    # Determine Empirical Verdict
    delta_acc = paired_analysis["effect_size"]["delta_accuracy"]
    is_sig = paired_analysis["mcnemar"]["is_statistically_significant"]
    if delta_acc < 0 and is_sig:
        verdict = "VERIFIED — SCHEME ISOLATION BENEFICIAL"
    elif delta_acc > 0 and is_sig:
        verdict = "VERIFIED — SCHEME ISOLATION HARMFUL"
    elif delta_acc != 0 or len(regressions) > 0 or len(rescues) > 0:
        verdict = "MIXED EFFECT — TRADE-OFF OBSERVED"
    else:
        verdict = "INCONCLUSIVE — EXPERIMENTAL LIMITATIONS"

    print(f"\n  Empirical Verdict: {verdict}")

    paired_summary = {
        "experiment": "Step 9.2.11.4.2: Controlled A2 Scheme-Isolation Ablation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit,
        "control_arm_a0": {
            "name": "Current Arm A (Temporal Enabled, Scheme Isolation Enabled, D0 Enabled)",
            "file": str(canonical_control_path),
            "sha256": a0_sha,
            "configuration_fingerprint": "ecc66bcea2705ef7",
            "metrics": metrics_a0,
        },
        "intervention_arm_a2": {
            "name": "Arm A2 (Temporal Enabled, Scheme Isolation Disabled, D0 Enabled)",
            "file": str(a2_result_path),
            "sha256": a2_sha,
            "configuration_fingerprint": fp_a2.get("fingerprint_hash"),
            "metrics": metrics_a2,
        },
        "paired_comparison": paired_analysis,
        "cross_scheme_penetration": penetration_analysis,
        "final_verdict": verdict,
    }

    with open(paired_comparison_path, "w", encoding="utf-8") as f:
        json.dump(paired_summary, f, indent=2)
    print(f"  Wrote Paired Comparison JSON: {paired_comparison_path}")

    # Manifest Output
    manifest_data = {
        "run_id": manifest.run_id,
        "start_time": manifest.start_time,
        "end_time": manifest.end_time,
        "git_commit": git_commit,
        "benchmark_dataset_sha256": bench_sha,
        "control_arm_a0_sha256": a0_sha,
        "intervention_arm_a2_sha256": a2_sha,
        "configuration_fingerprint_a2": fp_a2,
        "total_cases_selected": manifest.total_cases_selected,
        "total_cases_executed": manifest.total_cases_executed,
        "successful_cases": manifest.successful_cases,
        "failed_cases": manifest.failed_cases,
        "final_verdict": verdict,
        "metrics_a0": metrics_a0,
        "metrics_a2": metrics_a2,
        "mcnemar_test": paired_analysis["mcnemar"],
        "cross_scheme_penetration_summary": {
            "total_penetrated_cases": penetration_analysis["total_penetrated_cases"],
            "total_penetrated_chunks": penetration_analysis["total_penetrated_chunks"],
            "penetration_case_rate": penetration_analysis["penetration_case_rate"],
            "by_scheme": penetration_analysis["by_scheme"],
        },
    }
    with open(manifest_output_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"  Wrote Experiment Manifest:    {manifest_output_path}")

    print("\n" + "=" * 90)
    print("STEP 9.2.11.4.2 EXECUTION COMPLETE")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())

