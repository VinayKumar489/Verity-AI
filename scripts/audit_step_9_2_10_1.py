"""
scripts/audit_step_9_2_10_1.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Complete independent audit script for Step 9.2.10.1.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

F_BENCH = Path("data/evaluation/benchmark_dataset.jsonl")
F_BASE = Path("data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl")
F_OPT = Path("data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl")
F_EXP = Path("data/evaluation/results/eval_dev_ollama_40case_expanded_20261110.jsonl")


def get_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    print("=" * 90)
    print("STEP 9.2.10.1: 40-CASE EVALUATION INTEGRITY & REPRODUCIBILITY AUDIT")
    print("=" * 90)

    # 1. Checksums
    print("\n--- 1. FILE CHECKSUMS ---")
    for name, p in [("Benchmark", F_BENCH), ("Baseline Top-5", F_BASE), ("Opt Top-3", F_OPT), ("Expanded 40-case", F_EXP)]:
        sha = get_file_sha256(p)
        print(f"  {name:<18} : {sha} ({sha[:16]})")

    # 2. Historical Paired Comparison
    print("\n--- 2. HISTORICAL PAIRED COMPARISON ---")
    base_recs = [json.loads(l) for l in open(F_BASE, encoding="utf-8") if l.strip()]
    opt_recs = [json.loads(l) for l in open(F_OPT, encoding="utf-8") if l.strip()]
    exp_recs = [json.loads(l) for l in open(F_EXP, encoding="utf-8") if l.strip()]

    base_map = {r["case_id"]: r for r in base_recs}
    opt_map = {r["case_id"]: r for r in opt_recs}
    exp_map = {r["case_id"]: r for r in exp_recs}

    common_ids = sorted(list(set(base_map.keys()) & set(opt_map.keys()) & set(exp_map.keys())))
    print(f"Common Case IDs Count: {len(common_ids)}")

    base_correct = 0
    opt_correct = 0
    exp_correct = 0

    print(f"{'Case ID':<15} {'Gold Label':<22} {'Baseline Top-5':<24} {'Opt Top-3':<24} {'Exp Step 9.2.10':<24}")
    print("-" * 110)

    for cid in common_ids:
        b = base_map[cid]
        o = opt_map[cid]
        e = exp_map[cid]

        gold = b["expected_category"]
        b_pred = b.get("predicted_category")
        o_pred = o.get("predicted_category")
        e_pred = e.get("predicted_category")

        b_ok = (b_pred == gold)
        o_ok = (o_pred == gold)
        e_ok = (e_pred == gold)

        if b_ok: base_correct += 1
        if o_ok: opt_correct += 1
        if e_ok: exp_correct += 1

        b_str = f"{b_pred} {'[PASS]' if b_ok else '[FAIL]'}"
        o_str = f"{o_pred} {'[PASS]' if o_ok else '[FAIL]'}"
        e_str = f"{e_pred} {'[PASS]' if e_ok else '[FAIL]'}"

        print(f"{cid:<15} {gold:<22} {b_str:<24} {o_str:<24} {e_str:<24}")

    print("-" * 110)
    print(f"Baseline Top-5 Accuracy:   {base_correct} / {len(common_ids)} = {base_correct / len(common_ids):.4f} ({base_correct / len(common_ids) * 100:.2f}%)")
    print(f"Opt Top-3 Accuracy:        {opt_correct} / {len(common_ids)} = {opt_correct / len(common_ids):.4f} ({opt_correct / len(common_ids) * 100:.2f}%)")
    print(f"Expanded Step 9.2.10 (20p):{exp_correct} / {len(common_ids)} = {exp_correct / len(common_ids):.4f} ({exp_correct / len(common_ids) * 100:.2f}%)")

    # Configuration Fingerprints
    print("\n--- CONFIGURATION FINGERPRINTS ---")
    print(f"  Baseline Top-5 Fingerprint: {base_recs[0].get('configuration_fingerprint')}")
    print(f"  Opt Top-3 Fingerprint:      {opt_recs[0].get('configuration_fingerprint')}")
    print(f"  Exp 40-case Fingerprint:    {exp_recs[0].get('configuration_fingerprint')}")

    # Execution Status Check
    print("\n--- EXECUTION STATUS AUDIT ---")
    for name, recs in [("Baseline Top-5", base_recs), ("Opt Top-3", opt_recs), ("Exp 40-case", exp_recs)]:
        statuses = Counter(r.get("execution_status") for r in recs)
        print(f"  {name:<18} : {dict(statuses)}")


if __name__ == "__main__":
    audit()

