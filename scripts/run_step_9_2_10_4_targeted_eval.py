"""
scripts/run_step_9_2_10_4_targeted_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Targeted Empirical Evaluation for Step 9.2.10.4:
Evaluates the 11 false CONFLICTING_EVIDENCE cases plus 3 control cases
(BENCH-JAY-003, BENCH-PMA-002, BENCH-PMK-002) using the remediated D4/D8 logic.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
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
logger = logging.getLogger("targeted_eval_9_2_10_4")

TARGET_CASES = [
    "BENCH-CSS-010",
    "BENCH-CSS-019",
    "BENCH-JAY-004",
    "BENCH-JAY-020",
    "BENCH-PMA-009",
    "BENCH-PMK-015",
    "BENCH-PMK-016",
    "BENCH-PMU-003",
    "BENCH-PMU-005",
    "BENCH-PMU-013",
    "BENCH-PMU-015",
]

CONTROL_CASES = [
    "BENCH-JAY-003",
    "BENCH-PMA-002",
    "BENCH-PMK-002",
]

ALL_EVAL_CASES = TARGET_CASES + CONTROL_CASES


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    baseline_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_full_20261110.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_phase_remediation_20261113.jsonl"

    print("=" * 80)
    print("STEP 9.2.10.4: TARGETED EMPIRICAL EVALUATION")
    print(f"Target cases: {len(TARGET_CASES)}, Controls: {len(CONTROL_CASES)}, Total: {len(ALL_EVAL_CASES)}")
    print("=" * 80)

    # 1. Verify baseline checksums
    bench_bytes = dataset_path.read_bytes()
    bench_sha = hashlib.sha256(bench_bytes).hexdigest()
    assert bench_sha == "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2", f"Benchmark mismatch: {bench_sha}"
    print(f"Benchmark SHA-256 verified: {bench_sha[:16]}...")

    # Load baseline predictions for comparison
    baseline_preds: dict[str, dict] = {}
    with open(baseline_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec.get("case_id")
            if cid in ALL_EVAL_CASES:
                baseline_preds[cid] = rec

    # Load benchmark records
    all_records = load_benchmark_jsonl(dataset_path)
    records_to_run = [r for r in all_records if r.case_id in ALL_EVAL_CASES]
    assert len(records_to_run) == len(ALL_EVAL_CASES), f"Expected {len(ALL_EVAL_CASES)}, found {len(records_to_run)}"
    for r in records_to_run:
        assert r.split == SplitType.DEV, f"Case {r.case_id} is not DEV!"

    # Initialize runner
    config = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=output_path,
        split=SplitType.DEV,
        limit=len(records_to_run),
        batch_size=1,
        top_n_evidence=3,
        compact_schema=True,
        provider="ollama",
        model="qwen3:4b-instruct-2507-q4_K_M",
        temperature=0.0,
        timeout=240.0,
        max_retries=0,
        resume=False,
    )
    runner = EvaluationRunner(config=config)
    fp = runner.get_configuration_fingerprint()
    print(f"Configuration Fingerprint: {fp.get('fingerprint_hash')}")
    assert fp.get("fingerprint_hash") == "ecc66bcea2705ef7", f"Fingerprint mismatch: {fp.get('fingerprint_hash')}"

    # Evaluate cases
    print("\nExecuting targeted evaluation...")
    remediated_results = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, rec in enumerate(records_to_run, 1):
            t0 = time.perf_counter()
            print(f"[{idx}/{len(records_to_run)}] Evaluating {rec.case_id} ({rec.scheme})...", end="", flush=True)
            res = runner.evaluate_case(rec)
            dur = time.perf_counter() - t0
            remediated_results.append(res)
            # Write to JSONL
            out_f.write(res.model_dump_json() + "\n")
            out_f.flush()
            print(f" DONE ({dur:.1f}s) -> Pred: {res.predicted_category} (Gold: {res.expected_category})")

    # Comparative analysis
    print("\n" + "=" * 90)
    print(f"{'Case ID':<15} {'Type':<8} {'Gold Category':<22} {'Baseline Pred':<22} {'Remediated Pred':<22} {'Outcome'}")
    print("=" * 90)

    improved_count = 0
    preserved_count = 0
    regressed_count = 0

    for res in remediated_results:
        cid = res.case_id
        gold = res.expected_category.value if res.expected_category else "NONE"
        rem_pred = res.predicted_category.value if res.predicted_category else "NONE"
        base_rec = baseline_preds.get(cid, {})
        base_pred = base_rec.get("predicted_category", "NONE")
        case_type = "TARGET" if cid in TARGET_CASES else "CONTROL"

        was_correct = (base_pred == gold)
        now_correct = (rem_pred == gold)

        if not was_correct and now_correct:
            outcome = "FIXED (+1)"
            improved_count += 1
        elif was_correct and now_correct:
            outcome = "PRESERVED"
            preserved_count += 1
        elif was_correct and not now_correct:
            outcome = "REGRESSED (-1)"
            regressed_count += 1
        else:
            outcome = "STILL_WRONG"

        print(f"{cid:<15} {case_type:<8} {gold:<22} {base_pred:<22} {rem_pred:<22} {outcome}")

    print("=" * 90)
    print(f"Target cases fixed:    {improved_count}/{len(TARGET_CASES)}")
    print(f"Controls preserved:    {preserved_count}/{len(CONTROL_CASES)}")
    print(f"Regressions:           {regressed_count}")
    print(f"Output saved to:       {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
