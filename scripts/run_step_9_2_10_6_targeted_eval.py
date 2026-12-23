"""
scripts/run_step_9_2_10_6_targeted_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Targeted Empirical Evaluation for Step 9.2.10.6:
Evaluates:
- Track A: 4 Condition-Specific Exclusion Cases (BENCH-CSS-008, BENCH-CSS-016, BENCH-CSS-019, BENCH-JAY-004)
- Track B: 7 Multi-Passage & Dilution Cases (BENCH-CSS-012, BENCH-CSS-020, BENCH-PMA-001, BENCH-PMA-007, BENCH-PMK-001, BENCH-JAY-011, BENCH-PMU-005)
- Controls: 3 Unaffected Cases (BENCH-PMK-002, BENCH-JAY-003, BENCH-PMA-002)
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
logger = logging.getLogger("targeted_eval_9_2_10_6")

TRACK_A_CASES = [
    "BENCH-CSS-008",
    "BENCH-CSS-016",
    "BENCH-CSS-019",
    "BENCH-JAY-004",
]

TRACK_B_CASES = [
    "BENCH-CSS-012",
    "BENCH-CSS-020",
    "BENCH-PMA-001",
    "BENCH-PMA-007",
    "BENCH-PMK-001",
    "BENCH-JAY-011",
    "BENCH-PMU-005",
]

CONTROL_CASES = [
    "BENCH-PMK-002",
    "BENCH-JAY-003",
    "BENCH-PMA-002",
]

ALL_EVAL_CASES = TRACK_A_CASES + TRACK_B_CASES + CONTROL_CASES


def main() -> int:
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    step_9_2_10_5_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_step_9_2_10_5_remediated.jsonl"
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_exclusion_multipassage_20261114.jsonl"

    print("=" * 95)
    print("STEP 9.2.10.6: TARGETED EXCLUSION PRECEDENCE AND MULTI-PASSAGE AGGREGATION")
    print(f"Track A (Exclusions): {len(TRACK_A_CASES)}, Track B (Multi-Passage): {len(TRACK_B_CASES)}, Controls: {len(CONTROL_CASES)}, Total: {len(ALL_EVAL_CASES)}")
    print("=" * 95)

    # 1. Verify baseline checksums
    canonical_hash = "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"
    step5_hash = "18cf9bcd499a0679f7af8a2ea9a756f1f01eaffbec94108be475a8ac30235c43"

    with open(dataset_path, "rb") as f:
        actual_canonical = hashlib.sha256(f.read()).hexdigest()
    assert actual_canonical == canonical_hash, f"Canonical benchmark altered! {actual_canonical}"

    with open(step_9_2_10_5_path, "rb") as f:
        actual_step5 = hashlib.sha256(f.read()).hexdigest()
    assert actual_step5 == step5_hash, f"Step 9.2.10.5 baseline altered! {actual_step5}"

    # Load Step 9.2.10.5 historical records for paired comparison
    step5_preds: dict[str, dict] = {}
    with open(step_9_2_10_5_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec.get("case_id")
            if cid in ALL_EVAL_CASES:
                step5_preds[cid] = rec

    # Load benchmark records
    all_records = load_benchmark_jsonl(dataset_path)
    records_to_run = [r for r in all_records if r.case_id in ALL_EVAL_CASES]
    assert len(records_to_run) == len(ALL_EVAL_CASES), f"Expected {len(ALL_EVAL_CASES)}, found {len(records_to_run)}"
    for r in records_to_run:
        assert r.split == SplitType.DEV, f"Case {r.case_id} is not DEV!"

    # Initialize runner with frozen configuration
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
            out_f.write(res.model_dump_json() + "\n")
            out_f.flush()
            print(f" DONE ({dur:.1f}s) -> Pred: {res.predicted_category} (Gold: {res.expected_category})")

    # Comparative analysis
    print("\n" + "=" * 115)
    print(f"{'Case ID':<15} {'Track':<10} {'Gold Category':<24} {'Step 9.2.10.5 Pred':<24} {'Step 9.2.10.6 Pred':<24} {'Transition':<15}")
    print("=" * 115)

    corrected_count = 0
    preserved_count = 0
    regressed_count = 0

    for res in remediated_results:
        cid = res.case_id
        gold = res.expected_category.value if res.expected_category else "NONE"
        step6_pred = res.predicted_category.value if res.predicted_category else "NONE"
        step5_rec = step5_preds.get(cid, {})
        step5_pred = step5_rec.get("predicted_category", "NONE")

        track = "Track A" if cid in TRACK_A_CASES else ("Track B" if cid in TRACK_B_CASES else "Control")

        was_correct = (step5_pred == gold)
        now_correct = (step6_pred == gold)

        if not was_correct and now_correct:
            trans = "CORRECTED"
            corrected_count += 1
        elif was_correct and now_correct:
            trans = "PRESERVED"
            preserved_count += 1
        elif was_correct and not now_correct:
            trans = "REGRESSED"
            regressed_count += 1
        else:
            trans = "UNCHANGED"

        print(f"{cid:<15} {track:<10} {gold:<24} {step5_pred:<24} {step6_pred:<24} {trans:<15}")

    print("=" * 115)
    print(f"Targeted Summary: {corrected_count} Corrected, {preserved_count} Preserved, {regressed_count} Regressed.")
    print(f"Results written to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
