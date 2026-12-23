"""
scripts/run_targeted_postremediation_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.9.8: Targeted Post-Remediation DEV Evaluation.
Evaluates BENCH-JAY-003, BENCH-PMA-001, and BENCH-PMK-001 using Ollama
(qwen3:4b-instruct-2507-q4_K_M) with Top-3 Compact Schema.
Validates the targeted corrections implemented in Step 9.2.9.7.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force Ollama provider configuration
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

from verity.config import get_settings
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationResultRecord, EvaluationRunConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("targeted_postremediation_eval")


def get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    target_case_ids = ["BENCH-JAY-003", "BENCH-PMA-001", "BENCH-PMK-001"]
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_targeted_postremediation_20261110.jsonl"
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    historical_opt_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl"

    print("=" * 80)
    print("STEP 9.2.9.8: TARGETED POST-REMEDIATION DEV EVALUATION")
    print("=" * 80)

    # Phase 1: Preflight Verification
    print("\n--- PHASE 1: PREFLIGHT VERIFICATION ---")
    git_commit = get_git_commit()
    print(f"Current Git Commit: {git_commit}")

    # Benchmark Checksum
    bench_data = dataset_path.read_bytes()
    bench_sha = hashlib.sha256(bench_data).hexdigest()
    bench_checksum = bench_sha[:16]
    print(f"Benchmark Dataset Path:     {dataset_path}")
    print(f"Benchmark Dataset Checksum: {bench_checksum}")
    assert bench_checksum == "2721e4c1d37ed9de", f"Benchmark checksum mismatch: {bench_checksum}"

    # Verify Target Cases
    benchmark_records = load_benchmark_jsonl(dataset_path)
    target_records = {r.case_id: r for r in benchmark_records if r.case_id in target_case_ids}
    assert len(target_records) == 3, f"Expected 3 target cases, found {len(target_records)}"

    for cid in target_case_ids:
        r = target_records[cid]
        assert r.split == SplitType.DEV, f"Case {cid} is in {r.split}, expected DEV"
        assert r.expected_category.value == "SUPPORTED", f"Case {cid} expected SUPPORTED, got {r.expected_category}"
        print(f"  [OK] {cid}: split={r.split.value}, scheme='{r.scheme}', expected={r.expected_category.value}")

    # Safety: Output file must not overwrite historical files
    assert output_path != historical_opt_path, "Output path cannot be historical result file"
    if output_path.exists():
        print(f"Warning: Output file {output_path} exists; removing for clean run...")
        output_path.unlink()

    # Configure Evaluation
    config = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=output_path,
        split=SplitType.DEV,
        case_ids=target_case_ids,
        limit=3,
        batch_size=3,
        top_n_evidence=3,
        compact_schema=True,
        provider="ollama",
        model="qwen3:4b-instruct-2507-q4_K_M",
        temperature=0.0,
        timeout=240.0,
        max_retries=0,
    )

    runner = EvaluationRunner(config=config)
    fp = runner.get_configuration_fingerprint()
    print(f"\nConfiguration Fingerprint: {fp['fingerprint_hash']}")
    print(f"  Provider:       {fp['provider']}")
    print(f"  Model:          {fp['model']}")
    print(f"  Prompt FP:      {fp['prompt_fingerprint']}")
    print(f"  Top-N Evidence: {fp['top_n_evidence']}")
    print(f"  Compact Schema: {fp['compact_schema']}")

    # Phase 2: Execution
    print("\n--- PHASE 2: RUNNING TARGETED EVALUATION ---")
    start_time = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - start_time
    print(f"\nExecution finished in {elapsed:.2f}s.")
    print(f"Manifest: executed={manifest.total_executed}, success={manifest.total_success}, failed={manifest.total_failed}")

    # Phase 3: Detailed Inspection
    print("\n--- PHASE 3: DETAILED PER-CASE TRACE INSPECTION ---")
    new_results: list[EvaluationResultRecord] = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                new_results.append(EvaluationResultRecord.model_validate_json(line_str))

    # Load historical results for comparison
    historical_results: dict[str, EvaluationResultRecord] = {}
    with open(historical_opt_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                rec = EvaluationResultRecord.model_validate_json(line_str)
                if rec.case_id in target_case_ids:
                    historical_results[rec.case_id] = rec

    for res in new_results:
        hist = historical_results.get(res.case_id)
        hist_pred = hist.predicted_category.value if hist and hist.predicted_category else "N/A"
        new_pred = res.predicted_category.value if res.predicted_category else "N/A"

        print(f"\n{'='*70}")
        print(f"Case ID: {res.case_id} ({res.scheme})")
        print(f"  Claim: '{res.input_claim}'")
        print(f"  Status: {res.execution_status.value}")
        print(f"  Predicted Category: {new_pred} (Historical: {hist_pred}, Expected: {res.expected_category.value})")
        print(f"  Decision Strength:  {res.decision_strength}")
        print(f"  Processing Time:    {res.processing_time_ms:.1f}ms")
        print(f"  Tokens: Input={res.input_tokens}, Output={res.output_tokens}, Total={res.total_tokens}")

        print(f"  Extracted Sub-claims ({len(res.extracted_claims)}):")
        for sc in res.extracted_claims:
            print(f"    [{sc.claim_index}] '{sc.claim_text}'")
            print(f"        -> Decision: {sc.predicted_category.value if sc.predicted_category else 'None'} (Strength: {sc.decision_strength})")
            print(f"        -> Reasons:  {sc.decision_reasons}")

        print(f"  Retrieved Sources ({len(res.retrieved_source_ids)}):")
        for s_id, score in zip(res.retrieved_source_ids, res.retrieval_scores):
            print(f"    - {s_id} (Score: {score:.4f})")

        print(f"  Decision Reasons: {res.decision_reasons}")

    print("\n" + "=" * 80)
    print("STEP 9.2.9.8 EVALUATION COMPLETE")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
