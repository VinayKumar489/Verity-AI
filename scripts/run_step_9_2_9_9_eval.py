"""
scripts/run_step_9_2_9_9_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.9.9: Temporal-Aware Retrieval and Evidence Selection DEV Evaluation.
Evaluates BENCH-PMK-001, BENCH-PMA-001, and BENCH-JAY-003 using Ollama
(qwen3:4b-instruct-2507-q4_K_M) with Top-3 Compact Schema and Reference-Date-Aware
evidence selection.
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
logger = logging.getLogger("temporal_retrieval_eval")


def get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    target_case_ids = ["BENCH-PMK-001", "BENCH-PMA-001", "BENCH-JAY-003"]
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_temporal_retrieval_postremediation_20261110.jsonl"
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    historical_opt_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl"

    print("=" * 80)
    print("STEP 9.2.9.9: TEMPORAL-AWARE RETRIEVAL POST-REMEDIATION EVALUATION")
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
        print(f"  [OK] {cid}: split={r.split.value}, scheme='{r.scheme}', ref_date={r.reference_date}, expected={r.expected_category.value}")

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
    print(f"Configuration Fingerprint Hash: {fp.get('fingerprint_hash')}")
    print(f"Prompt Fingerprint:            {fp.get('prompt_fingerprint')}")
    print(f"Output Destination:            {output_path}")

    # Phase 2: Execution
    print("\n--- PHASE 2: RUNNING EVALUATION ---")
    start_time = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - start_time
    print(f"Evaluation completed in {elapsed:.2f}s")
    print(f"Total Cases Executed: {manifest.total_cases_executed}")
    print(f"Successful Cases:     {manifest.successful_cases}")
    print(f"Failed Cases:         {manifest.failed_cases}")

    # Phase 3: Results Analysis
    print("\n--- PHASE 3: CASE RESULTS ---")
    with open(output_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    print(f"Total records in output: {len(records)}")
    for r in records:
        cid = r["case_id"]
        pred = r["predicted_category"]
        exp = r["expected_category"]
        strength = r.get("decision_strength", 0.0)
        t_in = r.get("input_tokens")
        t_out = r.get("output_tokens")
        t_tot = r.get("total_tokens")
        dur_s = r.get("processing_time_ms", 0.0) / 1000.0
        match_str = "MATCH" if pred == exp else "MISMATCH"
        print(f"[{match_str}] {cid} ({r.get('scheme')}): Pred={pred} | Gold={exp} | Strength={strength:.3f} | Tokens={t_tot} (In={t_in}, Out={t_out}) | Latency={dur_s:.1f}s")
        print("  Extracted Claims:")
        for sc in r.get("extracted_claims", []):
            print(f"    - [{sc.get('predicted_category')}] (strength: {sc.get('decision_strength')}) {sc.get('claim_text')}")
            print(f"      Reasons: {sc.get('decision_reasons')}")
        print("  Retrieved Sources:", r.get("retrieved_source_ids"))
        print("  Retrieval Scores: ", r.get("retrieval_scores"))
        print()

    print("\n--- EVALUATION COMPLETED SUCCESSFULLY ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
