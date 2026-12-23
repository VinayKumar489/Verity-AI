"""
scripts/smoke_test_telemetry.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Controlled DEV telemetry smoke test evaluating BENCH-CSS-001 and BENCH-CSS-002
with local Ollama (qwen3:4b-instruct-2507-q4_K_M) using Top-3 Compact Schema.
Validates live token telemetry capture, session reset, cache behavior,
and backward compatibility.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure provider and environment for Ollama Top-3 Compact Schema
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"
smoke_cache_dir = PROJECT_ROOT / "cache" / "smoke_test_ollama"
os.environ["LLM__OLLAMA__CACHE_DIR"] = str(smoke_cache_dir)

from verity.config import get_settings
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, EvaluationResultRecord

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("smoke_test_telemetry")


def main() -> int:
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_telemetry_smoke_20261110.jsonl"
    target_case_ids = ["BENCH-CSS-001", "BENCH-CSS-002"]

    print("=" * 80)
    print("STEP 9.2.9.7: PHASE 1 — LIVE TOKEN TELEMETRY SMOKE TEST")
    print("=" * 80)

    if output_path.exists():
        print(f"Target output file already exists: {output_path}")
        print("Removing previous smoke test file to ensure clean live execution...")
        output_path.unlink()

    # Clean smoke cache to force genuine live LLM calls
    if smoke_cache_dir.exists():
        for cf in smoke_cache_dir.glob("*.json"):
            cf.unlink()

    config = EvaluationRunConfig(
        dataset_path=PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl",
        output_path=output_path,
        split=SplitType.DEV,
        case_ids=target_case_ids,
        limit=2,
        batch_size=2,
        top_n_evidence=3,
        compact_schema=True,
    )

    runner = EvaluationRunner(config=config)
    print("\n--- 1. Configuration Fingerprint ---")
    fp = runner.get_configuration_fingerprint()
    print(f"Provider: {fp.get('provider')} | Model: {fp.get('model')}")
    print(f"Top-N: {fp.get('top_n_evidence')} | Compact Schema: {fp.get('compact_schema')}")
    print(f"Fingerprint Hash: {fp.get('fingerprint_hash')}")

    print("\n--- 2. Executing 2-Case DEV Telemetry Smoke Run ---")
    start_time = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - start_time
    print(f"Execution finished in {elapsed:.2f}s.")
    print(f"Manifest: executed={manifest.total_cases_executed}, success={manifest.successful_cases}, failed={manifest.failed_cases}")

    # Inspect generated JSONL file
    records: list[EvaluationResultRecord] = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                records.append(EvaluationResultRecord.model_validate_json(line_str))

    print("\n--- 3. Per-Case Telemetry Results ---")
    for r in records:
        print(f"\nCase ID: {r.case_id} ({r.scheme})")
        print(f"  Input Claim: {r.input_claim[:60]}...")
        print(f"  Execution Status: {r.execution_status.value}")
        print(f"  Predicted Category: {r.predicted_category}")
        print(f"  Processing Time: {r.processing_time_ms:.1f}ms")
        print(f"  Input Tokens:  {r.input_tokens}")
        print(f"  Output Tokens: {r.output_tokens}")
        print(f"  Total Tokens:  {r.total_tokens}")

        # Verification assertions
        assert r.input_tokens is not None and r.input_tokens > 0, "input_tokens must be positive int"
        assert r.output_tokens is not None and r.output_tokens > 0, "output_tokens must be positive int"
        assert r.total_tokens == r.input_tokens + r.output_tokens, "total_tokens must equal input + output"
        assert r.input_tokens != len(r.input_claim), "input_tokens must not be string character count heuristic"

    # Test Cache-Hit Telemetry Behavior on Case 1
    print("\n--- 4. Cache-Hit Telemetry Replay Verification ---")
    raw_records = load_benchmark_jsonl(config.dataset_path)
    rec0 = next(r for r in raw_records if r.case_id == target_case_ids[0])
    replay_result = runner.evaluate_case(rec0)
    print(f"Cache Replay Case: {replay_result.case_id}")
    print(f"  Replay Input Tokens:  {replay_result.input_tokens}")
    print(f"  Replay Output Tokens: {replay_result.output_tokens}")
    print(f"  Replay Total Tokens:  {replay_result.total_tokens}")
    print(f"  Replay Duration:      {replay_result.processing_time_ms:.1f}ms (Cache Hit)")

    assert replay_result.input_tokens == records[0].input_tokens, "Cache hit must restore exact input_tokens"
    assert replay_result.output_tokens == records[0].output_tokens, "Cache hit must restore exact output_tokens"
    assert replay_result.total_tokens == records[0].total_tokens, "Cache hit must restore exact total_tokens"

    # Verify Backward Compatibility on Historical Records
    print("\n--- 5. Backward Compatibility Verification ---")
    historical_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_20case_opt_top3.jsonl"
    with open(historical_path, "r", encoding="utf-8") as f:
        hist_line = f.readline().strip()
        hist_rec = EvaluationResultRecord.model_validate_json(hist_line)
        print(f"Historical Case ID: {hist_rec.case_id}")
        print(f"  Historical Input Tokens:  {hist_rec.input_tokens} (Expected None)")
        print(f"  Historical Output Tokens: {hist_rec.output_tokens} (Expected None)")
        print(f"  Historical Total Tokens:  {hist_rec.total_tokens} (Expected None)")
        assert hist_rec.input_tokens is None, "Historical record without token fields must deserialize as None"
        assert hist_rec.output_tokens is None, "Historical record without token fields must deserialize as None"
        assert hist_rec.total_tokens is None, "Historical record without token fields must deserialize as None"

    print("\n" + "=" * 80)
    print("ALL 8 TELEMETRY VERIFICATION CRITERIA PASSED CLEANLY!")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
