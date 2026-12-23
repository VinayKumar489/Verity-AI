"""
scripts/run_ollama_opt_pilot.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.6.1: Ollama Five-Case DEV Pilot with Configurable 240s Timeout.
Evaluates BENCH-CSS-001 through BENCH-CSS-005 using Ollama qwen3:4b-instruct-2507-q4_K_M
with timeout=240s and max_retries=0, avoiding repeated retries.
Compares results against the baseline Groq evaluation and the previous Ollama pilot.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Select Ollama provider and set 240s timeout
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_TIMEOUT"] = "240.0"

import psutil
import urllib.request

from verity.config import get_settings
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, EvaluationResultRecord

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ollama_opt_pilot")


def main() -> int:
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_pilot_20261108_opt.jsonl"
    prev_ollama_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_pilot_20261108.jsonl"
    groq_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_full_20261108_141100.jsonl"
    target_ids = ["BENCH-CSS-001", "BENCH-CSS-002", "BENCH-CSS-003", "BENCH-CSS-004", "BENCH-CSS-005"]

    print("=" * 75)
    print("STEP 9.2.6.1: OLLAMA FIVE-CASE DEV PILOT (240s TIMEOUT OPTIMIZED)")
    print("=" * 75)

    # 1. Output collision guard & preservation check
    if output_path.exists():
        print(f"❌ Target output file already exists: {output_path}")
        print("Halting to prevent overwriting existing results.")
        return 1

    if not prev_ollama_path.exists():
        print(f"❌ Previous Ollama pilot file missing: {prev_ollama_path}")
        return 1

    if not groq_path.exists():
        print(f"❌ Baseline Groq evaluation file missing: {groq_path}")
        return 1

    # 2. Memory baseline check
    mem_before = psutil.virtual_memory()
    print(f"Initial System RAM: Total={mem_before.total / (1024**3):.1f}GB, Available={mem_before.available / (1024**3):.1f}GB, Used={mem_before.percent}%")
    if mem_before.available < 1.5 * (1024**3):
        print(f"❌ Available RAM too low (<1.5 GB): {mem_before.available / (1024**3):.2f} GB. Aborting.")
        return 1

    # 3. Setup configuration
    config = EvaluationRunConfig(
        dataset_path=PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl",
        output_path=output_path,
        split=SplitType.DEV,
        case_ids=target_ids,
        limit=len(target_ids),
        resume=False,
        persist=False,
        enable_external_search=False,
        rate_limit_delay_seconds=0.5,
    )

    runner = EvaluationRunner(config=config)
    fp = runner.get_configuration_fingerprint()

    print(f"Active Provider : {fp.get('llm_provider')}")
    print(f"Active Model    : {fp.get('llm_model')}")
    print(f"Fingerprint     : {fp.get('fingerprint_hash')}")
    print(f"Config Timeout  : {get_settings().llm.ollama.timeout}s (max_retries={get_settings().llm.ollama.max_retries})")
    print(f"Target IDs      : {target_ids}")
    print(f"Output File     : {output_path}")
    print("-" * 75)

    # 4. Execute pilot
    t_start = time.perf_counter()
    peak_ram_percent = mem_before.percent

    try:
        manifest = runner.run_evaluation()
    except Exception as exc:
        print(f"❌ Execution encountered unhandled exception: {exc}")
        logger.exception("Pilot runner exception")
        return 1

    total_duration = time.perf_counter() - t_start

    # Memory after
    mem_after = psutil.virtual_memory()
    peak_ram_percent = max(peak_ram_percent, mem_after.percent)

    # 5. Load records from previous Ollama run and Groq run for comparison
    prev_ollama_records = {}
    with prev_ollama_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prev_ollama_records[r["case_id"]] = r

    groq_records = {}
    with groq_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                groq_records[r["case_id"]] = r

    ollama_records: dict[str, EvaluationResultRecord] = {}
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = EvaluationResultRecord.model_validate_json(line)
                ollama_records[rec.case_id] = rec

    # 6. Print summary
    successful_cases = [r for r in ollama_records.values() if r.execution_status == "SUCCESS"]
    failed_cases = [r for r in ollama_records.values() if r.execution_status != "SUCCESS"]

    print("\n" + "=" * 75)
    print("PILOT EXECUTION COMPLETE")
    print("=" * 75)
    print(f"Total Cases Selected : {manifest.total_cases_selected}")
    print(f"Total Cases Executed : {manifest.total_cases_executed}")
    print(f"Successful Cases     : {manifest.successful_cases}")
    print(f"Failed Cases         : {manifest.failed_cases}")
    print(f"Total Duration       : {total_duration:.2f}s (Average: {total_duration / max(1, manifest.total_cases_executed):.2f}s/case)")
    print(f"RAM Usage After      : {mem_after.percent}% (Peak Observed: {peak_ram_percent}%)")
    print(f"Output File Created  : {output_path}")
    print("-" * 75)

    print("\n" + "=" * 75)
    print("FOUR-WAY COMPARATIVE EVALUATION (GOLD vs GROQ vs OLLAMA 60s vs OLLAMA 240s)")
    print("=" * 75)

    for cid in target_ids:
        r = ollama_records.get(cid)
        if not r:
            continue
        prev_ol = prev_ollama_records.get(cid, {})
        g = groq_records.get(cid, {})

        gold = r.expected_category
        g_pred = g.get("predicted_category")
        g_lat = g.get("processing_time_ms", 0) / 1000.0 if g.get("processing_time_ms") else 0
        g_str = g.get("decision_strength")

        prev_ol_pred = prev_ol.get("predicted_category")
        prev_ol_lat = prev_ol.get("processing_time_ms", 0) / 1000.0 if prev_ol.get("processing_time_ms") else 0
        prev_ol_status = prev_ol.get("execution_status")

        new_ol_pred = r.predicted_category
        new_ol_lat = r.processing_time_ms / 1000.0
        new_ol_status = r.execution_status
        new_ol_str = r.decision_strength

        match_gold = (str(new_ol_pred) == str(gold))

        print(f"\n[{cid}] Scheme: {r.scheme}")
        print(f"  Claim           : \"{r.input_claim}\"")
        print(f"  Gold Label      : {gold}")
        print(f"  Groq Pred       : {g_pred} (Strength: {g_str}, Latency: {g_lat:.2f}s) -> Match Gold? {g_pred == gold}")
        print(f"  Ollama (60s)    : {prev_ol_pred} (Status: {prev_ol_status}, Latency: {prev_ol_lat:.2f}s)")
        print(f"  Ollama (240s)   : {new_ol_pred} (Status: {new_ol_status}, Strength: {new_ol_str}, Latency: {new_ol_lat:.2f}s) -> Match Gold? {match_gold}")
        print(f"  Ollama Claims   : {len(r.extracted_claims)} claim(s), Mapping Status: {r.claim_mapping_status}")
        for idx, sub in enumerate(r.extracted_claims):
            print(f"    Subclaim {idx}: \"{sub.claim_text}\" -> {sub.predicted_category} (Strength: {sub.decision_strength}, EvCount: {sub.evidence_count})")
        if r.decision_reasons:
            print(f"  Decision Reasons: {r.decision_reasons}")

    print("\n" + "=" * 75)

    # 7. Unload model to restore RAM
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({"model": "qwen3:4b-instruct-2507-q4_K_M", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                print("Unloaded Ollama model from memory (keep_alive=0).")
    except Exception as exc:
        print(f"Warning: Failed to unload model: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
