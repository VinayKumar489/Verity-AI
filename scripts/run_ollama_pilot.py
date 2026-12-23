"""
scripts/run_ollama_pilot.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.6: Ollama Five-Case DEV Pilot Runner & Comparison.
Evaluates BENCH-CSS-001 through BENCH-CSS-005 using Ollama qwen3:4b-instruct-2507-q4_K_M
and compares results against the baseline Groq evaluation.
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

# Select Ollama provider
os.environ["LLM_PROVIDER"] = "ollama"

import psutil
import urllib.request

from verity.config import get_settings
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, EvaluationResultRecord

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ollama_pilot")


def main() -> int:
    output_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_pilot_20261108.jsonl"
    groq_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_full_20261108_141100.jsonl"
    target_ids = ["BENCH-CSS-001", "BENCH-CSS-002", "BENCH-CSS-003", "BENCH-CSS-004", "BENCH-CSS-005"]

    print("=" * 70)
    print("STEP 9.2.6: OLLAMA FIVE-CASE DEV PILOT EXECUTION")
    print("=" * 70)

    # 1. Output collision guard
    if output_path.exists():
        print(f"❌ Output file already exists: {output_path}")
        print("Halting to prevent overwriting existing results.")
        return 1

    # 2. Memory baseline
    mem_before = psutil.virtual_memory()
    print(f"Initial System RAM: Total={mem_before.total / (1024**3):.1f}GB, Available={mem_before.available / (1024**3):.1f}GB, Used={mem_before.percent}%")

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
    print(f"Target IDs      : {target_ids}")
    print(f"Output File     : {output_path}")
    print("-" * 70)

    # 4. Execute pilot
    t_start = time.perf_counter()
    peak_ram_used = mem_before.percent
    try:
        manifest = runner.run_evaluation()
    except Exception as exc:
        logger.error("Pilot execution failed with unhandled exception: %s", exc)
        return 1

    t_total = time.perf_counter() - t_start
    mem_after = psutil.virtual_memory()
    peak_ram_used = max(peak_ram_used, mem_after.percent)

    print("\n" + "=" * 70)
    print("PILOT EXECUTION COMPLETE")
    print("=" * 70)
    print(f"Total Cases Selected : {manifest.total_cases_selected}")
    print(f"Total Cases Executed : {manifest.total_cases_executed}")
    print(f"Successful Cases     : {manifest.successful_cases}")
    print(f"Failed Cases         : {manifest.failed_cases}")
    print(f"Total Duration       : {t_total:.2f}s (Average: {t_total / max(1, manifest.total_cases_executed):.2f}s/case)")
    print(f"RAM Usage After      : {mem_after.percent}% (Peak Observed: {peak_ram_used}%)")
    print(f"Output File Created  : {manifest.output_file}")
    print("-" * 70)

    # 5. Load Ollama results
    ollama_records: dict[str, EvaluationResultRecord] = {}
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = EvaluationResultRecord.model_validate_json(line)
                ollama_records[rec.case_id] = rec

    # 6. Load baseline Groq results
    groq_records: dict[str, EvaluationResultRecord] = {}
    if groq_path.exists():
        with open(groq_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = EvaluationResultRecord.model_validate_json(line)
                    if rec.case_id in target_ids:
                        groq_records[rec.case_id] = rec

    # 7. Print Comparative Report
    print("\n" + "=" * 70)
    print("COMPARATIVE EVALUATION: OLLAMA vs GROQ vs GOLD")
    print("=" * 70)

    for cid in target_ids:
        o_rec = ollama_records.get(cid)
        g_rec = groq_records.get(cid)

        if not o_rec:
            print(f"❌ Missing Ollama record for {cid}")
            continue

        gold = o_rec.expected_category.value if hasattr(o_rec.expected_category, "value") else str(o_rec.expected_category)
        o_pred = o_rec.predicted_category.value if o_rec.predicted_category and hasattr(o_rec.predicted_category, "value") else str(o_rec.predicted_category)
        g_pred = g_rec.predicted_category.value if g_rec and g_rec.predicted_category and hasattr(g_rec.predicted_category, "value") else str(getattr(g_rec, "predicted_category", None))

        providers_agree = (o_pred == g_pred)
        ollama_matches_gold = (o_pred == gold)
        groq_matches_gold = (g_pred == gold)

        o_time = o_rec.processing_time_ms / 1000.0 if o_rec.processing_time_ms else 0.0
        g_time = g_rec.processing_time_ms / 1000.0 if g_rec and g_rec.processing_time_ms else 0.0

        print(f"\n[{cid}] Scheme: {o_rec.scheme}")
        print(f"  Claim       : \"{o_rec.input_claim}\"")
        print(f"  Gold Label  : {gold}")
        print(f"  Ollama Pred : {o_pred} (Strength: {o_rec.decision_strength}, Latency: {o_time:.2f}s) -> Match Gold? {ollama_matches_gold}")
        print(f"  Groq Pred   : {g_pred} (Strength: {getattr(g_rec, 'decision_strength', None)}, Latency: {g_time:.2f}s) -> Match Gold? {groq_matches_gold}")
        print(f"  Agreement   : Providers Agree? {providers_agree}")
        print(f"  Ollama Claims: {len(o_rec.extracted_claims)} claim(s), Mapping Status: {o_rec.claim_mapping_status.value}")
        for i, c in enumerate(o_rec.extracted_claims):
            print(f"    Subclaim {i}: \"{c.claim_text}\" -> {c.predicted_category.value if c.predicted_category else None} ({c.decision_strength})")
        if o_rec.decision_reasons:
            print(f"  Ollama Decision Reasons: {o_rec.decision_reasons}")

    print("\n" + "=" * 70)

    # 8. Unload model to preserve RAM
    try:
        urllib.request.urlopen(urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({"model": "qwen3:4b-instruct-2507-q4_K_M", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        ), timeout=5)
        print("Unloaded Ollama model from memory (keep_alive=0).")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    sys.exit(main())

