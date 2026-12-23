"""scripts/run_b7_eval.py
~~~~~~~~~~~~~~~~~~~~~
Phase 10.3: Execute B7 Proposed Verity AI Architecture (C4 Profile).
Outputs:
- data/evaluation/results/eval_dev_step_10_3_B7_verity_ai.jsonl
- data/evaluation/results/eval_dev_step_10_3_B7_verity_ai.manifest.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enforce approved Ollama configuration
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"

from verity.config import get_settings
get_settings.cache_clear()

from verity.evaluation.eval_runner import EvaluationRunConfig, EvaluationRunner, SplitType

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    logger.info("Executing B7 Proposed Verity AI Architecture (C4 Profile)...")
    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    out_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_3_B7_verity_ai.jsonl"

    if out_path.exists():
        out_path.unlink()

    cfg = EvaluationRunConfig(
        dataset_path=dataset_path,
        output_path=out_path,
        split=SplitType.DEV,
        limit=100,
        batch_size=10,
        top_n_evidence=3,
        compact_schema=True,
        enable_exclusion_precedence=True,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_phase_aware_contradiction_handling=True,
        enable_runtime_scheme_alias_normalization=True,
        enable_runtime_canonical_metadata_fallback=True,
        simulate_temporal_metadata_loss=False,
        resume=False,
    )

    runner = EvaluationRunner(config=cfg)
    fp = runner.get_configuration_fingerprint()
    logger.info("Configuration Fingerprint: %s", fp["fingerprint_hash"])
    assert fp["fingerprint_hash"] == "ecc66bcea2705ef7", f"Unexpected fingerprint: {fp['fingerprint_hash']}"

    t0 = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - t0

    logger.info("B7 completed in %.2fs. Executed: %d, Success: %d, Failed: %d",
                elapsed, manifest.total_cases_executed, manifest.successful_cases, manifest.failed_cases)

    # Save dedicated baseline execution manifest
    manifest_dict = manifest.to_dict()
    manifest_dict["baseline_id"] = "B7"
    manifest_dict["baseline_name"] = "Proposed Verity AI Architecture (C4 Profile)"
    manifest_dict["output_file_sha256"] = sha256_file(out_path)
    manifest_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_3_B7_verity_ai.manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_dict, f, indent=2)

    logger.info("Wrote manifest to %s", manifest_path)

if __name__ == "__main__":
    main()

