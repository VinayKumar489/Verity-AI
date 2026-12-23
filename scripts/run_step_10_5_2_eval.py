"""scripts/run_step_10_5_2_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.5.2: Controlled Performance Optimization Evaluation Runner.

Executes:
- O0: Frozen C4 reference (reused from historical canonical B7 run)
- O1: C4 + OPT-2 only (evidence-grounded contradiction gating + calibrated multi-clause aggregation)
- O2: C4 + OPT-3 only (hybrid BM25 lexical + dense retrieval via Reciprocal Rank Fusion)
- O3: C4 + OPT-2 + OPT-3 (combined)

Preserves ground-truth isolation: zero TEST split access, DEV only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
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


def setup_o0_reference():
    """Verify and setup O0 frozen C4 reference from historical B7 results."""
    b7_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_3_B7_verity_ai.jsonl"
    o0_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_2_O0_c4_reference.jsonl"
    if not b7_path.exists():
        raise FileNotFoundError(f"Missing B7 reference at {b7_path}")
    shutil.copyfile(b7_path, o0_path)
    logger.info("O0 reference copied to %s (SHA-256: %s)", o0_path, sha256_file(o0_path))
    return o0_path


def run_configuration(
    arm_id: str,
    arm_name: str,
    enable_opt2: bool,
    enable_opt3: bool,
    out_path: Path,
):
    """Run an optimization arm evaluation over the canonical DEV benchmark."""
    logger.info("=" * 70)
    logger.info("Executing Arm %s: %s", arm_id, arm_name)
    logger.info("  OPT-2 (Grounded Contradiction + Calibrated Aggregation): %s", enable_opt2)
    logger.info("  OPT-3 (Hybrid BM25 + Dense RRF Retrieval): %s", enable_opt3)
    logger.info("=" * 70)

    dataset_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"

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
        enable_bm25_hybrid_retrieval=enable_opt3,
        enable_evidence_grounded_contradiction_gating=enable_opt2,
        enable_calibrated_multiclause_aggregation=enable_opt2,
        resume=False,
    )

    runner = EvaluationRunner(config=cfg)
    t0 = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - t0

    logger.info("%s completed in %.2fs. Total: %d, Success: %d, Failed: %d",
                arm_id, elapsed, manifest.total_cases_executed, manifest.successful_cases, manifest.failed_cases)

    # Save manifest
    if hasattr(manifest, "model_dump"):
        manifest_dict = manifest.model_dump()
    elif hasattr(manifest, "dict"):
        manifest_dict = manifest.dict()
    else:
        manifest_dict = json.loads(manifest.json())
    manifest_dict["arm_id"] = arm_id
    manifest_dict["arm_name"] = arm_name
    manifest_dict["enable_opt2"] = enable_opt2
    manifest_dict["enable_opt3"] = enable_opt3
    manifest_dict["elapsed_seconds"] = round(elapsed, 2)
    manifest_dict["output_file_sha256"] = sha256_file(out_path)

    manifest_path = out_path.with_suffix(".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_dict, f, indent=2)

    logger.info("Wrote manifest to %s", manifest_path)
    return manifest_dict


def main():
    parser = argparse.ArgumentParser(description="Phase 10.5.2 Evaluation Runner")
    parser.add_argument("--arms", nargs="+", default=["O0", "O1", "O2", "O3"], help="Arms to run")
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / "data" / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if "O0" in args.arms:
        setup_o0_reference()

    if "O1" in args.arms:
        run_configuration(
            arm_id="O1",
            arm_name="C4 + OPT-2 (Contradiction Gating & Calibrated Aggregation)",
            enable_opt2=True,
            enable_opt3=False,
            out_path=results_dir / "eval_dev_step_10_5_2_O1_opt2.jsonl",
        )

    if "O2" in args.arms:
        run_configuration(
            arm_id="O2",
            arm_name="C4 + OPT-3 (Hybrid BM25 + Dense RRF Retrieval)",
            enable_opt2=False,
            enable_opt3=True,
            out_path=results_dir / "eval_dev_step_10_5_2_O2_opt3.jsonl",
        )

    if "O3" in args.arms:
        run_configuration(
            arm_id="O3",
            arm_name="C4 + OPT-2 + OPT-3 (Combined Optimization)",
            enable_opt2=True,
            enable_opt3=True,
            out_path=results_dir / "eval_dev_step_10_5_2_O3_combined.jsonl",
        )


if __name__ == "__main__":
    main()

