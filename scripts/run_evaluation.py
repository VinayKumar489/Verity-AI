"""
scripts/run_evaluation.py
~~~~~~~~~~~~~~~~~~~~~~~~~
CLI entry point for running the Verity AI Automated Evaluation Runner.

Usage:
------
# Run default 5-sample DEV evaluation on PM-KISAN:
python scripts/run_evaluation.py --split dev --scheme PM-KISAN --limit 5

# Run 5-sample DEV evaluation across all schemes:
python scripts/run_evaluation.py --split dev --limit 5

# Resume interrupted evaluation:
python scripts/run_evaluation.py --split dev --resume --output data/evaluation/results/my_run.jsonl

# Run TEST partition (requires explicit --allow-test confirmation):
python scripts/run_evaluation.py --split test --allow-test --limit 10
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_evaluation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verity AI Automated Evaluation Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/benchmark_dataset.jsonl"),
        help="Path to the canonical benchmark JSONL dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write evaluation results JSONL. Auto-generated in data/evaluation/results/ if omitted.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test", "all"],
        help="Evaluation split to execute (dev, test, or all).",
    )
    parser.add_argument(
        "--scheme",
        type=str,
        default=None,
        help="Optional scheme filter (e.g. 'PM-KISAN', 'Ayushman Bharat PM-JAY').",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Optional comma-separated list of specific benchmark case IDs to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of cases to evaluate (default 5 for safe development sampling). Use 0 or negative for all.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Batch processing size.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an evaluation by skipping cases already recorded in the output file.",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicit confirmation required to evaluate the held-out TEST partition.",
    )
    parser.add_argument(
        "--enable-external-search",
        action="store_true",
        help="Enable live Tavily external web search retrieval during verification.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between consecutive case evaluations to prevent rate-limiting.",
    )
    parser.add_argument(
        "--top-n-evidence",
        type=int,
        default=5,
        choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        help="Number of retrieved evidence passages evaluated in C4 matching (default: 5).",
    )
    parser.add_argument(
        "--compact-schema",
        action="store_true",
        help="Use compact C4 response schema with deterministic detail normalization.",
    )

    return parser.parse_args()


def main() -> int:
    # Use currently active Gemini model endpoint if default was gemini-2.0-flash
    if os.environ.get("LLM__MODEL") is None:
        from verity.config import get_settings as _gs
        if _gs().llm.model == "gemini-2.0-flash":
            os.environ["LLM__MODEL"] = "gemini-2.5-flash"
            _gs.cache_clear()

    args = parse_args()

    # Map split
    split_map = {
        "dev": SplitType.DEV,
        "test": SplitType.TEST,
        "all": None,
    }
    target_split = split_map.get(args.split.lower())

    # Build config
    limit_val = args.limit if args.limit > 0 else None
    case_ids_list = [c.strip() for c in args.case_ids.split(",") if c.strip()] if args.case_ids else None
    config = EvaluationRunConfig(
        dataset_path=args.dataset,
        output_path=args.output,
        split=target_split,
        scheme=args.scheme,
        case_ids=case_ids_list,
        limit=limit_val,
        batch_size=args.batch_size,
        resume=args.resume,
        allow_test=args.allow_test,
        enable_external_search=args.enable_external_search,
        rate_limit_delay_seconds=args.delay,
        persist=False,  # Strictly False for evaluation
        top_n_evidence=args.top_n_evidence,
        compact_schema=args.compact_schema,
    )

    runner = EvaluationRunner(config=config)

    logger.info("Initializing EvaluationRunner...")
    logger.info("  Git Commit: %s", runner.get_git_commit())
    logger.info("  Config Fingerprint Hash: %s", runner.get_configuration_fingerprint().get("fingerprint_hash"))
    logger.info("  Partition: %s", target_split.value if target_split else "ALL")
    logger.info("  Scheme: %s", args.scheme or "ALL")
    logger.info("  Limit: %s", limit_val or "ALL")
    logger.info("  Allow Test: %s", args.allow_test)
    logger.info("  Top-N Evidence: %d", args.top_n_evidence)
    logger.info("  Compact Schema: %s", args.compact_schema)

    try:
        manifest = runner.run_evaluation()
    except Exception as exc:
        logger.error("Evaluation run failed: %s", exc)
        return 1

    print("\n" + "=" * 60)
    print("VERITY AI EVALUATION RUN SUMMARY")
    print("=" * 60)
    print(f"Run ID:             {manifest.run_id}")
    print(f"Git Commit:         {manifest.git_commit}")
    print(f"Partition:          {manifest.split or 'ALL'}")
    print(f"Scheme Filter:      {manifest.scheme_filter or 'ALL'}")
    print(f"Total Selected:     {manifest.total_cases_selected}")
    print(f"Total Executed:     {manifest.total_cases_executed}")
    print(f"Successful Cases:   {manifest.successful_cases}")
    print(f"Failed Cases:       {manifest.failed_cases}")
    print(f"Skipped Cases:      {manifest.skipped_cases}")
    print(f"Output File:        {manifest.output_file}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
