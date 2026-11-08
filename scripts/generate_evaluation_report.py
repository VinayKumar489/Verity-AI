"""
scripts/generate_evaluation_report.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
CLI tool for generating structured JSON and GitHub-flavored Markdown evaluation
reports from Verity AI evaluation runner result files (.jsonl).

Usage:
------
# Generate report for recent DEV evaluation run:
python scripts/generate_evaluation_report.py --results data/evaluation/results/eval_dev_20261108_053602.jsonl

# Generate report to a custom directory:
python scripts/generate_evaluation_report.py --results data/evaluation/results/my_run.jsonl --output-dir reports/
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

from verity.evaluation.reporter import EvaluationReportGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("generate_report")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Verity AI Evaluation Reports (JSON + Markdown)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to evaluation results JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/evaluation/reports"),
        help="Directory where JSON and Markdown reports will be written.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Base filename for generated reports (defaults to results stem).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional evaluation run identifier.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional evaluation partition override (dev, test, or all).",
    )
    parser.add_argument(
        "--total-selected",
        type=int,
        default=None,
        help="Optional total number of selected cases before skipping.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    results_path = args.results.resolve()
    if not results_path.exists():
        logger.error("Results file does not exist: %s", results_path)
        return 1

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = args.output_name or f"{results_path.stem}_report"
    json_path = output_dir / f"{base_name}.json"
    md_path = output_dir / f"{base_name}.md"

    logger.info("Loading evaluation results from %s...", results_path)
    try:
        generator = EvaluationReportGenerator.from_jsonl(
            path=results_path,
            run_id=args.run_id or results_path.stem,
            split=args.split,
            total_selected=args.total_selected,
        )
    except Exception as exc:
        logger.error("Failed to parse evaluation results: %s", exc, exc_info=True)
        return 1

    logger.info("Generating JSON evaluation report at %s...", json_path)
    generator.save_json(json_path)

    logger.info("Generating Markdown evaluation report at %s...", md_path)
    generator.save_markdown(md_path)

    summary = generator.summary
    c_m = summary.classification_metrics
    cov = summary.coverage_metrics

    print("\n" + "=" * 60)
    print(" Verity AI Evaluation Report Generated Successfully")
    print("=" * 60)
    print(f" Cases Evaluated:       {cov.total_executed_cases}")
    print(f" Successful Completions: {cov.successful_completions} ({cov.execution_completion_rate:.1%})")
    print(f" Prediction Coverage:    {cov.prediction_coverage:.1%}")
    print(f" Overall Accuracy:       {c_m.accuracy:.2%}")
    print(f" Macro F1 Score:         {c_m.macro_f1:.4f}")
    print(f" Balanced Accuracy:      {c_m.balanced_accuracy:.2%}")
    print("-" * 60)
    print(f" JSON Report:            {json_path}")
    print(f" Markdown Report:        {md_path}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())

