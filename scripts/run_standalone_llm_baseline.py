"""scripts/run_standalone_llm_baseline.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10 Comparative Baselines: B5 Standalone LLM Baseline (Qwen3-4B).

Evaluates the parametric knowledge of local LLM Qwen3-4B on the canonical DEV benchmark
without access to any external documents or retrieved evidence.

Features:
- Pure zero-shot classification prompt with 6 neutral verdict definitions.
- Inputs provided: `claim_text`, canonical `scheme`, and `reference_date`.
- Excluded: Zero retrieved passages, zero external documents, zero gold annotations.
- Generation parameters: temperature=0.0, max_output_tokens=4096, timeout=240.0, max_retries=0.
- Output parser: Multi-stage JSON parser with regex fallback from comparative_utils.
- Cache isolation: Dedicated cache directory `cache/comparative_b5`.

Usage:
  python scripts/run_standalone_llm_baseline.py --validate-only  # Deterministic test on synthetic data (Phase 10.2 default)
  python scripts/run_standalone_llm_baseline.py --execute        # Full DEV execution (Phase 10.3)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparative_utils import (
    ComparativeEvaluationRecord,
    LABEL_ORDER,
    compute_comparative_metrics,
    parse_llm_verdict_response,
)
from verity.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)

# Baseline Metadata
BASELINE_ID = "B5"
BASELINE_NAME = "Standalone Qwen3-4B"
MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "comparative_b5"

# Approved Phase 10.1 B5 Prompt Template
B5_PROMPT_TEMPLATE = """You are an expert fact-checker evaluating Indian Government Welfare Scheme claims.
Evaluate the following claim based strictly on verified policy knowledge as of the reference date.

Scheme: {scheme}
Reference Date: {reference_date}
Claim: {claim_text}

Select exactly one verdict from:
- SUPPORTED: The claim is completely confirmed by official policy.
- CONTRADICTED: The claim is directly contradicted by official policy.
- PARTIALLY_SUPPORTED: Part of the claim is true, but part is inaccurate.
- INSUFFICIENT_EVIDENCE: There is insufficient policy evidence to verify.
- CONFLICTING_EVIDENCE: Authoritative sources directly conflict on this claim.
- TEMPORALLY_UNDETERMINED: The claim validity cannot be determined for the reference date.

Respond in valid JSON format:
{{"verdict": "<VERDICT>", "rationale": "<EXPLANATION>"}}"""


def format_b5_prompt(scheme: str, reference_date: Optional[str], claim_text: str) -> str:
    """Format the B5 zero-shot prompt with strict information isolation."""
    ref_date_str = reference_date if reference_date else "Not specified"
    return B5_PROMPT_TEMPLATE.format(
        scheme=scheme,
        reference_date=ref_date_str,
        claim_text=claim_text.strip(),
    )


def compute_prompt_fingerprint(prompt: str) -> str:
    """Compute SHA-256 fingerprint of the prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def evaluate_single_claim(
    case: Dict[str, Any],
    llm_client: OllamaClient,
    split: str = "DEV",
) -> ComparativeEvaluationRecord:
    """Evaluate a single claim using standalone LLM inference."""
    case_id = case.get("case_id", "UNKNOWN")
    scheme = case.get("scheme", "UNKNOWN")
    reference_date = case.get("reference_date")
    claim_text = case.get("claim_text", "")
    gold_verdict = case.get("gold_verdict") or case.get("verdict") or case.get("expected_category")

    # Safety assertion: forbid TEST split access
    if "test" in str(split).lower():
        raise PermissionError(f"TEST split evaluation is strictly forbidden during Phase 10! Got split='{split}'")

    prompt = format_b5_prompt(scheme, reference_date, claim_text)
    prompt_fp = compute_prompt_fingerprint(prompt)

    start_time = time.perf_counter()
    raw_response: str = ""
    error_msg: Optional[str] = None
    execution_status = "SUCCESS"

    try:
        resp = llm_client.generate(
            prompt=prompt,
            json_mode=True,
            extra_params={"options": {"temperature": 0.0, "num_predict": 4096}},
        )
        if isinstance(resp, dict):
            raw_response = json.dumps(resp)
        else:
            raw_response = str(resp)
    except Exception as exc:
        logger.error("LLM generation error on case %s: %s", case_id, exc)
        raw_response = ""
        error_msg = str(exc)
        execution_status = "EXECUTION_ERROR"

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    if execution_status == "SUCCESS":
        predicted_verdict, _, parse_status = parse_llm_verdict_response(raw_response)
        if parse_status != "SUCCESS":
            execution_status = parse_status
    else:
        predicted_verdict = "EXECUTION_ERROR"

    return ComparativeEvaluationRecord(
        baseline_id=BASELINE_ID,
        baseline_name=BASELINE_NAME,
        case_id=case_id,
        split=split,
        scheme=scheme,
        reference_date=reference_date,
        input_claim=claim_text,
        gold_verdict=gold_verdict,
        predicted_verdict=predicted_verdict,
        execution_status=execution_status,
        prompt_fingerprint=prompt_fp,
        model_configuration_fingerprint=f"ollama_{MODEL_NAME}_temp0.0",
        raw_response=raw_response,
        retrieved_evidence_ids=[],
        retrieval_scores=[],
        processing_time_ms=elapsed_ms,
        error_message=error_msg,
    )


def validate_b5_determinism() -> bool:
    """Validate B5 prompt formatting, parsing, and execution on synthetic fixture data."""
    logger.info("Running deterministic validation for B5 Standalone LLM...")

    synthetic_cases = [
        {
            "case_id": "SYNTH-001",
            "scheme": "PM-KISAN",
            "reference_date": "2023-01-01",
            "claim_text": "Farmers receive ₹6,000 annually under PM-KISAN.",
            "gold_verdict": "SUPPORTED",
        },
        {
            "case_id": "SYNTH-002",
            "scheme": "PMUY",
            "reference_date": "2022-05-01",
            "claim_text": "PMUY provides 5 free gas cylinders per year to all citizens.",
            "gold_verdict": "CONTRADICTED",
        },
    ]

    # Verify prompt formatting contains required fields and no gold verdict
    for c in synthetic_cases:
        prompt = format_b5_prompt(c["scheme"], c["reference_date"], c["claim_text"])
        assert c["claim_text"] in prompt, "Prompt missing claim_text"
        assert c["scheme"] in prompt, "Prompt missing scheme"
        assert c["reference_date"] in prompt, "Prompt missing reference_date"
        assert c["gold_verdict"] not in prompt.split("Select exactly one verdict from:")[0], "Prompt leaks gold verdict"
        assert "Retrieved Excerpt" not in prompt, "B5 prompt leaks retrieval structure"

    # Verify parsing with synthetic responses
    mock_success = '{"verdict": "SUPPORTED", "rationale": "Verified by policy."}'
    v, _, s = parse_llm_verdict_response(mock_success)
    assert v == "SUPPORTED" and s == "SUCCESS"

    mock_error = 'Invalid non-json output'
    v, _, s = parse_llm_verdict_response(mock_error)
    assert v == "EXECUTION_ERROR" and s == "PARSE_ERROR"

    logger.info("B5 deterministic validation passed successfully (0 live LLM calls made).")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 10 B5 Standalone LLM Baseline Runner")
    parser.add_argument("--validate-only", action="store_true", default=True, help="Run validation only without calling LLM")
    parser.add_argument("--execute", action="store_true", help="Execute full DEV evaluation (Phase 10.3 only)")
    parser.add_argument("--output", type=str, default="data/evaluation/results/eval_dev_step_10_3_B5_standalone_qwen3.jsonl")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.execute:
        logger.warning("Executing B5 Standalone LLM on canonical DEV benchmark...")
        dev_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
        with open(dev_path, "r", encoding="utf-8") as f:
            dev_cases = [json.loads(line) for line in f if line.strip() and json.loads(line).get("split") == "DEV"]

        client = OllamaClient(
            model=MODEL_NAME,
            temperature=0.0,
            max_output_tokens=4096,
            timeout=240.0,
            max_retries=0,
            cache_dir=DEFAULT_CACHE_DIR,
        )

        records: List[ComparativeEvaluationRecord] = []
        for idx, case in enumerate(dev_cases, 1):
            logger.info("Processing case %d/%d (%s)...", idx, len(dev_cases), case["case_id"])
            rec = evaluate_single_claim(case, client, split="DEV")
            records.append(rec)

        out_path = PROJECT_ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

        logger.info("Wrote %d B5 records to %s", len(records), out_path)
    else:
        validate_b5_determinism()
