"""scripts/run_standard_rag_baseline.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10 Comparative Baselines: B6 Standard RAG Baseline.

Evaluates conventional unconstrained dense RAG on the canonical DEV benchmark using:
- Pure dense FAISS retrieval (top-3 chunks, multilingual-e5-small, 384 dim).
- Unfiltered retrieval: No scheme isolation (A2), no temporal filtering (A1),
  no alias normalization (A4.1), no metadata fallback (A4.2).
- Zero multi-stage pipeline: Direct single-prompt verification via local Qwen3-4B.
- Generation parameters: temperature=0.0, max_output_tokens=4096, timeout=240.0, max_retries=0.
- Cache isolation: Dedicated cache directory `cache/comparative_b6`.

Usage:
  python scripts/run_standard_rag_baseline.py --validate-only  # Deterministic test on synthetic data (Phase 10.2 default)
  python scripts/run_standard_rag_baseline.py --execute        # Full DEV execution (Phase 10.3)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
from verity.retrieval.vector_store import VectorSearchResult, VectorStore

logger = logging.getLogger(__name__)

# Baseline Metadata
BASELINE_ID = "B6"
BASELINE_NAME = "Standard RAG"
MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "comparative_b6_corrected"
DEFAULT_VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
DEFAULT_OUTPUT_FILE = "data/evaluation/results/eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl"
TOP_K_EVIDENCE = 3

# Approved Phase 10.1 B6 Prompt Template
B6_PROMPT_TEMPLATE = """You are an AI assistant verifying claims about Indian Government Welfare Schemes.
Read the retrieved document excerpts below and determine whether the claim is supported.

{retrieved_excerpts}

Claim: {claim_text}
Scheme: {scheme}
Reference Date: {reference_date}

Select exactly one verdict from: [SUPPORTED, CONTRADICTED, PARTIALLY_SUPPORTED, INSUFFICIENT_EVIDENCE, CONFLICTING_EVIDENCE, TEMPORALLY_UNDETERMINED].
Respond in valid JSON format:
{{"verdict": "<VERDICT>", "rationale": "<EXPLANATION>"}}"""


def format_retrieved_excerpts(results: List[VectorSearchResult]) -> str:
    """Format top-k retrieved chunks into standard prompt excerpts."""
    if not results:
        return "[No evidence excerpts retrieved]"

    excerpts: List[str] = []
    for idx, res in enumerate(results, 1):
        source_id = res.metadata.get("source_id") or res.source_file or "unknown_source"
        text_content = res.text.strip()
        excerpts.append(f"[Retrieved Excerpt {idx}] (Source: {source_id})\n{text_content}")

    return "\n\n".join(excerpts)


def format_b6_prompt(
    scheme: str,
    reference_date: Optional[str],
    claim_text: str,
    results: List[VectorSearchResult],
) -> str:
    """Format the B6 standard RAG prompt with retrieved excerpts."""
    ref_date_str = reference_date if reference_date else "Not specified"
    excerpts_text = format_retrieved_excerpts(results)
    return B6_PROMPT_TEMPLATE.format(
        retrieved_excerpts=excerpts_text,
        claim_text=claim_text.strip(),
        scheme=scheme,
        reference_date=ref_date_str,
    )


def compute_prompt_fingerprint(prompt: str) -> str:
    """Compute SHA-256 fingerprint of the prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def evaluate_single_claim_rag(
    case: Dict[str, Any],
    vector_store: VectorStore,
    embedder: Any,
    llm_client: OllamaClient,
    split: str = "DEV",
) -> ComparativeEvaluationRecord:
    """Evaluate a single claim using standard unfiltered RAG."""
    case_id = case.get("case_id", "UNKNOWN")
    scheme = case.get("scheme", "UNKNOWN")
    reference_date = case.get("reference_date")
    claim_text = case.get("claim_text", "")
    gold_verdict = case.get("gold_verdict") or case.get("verdict") or case.get("expected_category")

    # Safety assertion: forbid TEST split access
    if "test" in str(split).lower():
        raise PermissionError(f"TEST split evaluation is strictly forbidden during Phase 10! Got split='{split}'")

    start_time = time.perf_counter()

    # 1. Unfiltered dense query embedding
    query_str = f"query: {claim_text.strip()}"
    query_vector = embedder.embed_texts([query_str])[0]

    # 2. Pure dense retrieval (top-3, no scheme/temporal filtering)
    search_results = vector_store.search(query_vector, top_k=TOP_K_EVIDENCE)
    
    # Fail-fast validation against empty retrieval
    if len(search_results) == 0:
        raise RuntimeError(f"FATAL: VectorStore returned 0 chunks for case {case_id}! Vector store must be populated.")
    for idx, res in enumerate(search_results):
        if not res.text or not res.text.strip():
            raise RuntimeError(f"FATAL: Empty excerpt text in search result {idx} for case {case_id}!")

    retrieved_ids = [res.chunk_id for res in search_results]
    retrieval_scores = [float(res.score) for res in search_results]
    retrieved_sources = [res.metadata.get("source_id") or res.source_file or "unknown_source" for res in search_results]

    # 3. Format standard RAG prompt
    prompt = format_b6_prompt(scheme, reference_date, claim_text, search_results)
    prompt_fp = compute_prompt_fingerprint(prompt)

    # 4. Generate LLM verdict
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
        model_configuration_fingerprint=f"ollama_{MODEL_NAME}_top3_dense",
        raw_response=raw_response,
        retrieved_evidence_ids=retrieved_ids,
        retrieval_scores=retrieval_scores,
        processing_time_ms=elapsed_ms,
        error_message=error_msg,
        retrieval_query=query_str,
        retrieved_sources=retrieved_sources,
        cache_status="CACHED" if elapsed_ms < 50.0 else "LIVE",
    )


def validate_b6_determinism() -> bool:
    """Validate B6 prompt formatting, excerpt assembling, and parsing on synthetic fixture data."""
    logger.info("Running deterministic validation for B6 Standard RAG...")

    # Mock search results
    mock_results = [
        VectorSearchResult(
            chunk_id="chunk-001",
            text="PM-KISAN provides income support of Rs 6,000 per year in three installments.",
            score=0.8845,
            source_file="guidelines/pm_kisan.pdf",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
            metadata={"source_id": "SRC-PMKISAN-001"},
        ),
        VectorSearchResult(
            chunk_id="chunk-002",
            text="Eligible farmer families are verified through State Governments.",
            score=0.8120,
            source_file="guidelines/pm_kisan.pdf",
            file_type="pdf",
            start_page=2,
            end_page=2,
            chunk_index=1,
            metadata={"source_id": "SRC-PMKISAN-001"},
        ),
        VectorSearchResult(
            chunk_id="chunk-003",
            text="Aadhaar authentication is mandatory for receiving benefits under PM-KISAN.",
            score=0.7950,
            source_file="guidelines/pm_kisan.pdf",
            file_type="pdf",
            start_page=3,
            end_page=3,
            chunk_index=2,
            metadata={"source_id": "SRC-PMKISAN-001"},
        ),
    ]

    prompt = format_b6_prompt(
        scheme="PM-KISAN",
        reference_date="2023-01-01",
        claim_text="Farmers receive ₹6,000 annually under PM-KISAN.",
        results=mock_results,
    )

    assert "[Retrieved Excerpt 1] (Source: SRC-PMKISAN-001)" in prompt
    assert "[Retrieved Excerpt 2] (Source: SRC-PMKISAN-001)" in prompt
    assert "[Retrieved Excerpt 3] (Source: SRC-PMKISAN-001)" in prompt
    assert "Farmers receive ₹6,000 annually under PM-KISAN." in prompt
    assert "PM-KISAN" in prompt
    assert "2023-01-01" in prompt
    assert "Select exactly one verdict from:" in prompt

    # Verify parsing
    mock_resp = '{"verdict": "SUPPORTED", "rationale": "Directly confirmed by excerpt 1."}'
    v, _, s = parse_llm_verdict_response(mock_resp)
    assert v == "SUPPORTED" and s == "SUCCESS"

    # Verify persisted vector store loading & integrity without live LLM calls
    vs = VectorStore.from_persisted(DEFAULT_VECTOR_STORE_DIR, dimension=384, expected_model="intfloat/multilingual-e5-small")
    assert vs.size == 1114, f"Expected 1114 chunks, got {vs.size}"
    assert len(vs._chunks) == 1114, f"Expected 1114 chunk metadata objects, got {len(vs._chunks)}"
    assert vs.dimension == 384, f"Expected dimension 384, got {vs.dimension}"

    # Verify top-3 retrieval with synthetic vector
    synthetic_query = np.zeros(384, dtype=np.float32)
    synthetic_query[0] = 1.0
    syn_results = vs.search(synthetic_query, top_k=TOP_K_EVIDENCE)
    assert len(syn_results) == TOP_K_EVIDENCE, f"Expected {TOP_K_EVIDENCE} results, got {len(syn_results)}"
    for r in syn_results:
        assert len(r.text.strip()) > 0, "Empty chunk text retrieved!"

    logger.info("B6 deterministic validation passed successfully (VectorStore 1,114 chunks verified, 0 live LLM calls made).")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 10 B6 Standard RAG Baseline Runner")
    parser.add_argument("--validate-only", action="store_true", default=True, help="Run validation only without calling LLM")
    parser.add_argument("--execute", action="store_true", help="Execute full DEV evaluation (Phase 10.4.1 corrected B6)")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.execute:
        logger.warning("Executing corrected B6 Standard RAG on canonical DEV benchmark...")
        from verity.ingestion.embedder import get_embedding_model

        dev_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
        with open(dev_path, "r", encoding="utf-8") as f:
            dev_cases = [json.loads(line) for line in f if line.strip() and json.loads(line).get("split") == "DEV"]

        logger.info("Loading persisted VectorStore from %s...", DEFAULT_VECTOR_STORE_DIR)
        vector_store = VectorStore.from_persisted(
            DEFAULT_VECTOR_STORE_DIR,
            dimension=384,
            expected_model="intfloat/multilingual-e5-small",
        )

        # Fail-fast validation
        if vector_store.size <= 0:
            raise RuntimeError(f"FATAL: Loaded VectorStore is empty (size={vector_store.size})!")
        if vector_store.size != 1114:
            raise RuntimeError(f"FATAL: Expected exactly 1114 chunks, got {vector_store.size}!")
        if len(vector_store._chunks) != vector_store.size:
            raise RuntimeError(f"FATAL: Mismatch between chunk metadata count ({len(vector_store._chunks)}) and FAISS index size ({vector_store.size})!")
        if vector_store.dimension != 384:
            raise RuntimeError(f"FATAL: Incompatible embedding dimension: expected 384, got {vector_store.dimension}!")
        logger.info("VectorStore validated: size=%d, dim=%d, model=%s", vector_store.size, vector_store.dimension, vector_store.manifest_embedding_model)

        embedder = get_embedding_model()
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
            rec = evaluate_single_claim_rag(case, vector_store, embedder, client, split="DEV")
            records.append(rec)

        out_path = PROJECT_ROOT / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

        # Also write manifest
        manifest_data = {
            "baseline_id": BASELINE_ID,
            "baseline_name": BASELINE_NAME,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_cases": len(records),
            "output_file": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "output_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "model_name": MODEL_NAME,
            "top_k_evidence": TOP_K_EVIDENCE,
            "cache_dir": str(DEFAULT_CACHE_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "vector_store_dir": str(DEFAULT_VECTOR_STORE_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "vector_store_chunks": vector_store.size,
            "vector_store_dim": vector_store.dimension,
            "prompt_template_sha256": hashlib.sha256(B6_PROMPT_TEMPLATE.encode("utf-8")).hexdigest(),
        }
        man_path = out_path.with_suffix(".manifest.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        logger.info("Wrote %d B6 records to %s and manifest to %s", len(records), out_path, man_path)
    else:
        validate_b6_determinism()
