"""scripts/run_step_10_5_4_k1_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.5.4: Controlled Corpus Expansion Experiment (K1 — C5 Knowledge Corpus).

Executes the exact frozen C4 verification architecture (Qwen3-4B, dense FAISS
top-3 evidence budget, OPT-2 disabled, OPT-3 disabled) over the expanded C5
knowledge corpus (`data/vector_store_c5/`) using an isolated cache namespace
(`cache/ollama_k1`).

Zero TEST split access: DEV split only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"

import psutil

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
get_settings.cache_clear()

from verity.claims.matcher import ClaimEvidenceMatcher
from verity.evaluation.eval_runner import EvaluationRunConfig, EvaluationRunner, SplitType
from verity.ingestion.embedder import EmbeddingModel
from verity.llm.ollama_client import OllamaClient
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorStore
from verity.services.verification_service import VerificationService
from verity.verification.contradiction import ContradictionAnalyzer
from verity.verification.final_decision import DecisionConfig, EvidenceAwareDecisionEngine
from verity.verification.temporal import TemporalValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_k1_service(cache_dir: Path) -> VerificationService:
    """Construct VerificationService wired to C5 vector store and isolated K1 cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    vs_c5 = VectorStore(dimension=384)
    vs_c5.load(PROJECT_ROOT / "data" / "vector_store_c5")
    embedder = EmbeddingModel(
        model_name="intfloat/multilingual-e5-small",
        batch_size=16,
        normalize_embeddings=True,
        device="cpu",
    )
    client = OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        cache_dir=cache_dir,
    )
    matcher = ClaimEvidenceMatcher(llm_client=client, compact_schema=True)
    retriever = EvidenceRetriever(
        vector_store=vs_c5,
        embedder=embedder,
        default_top_k=3,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_runtime_scheme_alias_normalization=True,
        enable_bm25_hybrid_retrieval=False,
    )
    decision_engine = EvidenceAwareDecisionEngine(
        config=DecisionConfig(
            enable_exclusion_precedence=True,
            enable_evidence_grounded_contradiction_gating=False,
            enable_calibrated_multiclause_aggregation=False,
        )
    )
    contradiction_analyzer = ContradictionAnalyzer(
        enable_phase_aware_contradiction_handling=True,
    )
    temporal_validator = TemporalValidator(
        enable_runtime_canonical_metadata_fallback=True,
        simulate_temporal_metadata_loss=False,
    )
    return VerificationService(
        llm_client=client,
        embedder=embedder,
        vector_store=vs_c5,
        evidence_retriever=retriever,
        claim_matcher=matcher,
        decision_engine=decision_engine,
        contradiction_analyzer=contradiction_analyzer,
        temporal_validator=temporal_validator,
    )


def run_smoke_test() -> None:
    logger.info("Running K1 C5 synthetic smoke test...")
    vm_before = psutil.virtual_memory()
    service = build_k1_service(PROJECT_ROOT / "cache" / "ollama_k1_smoke")
    t0 = time.perf_counter()
    resp = service.verify_answer(
        answer="Under Ayushman Bharat PM-JAY, beneficiaries can avail cashless hospitalization up to Rs. 5 lakh per family per year.",
        scheme="Ayushman Bharat PM-JAY",
        reference_date="2024-10-01",
    )
    elapsed = time.perf_counter() - t0
    vm_after = psutil.virtual_memory()
    logger.info(
        "Smoke test passed in %.2fs! Decision=%s, Claims=%d, RAM avail=%.2f GB -> %.2f GB",
        elapsed,
        resp.overall_decision.category if resp.overall_decision else "N/A",
        len(resp.claims),
        vm_before.available / (1024**3),
        vm_after.available / (1024**3),
    )


def run_full_k1(resume: bool = True) -> None:
    out_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_4_K1_c5_corpus.jsonl"
    if not resume and out_path.exists():
        out_path.unlink()

    cache_dir = PROJECT_ROOT / "cache" / "ollama_k1"
    service = build_k1_service(cache_dir)

    cfg = EvaluationRunConfig(
        dataset_path=PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl",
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
        enable_bm25_hybrid_retrieval=False,
        enable_evidence_grounded_contradiction_gating=False,
        enable_calibrated_multiclause_aggregation=False,
        resume=resume,
    )

    vm_start = psutil.virtual_memory()
    runner = EvaluationRunner(service=service, config=cfg)
    t0 = time.perf_counter()
    manifest = runner.run_evaluation()
    elapsed = time.perf_counter() - t0
    vm_end = psutil.virtual_memory()

    manifest_dict = manifest.model_dump() if hasattr(manifest, "model_dump") else json.loads(manifest.json())
    manifest_dict["arm_id"] = "K1"
    manifest_dict["arm_name"] = "Expanded Knowledge Candidate (C5 Corpus)"
    manifest_dict["corpus_version"] = "C5"
    manifest_dict["cache_namespace"] = "cache/ollama_k1"
    manifest_dict["elapsed_seconds"] = round(elapsed, 2)
    manifest_dict["output_file_sha256"] = sha256_file(out_path)

    with open(out_path.with_suffix(".manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_dict, f, indent=2, default=str)

    # Save resource usage report
    resource_usage = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arm_id": "K1",
        "total_runtime_seconds": round(elapsed, 2),
        "total_cases": manifest.total_cases_executed,
        "successful_cases": manifest.successful_cases,
        "failed_cases": manifest.failed_cases,
        "ram_available_start_gb": round(vm_start.available / (1024**3), 2),
        "ram_available_end_gb": round(vm_end.available / (1024**3), 2),
        "ram_used_start_gb": round(vm_start.used / (1024**3), 2),
        "ram_used_end_gb": round(vm_end.used / (1024**3), 2),
        "cache_namespace": "cache/ollama_k1",
        "cache_files_count": len(list(cache_dir.glob("*.json"))),
    }
    res_path = PROJECT_ROOT / "research" / "reports" / "step_10_5_4_resource_usage.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(resource_usage, f, indent=2)

    logger.info("K1 complete in %.2fs! Output: %s", elapsed, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    if args.full:
        run_full_k1(resume=not args.no_resume)
