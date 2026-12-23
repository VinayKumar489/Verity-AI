"""scripts/run_step_10_6_llm_systems.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.6: Sequential, memory-efficient, checkpointed TEST evaluation for:
  - B5: Standalone Qwen3-4B (cache/comparative_b5_test)
  - B6: Corrected Standard Dense RAG on C4 (decoupled retrieval -> generation, cache/comparative_b6_test)
  - B7: Frozen Verity AI C4 (3-phase decoupled C1+C2 -> C3 -> C4..D8, cache/comparative_b7_test)

Common timeout policy: 480.0s, max_retries=0, temperature=0.0, max_output_tokens=4096.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
get_settings.cache_clear()

from scripts.comparative_utils import parse_llm_verdict_response
from scripts.run_standalone_llm_baseline import compute_prompt_fingerprint, format_b5_prompt
from scripts.run_standard_rag_baseline import B6_PROMPT_TEMPLATE
from scripts.run_step_10_5_4_2_decoupled import run_phase1, run_phase3, unload_ollama_model
from verity.claims.extractor import ExtractedClaim
from verity.ingestion.embedder import EmbeddingModel
from verity.llm.ollama_client import OllamaClient
from verity.retrieval.retriever import EvidenceRetriever
from verity.retrieval.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"
WORK_DIR = PROJECT_ROOT / "data" / "evaluation" / "test_work_10_6"
WORK_DIR.mkdir(parents=True, exist_ok=True)


def load_test_cases() -> list[dict[str, Any]]:
    ds = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    rows = [json.loads(l) for l in open(ds, "r", encoding="utf-8") if l.strip()]
    test_rows = [r for r in rows if r.get("split") == "TEST"]
    assert len(test_rows) == 100, f"Expected 100 TEST rows, got {len(test_rows)}"
    return test_rows


def run_b5_test() -> None:
    logger.info("=== B5: STANDALONE QWEN3-4B TEST EVALUATION ===")
    cases = load_test_cases()
    out_path = RESULTS_DIR / "eval_test_step_10_6_B5_standalone_qwen3.jsonl"
    cache_dir = PROJECT_ROOT / "cache" / "comparative_b5_test"
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        cache_dir=cache_dir,
        timeout=480.0,
        max_retries=0,
        temperature=0.0,
        max_output_tokens=4096,
    )

    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for l in open(out_path, "r", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("execution_status") == "SUCCESS":
                    existing[r["case_id"]] = r

    for idx, c in enumerate(cases, 1):
        cid = c["case_id"]
        if cid in existing:
            continue
        prompt = format_b5_prompt(c["scheme"], c.get("reference_date"), c["claim_text"])
        pfp = compute_prompt_fingerprint(prompt)
        t0 = time.perf_counter()
        try:
            resp = client.generate(prompt=prompt, json_mode=True)
            raw_txt = resp.get("text", json.dumps(resp)) if isinstance(resp, dict) else str(resp)
            verdict, rationale, p_status = parse_llm_verdict_response(raw_txt)
            exec_status = "SUCCESS" if p_status in ("SUCCESS", "OK", "REGEX_FALLBACK") else "PARSE_ERROR"
        except Exception as exc:
            raw_txt = ""
            verdict = "EXECUTION_ERROR"
            rationale = str(exc)
            exec_status = "FAILED"
        dur_ms = (time.perf_counter() - t0) * 1000.0
        existing[cid] = {
            "baseline_id": "B5",
            "baseline_name": "Standalone Qwen3-4B",
            "case_id": cid,
            "split": "TEST",
            "scheme": c["scheme"],
            "reference_date": c.get("reference_date"),
            "input_claim": c["claim_text"],
            "gold_verdict": c["expected_category"],
            "predicted_verdict": verdict,
            "rationale": rationale,
            "raw_response": raw_txt,
            "prompt_fingerprint": pfp,
            "execution_status": exec_status,
            "processing_time_ms": round(dur_ms, 2),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            for k in [x["case_id"] for x in cases if x["case_id"] in existing]:
                f.write(json.dumps(existing[k]) + "\n")
        if idx % 10 == 0 or idx == len(cases):
            logger.info("B5 progress: %d/100 (last=%s, %.1fs)", idx, verdict, dur_ms / 1000.0)

    unload_ollama_model()


def run_b6_retrieval_only() -> None:
    logger.info("=== B6 STAGE 1: DENSE C4 RETRIEVAL ONLY (100 TEST claims) ===")
    cases = load_test_cases()
    vs = VectorStore(dimension=384)
    vs.load(PROJECT_ROOT / "data" / "vector_store")
    assert vs.size == 1114, f"Expected 1114 C4 chunks, got {vs.size}"
    embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small", batch_size=16, normalize_embeddings=True, device="cpu")

    out_ret = WORK_DIR / "b6_retrieval.jsonl"
    with open(out_ret, "w", encoding="utf-8") as f:
        for c in cases:
            t0 = time.perf_counter()
            q_vec = embedder.embed_query(c["claim_text"])
            res = vs.search(q_vec, top_k=3)
            assert len(res) > 0, f"Empty B6 retrieval for {c['case_id']}"
            excerpts = []
            for idx_r, r in enumerate(res, 1):
                sid = r.metadata.get("source_id") or r.source_file or "unknown_source"
                excerpts.append(f"[Retrieved Excerpt {idx_r}] (Source: {sid})\n{r.text.strip()}")
            rec = {
                "case_id": c["case_id"],
                "retrieved_excerpts_text": "\n\n".join(excerpts),
                "retrieved_chunk_ids": [r.chunk_id for r in res],
                "retrieved_source_ids": [r.metadata.get("source_id") for r in res],
                "retrieval_scores": [float(r.score) for r in res],
                "retrieval_duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            f.write(json.dumps(rec) + "\n")
    logger.info("B6 retrieval complete for 100 TEST claims!")


def run_b6_test() -> None:
    logger.info("=== B6: CORRECTED STANDARD DENSE RAG TEST EVALUATION ===")
    ret_file = WORK_DIR / "b6_retrieval.jsonl"
    if not ret_file.exists():
        subprocess.run([sys.executable, __file__, "--b6-retrieval-only"], check=True)
    ret_map = {r["case_id"]: r for r in (json.loads(l) for l in open(ret_file, "r", encoding="utf-8") if l.strip())}
    cases = load_test_cases()

    out_path = RESULTS_DIR / "eval_test_step_10_6_B6_standard_rag.jsonl"
    cache_dir = PROJECT_ROOT / "cache" / "comparative_b6_test"
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(
        model="qwen3:4b-instruct-2507-q4_K_M",
        cache_dir=cache_dir,
        timeout=480.0,
        max_retries=0,
        temperature=0.0,
        max_output_tokens=4096,
    )

    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for l in open(out_path, "r", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("execution_status") == "SUCCESS":
                    existing[r["case_id"]] = r

    for idx, c in enumerate(cases, 1):
        cid = c["case_id"]
        if cid in existing:
            continue
        rr = ret_map[cid]
        prompt = B6_PROMPT_TEMPLATE.format(
            retrieved_excerpts=rr["retrieved_excerpts_text"],
            claim_text=c["claim_text"].strip(),
            scheme=c["scheme"],
            reference_date=c.get("reference_date") or "Not specified",
        )
        pfp = compute_prompt_fingerprint(prompt)
        t0 = time.perf_counter()
        try:
            resp = client.generate(prompt=prompt, json_mode=True)
            raw_txt = resp.get("text", json.dumps(resp)) if isinstance(resp, dict) else str(resp)
            verdict, rationale, p_status = parse_llm_verdict_response(raw_txt)
            exec_status = "SUCCESS" if p_status in ("SUCCESS", "OK", "REGEX_FALLBACK") else "PARSE_ERROR"
        except Exception as exc:
            raw_txt = ""
            verdict = "EXECUTION_ERROR"
            rationale = str(exc)
            exec_status = "FAILED"
        dur_ms = (time.perf_counter() - t0) * 1000.0
        existing[cid] = {
            "baseline_id": "B6",
            "baseline_name": "Standard RAG (C4)",
            "case_id": cid,
            "split": "TEST",
            "scheme": c["scheme"],
            "reference_date": c.get("reference_date"),
            "input_claim": c["claim_text"],
            "gold_verdict": c["expected_category"],
            "predicted_verdict": verdict,
            "rationale": rationale,
            "raw_response": raw_txt,
            "prompt_fingerprint": pfp,
            "retrieved_chunk_ids": rr["retrieved_chunk_ids"],
            "retrieved_source_ids": rr["retrieved_source_ids"],
            "retrieval_scores": rr["retrieval_scores"],
            "retrieval_duration_ms": rr["retrieval_duration_ms"],
            "execution_status": exec_status,
            "processing_time_ms": round(dur_ms, 2),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            for k in [x["case_id"] for x in cases if x["case_id"] in existing]:
                f.write(json.dumps(existing[k]) + "\n")
        if idx % 10 == 0 or idx == len(cases):
            logger.info("B6 progress: %d/100 (last=%s, %.1fs)", idx, verdict, dur_ms / 1000.0)

    unload_ollama_model()


def run_b7_phase2_c4() -> None:
    logger.info("=== B7 PHASE 2: C3 C4 RETRIEVAL ONLY (100 TEST claims) ===")
    p1_file = WORK_DIR / "b7_phase1.jsonl"
    p2_file = WORK_DIR / "b7_phase2.jsonl"
    vs_c4 = VectorStore(dimension=384)
    vs_c4.load(PROJECT_ROOT / "data" / "vector_store")
    assert vs_c4.size == 1114, f"Expected 1114 C4 chunks, got {vs_c4.size}"
    embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small", batch_size=16, normalize_embeddings=True, device="cpu")
    retriever = EvidenceRetriever(
        vector_store=vs_c4,
        embedder=embedder,
        default_top_k=3,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_runtime_scheme_alias_normalization=True,
        enable_bm25_hybrid_retrieval=False,
    )

    p1_rows = [json.loads(l) for l in open(p1_file, "r", encoding="utf-8") if l.strip()]
    with open(p2_file, "w", encoding="utf-8") as f:
        for row in p1_rows:
            ev_by_claim = {}
            tc0 = time.perf_counter()
            for cl in row.get("extracted_claims", []):
                ec = ExtractedClaim(**cl)
                ev_list = retriever.retrieve_evidence(claim=ec, scheme=row["scheme"], reference_date=row["reference_date"])
                ev_by_claim[ec.claim_id] = [
                    {
                        "evidence_id": e.evidence_id, "claim_id": e.claim_id, "chunk_id": e.chunk_id,
                        "evidence_text": e.evidence_text, "similarity_score": float(e.similarity_score),
                        "source_id": e.source_id, "scheme": e.scheme, "doc_title": e.doc_title,
                        "source_url": e.source_url, "published_date": e.published_date,
                        "effective_date": e.effective_date, "version_label": e.version_label,
                        "authority_tier": e.authority_tier, "start_page": e.start_page,
                        "end_page": e.end_page, "source_file": e.source_file, "metadata": e.metadata,
                    }
                    for e in ev_list
                ]
            f.write(json.dumps({
                "case_id": row["case_id"],
                "retrieval_duration_s": round(time.perf_counter() - tc0, 3),
                "evidence_by_claim": ev_by_claim,
            }) + "\n")
    logger.info("B7 Phase 2 C4 retrieval complete!")


def run_b7_test() -> None:
    logger.info("=== B7: FROZEN VERITY AI C4 TEST EVALUATION (3-PHASE DECOUPLED) ===")
    cases = [
        {
            "case_id": r["case_id"], "scheme": r["scheme"], "claim_text": r["claim_text"],
            "reference_date": r.get("reference_date"), "expected_category": r["expected_category"],
            "retrieval_scheme": r["scheme"],
        }
        for r in load_test_cases()
    ]
    p1_file = WORK_DIR / "b7_phase1.jsonl"
    p2_file = WORK_DIR / "b7_phase2.jsonl"
    out_path = RESULTS_DIR / "eval_test_step_10_6_B7_verity_ai.jsonl"
    cache_dir = PROJECT_ROOT / "cache" / "comparative_b7_test"
    cache_dir.mkdir(parents=True, exist_ok=True)

    run_phase1(cases, p1_file, cache_dir, timeout=480.0)
    if not p2_file.exists():
        subprocess.run([sys.executable, __file__, "--b7-phase2-only"], check=True)
    run_phase3(p1_file, p2_file, out_path, cache_dir, timeout=480.0)
    unload_ollama_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--b5", action="store_true")
    parser.add_argument("--b6-retrieval-only", action="store_true")
    parser.add_argument("--b6", action="store_true")
    parser.add_argument("--b7-phase2-only", action="store_true")
    parser.add_argument("--b7", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.b6_retrieval_only:
        run_b6_retrieval_only()
    if args.b7_phase2_only:
        run_b7_phase2_c4()
    if args.b5 or args.all:
        run_b5_test()
    if args.b6 or args.all:
        run_b6_test()
    if args.b7 or args.all:
        run_b7_test()
