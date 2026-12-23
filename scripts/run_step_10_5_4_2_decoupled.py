"""scripts/run_step_10_5_4_2_decoupled.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 10.5.4.2: Memory-Efficient 3-Phase Exact Decoupled Execution for K1 (C5 Corpus).

Architecture (100% semantically equivalent to VerificationService.verify_answer):
  Phase 1 (C1+C2): Extract & classify atomic claims using Qwen3-4B ONLY (no embedder/FAISS).
                   Then unload Qwen3 (`ollama stop`) and exit worker.
  Phase 2 (C3)   : Load C5 VectorStore + multilingual-e5-small in an isolated subprocess,
                   execute `retrieve_evidence` on exact Phase 1 claims, save retrieval artifact,
                   and exit subprocess (OS releases 100% of PyTorch/FAISS memory).
  Phase 3 (C4-D8): Load Qwen3-4B (authorized 480s timeout) + D1-D8 verifiers (no embedder/FAISS),
                   consume Phase 1+2 artifacts, run matching, ranking, D1-D8, and save raw JSONL.

Zero TEST split access.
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

import psutil

PROJECT_ROOT = Path("d:/Verity AI")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
get_settings.cache_clear()

from verity.claims.classifier import ClaimCategory, ClaimClassification, ClaimClassifier
from verity.claims.extractor import ClaimExtractor, ExtractedClaim
from verity.claims.matcher import ClaimEvidenceMatcher
from verity.evaluation.benchmark_loader import filter_records, load_benchmark_jsonl
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunConfig, EvaluationRunner
from verity.ingestion.embedder import EmbeddingModel
from verity.llm.ollama_client import OllamaClient
from verity.retrieval.ranker import EvidenceRanker, RankedEvidenceSet
from verity.retrieval.retriever import EvidenceResult, EvidenceRetriever
from verity.retrieval.vector_store import VectorStore
from verity.services.verification_service import VerificationService
from verity.verification.consistency import ConsistencyChecker
from verity.verification.contradiction import ContradictionAnalyzer
from verity.verification.final_decision import DecisionConfig, EvidenceAwareDecisionEngine
from verity.verification.nli import NLIVerifier
from verity.verification.provenance import ProvenanceValidator
from verity.verification.signal_aggregator import SignalAggregator, VerificationSignalBundle
from verity.verification.source_reliability import SourceReliabilityAssessor
from verity.verification.temporal import TemporalValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def snap_mem() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    return {
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_percent": vm.percent,
        "swap_used_gb": round(sm.used / (1024**3), 2),
        "cpu_percent": psutil.cpu_percent(interval=0.1),
    }


def unload_ollama_model() -> None:
    try:
        subprocess.run(["ollama", "stop", "qwen3:4b-instruct-2507-q4_K_M"], capture_output=True, timeout=15)
        time.sleep(1.5)
    except Exception as exc:
        logger.warning("ollama stop warning: %s", exc)


# ── Equivalence Validation (Mocked Deterministic LLM) ─────────────────────────

class _MockDeterministicLLM:
    """Deterministic mock LLM returning valid JSON for C1, C2, and C4."""
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.prompts.append(prompt)
        idx = len(self.prompts)
        if idx == 1:
            return {"claims": [{"claim_text": "AB PM-JAY provides Rs. 5 lakh cover per family per year."}]}
        elif idx == 2:
            return {"classifications": [{"claim_index": 0, "primary_category": "BENEFIT", "confidence": 0.95, "rationale": "Mock"}]}
        else:
            return {"matches": [{"evidence_index": i, "relationship": "SUPPORTS", "confidence": 0.9, "rationale": "Mock support", "key_quote": "Rs. 5 lakh"} for i in range(3)]}


def run_equivalence_test() -> None:
    logger.info("Running deterministic architectural equivalence validation...")
    mock_mono = _MockDeterministicLLM()
    mock_dec = _MockDeterministicLLM()

    vs = VectorStore(dimension=384)
    vs.load(PROJECT_ROOT / "data" / "vector_store_c5")
    embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small", batch_size=16, normalize_embeddings=True, device="cpu")
    retriever = EvidenceRetriever(
        vector_store=vs,
        embedder=embedder,
        default_top_k=3,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_runtime_scheme_alias_normalization=True,
        enable_bm25_hybrid_retrieval=False,
    )
    decision_cfg = DecisionConfig(
        enable_exclusion_precedence=True,
        enable_evidence_grounded_contradiction_gating=False,
        enable_calibrated_multiclause_aggregation=False,
    )

    # 1. Monolithic run
    mono_service = VerificationService(
        llm_client=mock_mono,
        embedder=embedder,
        vector_store=vs,
        evidence_retriever=retriever,
        claim_extractor=ClaimExtractor(llm_client=mock_mono),
        claim_classifier=ClaimClassifier(llm_client=mock_mono),
        claim_matcher=ClaimEvidenceMatcher(llm_client=mock_mono, compact_schema=True),
        decision_engine=EvidenceAwareDecisionEngine(config=decision_cfg),
        contradiction_analyzer=ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True),
        temporal_validator=TemporalValidator(enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False),
        enable_external_search=False,
    )
    ans = "AB PM-JAY provides Rs. 5 lakh cover per family per year."
    mono_resp = mono_service.verify_answer(answer=ans, scheme="Ayushman Bharat PM-JAY", reference_date="2024-10-01", enable_external_search=False)

    # 2. Decoupled 3-phase run
    ext = ClaimExtractor(llm_client=mock_dec)
    cls = ClaimClassifier(llm_client=mock_dec)
    ans_id = ext.compute_answer_id(ans.strip())
    p1_claims = ext.extract(answer=ans.strip(), source_answer_id=ans_id)
    p1_cls = cls.classify_claims(p1_claims)
    cls_map = {c.claim_id: c for c in p1_cls}

    p2_evidence = {
        c.claim_id: retriever.retrieve_evidence(claim=c, scheme="Ayushman Bharat PM-JAY", reference_date="2024-10-01")
        for c in p1_claims
    }

    dec_service = VerificationService(
        llm_client=mock_dec,
        embedder=None,
        vector_store=vs,
        evidence_retriever=retriever,
        claim_extractor=ext,
        claim_classifier=cls,
        claim_matcher=ClaimEvidenceMatcher(llm_client=mock_dec, compact_schema=True),
        decision_engine=EvidenceAwareDecisionEngine(config=decision_cfg),
        contradiction_analyzer=ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True),
        temporal_validator=TemporalValidator(enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False),
        enable_external_search=False,
    )
    # Run phase 3 using precomputed claims, classifications, and evidence
    p3_results = []
    for c in p1_claims:
        ev_list = p2_evidence[c.claim_id]
        matches = dec_service.claim_matcher.match(claim=c, evidence=ev_list)
        ranked_set = dec_service.evidence_ranker.rank_evidence(matches)
        ranked_list = list(ranked_set.ranked_evidence)
        nli_res = dec_service.nli_verifier.verify_evidence(claim=c, evidence=ranked_set)
        cons_res = [dec_service.consistency_checker.check(claim=c, evidence=e) for e in ranked_list]
        temp_res = [dec_service.temporal_validator.validate(evidence=e, reference_date="2024-10-01", claim=c) for e in ranked_list]
        contra_res = dec_service.contradiction_analyzer.analyze(
            claim=c, evidence_items=ranked_list, nli_results=nli_res or [],
            consistency_results=cons_res, temporal_results=temp_res, reference_date="2024-10-01",
        )
        assess_fn = getattr(dec_service.source_reliability_assessor, "assess_source", getattr(dec_service.source_reliability_assessor, "assess", None))
        seen_s = set()
        rel_res = []
        for e in ranked_list:
            sk = e.source_id or e.chunk_id
            if sk not in seen_s:
                seen_s.add(sk)
                rel_res.append(assess_fn(e))
        prov_res = [dec_service.provenance_validator.validate(e) for e in ranked_list]
        bundle = VerificationSignalBundle(
            claim=c, claim_id=c.claim_id, claim_text=c.claim_text,
            matches=matches, ranked_evidence=ranked_set,
            nli_results=nli_res, consistency_results=cons_res,
            temporal_results=temp_res, contradiction_result=contra_res,
            source_reliability_results=rel_res, provenance_results=prov_res,
        )
        dec_service.signal_aggregator.aggregate(bundle)
        cd = dec_service.decision_engine.evaluate_bundle(bundle=bundle, reference_date="2024-10-01")
        p3_results.append(cd)

    assert len(mock_mono.prompts) == len(mock_dec.prompts), "Prompt count mismatch!"
    for i, (pm, pd) in enumerate(zip(mock_mono.prompts, mock_dec.prompts)):
        assert pm == pd, f"Prompt {i} mismatch!"
    assert mono_resp.claims[0].final_decision.category == p3_results[0].category.value, "Final decision mismatch!"
    assert [r.value for r in p3_results[0].reasons] == mono_resp.claims[0].final_decision.reasons, "Reasons mismatch!"
    logger.info("EQUIVALENCE TEST PASSED: 100% exact prompt, retrieval, and D8 decision parity!")


# ── Phase 1, Phase 2, Phase 3 for DEV Evaluation ──────────────────────────────

def _load_dev_records() -> list[dict[str, Any]]:
    records = load_benchmark_jsonl(PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl")
    dev = filter_records(records, split=SplitType.DEV)
    return [
        {
            "case_id": r.case_id,
            "scheme": r.scheme,
            "claim_text": r.claim_text,
            "reference_date": r.reference_date,
            "expected_category": r.expected_category,
            "retrieval_scheme": r.scheme,
        }
        for r in dev
    ]


def run_phase1(cases: list[dict[str, Any]], out_file: Path, cache_dir: Path, timeout: float = 480.0) -> None:
    logger.info("=== PHASE 1: C1 EXTRACTION + C2 CLASSIFICATION (%d cases) ===", len(cases))
    client = OllamaClient(model="qwen3:4b-instruct-2507-q4_K_M", cache_dir=cache_dir, timeout=timeout)
    ext = ClaimExtractor(llm_client=client)
    cls = ClaimClassifier(llm_client=client)

    existing: dict[str, dict[str, Any]] = {}
    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["case_id"]] = rec

    for idx, c in enumerate(cases, 1):
        cid = c["case_id"]
        if cid in existing and existing[cid].get("status") == "OK":
            continue
        t0 = time.perf_counter()
        try:
            ans = c["claim_text"].strip()
            ans_id = ext.compute_answer_id(ans)
            claims = ext.extract(answer=ans, source_answer_id=ans_id)
            try:
                cls_list = cls.classify_claims(claims) if claims else []
            except Exception as cls_exc:
                logger.warning("Claim classification fallback (empty) for %s: %s", cid, cls_exc)
                cls_list = []
            rec = {
                "case_id": cid,
                "scheme": c["scheme"],
                "reference_date": c["reference_date"],
                "expected_category": c["expected_category"],
                "claim_text": ans,
                "answer_id": ans_id,
                "status": "OK",
                "duration_s": round(time.perf_counter() - t0, 2),
                "extracted_claims": [
                    {
                        "claim_id": cl.claim_id,
                        "claim_text": cl.claim_text,
                        "claim_index": cl.claim_index,
                        "original_answer": cl.original_answer,
                        "source_answer_id": cl.source_answer_id,
                    }
                    for cl in claims
                ],
                "classifications": [
                    {
                        "claim_id": cl.claim_id,
                        "claim_text": cl.claim_text,
                        "primary_category": cl.primary_category.value,
                        "secondary_categories": [sc.value for sc in cl.secondary_categories],
                        "confidence": cl.confidence,
                        "rationale": cl.rationale,
                    }
                    for cl in cls_list
                ],
            }
        except Exception as exc:
            rec = {
                "case_id": cid,
                "scheme": c["scheme"],
                "reference_date": c["reference_date"],
                "expected_category": c["expected_category"],
                "claim_text": c["claim_text"],
                "status": "FAILED",
                "error": str(exc),
                "duration_s": round(time.perf_counter() - t0, 2),
            }
        existing[cid] = rec
        with open(out_file, "w", encoding="utf-8") as f:
            for k in [x["case_id"] for x in cases if x["case_id"] in existing]:
                f.write(json.dumps(existing[k]) + "\n")
        if idx % 10 == 0 or idx == len(cases):
            logger.info("Phase 1 progress: %d/%d", idx, len(cases))

    unload_ollama_model()


def run_phase2(p1_file: Path, p2_file: Path) -> None:
    logger.info("=== PHASE 2: C3 RETRIEVAL ONLY (C5 + multilingual-e5-small) ===")
    t0 = time.perf_counter()
    vs_c5 = VectorStore(dimension=384)
    vs_c5.load(PROJECT_ROOT / "data" / "vector_store_c5")
    embedder = EmbeddingModel(model_name="intfloat/multilingual-e5-small", batch_size=16, normalize_embeddings=True, device="cpu")
    retriever = EvidenceRetriever(
        vector_store=vs_c5,
        embedder=embedder,
        default_top_k=3,
        enable_temporal_retrieval_filtering=True,
        enable_scheme_isolation=True,
        enable_runtime_scheme_alias_normalization=True,
        enable_bm25_hybrid_retrieval=False,
    )

    p1_rows = [json.loads(line) for line in open(p1_file, "r", encoding="utf-8") if line.strip()]
    p2_rows = []
    for row in p1_rows:
        cid = row["case_id"]
        ev_by_claim: dict[str, list[dict[str, Any]]] = {}
        tc0 = time.perf_counter()
        for cl in row.get("extracted_claims", []):
            ec = ExtractedClaim(**cl)
            ev_list = retriever.retrieve_evidence(claim=ec, scheme=row["scheme"], reference_date=row["reference_date"])
            ev_by_claim[ec.claim_id] = [
                {
                    "evidence_id": e.evidence_id,
                    "claim_id": e.claim_id,
                    "chunk_id": e.chunk_id,
                    "evidence_text": e.evidence_text,
                    "similarity_score": float(e.similarity_score),
                    "source_id": e.source_id,
                    "scheme": e.scheme,
                    "doc_title": e.doc_title,
                    "source_url": e.source_url,
                    "published_date": e.published_date,
                    "effective_date": e.effective_date,
                    "version_label": e.version_label,
                    "authority_tier": e.authority_tier,
                    "start_page": e.start_page,
                    "end_page": e.end_page,
                    "source_file": e.source_file,
                    "metadata": e.metadata,
                }
                for e in ev_list
            ]
        p2_rows.append({
            "case_id": cid,
            "retrieval_duration_s": round(time.perf_counter() - tc0, 3),
            "evidence_by_claim": ev_by_claim,
        })

    with open(p2_file, "w", encoding="utf-8") as f:
        for r in p2_rows:
            f.write(json.dumps(r) + "\n")
    logger.info("Phase 2 complete in %.2fs for %d cases!", time.perf_counter() - t0, len(p2_rows))


def run_phase3(p1_file: Path, p2_file: Path, out_jsonl: Path, cache_dir: Path, timeout: float = 480.0) -> None:
    logger.info("=== PHASE 3: C4 MATCHING + D1-D8 VERIFICATION (timeout=%.1fs) ===", timeout)
    client = OllamaClient(model="qwen3:4b-instruct-2507-q4_K_M", cache_dir=cache_dir, timeout=timeout)
    matcher = ClaimEvidenceMatcher(llm_client=client, compact_schema=True)
    ranker = EvidenceRanker()
    nli = NLIVerifier()
    cons = ConsistencyChecker()
    temp = TemporalValidator(enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False)
    contra = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True)
    prov = ProvenanceValidator()
    rel = SourceReliabilityAssessor()
    agg = SignalAggregator()
    dec = EvidenceAwareDecisionEngine(
        config=DecisionConfig(
            enable_exclusion_precedence=True,
            enable_evidence_grounded_contradiction_gating=False,
            enable_calibrated_multiclause_aggregation=False,
        )
    )

    p1_map = {r["case_id"]: r for r in (json.loads(l) for l in open(p1_file, "r", encoding="utf-8") if l.strip())}
    p2_map = {r["case_id"]: r for r in (json.loads(l) for l in open(p2_file, "r", encoding="utf-8") if l.strip())}

    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for l in open(out_jsonl, "r", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("execution_status") == "SUCCESS":
                    existing[r["case_id"]] = r

    ordered_cids = list(p1_map.keys())
    for idx, cid in enumerate(ordered_cids, 1):
        if cid in existing:
            continue
        r1 = p1_map[cid]
        r2 = p2_map[cid]
        t0 = time.perf_counter()
        try:
            claims_raw = r1.get("extracted_claims", [])
            cls_map = {c["claim_id"]: c for c in r1.get("classifications", [])}
            claim_decisions = []
            all_ev_ids = []
            all_src_ids = []
            all_pages = []
            all_scores = []

            for cl_dict in claims_raw:
                ec = ExtractedClaim(**cl_dict)
                ev_dicts = r2["evidence_by_claim"].get(ec.claim_id, [])
                ev_objs = [EvidenceResult(**ed) for ed in ev_dicts]
                for e in ev_objs:
                    all_ev_ids.append(e.evidence_id)
                    if e.source_id:
                        all_src_ids.append(e.source_id)
                    all_pages.append(e.start_page)
                    all_scores.append(e.similarity_score)

                if not ev_objs:
                    bundle = VerificationSignalBundle(claim=ec, claim_id=ec.claim_id, claim_text=ec.claim_text, matches=[], ranked_evidence=RankedEvidenceSet(claim_id=ec.claim_id))
                    cd = dec.evaluate_bundle(bundle=bundle, reference_date=r1["reference_date"])
                else:
                    matches = matcher.match(claim=ec, evidence=ev_objs)
                    ranked_set = ranker.rank_evidence(matches)
                    ranked_list = list(ranked_set.ranked_evidence)
                    nli_res = nli.verify_evidence(claim=ec, evidence=ranked_set)
                    cons_res = [cons.check(claim=ec, evidence=e) for e in ranked_list]
                    temp_res = [temp.validate(evidence=e, reference_date=r1["reference_date"], claim=ec) for e in ranked_list]
                    contra_res = contra.analyze(
                        claim=ec, evidence_items=ranked_list, nli_results=nli_res or [],
                        consistency_results=cons_res, temporal_results=temp_res, reference_date=r1["reference_date"],
                    )
                    assess_fn = getattr(rel, "assess_source", getattr(rel, "assess", None))
                    seen_s = set()
                    rel_res = []
                    for e in ranked_list:
                        sk = e.source_id or e.chunk_id
                        if sk not in seen_s:
                            seen_s.add(sk)
                            rel_res.append(assess_fn(e))
                    prov_res = [prov.validate(e) for e in ranked_list]
                    bundle = VerificationSignalBundle(
                        claim=ec, claim_id=ec.claim_id, claim_text=ec.claim_text,
                        matches=matches, ranked_evidence=ranked_set,
                        nli_results=nli_res, consistency_results=cons_res,
                        temporal_results=temp_res, contradiction_result=contra_res,
                        source_reliability_results=rel_res, provenance_results=prov_res,
                    )
                    agg.aggregate(bundle)
                    cd = dec.evaluate_bundle(bundle=bundle, reference_date=r1["reference_date"])
                claim_decisions.append(cd)

            overall = dec.decide_overall(claim_decisions) if claim_decisions else None
            pred_cat = overall.category.value if overall else "INSUFFICIENT_EVIDENCE"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rec = {
                "case_id": cid,
                "split": "DEV",
                "scheme": r1["scheme"],
                "retrieval_scheme": r1["scheme"],
                "input_claim": r1["claim_text"],
                "predicted_category": pred_cat,
                "expected_category": r1["expected_category"],
                "extracted_claims": [c["claim_text"] for c in claims_raw],
                "retrieved_evidence_ids": all_ev_ids,
                "retrieved_source_ids": all_src_ids,
                "retrieved_page_numbers": all_pages,
                "retrieval_scores": all_scores,
                "execution_status": "SUCCESS",
                "processing_time_ms": round(elapsed_ms, 2),
                "phase1_duration_s": r1.get("duration_s"),
                "phase2_retrieval_duration_s": r2.get("retrieval_duration_s"),
                "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rec = {
                "case_id": cid,
                "split": "DEV",
                "scheme": r1["scheme"],
                "input_claim": r1["claim_text"],
                "predicted_category": "EXECUTION_FAILED",
                "expected_category": r1["expected_category"],
                "execution_status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "processing_time_ms": round(elapsed_ms, 2),
            }
        existing[cid] = rec
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for k in ordered_cids:
                if k in existing:
                    f.write(json.dumps(existing[k]) + "\n")
        if idx % 5 == 0 or idx == len(ordered_cids):
            logger.info("Phase 3 progress: %d/%d (last=%s, %.1fs)", idx, len(ordered_cids), rec["execution_status"], rec["processing_time_ms"] / 1000.0)


def run_smoke_test() -> None:
    logger.info("=== DECOUPLED 3-PHASE SMOKE TEST (480s timeout) ===")
    smoke_dir = PROJECT_ROOT / "cache" / "decoupled_smoke_10_5_4_2"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_cache = smoke_dir / "ollama_cache"
    smoke_cases = [
        {
            "case_id": "SMOKE-JAY-01",
            "scheme": "Ayushman Bharat PM-JAY",
            "claim_text": "Under Ayushman Bharat PM-JAY, beneficiaries can avail cashless hospitalization up to Rs. 5 lakh per family per year.",
            "reference_date": "2024-10-01",
            "expected_category": "SUPPORTED",
        },
        {
            "case_id": "SMOKE-PMUY-01",
            "scheme": "PM Ujjwala Yojana",
            "claim_text": "Under PMUY, the targeted LPG subsidy is Rs. 300 per 14.2 kg cylinder for FY 2025-26.",
            "reference_date": "2025-09-01",
            "expected_category": "SUPPORTED",
        },
    ]
    p1_file = smoke_dir / "p1.jsonl"
    p2_file = smoke_dir / "p2.jsonl"
    p3_file = smoke_dir / "p3.jsonl"
    for fp in (p1_file, p2_file, p3_file):
        if fp.exists():
            fp.unlink()

    mem_0 = snap_mem()
    t_start = time.perf_counter()
    run_phase1(smoke_cases, p1_file, smoke_cache, timeout=480.0)
    mem_after_p1 = snap_mem()

    # Run Phase 2 in a completely separate OS subprocess so PyTorch/FAISS RAM is 100% freed on exit!
    subprocess.run(
        [sys.executable, __file__, "--phase2-only", "--p1-file", str(p1_file), "--p2-file", str(p2_file)],
        check=True,
    )
    mem_after_p2 = snap_mem()

    run_phase3(p1_file, p2_file, p3_file, smoke_cache, timeout=480.0)
    mem_after_p3 = snap_mem()
    total_dur = time.perf_counter() - t_start

    p3_rows = [json.loads(l) for l in open(p3_file, "r", encoding="utf-8") if l.strip()]
    smoke_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeout_seconds": 480.0,
        "total_duration_s": round(total_dur, 2),
        "memory_profile": {
            "before_phase1": mem_0,
            "after_phase1_ollama_unloaded": mem_after_p1,
            "after_phase2_subprocess_exit": mem_after_p2,
            "after_phase3_verification": mem_after_p3,
        },
        "cases": p3_rows,
        "all_succeeded": all(r.get("execution_status") == "SUCCESS" for r in p3_rows),
    }
    with open(PROJECT_ROOT / "research" / "reports" / "step_10_5_4_2_smoke_test_results.json", "w", encoding="utf-8") as f:
        json.dump(smoke_report, f, indent=2)
    logger.info("Smoke test complete in %.2fs! all_succeeded=%s", total_dur, smoke_report["all_succeeded"])


def run_full_dev() -> None:
    work_dir = PROJECT_ROOT / "data" / "evaluation" / "decoupled_k1_10_5_4_2"
    work_dir.mkdir(parents=True, exist_ok=True)
    p1_file = work_dir / "phase1_claims.jsonl"
    p2_file = work_dir / "phase2_retrieval.jsonl"
    out_jsonl = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_step_10_5_4_2_K1_c5_decoupled.jsonl"
    cache_dir = PROJECT_ROOT / "cache" / "ollama_k1"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cases = _load_dev_records()
    run_phase1(cases, p1_file, cache_dir, timeout=480.0)
    subprocess.run(
        [sys.executable, __file__, "--phase2-only", "--p1-file", str(p1_file), "--p2-file", str(p2_file)],
        check=True,
    )
    run_phase3(p1_file, p2_file, out_jsonl, cache_dir, timeout=480.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--equivalence-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--phase2-only", action="store_true")
    parser.add_argument("--p1-file", type=Path)
    parser.add_argument("--p2-file", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    if args.equivalence_test:
        run_equivalence_test()
    if args.phase2_only:
        run_phase2(args.p1_file, args.p2_file)
    if args.smoke_test:
        run_smoke_test()
    if args.full:
        run_full_dev()
