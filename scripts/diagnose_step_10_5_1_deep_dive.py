"""scripts/diagnose_step_10_5_1_deep_dive.py
Diagnostic forensic script for Phase 10.5.1 Performance Bottleneck and Root Cause Analysis.
Inspects all 39 incorrect cases of B7 on the canonical DEV benchmark.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path("d:/Verity AI")

def run_deep_dive():
    # 1. Load benchmark dataset
    bench = {}
    with open(PROJECT_ROOT / "data/evaluation/benchmark_dataset.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d.get("split") == "DEV":
                    bench[d["case_id"]] = d

    # 2. Load B7 results
    b7 = {}
    with open(PROJECT_ROOT / "data/evaluation/results/eval_dev_step_10_3_B7_verity_ai.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                b7[d["case_id"]] = d

    # 3. Load B6 results
    b6 = {}
    with open(PROJECT_ROOT / "data/evaluation/results/eval_dev_step_10_4_1_B6_standard_rag_corrected.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                b6[d["case_id"]] = d

    # 4. Load corpus metadata & source registry
    sources_map = {}
    with open(PROJECT_ROOT / "data/sources.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sources_map[r["title"]] = r["source_id"]
            sources_map[r["source_id"]] = r["title"]

    chunks_data = json.load(open(PROJECT_ROOT / "data/vector_store/chunks.json", "r", encoding="utf-8"))
    corpus_chunks = chunks_data["chunks"]
    corpus_source_ids = {c.get("metadata", {}).get("source_id") or c.get("source_id") for c in corpus_chunks}

    # 5. Analyze each of the 39 error cases
    records = []
    category_counts = {
        "A_corpus_missing_evidence": 0,
        "B_retrieval_miss": 0,
        "C_llm_reasoning_nli_error": 0,
        "D_pipeline_aggregation_over_conservatism": 0,
        "E_benchmark_annotation_subtlety": 0,
    }

    for cid in sorted(bench.keys()):
        gold = bench[cid]["expected_category"]
        b7_rec = b7[cid]
        pred = b7_rec.get("predicted_category") or b7_rec.get("predicted_verdict")

        if pred == gold:
            continue

        claim_text = bench[cid]["claim_text"]
        scheme = bench[cid]["scheme"]
        ref_date = bench[cid].get("reference_date", "2024-01-01")
        gold_srcs = bench[cid].get("gold_source_ids") or []
        gold_evidence = bench[cid].get("gold_evidence") or []
        rationale = bench[cid].get("annotation_rationale", "")

        ret_titles = b7_rec.get("retrieved_source_ids") or []
        ret_src_ids = [sources_map.get(t, t) for t in ret_titles]
        ret_ev_ids = b7_rec.get("retrieved_evidence_ids") or []
        b6_pred = b6[cid].get("predicted_verdict")

        ext_claims = b7_rec.get("extracted_claims") or []
        atomic_reasons = []
        atomic_preds = []
        for ec in ext_claims:
            atomic_reasons.extend(ec.get("decision_reasons") or [])
            atomic_preds.append(ec.get("predicted_category"))

        # Determine failure mechanism
        # Check if gold sources are in corpus
        gold_in_corpus = any(gs in corpus_source_ids for gs in gold_srcs)
        # Check if gold sources were retrieved
        gold_retrieved = any(gs in ret_src_ids for gs in gold_srcs)

        primary_cat = ""
        sec_cat = ""
        diag_conf = "HIGH"
        remedy = ""

        if not gold_in_corpus and len(gold_srcs) > 0:
            primary_cat = "A. Corpus & Evidence Availability"
            sec_cat = "Required source not in indexed corpus"
            category_counts["A_corpus_missing_evidence"] += 1
            remedy = "Expand official document ingestion"
        elif not gold_retrieved and ("no_relevant_evidence" in atomic_reasons or pred == "INSUFFICIENT_EVIDENCE"):
            primary_cat = "B. Retrieval Failure"
            sec_cat = "Gold source in corpus but not in top-k retrieved chunks"
            category_counts["B_retrieval_miss"] += 1
            remedy = "Hybrid BM25+dense retrieval or query expansion"
        elif "direct_nli_contradiction" in atomic_reasons and gold == "SUPPORTED":
            primary_cat = "C. LLM Reasoning / NLI Failure"
            sec_cat = "4B model hallucinated contradiction / misread evidence"
            category_counts["C_llm_reasoning_nli_error"] += 1
            remedy = "Stronger reasoning LLM (8B/14B) or refined NLI prompt"
        elif pred == "PARTIALLY_SUPPORTED" and gold == "SUPPORTED":
            primary_cat = "D. Verification Pipeline Over-Conservatism"
            sec_cat = "Sub-claim decomposition over-splintering or semantic nitpicking"
            category_counts["D_pipeline_aggregation_over_conservatism"] += 1
            remedy = "Calibrate D7 aggregation threshold for multi-clause claims"
        elif gold == "CONTRADICTED" and pred == "SUPPORTED":
            primary_cat = "C. LLM Reasoning / Negation Failure"
            sec_cat = "Failed to detect subtle numerical or statutory contradiction"
            category_counts["C_llm_reasoning_nli_error"] += 1
            remedy = "Strict numerical verification module"
        elif gold == "INSUFFICIENT_EVIDENCE" and pred == "CONTRADICTED":
            primary_cat = "C. LLM Reasoning / Overconfidence"
            sec_cat = "Model assumed absence of proof constitutes proof of absence"
            category_counts["C_llm_reasoning_nli_error"] += 1
            remedy = "Enforce explicit contradiction proof threshold"
        else:
            primary_cat = "C. LLM Reasoning Failure"
            sec_cat = f"Atomic verdicts {atomic_preds} led to {pred}"
            category_counts["C_llm_reasoning_nli_error"] += 1
            remedy = "Prompt and reasoning refinement"

        records.append({
            "case_id": cid,
            "scheme": scheme,
            "claim_text": claim_text,
            "reference_date": ref_date,
            "gold_verdict": gold,
            "predicted_verdict": pred,
            "b6_verdict": b6_pred,
            "gold_source_ids": ";".join(gold_srcs),
            "retrieved_source_ids": ";".join(ret_src_ids),
            "retrieved_evidence_ids": ";".join(ret_ev_ids),
            "gold_retrieved": gold_retrieved,
            "atomic_preds": ";".join(str(p) for p in atomic_preds),
            "atomic_reasons": ";".join(atomic_reasons),
            "primary_failure_mechanism": primary_cat,
            "secondary_failure_mechanism": sec_cat,
            "diagnostic_confidence": diag_conf,
            "potential_corrective_action": remedy,
            "annotation_rationale": rationale,
        })

    print(f"Total diagnosed error cases: {len(records)}")
    print("Failure mechanism distribution:")
    for k, v in category_counts.items():
        print(f"  {k}: {v} ({v/len(records)*100:.1f}%)")

    return records, category_counts

if __name__ == "__main__":
    run_deep_dive()

