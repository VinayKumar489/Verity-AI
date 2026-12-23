"""
scripts/analyze_all_errors.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive diagnostic audit of all 53 incorrect cases from the 100-case DEV evaluation.
Correlates evaluation results with canonical benchmark metadata and vector store chunks
to diagnose primary root causes and secondary factors.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_data():
    bench_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_full_20261110.jsonl"

    with open(bench_path, "r", encoding="utf-8") as f:
        bench = {r["case_id"]: r for r in (json.loads(line) for line in f if line.strip()) if r.get("split") == "DEV"}

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_recs = {r["case_id"]: r for r in (json.loads(line) for line in f if line.strip())}

    return bench, eval_recs

def main():
    bench, eval_recs = load_data()
    incorrect_ids = [cid for cid, r in eval_recs.items() if r.get("expected_category") != r.get("predicted_category")]
    incorrect_ids.sort()

    print(f"Loaded {len(incorrect_ids)} incorrect cases out of {len(eval_recs)} total DEV cases.")

    # We will build a detailed profile for each case
    error_profiles = []

    for cid in incorrect_ids:
        e = eval_recs[cid]
        b = bench.get(cid, {})

        exp = e.get("expected_category")
        pred = e.get("predicted_category")
        scheme = e.get("scheme")
        claim = e.get("input_claim")

        extracted_claims = e.get("extracted_claims", [])
        subclaim_count = len(extracted_claims)
        subclaim_preds = [sc.get("predicted_category") for sc in extracted_claims]
        subclaim_reasons = [sc.get("decision_reasons", []) for sc in extracted_claims]

        retrieved_srcs = e.get("retrieved_source_ids", [])
        gold_srcs = b.get("gold_source_ids", [])
        gold_ev = b.get("gold_evidence", [])
        rationale = b.get("annotation_rationale", "")

        proc_time_s = round((e.get("processing_time_ms") or 0) / 1000.0, 2)
        tokens = {
            "input": e.get("input_tokens"),
            "output": e.get("output_tokens"),
            "total": e.get("total_tokens"),
        }
        mod_signals = e.get("module_signals") or {}

        # Check source overlap
        src_overlap = any(any(gs.lower() in rs.lower() or rs.lower() in gs.lower() for gs in gold_srcs) for rs in retrieved_srcs)

        profile = {
            "case_id": cid,
            "scheme": scheme,
            "expected_category": exp,
            "predicted_category": pred,
            "input_claim": claim,
            "subclaim_count": subclaim_count,
            "subclaims": [
                {
                    "claim_id": sc.get("claim_id"),
                    "text": sc.get("claim_text"),
                    "predicted": sc.get("predicted_category"),
                    "strength": sc.get("decision_strength"),
                    "reasons": sc.get("decision_reasons"),
                }
                for sc in extracted_claims
            ],
            "retrieved_sources": retrieved_srcs,
            "gold_sources": gold_srcs,
            "source_overlap": src_overlap,
            "gold_rationale": rationale,
            "processing_time_s": proc_time_s,
            "tokens": tokens,
            "module_signals": mod_signals,
        }
        error_profiles.append(profile)

    # Let's inspect specific patterns
    print("\n--- Summary of Subclaim Count in Incorrect Cases ---")
    sc_counts = Counter(p["subclaim_count"] for p in error_profiles)
    for cnt, num in sorted(sc_counts.items()):
        print(f"  {cnt} subclaims: {num} cases")

    print("\n--- Source Overlap Rate in Incorrect Cases ---")
    ov_counts = Counter(p["source_overlap"] for p in error_profiles)
    print(f"  Gold source retrieved in top-3: {ov_counts[True]}/{len(error_profiles)} ({ov_counts[True]/len(error_profiles)*100:.1f}%)")
    print(f"  Gold source NOT retrieved in top-3: {ov_counts[False]}/{len(error_profiles)} ({ov_counts[False]/len(error_profiles)*100:.1f}%)")

    # Save initial profile dump
    out_path = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_3_error_raw_profiles.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(error_profiles, f, indent=2)
    print(f"Wrote raw error profiles to {out_path}")

if __name__ == "__main__":
    main()

