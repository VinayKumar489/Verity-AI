"""
scripts/classify_all_errors.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Systematic classification of all 53 incorrect cases into the 10-category taxonomy.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.retrieval.vector_store import VectorStore

def main():
    bench_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_100case_full_20261110.jsonl"

    with open(bench_path, "r", encoding="utf-8") as f:
        bench = {r["case_id"]: r for r in (json.loads(line) for line in f if line.strip()) if r.get("split") == "DEV"}

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_recs = {r["case_id"]: r for r in (json.loads(line) for line in f if line.strip())}

    vs = VectorStore()
    vs.load("data/vector_store")
    sid_to_title = {c.metadata.get("source_id"): c.metadata.get("doc_title") for c in vs._chunks if c.metadata.get("source_id")}

    incorrect_ids = [cid for cid, r in eval_recs.items() if r.get("expected_category") != r.get("predicted_category")]
    incorrect_ids.sort()

    classified_cases = []

    for cid in incorrect_ids:
        e = eval_recs[cid]
        b = bench[cid]

        exp = e["expected_category"]
        pred = e["predicted_category"]
        scheme = e["scheme"]
        claim = e["input_claim"]

        gold_srcs = b.get("gold_source_ids", [])
        gold_titles = [sid_to_title.get(s, s) for s in gold_srcs]
        ret_titles = e.get("retrieved_source_ids", [])

        # Check if any gold source document was retrieved
        src_retrieved = any(gt in ret_titles for gt in gold_titles)

        extracted = e.get("extracted_claims", [])
        num_subclaims = len(extracted)

        sub_preds = [sc.get("predicted_category") for sc in extracted]
        sub_reasons = [sc.get("decision_reasons", []) for sc in extracted]
        all_reasons = [r for sub in sub_reasons for r in sub]

        primary_cause = ""
        secondary_factor = ""
        diagnostic_notes = ""

        # Classification logic based on empirical trace signals
        # 1. False CONFLICTING_EVIDENCE
        if pred == "CONFLICTING_EVIDENCE":
            if exp == "SUPPORTED":
                if "source_conflict_unresolved" in all_reasons or ("SUPPORTED" in sub_preds and ("CONTRADICTED" in sub_preds or "CONFLICTING_EVIDENCE" in sub_preds)):
                    primary_cause = "D8 aggregation failure"
                    secondary_factor = "Claim extraction/decomposition failure"
                    diagnostic_notes = "Multi-claim decomposition produced subclaims with differing polarities; D8 aggregated the cross-subclaim variance into answer-level CONFLICTING_EVIDENCE instead of weighting the primary fact."
                elif not src_retrieved:
                    primary_cause = "Retrieval failure"
                    secondary_factor = "Contradiction analysis failure"
                    diagnostic_notes = "Gold source document not in top-3; irrelevant passages produced spurious cross-source conflict."
                else:
                    primary_cause = "Contradiction analysis failure"
                    secondary_factor = "Evidence matching failure"
                    diagnostic_notes = "Spurious contradiction flagged between retrieved passages that represent non-conflicting clauses."
            elif exp == "CONTRADICTED":
                primary_cause = "D8 aggregation failure"
                secondary_factor = "Evidence matching failure"
                diagnostic_notes = "One subclaim refuted but another received partial support; D8 synthesized as CONFLICTING_EVIDENCE instead of allowing contradiction dominance."
            elif exp == "PARTIALLY_SUPPORTED":
                primary_cause = "D8 aggregation failure"
                secondary_factor = "Claim extraction/decomposition failure"
                diagnostic_notes = "Partially supported gold claim synthesized as CONFLICTING_EVIDENCE due to inter-subclaim polarity variance."

        # 2. SUPPORTED -> INSUFFICIENT_EVIDENCE
        elif exp == "SUPPORTED" and pred == "INSUFFICIENT_EVIDENCE":
            if not src_retrieved:
                primary_cause = "Retrieval failure"
                secondary_factor = "Evidence matching failure"
                diagnostic_notes = f"Gold source document ({gold_titles}) was completely absent from top-3 retrieved passages."
            else:
                # Source was retrieved, but did it match?
                if "no_relevant_evidence" in all_reasons:
                    primary_cause = "Evidence matching failure"
                    secondary_factor = "Retrieval failure"
                    diagnostic_notes = "Gold source was retrieved, but specific paragraph/chunk was either ranked outside top-3 or C4 matcher conservative threshold failed to find explicit entailment."
                else:
                    primary_cause = "Evidence matching failure"
                    secondary_factor = "NLI failure"
                    diagnostic_notes = "Relevant evidence present in top-3, but C4 matcher failed to recognize semantic support."

        # 3. SUPPORTED -> PARTIALLY_SUPPORTED
        elif exp == "SUPPORTED" and pred == "PARTIALLY_SUPPORTED":
            if num_subclaims > 1:
                primary_cause = "Claim extraction/decomposition failure"
                secondary_factor = "D8 aggregation failure"
                diagnostic_notes = f"Claim over-decomposed into {num_subclaims} atomic subclaims. While main proposition was supported, peripheral subclaim had missing evidence, demoting whole claim under conjunction rule."
            else:
                primary_cause = "Evidence matching failure"
                secondary_factor = "Numerical/semantic consistency failure"
                diagnostic_notes = "Single subclaim matched partially due to qualifier or boundary mismatch in C4/consistency."

        # 4. SUPPORTED -> CONTRADICTED
        elif exp == "SUPPORTED" and pred == "CONTRADICTED":
            if "direct_nli_contradiction" in all_reasons:
                primary_cause = "NLI failure"
                secondary_factor = "Evidence matching failure"
                diagnostic_notes = "Model over-applied an exclusion clause or negative phrasing in retrieved text to refute a legitimate general entitlement."
            elif "numerical_or_factual_mismatch" in all_reasons:
                primary_cause = "Numerical/semantic consistency failure"
                secondary_factor = "Evidence matching failure"
                diagnostic_notes = "Deterministic comparator flagged numerical mismatch between claim figure and unrelated retrieved number."
            else:
                primary_cause = "Evidence matching failure"
                secondary_factor = "Contradiction analysis failure"
                diagnostic_notes = "Model hallucinated or misinferred refutation from guideline context."

        # 5. CONTRADICTED -> SUPPORTED
        elif exp == "CONTRADICTED" and pred == "SUPPORTED":
            primary_cause = "Evidence matching failure"
            secondary_factor = "NLI failure"
            diagnostic_notes = "Model failed to detect contradiction and incorrectly affirmed support."

        # 6. CONTRADICTED -> PARTIALLY_SUPPORTED
        elif exp == "CONTRADICTED" and pred == "PARTIALLY_SUPPORTED":
            primary_cause = "D8 aggregation failure"
            secondary_factor = "Claim extraction/decomposition failure"
            diagnostic_notes = "Claim decomposed into true and false elements; D8 aggregated to PARTIALLY_SUPPORTED instead of flagging core contradiction."

        # 7. CONTRADICTED -> INSUFFICIENT_EVIDENCE
        elif exp == "CONTRADICTED" and pred == "INSUFFICIENT_EVIDENCE":
            if not src_retrieved:
                primary_cause = "Retrieval failure"
                secondary_factor = "Evidence matching failure"
                diagnostic_notes = "Refuting evidence not retrieved in top-3 passages."
            else:
                primary_cause = "Evidence matching failure"
                secondary_factor = "NLI failure"
                diagnostic_notes = "Refuting evidence retrieved, but model failed to assert refutation."

        # 8. INSUFFICIENT_EVIDENCE -> CONTRADICTED
        elif exp == "INSUFFICIENT_EVIDENCE" and pred == "CONTRADICTED":
            primary_cause = "Contradiction analysis failure"
            secondary_factor = "NLI failure"
            diagnostic_notes = "Model hallucinated contradiction on out-of-scope or unsupported claim rather than correctly abstaining."

        # 9. PARTIALLY_SUPPORTED -> CONTRADICTED
        elif exp == "PARTIALLY_SUPPORTED" and pred == "CONTRADICTED":
            primary_cause = "D8 aggregation failure"
            secondary_factor = "NLI failure"
            diagnostic_notes = "Partially supported claim had one contradicted subclause which dominated aggregation."

        # 10. PARTIALLY_SUPPORTED -> INSUFFICIENT_EVIDENCE
        elif exp == "PARTIALLY_SUPPORTED" and pred == "INSUFFICIENT_EVIDENCE":
            primary_cause = "Evidence matching failure"
            secondary_factor = "Retrieval failure"
            diagnostic_notes = "Supporting subclause evidence not matched or retrieved."

        else:
            primary_cause = "Gold ambiguity or insufficient diagnostic information"
            secondary_factor = "None"
            diagnostic_notes = f"Unhandled transition: {exp} -> {pred}"

        classified_cases.append({
            "case_id": cid,
            "scheme": scheme,
            "expected_category": exp,
            "predicted_category": pred,
            "claim_text": claim,
            "subclaim_count": num_subclaims,
            "subclaims": [
                {
                    "text": sc.get("claim_text"),
                    "predicted": sc.get("predicted_category"),
                    "reasons": sc.get("decision_reasons"),
                }
                for sc in extracted
            ],
            "gold_sources": gold_srcs,
            "gold_titles": gold_titles,
            "retrieved_sources": ret_titles,
            "gold_source_retrieved": src_retrieved,
            "primary_root_cause": primary_cause,
            "secondary_factor": secondary_factor,
            "diagnostic_notes": diagnostic_notes,
            "gold_rationale": b.get("annotation_rationale", ""),
            "processing_time_s": round((e.get("processing_time_ms") or 0) / 1000.0, 2),
            "tokens": {
                "input": e.get("input_tokens"),
                "output": e.get("output_tokens"),
                "total": e.get("total_tokens"),
            },
        })

    print("\n--- Primary Root-Cause Distribution Across 53 Incorrect Cases ---")
    prim_counts = Counter(c["primary_root_cause"] for c in classified_cases)
    for cause, cnt in prim_counts.most_common():
        pct = (cnt / len(classified_cases)) * 100.0
        print(f"  {cause:<45}: {cnt:2d} ({pct:5.1f}%)")

    print("\n--- Primary Root-Cause by Scheme ---")
    by_scheme = {}
    for c in classified_cases:
        by_scheme.setdefault(c["scheme"], []).append(c["primary_root_cause"])
    for s, causes in sorted(by_scheme.items()):
        print(f"\n{s} ({len(causes)} errors):")
        for cause, cnt in Counter(causes).most_common():
            print(f"  - {cause}: {cnt}")

    # Save to final JSON
    out_json = PROJECT_ROOT / "research" / "tables" / "step_9_2_10_3_error_analysis.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(classified_cases, f, indent=2)
    print(f"\nSaved structured error analysis to {out_json}")

if __name__ == "__main__":
    main()

