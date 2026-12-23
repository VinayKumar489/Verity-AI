"""
scripts/deep_inspect_errors.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Inspect the detailed traces of all 53 incorrect cases.
"""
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
    chunk_by_id = {c.chunk_id: c for c in vs._chunks}
    sid_to_title = {c.metadata.get("source_id"): c.metadata.get("doc_title") for c in vs._chunks if c.metadata.get("source_id")}

    incorrect_ids = [cid for cid, r in eval_recs.items() if r.get("expected_category") != r.get("predicted_category")]
    incorrect_ids.sort()

    print(f"Total incorrect: {len(incorrect_ids)}")

    # Group by (expected, predicted)
    groups = {}
    for cid in incorrect_ids:
        e = eval_recs[cid]
        key = (e["expected_category"], e["predicted_category"])
        groups.setdefault(key, []).append(cid)

    for (exp, pred), cids in sorted(groups.items(), key=lambda x: -len(x[1])):
        print(f"\n{'='*80}")
        print(f"GROUP: Expected {exp} -> Predicted {pred} ({len(cids)} cases)")
        print(f"{'='*80}")
        for cid in cids:
            e = eval_recs[cid]
            b = bench[cid]
            gold_titles = [sid_to_title.get(s, s) for s in b.get("gold_source_ids", [])]
            ret_titles = e.get("retrieved_source_ids", [])
            overlap = any(gt in ret_titles for gt in gold_titles)

            print(f"\n--- [{cid}] Scheme: {e['scheme']} | Overlap: {overlap} | Time: {(e.get('processing_time_ms') or 0)/1000.0:.1f}s")
            print(f"Claim: {e['input_claim']}")
            print(f"Gold Rationale: {b.get('annotation_rationale')}")
            print(f"Gold Sources: {b.get('gold_source_ids')} ({gold_titles})")
            print(f"Retrieved Sources: {ret_titles}")
            print(f"Subclaims ({len(e.get('extracted_claims', []))}):")
            for sc in e.get("extracted_claims", []):
                print(f"  * [{sc.get('predicted_category')}] (Str: {sc.get('decision_strength')}) {sc.get('claim_text')}")
                print(f"    Reasons: {sc.get('decision_reasons')}")
            print(f"Module Signals: {e.get('module_signals')}")

if __name__ == "__main__":
    main()
