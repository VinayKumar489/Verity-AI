"""Trace intermediate signals and evidence quality for each evaluated case."""
import json
from pathlib import Path

result_file = Path("data/evaluation/results/eval_dev_step932_20261108_133138.jsonl")

with open(result_file, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

for r in records:
    cid = r["case_id"]
    scheme = r["scheme"]
    print("\n" + "=" * 80)
    print(f"CASE: {cid} | Scheme: {scheme}")
    print(f"Input Claim: {r['input_claim']}")
    print(f"Expected: {r['expected_category']} | Predicted: {r['predicted_category']} (strength={r.get('decision_strength')})")
    print(f"Mapping Status: {r.get('claim_mapping_status')} | Ambiguous: {r.get('is_ambiguous_mapping')}")
    print(f"Reasons: {r.get('decision_reasons')}")

    print("\nExtracted Claims:")
    for idx, c in enumerate(r.get("extracted_claims", [])):
        print(f"  [{idx}] {c.get('claim_text')}")

    print("\nRetrieved Sources & Chunks:")
    src_ids = r.get("retrieved_source_ids", [])
    ev_ids = r.get("retrieved_evidence_ids", [])
    scores = r.get("retrieval_scores", [])
    for sid, eid, sc in zip(src_ids, ev_ids, scores):
        print(f"  - Source: {sid:25s} | EvID: {eid:35s} | Score: {sc:.4f}")

    print("\nModule Signals (D1-D8):")
    mod_sigs = r.get("module_signals", {})
    if isinstance(mod_sigs, dict):
        for k, v in mod_sigs.items():
            print(f"  {k:30s}: {v}")
    elif isinstance(mod_sigs, list):
        for sig in mod_sigs:
            print(f"  {sig}")
