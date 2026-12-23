"""
scripts/generate_step_9_2_10_4_1_table.py
Generate machine-readable transition table for all 11 cases.
"""
import json
from pathlib import Path

TARGET_CASES = [
    "BENCH-CSS-010",
    "BENCH-CSS-019",
    "BENCH-JAY-004",
    "BENCH-JAY-020",
    "BENCH-PMA-009",
    "BENCH-PMK-015",
    "BENCH-PMK-016",
    "BENCH-PMU-003",
    "BENCH-PMU-005",
    "BENCH-PMU-013",
    "BENCH-PMU-015",
]

# Load benchmark
bench = {}
with open("data/evaluation/benchmark_dataset.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            bench[r["case_id"]] = r

# Load baseline 100
base = {}
with open("data/evaluation/results/eval_dev_ollama_100case_full_20261110.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            base[r["case_id"]] = r

# Load remediated 100
rem = {}
with open("data/evaluation/results/eval_dev_ollama_100case_step_9_2_10_4_remediated.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["case_id"] in TARGET_CASES:
            rem[r["case_id"]] = r

transitions = []

classification_map = {
    "BENCH-JAY-004": "Corrected to exact gold",
    "BENCH-CSS-019": "Corrected to exact gold",
    "BENCH-PMA-009": "Improved but still incorrect",
    "BENCH-JAY-020": "Improved but still incorrect",
    "BENCH-PMK-015": "Changed to another incorrect category",
    "BENCH-PMK-016": "Changed to another incorrect category",
    "BENCH-PMU-003": "Changed to another incorrect category",
    "BENCH-PMU-013": "Changed to another incorrect category",
    "BENCH-PMU-005": "Unchanged",
    "BENCH-PMU-015": "Unchanged",
    "BENCH-CSS-010": "Unchanged",
}

for cid in TARGET_CASES:
    b = bench[cid]
    bs = base[cid]
    rm = rem[cid]

    gold_cat = b["expected_category"]
    base_pred = bs["predicted_category"]
    rem_pred = rm["predicted_category"]

    was_correct = (base_pred == gold_cat)
    is_correct = (rem_pred == gold_cat)

    t_class = classification_map[cid]

    # D8 rule deduction
    rem_reasons = rm.get("decision_reasons", [])
    sc_reasons = []
    for sc in rm.get("extracted_claims", []):
        sc_reasons.extend(sc.get("decision_reasons", []))

    if "direct_nli_contradiction" in sc_reasons or "direct_nli_contradiction" in rem_reasons:
        d8_rule = "Rule 2a / Rule 3: Refutation dominance via direct NLI contradiction"
    elif "partial_predicate_match" in sc_reasons or "partial_predicate_match" in rem_reasons:
        d8_rule = "Rule 2b: Same-source differing clauses fallback (PARTIALLY_SUPPORTED)"
    elif "corroborated_by_official_source" in sc_reasons and "no_relevant_evidence" in sc_reasons:
        d8_rule = "Synthesis Decider: Asymmetric compound claim aggregation (Supported + Insufficient -> PARTIALLY_SUPPORTED)"
    elif "source_conflict_unresolved" in sc_reasons or "source_conflict_unresolved" in rem_reasons:
        d8_rule = "Rule 2: Opposing official sources standoff (CONFLICTING_EVIDENCE)"
    else:
        d8_rule = "Synthesis Aggregation"

    entry = {
        "case_id": cid,
        "scheme": b["scheme"],
        "claim_text": b["claim_text"],
        "reference_date": b.get("reference_date"),
        "gold_category": gold_cat,
        "baseline_prediction": base_pred,
        "remediated_prediction": rem_pred,
        "was_correct_baseline": was_correct,
        "is_correct_remediated": is_correct,
        "transition_classification": t_class,
        "subclaim_count": len(rm.get("extracted_claims", [])),
        "retrieved_sources": rm.get("retrieved_source_ids", []),
        "retrieved_pages": rm.get("retrieved_page_numbers", []),
        "baseline_reasons": bs.get("decision_reasons", []),
        "remediated_reasons": rm.get("decision_reasons", []),
        "subclaims_remediated": [
            {
                "claim_text": sc["claim_text"],
                "predicted": sc["predicted_category"],
                "reasons": sc.get("decision_reasons", [])
            }
            for sc in rm.get("extracted_claims", [])
        ],
        "d8_rule_applied": d8_rule,
        "underlying_root_cause": (
            "Premise refutation correctly prioritized over generic background" if t_class == "Corrected to exact gold"
            else "Same-source clause variance or compound subclaim unmasked from false conflict" if t_class == "Improved but still incorrect"
            else "NLI false contradiction on truncated passage or consistency unit mismatch exposed when D4 conflict mask was removed" if t_class == "Changed to another incorrect category"
            else "Metadata dates missing or unparsed in sources.csv, preventing D4 phase-aware demotion"
        )
    }
    transitions.append(entry)

out_path = Path("research/tables/step_9_2_10_4_1_transitions.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"step": "9.2.10.4.1", "total_audited_cases": len(transitions), "transitions": transitions}, f, indent=2)

print(f"Transition table successfully written to {out_path} ({len(transitions)} cases).")

