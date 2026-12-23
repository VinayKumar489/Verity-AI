"""
scripts/select_step_9_2_10_cohort.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Deterministic 40-case DEV cohort selection for Step 9.2.10.
"""
import json
from collections import Counter
from pathlib import Path

BENCHMARK_PATH = Path("data/evaluation/benchmark_dataset.jsonl")


def select_cohort():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        dev_records = [json.loads(l) for l in f if json.loads(l).get("split") == "DEV"]

    by_scheme = {}
    for r in dev_records:
        by_scheme.setdefault(r["scheme"], []).append(r)

    # Documented deterministic selection rule:
    # Per scheme (8 cases):
    # 1. 001, 002, 003, 004 (historical 20 paired cases from Step 9.2.9.4)
    # 2. 005 (SUPPORTED, includes CSS-005)
    # 3. Lowest index PARTIALLY_SUPPORTED
    # 4. Lowest index INSUFFICIENT_EVIDENCE
    # 5. One additional CONTRADICTED case (preferring MEDIUM difficulty, lowest index not in 001-004)

    cohort = []
    cohort_details = []

    for scheme, recs in by_scheme.items():
        prefix = recs[0]["case_id"].split("-")[1]
        paired = [f"BENCH-{prefix}-001", f"BENCH-{prefix}-002", f"BENCH-{prefix}-003", f"BENCH-{prefix}-004"]
        c005 = [f"BENCH-{prefix}-005"]

        part = [r["case_id"] for r in recs if r["expected_category"] == "PARTIALLY_SUPPORTED"]
        part_sel = [part[0]]

        ins = [r["case_id"] for r in recs if r["expected_category"] == "INSUFFICIENT_EVIDENCE"]
        ins_sel = [ins[0]]

        contra_med = [
            r["case_id"]
            for r in recs
            if r["expected_category"] == "CONTRADICTED" and r["difficulty"] == "MEDIUM" and r["case_id"] not in paired
        ]
        if contra_med:
            contra_sel = [contra_med[0]]
        else:
            contra_other = [
                r["case_id"]
                for r in recs
                if r["expected_category"] == "CONTRADICTED" and r["case_id"] not in paired
            ]
            contra_sel = [contra_other[0]]

        scheme_selected = paired + c005 + contra_sel + part_sel + ins_sel
        assert len(scheme_selected) == 8, f"Expected 8 cases for {scheme}, got {len(scheme_selected)}"
        cohort.extend(scheme_selected)

    sel_records = [r for r in dev_records if r["case_id"] in cohort]
    return cohort, sel_records


if __name__ == "__main__":
    cohort, sel_records = select_cohort()
    print(f"Total Cohort Size: {len(cohort)}")
    cats = Counter(r["expected_category"] for r in sel_records)
    diffs = Counter(r["difficulty"] for r in sel_records)
    print(f"Category Distribution: {dict(cats)}")
    print(f"Difficulty Distribution: {dict(diffs)}")

    by_scheme = {}
    for r in sel_records:
        by_scheme.setdefault(r["scheme"], []).append(r)

    for s, recs in by_scheme.items():
        print(f"\n--- {s} (8 cases) ---")
        for r in recs:
            print(f"  {r['case_id']}: {r['expected_category']:<22} {r['difficulty']:<7} {r['claim_text'][:45]}...")

