"""
scripts/generate_cohort_b_acronym.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Deterministic generator for Cohort B (Acronym Robustness Stress Test).

Generates data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl from
the canonical DEV split of data/evaluation/benchmark_dataset.jsonl.

Preserves all original fields, including the immutable canonical scheme,
while attaching the derived retrieval_scheme (acronym/colloquial variant)
for testing runtime alias normalization.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CANONICAL_BENCHMARK_PATH = Path("data/evaluation/benchmark_dataset.jsonl")
EXPECTED_CANONICAL_SHA256 = "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2"
COHORT_B_OUTPUT_PATH = Path("data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl")

# Predefined canonical-to-acronym transformation mapping (Section 4)
SCHEME_TRANSFORMATION_MAP: dict[str, str] = {
    "PM-KISAN": "PM Kisan",
    "Ayushman Bharat PM-JAY": "PM-JAY",
    "PM Awas Yojana Urban": "PMAY-U",
    "PM Ujjwala Yojana": "PMUY",
    "National Scholarship Portal - CSSS": "CSSS",
}


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def generate_cohort_b() -> dict[str, Any]:
    if not CANONICAL_BENCHMARK_PATH.is_file():
        raise FileNotFoundError(f"Canonical benchmark not found at {CANONICAL_BENCHMARK_PATH}")

    # 1. Verify canonical checksum
    actual_canon_sha = sha256_file(CANONICAL_BENCHMARK_PATH)
    if actual_canon_sha != EXPECTED_CANONICAL_SHA256:
        raise ValueError(
            f"Canonical benchmark checksum mismatch! Expected {EXPECTED_CANONICAL_SHA256}, got {actual_canon_sha}"
        )

    # 2. Load canonical DEV records
    dev_records: list[dict[str, Any]] = []
    with open(CANONICAL_BENCHMARK_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            rec = json.loads(line_str)
            if rec.get("split") == "DEV":
                dev_records.append(rec)

    if len(dev_records) != 100:
        raise ValueError(f"Expected exactly 100 DEV records, found {len(dev_records)}")

    # 3. Transform records deterministically
    transformed_records: list[dict[str, Any]] = []
    scheme_counts: dict[str, int] = {}
    acronym_counts: dict[str, int] = {}

    for rec in dev_records:
        cid = rec["case_id"]
        canonical_scheme = rec["scheme"]
        if canonical_scheme not in SCHEME_TRANSFORMATION_MAP:
            raise KeyError(f"Unknown canonical scheme '{canonical_scheme}' in case {cid}")

        derived_retrieval_scheme = SCHEME_TRANSFORMATION_MAP[canonical_scheme]

        # Construct new record: preserve all fields, add canonical_scheme and retrieval_scheme
        new_rec = dict(rec)
        new_rec["canonical_scheme"] = canonical_scheme
        new_rec["retrieval_scheme"] = derived_retrieval_scheme
        # scheme remains the canonical scheme to avoid breaking gold dataset invariants
        # retrieval_scheme is explicitly separate as required by Section 4

        transformed_records.append(new_rec)
        scheme_counts[canonical_scheme] = scheme_counts.get(canonical_scheme, 0) + 1
        acronym_counts[derived_retrieval_scheme] = acronym_counts.get(derived_retrieval_scheme, 0) + 1

    # 4. Write to output file deterministically (sorted keys, UTF-8, trailing newline)
    COHORT_B_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(COHORT_B_OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in transformed_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    output_sha = sha256_file(COHORT_B_OUTPUT_PATH)

    summary = {
        "status": "SUCCESS",
        "canonical_benchmark_sha256": actual_canon_sha,
        "cohort_b_output_path": str(COHORT_B_OUTPUT_PATH),
        "cohort_b_sha256": output_sha,
        "record_count": len(transformed_records),
        "scheme_distribution": scheme_counts,
        "acronym_distribution": acronym_counts,
        "transformation_map": SCHEME_TRANSFORMATION_MAP,
    }
    return summary


if __name__ == "__main__":
    res = generate_cohort_b()
    print(json.dumps(res, indent=2))

