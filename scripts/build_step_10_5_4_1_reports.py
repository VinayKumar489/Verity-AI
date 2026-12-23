"""scripts/build_step_10_5_4_1_reports.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generates Phase 10.5.4.1 authoritative metrics, comparative CSV, case transition
ledger, statistical comparisons, and integrity manifest after Stage C smoke-test
hardware blocker. Zero TEST access.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path("d:/Verity AI")
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"

FROZEN_REFERENCES = {
    "canonical_dev_benchmark": (
        "data/evaluation/benchmark_dataset.jsonl",
        "2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2",
    ),
    "derived_acronym_cohort_b": (
        "data/evaluation/benchmark_dataset_cohort_b_acronym.jsonl",
        "a6f834bbafa53e0094912fc6ce22e5516e497316cac829903914167160bdaedb",
    ),
    "historical_canonical_a0": (
        "data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl",
        "d73427bdd31953d9121f3142aa3a16013c2f241bd6a15e3d457e8d1bd106d13b",
    ),
    "source_registry": (
        "data/sources.csv",
        "355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34",
    ),
    "faiss_index": (
        "data/vector_store/faiss.index",
        "d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0",
    ),
    "chunk_metadata": (
        "data/vector_store/chunks.json",
        "0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd",
    ),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()

    # Copy deterministic Phase 10.5.4 reconciled metrics/ledger/stats to 10.5.4.1
    # updating status fields to reflect Stage C smoke-test blocker in 10.5.4.1
    with open(REPORTS_DIR / "step_10_5_4_authoritative_metrics.json", "r", encoding="utf-8") as f:
        auth = json.load(f)
    auth["phase"] = "10.5.4.1"
    auth["generated_at"] = now_iso
    auth["arms"]["K1_c5_corpus"] = {
        "status": "ABORTED_AT_STAGE_C_SMOKE_TEST_240S_TIMEOUT",
        "n_cases": 0,
        "blocker": "claim_matcher.match timed out at 242.25s (240.0s limit) under 91.9% RAM (1.27 GB avail, 1.70 GB swap, 99.4% CPU)",
    }
    with open(REPORTS_DIR / "step_10_5_4_1_authoritative_metrics.json", "w", encoding="utf-8") as f:
        json.dump(auth, f, indent=2)

    shutil.copyfile(REPORTS_DIR / "step_10_5_4_comparative_metrics.csv", REPORTS_DIR / "step_10_5_4_1_comparative_metrics.csv")
    shutil.copyfile(REPORTS_DIR / "step_10_5_4_case_transition_ledger.csv", REPORTS_DIR / "step_10_5_4_1_case_transition_ledger.csv")

    with open(REPORTS_DIR / "step_10_5_4_statistical_comparisons.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    stats["phase"] = "10.5.4.1"
    stats["generated_at"] = now_iso
    stats["K1_vs_K0"] = {"status": "NOT_RUN_DUE_TO_STAGE_C_TIMEOUT_AND_CPU_RAM_LIMITATION"}
    with open(REPORTS_DIR / "step_10_5_4_1_statistical_comparisons.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Verify all 6 frozen references + C5 manifest
    frozen_checks = {}
    all_ok = True
    for k, (rel, exp) in FROZEN_REFERENCES.items():
        act = sha256_file(PROJECT_ROOT / rel)
        ok = act == exp
        if not ok:
            all_ok = False
        frozen_checks[k] = {"path": rel, "expected_sha256": exp, "actual_sha256": act, "status": "VERIFIED_MATCH" if ok else "MISMATCH"}

    with open(PROJECT_ROOT / "data" / "vector_store_c5" / "index_manifest.json", "r", encoding="utf-8") as f:
        c5m = json.load(f)
    c5_faiss_act = sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "faiss.index")
    c5_chunks_act = sha256_file(PROJECT_ROOT / "data" / "vector_store_c5" / "chunks.json")
    c5_ok = (c5_faiss_act == c5m["faiss_index_sha256"]) and (c5_chunks_act == c5m["chunks_json_sha256"])

    integrity = {
        "generated_at": now_iso,
        "phase": "10.5.4.1",
        "all_frozen_references_preserved": all_ok,
        "c5_corpus_preserved": c5_ok,
        "zero_test_split_access": True,
        "frozen_reference_artifacts": frozen_checks,
        "c5_artifacts": {
            "faiss_index_sha256": c5_faiss_act,
            "chunks_json_sha256": c5_chunks_act,
            "total_chunks": c5m["total_chunks"],
        },
    }
    with open(REPORTS_DIR / "step_10_5_4_1_integrity_manifest.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("Phase 10.5.4.1 reports built! Frozen OK:", all_ok, "| C5 OK:", c5_ok)


if __name__ == "__main__":
    main()

