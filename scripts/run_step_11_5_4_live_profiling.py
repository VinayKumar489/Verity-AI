"""
scripts/run_step_11_5_4_live_profiling.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Controlled live profiling harness for Phase 11.5.4 (L4 and L5 profiles).
Uses isolated cache directories, persist=False, and zero TEST access.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["OLLAMA_TIMEOUT"] = "480.0"

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
get_settings.cache_clear()

from verity.llm.ollama_client import OllamaClient
from verity.services.verification_service import VerificationService
from scripts.run_step_11_5_3_controlled_smoke import CASES, _instrument_service


FALLBACK_CASE = {
    "case_id": "SMOKE-11-5-4-FALLBACK",
    "scheme": "PM-KISAN",
    "reference_date": "2024-06-01",
    "expected_verdict": "SUPPORTED",
    "answer": "Under PM-KISAN, eligible farmer families must complete e-KYC requirements unless exempted by applicable rules.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["L4", "L5"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--include-fallback", action="store_true")
    args = parser.parse_args()

    is_l5 = args.profile == "L5"
    cache_dir = PROJECT_ROOT / "cache" / f"step_11_5_4_{args.profile}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(cache_dir=cache_dir)
    svc = VerificationService(
        llm_client=client,
        top_n_evidence=3,
        matcher_compact_schema=True,
        enable_period_aware_numerical_consistency=True,
        enable_evidence_grounded_numeric_precedence=True,
        enable_critical_claim_aggregation=True,
        enable_ultra_compact_evidence_matching=True,
        enable_deterministic_numeric_fast_path=is_l5,
    )

    state: dict[str, Any] = {"llm_calls": [], "stage_times": {}}
    _instrument_service(svc, state)

    run_cases = list(CASES) + ([FALLBACK_CASE] if args.include_fallback else [])
    results = []
    for case in run_cases:
        state["llm_calls"] = []
        state["stage_times"] = {}
        svc._fast_path_audit_log = []

        vm_before = psutil.virtual_memory()
        psutil.cpu_percent(interval=None)
        t0 = time.perf_counter()
        resp = svc.verify_answer(
            answer=case["answer"],
            scheme=case["scheme"],
            reference_date=case["reference_date"],
            source_answer_id=f"{args.profile}-{case['case_id']}",
            enable_external_search=False,
            persist=False,
        )
        total_s = time.perf_counter() - t0
        vm_after = psutil.virtual_memory()

        actual_verdict = resp.overall_decision.category if resp.overall_decision else "UNKNOWN"
        entry = {
            "profile": args.profile,
            "case_id": case["case_id"],
            "scheme": case["scheme"],
            "reference_date": case["reference_date"],
            "expected_verdict": case["expected_verdict"],
            "actual_verdict": actual_verdict,
            "verdict_match": actual_verdict == case["expected_verdict"],
            "claim_count": resp.claim_count,
            "claims": [
                {
                    "claim_text": c.claim_text,
                    "verdict": c.final_decision.category if c.final_decision else None,
                    "decision_strength": c.final_decision.decision_strength if c.final_decision else None,
                    "reasons": c.final_decision.reasons if c.final_decision else [],
                    "evidence_ids": [e.evidence_id for e in c.ranked_evidence],
                }
                for c in resp.claims
            ],
            "fast_path_audit": list(svc._fast_path_audit_log),
            "wall_clock_s": round(total_s, 3),
            "stage_times_s": {k: round(v, 3) for k, v in state["stage_times"].items()},
            "llm_call_count": len(state["llm_calls"]),
            "llm_calls": list(state["llm_calls"]),
            "ram_before_gb": round(vm_before.available / 1e9, 2),
            "ram_after_gb": round(vm_after.available / 1e9, 2),
            "ram_used_pct_after": vm_after.percent,
        }
        results.append(entry)
        print(
            f"[{args.profile}] {case['case_id']}: actual={actual_verdict} expected={case['expected_verdict']} "
            f"wall={total_s:.2f}s llm_calls={len(state['llm_calls'])} fast_path={[x['eligible'] for x in svc._fast_path_audit_log]}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "profile": args.profile, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
