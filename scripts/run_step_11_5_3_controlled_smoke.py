"""
scripts/run_step_11_5_3_controlled_smoke.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Controlled live diagnostic smoke-test harness for Phase 11.5.3.
Instruments C1-D8 wall-clock timings and per-call Ollama telemetry using
isolated cache directories and persist=False (zero DB writes, zero TEST access).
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


CASES = [
    {
        "case_id": "SMOKE-11-5-3-CASE1",
        "scheme": "PM-KISAN",
        "reference_date": "2024-06-01",
        "expected_verdict": "CONTRADICTED",
        "answer": "Under the PM-KISAN scheme, eligible farmer families receive financial assistance of Rs. 12,000 per year in three equal instalments.",
    },
    {
        "case_id": "SMOKE-11-5-3-CASE2",
        "scheme": "PM-KISAN",
        "reference_date": "2024-06-01",
        "expected_verdict": "SUPPORTED",
        "answer": "Under the PM-KISAN scheme, eligible farmer families receive financial assistance of Rs. 6,000 per year in three equal instalments.",
    },
]


def _instrument_service(svc: VerificationService, state: dict[str, Any]) -> None:
    current_stage = {"name": "unknown"}

    def _wrap_method(obj: Any, method_name: str, stage_label: str) -> None:
        if not hasattr(obj, method_name):
            return
        orig = getattr(obj, method_name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            prev = current_stage["name"]
            current_stage["name"] = stage_label
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                st = state["stage_times"]
                st[stage_label] = st.get(stage_label, 0.0) + dt
                current_stage["name"] = prev

        setattr(obj, method_name, wrapped)

    orig_gen = svc.llm_client.generate

    def wrapped_generate(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        before_files = len(list(svc.llm_client._cache_dir.glob("*.json")))
        res = orig_gen(*args, **kwargs)
        after_files = len(list(svc.llm_client._cache_dir.glob("*.json")))
        was_cached = (after_files == before_files)
        dt = time.perf_counter() - t0
        usage = dict(getattr(svc.llm_client, "_last_usage", {}) or {})
        vm = psutil.virtual_memory()
        state["llm_calls"].append(
            {
                "stage": current_stage["name"],
                "wall_s": round(dt, 3),
                "cache_hit": was_cached,
                "prompt_eval_count": usage.get("prompt_eval_count"),
                "eval_count": usage.get("eval_count"),
                "load_duration_s": round(usage["load_duration"] / 1e9, 3) if usage.get("load_duration") else None,
                "prompt_eval_duration_s": round(usage["prompt_eval_duration"] / 1e9, 3) if usage.get("prompt_eval_duration") else None,
                "eval_duration_s": round(usage["eval_duration"] / 1e9, 3) if usage.get("eval_duration") else None,
                "total_duration_s": round(usage["total_duration"] / 1e9, 3) if usage.get("total_duration") else None,
                "ram_avail_gb": round(vm.available / 1e9, 2),
                "cpu_pct": psutil.cpu_percent(interval=None),
            }
        )
        return res

    svc.llm_client.generate = wrapped_generate

    _wrap_method(svc.claim_extractor, "extract", "C1_extract")
    for m in ("classify_claim", "classify_claims", "classify"):
        _wrap_method(svc.claim_classifier, m, "C2_classify")
    _wrap_method(svc.evidence_retriever, "retrieve", "C3_retrieve")
    _wrap_method(svc.claim_matcher, "match", "C4_match")
    _wrap_method(svc.evidence_ranker, "rank", "C5_rank")
    for m in ("verify_batch", "verify_claim", "verify"):
        _wrap_method(svc.nli_verifier, m, "D1_nli")
    _wrap_method(svc.consistency_checker, "check", "D2_consistency")
    for m in ("validate_batch", "validate"):
        _wrap_method(svc.temporal_validator, m, "D3_temporal")
    _wrap_method(svc.contradiction_analyzer, "analyze", "D4_contradiction")
    for m in ("assess_batch", "assess"):
        _wrap_method(svc.source_reliability_assessor, m, "D5_reliability")
    for m in ("validate_batch", "validate"):
        _wrap_method(svc.provenance_validator, m, "D6_provenance")
    _wrap_method(svc.signal_aggregator, "aggregate", "D7_aggregate")
    _wrap_method(svc.decision_engine, "decide_claim", "D8_decide_claim")
    _wrap_method(svc.decision_engine, "decide_overall", "D8_decide_overall")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["L1", "L2"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    is_l2 = args.profile == "L2"
    cache_dir = PROJECT_ROOT / "cache" / f"step_11_5_3_{args.profile}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(cache_dir=cache_dir)
    svc = VerificationService(
        llm_client=client,
        top_n_evidence=3,
        matcher_compact_schema=True,
        enable_period_aware_numerical_consistency=is_l2,
        enable_evidence_grounded_numeric_precedence=is_l2,
        enable_critical_claim_aggregation=is_l2,
    )

    state: dict[str, Any] = {"llm_calls": [], "stage_times": {}}
    _instrument_service(svc, state)

    results = []
    for case in CASES:
        state["llm_calls"] = []
        state["stage_times"] = {}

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
        llm_calls = list(state["llm_calls"])
        stage_times = dict(state["stage_times"])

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
                    "evidence_count": c.evidence_count,
                }
                for c in resp.claims
            ],
            "wall_clock_s": round(total_s, 3),
            "stage_times_s": {k: round(v, 3) for k, v in stage_times.items()},
            "llm_call_count": len(llm_calls),
            "llm_calls": llm_calls,
            "ram_before_gb": round(vm_before.available / 1e9, 2),
            "ram_after_gb": round(vm_after.available / 1e9, 2),
            "ram_used_pct_after": vm_after.percent,
        }
        results.append(entry)
        print(
            f"[{args.profile}] {case['case_id']}: actual={actual_verdict} expected={case['expected_verdict']} "
            f"wall={total_s:.2f}s llm_calls={len(llm_calls)} ram_after={vm_after.available/1e9:.2f}GB"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "profile": args.profile, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
