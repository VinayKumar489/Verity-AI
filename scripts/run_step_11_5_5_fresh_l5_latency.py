"""
scripts/run_step_11_5_5_fresh_l5_latency.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Fresh end-to-end L5 latency validation using an isolated empty cache.
Measures true uncached end-to-end latency, stage breakdown (C1/C2/C3/C4/D1-D8),
fast-path eligibility & execution, model residency, and CPU/RAM utilization.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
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


FRESH_CASES = [
    CASES[0],  # Incorrect Rs. 12,000 annual PM-KISAN claim -> CONTRADICTED
    CASES[1],  # Correct Rs. 6,000 annual PM-KISAN claim -> SUPPORTED
    {
        "case_id": "FRESH-L5-CASE3-CONDITIONAL",
        "scheme": "PM-KISAN",
        "reference_date": "2024-06-01",
        "expected_verdict": None,  # Conditional/non-numerical claim expected to require full C4
        "answer": "Under PM-KISAN, eligible farmer families must complete e-KYC requirements unless exempted by applicable rules.",
    },
]


def _ollama_ps() -> str:
    try:
        res = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10)
        return res.stdout.strip()
    except Exception as exc:
        return f"error: {exc}"


def main() -> None:
    cache_dir = PROJECT_ROOT / "cache" / "step_11_5_5_fresh_l5"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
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
        enable_deterministic_numeric_fast_path=True,
    )

    state: dict[str, Any] = {"llm_calls": [], "stage_times": {}, "c3_retrieval_s": 0.0}
    _instrument_service(svc, state)

    # Also instrument C3 retrieval directly
    orig_retrieve = svc.evidence_retriever.retrieve_evidence
    @functools.wraps(orig_retrieve)
    def wrapped_retrieve(*a, **kw):
        t0 = time.perf_counter()
        out = orig_retrieve(*a, **kw)
        state["c3_retrieval_s"] = round(state.get("c3_retrieval_s", 0.0) + (time.perf_counter() - t0), 3)
        return out
    svc.evidence_retriever.retrieve_evidence = wrapped_retrieve

    results = []
    for idx, case in enumerate(FRESH_CASES, start=1):
        state["llm_calls"] = []
        state["stage_times"] = {}
        state["c3_retrieval_s"] = 0.0
        svc._fast_path_audit_log = []

        residency_before = _ollama_ps()
        vm_before = psutil.virtual_memory()
        psutil.cpu_percent(interval=None)
        t0 = time.perf_counter()
        resp = svc.verify_answer(
            answer=case["answer"],
            scheme=case["scheme"],
            reference_date=case["reference_date"],
            source_answer_id=f"FRESH-L5-{case['case_id']}",
            enable_external_search=False,
            persist=False,
        )
        total_s = time.perf_counter() - t0
        cpu_after = psutil.cpu_percent(interval=None)
        vm_after = psutil.virtual_memory()
        residency_after = _ollama_ps()

        actual_verdict = resp.overall_decision.category if resp.overall_decision else "UNKNOWN"
        c4_calls = [c for c in state["llm_calls"] if c.get("stage") == "C4_match"]
        c1_c2_s = round(sum(c.get("wall_s", 0.0) for c in state["llm_calls"] if c.get("stage") in ("C1_extract", "C2_classify")), 3)
        c4_s = round(sum(c.get("wall_s", 0.0) for c in c4_calls), 3)
        any_cache_hit = any(c.get("cache_hit", False) for c in state["llm_calls"])

        entry = {
            "run_order": idx,
            "run_condition": "cold_start_and_model_load" if idx == 1 else "warm_model_fresh_input",
            "case_id": case["case_id"],
            "scheme": case["scheme"],
            "reference_date": case["reference_date"],
            "expected_verdict": case["expected_verdict"],
            "actual_verdict": actual_verdict,
            "verdict_match": (actual_verdict == case["expected_verdict"]) if case["expected_verdict"] else None,
            "claim_count": len(resp.claims),
            "wall_clock_s": round(total_s, 3),
            "c1_c2_inference_s": c1_c2_s,
            "c3_retrieval_and_embed_s": state["c3_retrieval_s"],
            "c4_inference_s": c4_s,
            "stage_times_s": dict(state["stage_times"]),
            "llm_call_count": len(state["llm_calls"]),
            "c4_call_count": len(c4_calls),
            "any_cache_hit": any_cache_hit,
            "fast_path_audit": list(svc._fast_path_audit_log),
            "llm_calls": list(state["llm_calls"]),
            "model_residency_before": residency_before,
            "model_residency_after": residency_after,
            "ram_before_gb": round(vm_before.available / (1024**3), 2),
            "ram_after_gb": round(vm_after.available / (1024**3), 2),
            "cpu_pct_during_run": cpu_after,
        }
        results.append(entry)
        print(
            f"[{idx}/3] {case['case_id']}: verdict={actual_verdict} (expected={case['expected_verdict']}) "
            f"wall={total_s:.2f}s llm={len(state['llm_calls'])} c4={len(c4_calls)} cache_hit={any_cache_hit} "
            f"fast_path={[fp.get('eligible') for fp in svc._fast_path_audit_log]}"
        )

    out_path = PROJECT_ROOT / "research" / "reports" / "step_11_5_5_fresh_latency_results.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "profile": "L5",
                "cache_dir": str(cache_dir),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved fresh latency results to {out_path}")


if __name__ == "__main__":
    main()
