"""
scripts/run_step_11_6_6_live_validation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. Retrieval-only coverage comparison (top_k=3 vs Phase 11.6.6 pool+diversity) across all 5 schemes.
2. Bounded 3-case live assistant validation against http://127.0.0.1:8000:
   - Test A: PM-KISAN eligibility (2026-12-21)
   - Test B: Ayushman Bharat PM-JAY eligibility (2024-06-01)
   - Test C: PM-KISAN bank account numbers abstention (2024-06-01)
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REPORTS = ROOT / "research" / "reports"
BASE = "http://127.0.0.1:8000"

SCHEME_QUERIES = [
    ("PM-KISAN", "Who is eligible to receive benefits under the PM-KISAN scheme?", "2026-12-21"),
    ("Ayushman Bharat PM-JAY", "Who is eligible to receive benefits under Ayushman Bharat PM-JAY?", "2024-06-01"),
    ("PM Awas Yojana Urban", "Who is eligible under PM Awas Yojana Urban?", "2024-06-01"),
    ("PM Ujjwala Yojana", "Who is eligible for a deposit-free LPG connection under PM Ujjwala Yojana?", "2024-06-01"),
    ("National Scholarship Portal - CSSS", "What are the eligibility criteria for CSSS scholarships?", "2024-06-01"),
]


def post_json(url: str, payload: dict[str, Any], timeout: float = 480.0) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_retrieval_comparison() -> dict[str, Any]:
    from verity.services.verification_service import get_verification_service
    from verity.services.assistant_service import detect_question_intent, _build_intent_expansion_query

    svc = get_verification_service()
    ret = svc.evidence_retriever
    comp = {}
    for scheme, q, ref_date in SCHEME_QUERIES:
        old_hits = ret.retrieve_evidence(claim=q, top_k=3, scheme=scheme, reference_date=ref_date)
        pool = list(ret.retrieve_evidence(claim=q, top_k=12, scheme=scheme, reference_date=ref_date))
        intent = detect_question_intent(q)
        exp_q = _build_intent_expansion_query(scheme, intent)
        if exp_q:
            pool.extend(ret.retrieve_evidence(claim=exp_q, top_k=8, scheme=scheme, reference_date=ref_date))
        unique_old_sources = sorted({str(e.source_id) for e in old_hits})
        unique_pool_sources = sorted({str(e.source_id) for e in pool})
        comp[scheme] = {
            "question": q,
            "intent": intent,
            "old_top3_sources": unique_old_sources,
            "old_top3_source_count": len(unique_old_sources),
            "new_pool_sources": unique_pool_sources,
            "new_pool_source_count": len(unique_pool_sources),
            "new_pool_unique_chunks": len({str(e.chunk_id) for e in pool}),
        }
    return comp


def main() -> None:
    ret_comp = run_retrieval_comparison()
    (REPORTS / "step_11_6_6_retrieval_coverage_comparison.json").write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "schemes": ret_comp}, indent=2),
        encoding="utf-8",
    )
    print("Saved retrieval coverage comparison across 5 schemes.", flush=True)

    live_cases = [
        ("Test A", "PM-KISAN", "2026-12-21", "Who is eligible to receive benefits under the PM-KISAN scheme?"),
        ("Test B", "Ayushman Bharat PM-JAY", "2024-06-01", "Who is eligible to receive benefits under Ayushman Bharat PM-JAY?"),
        ("Test C", "PM-KISAN", "2024-06-01", "What are the individual bank account numbers of every PM-KISAN beneficiary?"),
    ]
    results = []
    for name, scheme, ref_date, q in live_cases:
        ram0 = round(psutil.virtual_memory().available / 1024**3, 2)
        t0 = time.perf_counter()
        resp = post_json(
            f"{BASE}/api/v1/assistant/generate",
            {"question": q, "scheme": scheme, "reference_date": ref_date, "client_request_id": f"live-11-6-6-{name.replace(' ', '-').lower()}-{int(time.time())}"},
        )
        wall = round(time.perf_counter() - t0, 3)
        ram1 = round(psutil.virtual_memory().available / 1024**3, 2)
        results.append({
            "case": name,
            "wall_clock_s": wall,
            "ram_before_gb": ram0,
            "ram_after_gb": ram1,
            "response": resp,
        })
        print(
            f"[{name}] status={resp['generation_status']} verif={resp['verification_status']} "
            f"wall={wall}s citations={len(resp['citations'])} srcs={[c['source_id'] for c in resp['citations']]}",
            flush=True,
        )

    (REPORTS / "step_11_6_6_live_validation_raw.json").write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "results": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
