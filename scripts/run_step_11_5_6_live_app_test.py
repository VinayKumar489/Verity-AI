"""
scripts/run_step_11_5_6_live_app_test.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bounded 3-case live HTTP application validation for Phase 11.5.6 against
the running local FastAPI backend (http://127.0.0.1:8000) under canonical O0.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parent.parent / "research" / "reports" / "step_11_5_6_live_application_validation.json"

CASES = [
    {
        "case": "Test Case A",
        "scheme": "PM-KISAN",
        "reference_date": "2024-06-01",
        "answer": "Under the PM-KISAN scheme, eligible farmer families receive financial assistance of Rs. 6,000 per year in three equal instalments.",
        "expected": "SUPPORTED",
    },
    {
        "case": "Test Case B",
        "scheme": "PM-KISAN",
        "reference_date": "2024-06-01",
        "answer": "Under the PM-KISAN scheme, eligible farmer families receive financial assistance of Rs. 12,000 per year in three equal instalments.",
        "expected": "CONTRADICTED (critical-attribute-sensitive expectation; O0 historical aggregation may yield PARTIALLY_SUPPORTED if decomposed into 2 claims)",
    },
    {
        "case": "Test Case C",
        "scheme": "PM Ujjwala Yojana",
        "reference_date": "2024-06-01",
        "answer": "Under Pradhan Mantri Ujjwala Yojana (PMUY), eligible adult women from BPL households receive a deposit-free LPG connection.",
        "expected": "SUPPORTED (official PMUY guidelines)",
    },
]


def get_json(url: str, timeout: float = 10.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    runtime = get_json(f"{BASE}/api/v1/health/runtime")
    health = get_json(f"{BASE}/api/v1/health")
    db_health = get_json(f"{BASE}/api/v1/health/database")

    results = []
    for idx, c in enumerate(CASES, start=1):
        cid = f"step-11-5-6-live-{idx}-{int(time.time())}"
        observed_stages: list[dict[str, Any]] = []
        stop_poll = threading.Event()

        def poll() -> None:
            while not stop_poll.is_set():
                try:
                    p = get_json(f"{BASE}/api/v1/verify/progress/{cid}", timeout=3.0)
                    if p.get("stage") and (not observed_stages or observed_stages[-1]["stage"] != p["stage"]):
                        observed_stages.append({"stage": p["stage"], "elapsed_s": p.get("elapsed_s"), "total_claims": p.get("total_claims")})
                except Exception:
                    pass
                stop_poll.wait(1.5)

        t_poll = threading.Thread(target=poll, daemon=True)
        t_poll.start()
        t0 = time.perf_counter()
        resp = post_json(
            f"{BASE}/api/v1/verify",
            {
                "answer": c["answer"],
                "scheme": c["scheme"],
                "reference_date": c["reference_date"],
                "source_answer_id": cid,
                "enable_external_search": False,
                "persist": True,
                "client_request_id": cid,
            },
        )
        wall_s = round(time.perf_counter() - t0, 2)
        stop_poll.set()
        t_poll.join(timeout=2.0)

        vid = resp.get("verification_id")
        hist_ok = False
        if vid:
            hdetail = get_json(f"{BASE}/api/v1/verifications/{vid}", timeout=10.0)
            hist_ok = str(hdetail.get("id")) == str(vid)

        overall = (resp.get("overall_decision") or {}).get("category")
        results.append({
            "case": c["case"],
            "scheme": c["scheme"],
            "reference_date": c["reference_date"],
            "expected": c["expected"],
            "actual_overall_verdict": overall,
            "claim_count": resp.get("claim_count"),
            "claims": [
                {
                    "claim_text": cl.get("claim_text"),
                    "verdict": (cl.get("final_decision") or {}).get("category"),
                    "evidence_count": cl.get("evidence_count"),
                }
                for cl in resp.get("claims", [])
            ],
            "wall_clock_s": wall_s,
            "processing_time_ms": resp.get("processing_time_ms"),
            "verification_id": vid,
            "persistence_status": resp.get("persistence_status"),
            "history_retrieval_verified": hist_ok,
            "observed_progress_stages": observed_stages,
        })
        print(
            f"[{c['case']}] actual={overall} claims={resp.get('claim_count')} wall={wall_s}s "
            f"persist={resp.get('persistence_status')} hist_ok={hist_ok} stages={[s['stage'] for s in observed_stages]}",
            flush=True,
        )

    OUT.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "health": health,
                "database_health": db_health,
                "runtime_profile": runtime,
                "live_cases": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved live validation results to {OUT}")


if __name__ == "__main__":
    main()
