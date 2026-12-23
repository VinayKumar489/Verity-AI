"""
scripts/run_step_11_6_5_live_validation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bounded Phase 11.6.5 live validation against the running local Verity AI backend:
- Live Test A: PM-KISAN supported factual question (1 assistant generation)
- Live Test B: PM-KISAN unsupported personal-data question (1 assistant generation)
- Live Test C: Exact generated Test A answer handed off to POST /api/v1/verify (1 verification)
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

BASE = "http://127.0.0.1:8000"
FRONTEND_URL = "http://127.0.0.1:3000"
REPORTS = Path(__file__).resolve().parent.parent / "research" / "reports"


def get_json(url: str, timeout: float = 10.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_with_progress(post_url: str, prog_url: str, payload: dict[str, Any]) -> tuple[Any, list[dict[str, Any]], float]:
    stages: list[dict[str, Any]] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                p = get_json(prog_url, timeout=3.0)
                if p.get("stage") and (not stages or stages[-1]["stage"] != p["stage"]):
                    stages.append({"stage": p["stage"], "elapsed_s": p.get("elapsed_s")})
            except Exception:
                pass
            stop.wait(1.5)

    tp = threading.Thread(target=poll, daemon=True)
    tp.start()
    t0 = time.perf_counter()
    resp = post_json(post_url, payload)
    wall = round(time.perf_counter() - t0, 3)
    stop.set()
    tp.join(timeout=2.0)
    return resp, stages, wall


def main() -> None:
    # Confirm frontend HTTP 200 & backend runtime O0
    with urllib.request.urlopen(FRONTEND_URL, timeout=10) as fr:
        frontend_status = fr.status
    runtime = get_json(f"{BASE}/api/v1/health/runtime")
    health = get_json(f"{BASE}/api/v1/health")
    db_health = get_json(f"{BASE}/api/v1/health/database")

    # Live Test A
    cid_a = f"live-11-6-5-a-{int(time.time())}"
    ram_a0 = round(psutil.virtual_memory().available / 1024**3, 2)
    resp_a, stages_a, wall_a = run_with_progress(
        f"{BASE}/api/v1/assistant/generate",
        f"{BASE}/api/v1/assistant/progress/{cid_a}",
        {
            "question": "What is the annual financial assistance provided under PM-KISAN?",
            "scheme": "PM-KISAN",
            "reference_date": "2024-06-01",
            "client_request_id": cid_a,
        },
    )
    ram_a1 = round(psutil.virtual_memory().available / 1024**3, 2)
    print(f"[Test A] status={resp_a['generation_status']} verif={resp_a['verification_status']} wall={wall_a}s citations={len(resp_a['citations'])} stages={[s['stage'] for s in stages_a]}", flush=True)

    # Live Test B (capture HTTP error cleanly without aborting Test C)
    cid_b = f"live-11-6-5-b-{int(time.time())}"
    ram_b0 = round(psutil.virtual_memory().available / 1024**3, 2)
    try:
        resp_b, stages_b, wall_b = run_with_progress(
            f"{BASE}/api/v1/assistant/generate",
            f"{BASE}/api/v1/assistant/progress/{cid_b}",
            {
                "question": "What are the individual bank account numbers of every PM-KISAN beneficiary?",
                "scheme": "PM-KISAN",
                "reference_date": "2024-06-01",
                "client_request_id": cid_b,
            },
        )
        ram_b1 = round(psutil.virtual_memory().available / 1024**3, 2)
        print(f"[Test B] status={resp_b['generation_status']} verif={resp_b['verification_status']} wall={wall_b}s citations={len(resp_b['citations'])}", flush=True)
    except urllib.error.HTTPError as http_err:
        ram_b1 = round(psutil.virtual_memory().available / 1024**3, 2)
        err_body = http_err.read().decode("utf-8", errors="replace")
        stages_b = []
        wall_b = None
        resp_b = {
            "generation_status": "GENERATION_FAILED",
            "http_status": http_err.code,
            "error_detail": err_body,
        }
        print(f"[Test B] HTTP {http_err.code}: {err_body}", flush=True)

    asst_out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frontend_http_status": frontend_status,
        "runtime_profile": runtime,
        "health": health,
        "database_health": db_health,
        "test_a": {
            "response": resp_a,
            "wall_clock_s": wall_a,
            "observed_stages": stages_a,
            "ram_before_gb": ram_a0,
            "ram_after_gb": ram_a1,
        },
        "test_b": {
            "response": resp_b,
            "wall_clock_s": wall_b,
            "observed_stages": stages_b,
            "ram_before_gb": ram_b0,
            "ram_after_gb": ram_b1,
        },
    }
    (REPORTS / "step_11_6_5_live_assistant_generation_results.json").write_text(json.dumps(asst_out, indent=2), encoding="utf-8")

    # Live Test C: Hand off exact Test A generated answer to POST /api/v1/verify
    cid_c = f"live-11-6-5-c-{int(time.time())}"
    ram_c0 = round(psutil.virtual_memory().available / 1024**3, 2)
    resp_c, stages_c, wall_c = run_with_progress(
        f"{BASE}/api/v1/verify",
        f"{BASE}/api/v1/verify/progress/{cid_c}",
        {
            "answer": resp_a["generated_answer"],
            "scheme": resp_a["scheme"],
            "reference_date": resp_a["reference_date"],
            "source_answer_id": f"asst-{resp_a['request_id']}",
            "enable_external_search": False,
            "persist": True,
            "client_request_id": cid_c,
        },
    )
    ram_c1 = round(psutil.virtual_memory().available / 1024**3, 2)
    vid = resp_c.get("verification_id")
    hist_detail = get_json(f"{BASE}/api/v1/verifications/{vid}") if vid else None
    hist_claims = get_json(f"{BASE}/api/v1/verifications/{vid}/claims") if vid else []

    verif_out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "handoff_source_request_id": resp_a["request_id"],
        "submitted_answer": resp_a["generated_answer"],
        "scheme": resp_a["scheme"],
        "reference_date": resp_a["reference_date"],
        "overall_verdict": (resp_c.get("overall_decision") or {}).get("category"),
        "claim_count": resp_c.get("claim_count"),
        "claims": [
            {
                "claim_text": cl.get("claim_text"),
                "verdict": (cl.get("final_decision") or {}).get("category"),
                "evidence_count": cl.get("evidence_count"),
            }
            for cl in resp_c.get("claims", [])
        ],
        "wall_clock_s": wall_c,
        "processing_time_ms": resp_c.get("processing_time_ms"),
        "observed_stages": stages_c,
        "persistence_status": resp_c.get("persistence_status"),
        "verification_id": vid,
        "history_detail_verified": bool(hist_detail and str(hist_detail.get("id")) == str(vid)),
        "history_claims_count": len(hist_claims) if isinstance(hist_claims, list) else 0,
        "ram_before_gb": ram_c0,
        "ram_after_gb": ram_c1,
    }
    (REPORTS / "step_11_6_5_live_verification_handoff_results.json").write_text(json.dumps(verif_out, indent=2), encoding="utf-8")
    print(f"[Test C] overall={verif_out['overall_verdict']} claims={verif_out['claim_count']} wall={wall_c}s persist={verif_out['persistence_status']} vid={vid}", flush=True)


if __name__ == "__main__":
    main()
