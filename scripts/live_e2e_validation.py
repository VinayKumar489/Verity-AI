"""
scripts/live_e2e_validation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Controlled live end-to-end integration validation script for Verity AI backend.

Validates:
1. Preflight configuration, credentials check (masked), and live Neon connectivity.
2. FastAPI application initialization and health endpoints.
3. Verification pipeline execution via POST /api/v1/verify on PM-KISAN answer.
4. Live Neon database persistence across all 6 models with foreign-key verification.
5. Read-only Verification History API endpoints (all 5 endpoints).
6. Non-destructive error handling and edge cases (404 missing UUID, 422 malformed UUID).

Security:
Zero raw credentials, connection strings, or API keys are printed or logged.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Use currently active Gemini model endpoint if default was gemini-2.0-flash
if os.environ.get("LLM__MODEL") is None:
    from verity.config import get_settings as _gs
    if _gs().llm.model == "gemini-2.0-flash":
        os.environ["LLM__MODEL"] = "gemini-2.5-flash"
        _gs.cache_clear()

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.api.main import create_app
from verity.config import get_settings
from verity.db.models import (
    ClaimRecord,
    EvidenceRecord,
    ExternalSearchLog,
    ProvenanceRecord,
    VerificationRun,
    VerificationSignal,
)
from verity.db.session import (
    check_database_connectivity,
    dispose_engine,
    get_engine,
    get_session_factory,
    mask_database_url,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("live_e2e_validation")


def run_validation() -> dict[str, Any]:
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "preflight": {},
        "health_checks": {},
        "verification_pipeline": {},
        "database_persistence": {},
        "history_api": {},
        "edge_case_checks": {},
        "errors": [],
    }

    print("=" * 80)
    print("VERITY AI – LIVE END-TO-END BACKEND VALIDATION")
    print("=" * 80)

    # ── Phase 1: Preflight ─────────────────────────────────────────────────────
    print("\n[Phase 1] Preflight & Environment Checks...")
    settings = get_settings()
    has_db_url = bool(settings.database_url and str(settings.database_url).strip())
    has_gemini = bool(settings.gemini_api_key and str(settings.gemini_api_key).strip())
    has_tavily = bool(settings.tavily_api_key and str(settings.tavily_api_key).strip())

    report["preflight"]["database_configured"] = has_db_url
    report["preflight"]["gemini_configured"] = has_gemini
    report["preflight"]["tavily_configured"] = has_tavily
    report["preflight"]["embedding_model"] = settings.embedding.model_name
    report["preflight"]["embedding_dim"] = settings.embedding.embedding_dim

    print(f"  - Database URL configured: {has_db_url} ({mask_database_url(settings.database_url)})")
    print(f"  - Gemini API Key configured: {has_gemini}")
    print(f"  - Tavily API Key configured: {has_tavily}")
    print(f"  - Embedding model: {settings.embedding.model_name} (dim={settings.embedding.embedding_dim})")

    if not has_db_url:
        print("ERROR: DATABASE_URL is not configured. Aborting live test.")
        report["errors"].append("DATABASE_URL not configured")
        return report

    # Check live DB connectivity
    db_connected = check_database_connectivity()
    report["preflight"]["database_connected"] = db_connected
    print(f"  - Live Neon PostgreSQL connectivity (SELECT 1): {db_connected}")
    if not db_connected:
        print("ERROR: Live database connection failed. Aborting live test.")
        report["errors"].append("Database connectivity failed")
        return report

    # ── Phase 2: App & Health Checks ───────────────────────────────────────────
    print("\n[Phase 2] Initializing FastAPI App & Health Endpoints...")
    app = create_app()
    client = TestClient(app)

    # 1. Root info
    r_info = client.get("/")
    assert r_info.status_code == 200, f"Root info failed: {r_info.status_code}"
    print(f"  - GET / -> HTTP 200 OK (status={r_info.json().get('status')})")

    # 2. Unversioned /health
    r_h = client.get("/health")
    assert r_h.status_code == 200, f"Unversioned /health failed: {r_h.status_code}"
    print(f"  - GET /health -> HTTP 200 OK (status={r_h.json().get('status')})")

    # 3. Versioned /api/v1/health
    r_v1_h = client.get("/api/v1/health")
    assert r_v1_h.status_code == 200, f"/api/v1/health failed: {r_v1_h.status_code}"
    print(f"  - GET /api/v1/health -> HTTP 200 OK ({r_v1_h.json().get('status')})")

    # 4. Versioned /api/v1/health/database
    r_v1_h_db = client.get("/api/v1/health/database")
    assert r_v1_h_db.status_code == 200, f"/api/v1/health/database failed: {r_v1_h_db.status_code}"
    report["health_checks"]["health_database"] = r_v1_h_db.json()
    print(f"  - GET /api/v1/health/database -> HTTP 200 OK ({r_v1_h_db.json()})")

    # ── Phase 3: Execute Verification Pipeline ─────────────────────────────────
    print("\n[Phase 3] Executing Verification Pipeline (POST /api/v1/verify)...")
    source_answer_id = f"ans-pmk-e2e-{uuid.uuid4().hex[:8]}"
    test_answer = (
        "Under the PM-KISAN scheme, eligible farmer families receive financial assistance "
        "of ₹6,000 per year, provided in three equal installments of ₹2,000 each."
    )
    payload = {
        "answer": test_answer,
        "scheme": "PM-KISAN",
        "reference_date": "2024-01-01",
        "source_answer_id": source_answer_id,
        "persist": True,
    }

    print(f"  - Input answer: {test_answer}")
    print(f"  - Scheme: {payload['scheme']}")
    print(f"  - Reference date: {payload['reference_date']}")
    print(f"  - Source answer ID: {source_answer_id}")
    print(f"  - Persist flag: {payload['persist']}")

    v_start = datetime.now(timezone.utc)
    resp = client.post("/api/v1/verify", json=payload)
    v_duration_sec = (datetime.now(timezone.utc) - v_start).total_seconds()

    print(f"  - POST /api/v1/verify responded with HTTP {resp.status_code} in {v_duration_sec:.2f}s")
    if resp.status_code != 200:
        print(f"ERROR: Verify endpoint returned HTTP {resp.status_code}: {resp.text}")
        report["errors"].append(f"Verify endpoint HTTP {resp.status_code}: {resp.text}")
        return report

    v_data = resp.json()
    verification_id = v_data.get("verification_id")
    request_id = v_data.get("request_id")
    persistence_status = v_data.get("persistence_status")
    claims_count = v_data.get("claim_count", 0)
    claims = v_data.get("claims", [])
    overall_status = v_data.get("status")

    report["verification_pipeline"] = {
        "status_code": resp.status_code,
        "duration_sec": v_duration_sec,
        "request_id": request_id,
        "verification_id": verification_id,
        "persistence_status": persistence_status,
        "status": overall_status,
        "claim_count": claims_count,
        "summary": v_data.get("summary"),
        "processing_time_ms": v_data.get("processing_time_ms"),
        "external_search": v_data.get("external_search"),
    }

    print(f"  - Request ID: {request_id}")
    print(f"  - Verification ID: {verification_id}")
    print(f"  - Persistence Status: {persistence_status}")
    print(f"  - Overall Pipeline Status: {overall_status}")
    print(f"  - Claims Extracted: {claims_count}")
    print(f"  - Synthesis Summary: {v_data.get('summary')}")

    for idx, c in enumerate(claims):
        print(f"\n    [Claim {idx + 1}] ID: {c.get('claim_id')}")
        print(f"      Text: {c.get('claim_text')}")
        print(f"      Status: {c.get('status')}")
        cls_info = c.get("classification") or {}
        print(f"      Category: {cls_info.get('primary_category')} (conf={cls_info.get('confidence')})")
        ev_list = c.get("ranked_evidence") or []
        print(f"      Retrieved Evidence Passages: {len(ev_list)}")
        for e_idx, ev in enumerate(ev_list[:3]):
            print(f"        (Ev {e_idx + 1}) Rank {ev.get('rank')} [{ev.get('relationship')}]: {ev.get('doc_title')} (score={ev.get('ranking_score')})")

    assert verification_id is not None, "verification_id was not returned in response"
    assert persistence_status == "PERSISTED", f"Expected persistence_status='PERSISTED', got '{persistence_status}'"

    # ── Phase 4: Direct Live Neon Database Inspection ──────────────────────────
    print("\n[Phase 4] Direct Live Neon PostgreSQL Inspection (Read-Only SELECTs)...")
    factory = get_session_factory()
    v_uuid = uuid.UUID(verification_id)

    with factory() as session:
        # 1. verification_runs
        run_row = session.scalar(select(VerificationRun).where(VerificationRun.id == v_uuid))
        assert run_row is not None, f"VerificationRun {v_uuid} not found in Neon database!"
        print(f"  - [verification_runs] Found row:")
        print(f"      id: {run_row.id}")
        print(f"      request_id: {run_row.request_id}")
        print(f"      status: {run_row.status}")
        print(f"      claims_count: {run_row.claims_count}")
        print(f"      query_scheme: {run_row.query_scheme}")
        print(f"      processing_time_ms: {run_row.processing_time_ms}")
        print(f"      created_at: {run_row.created_at}")

        report["database_persistence"]["verification_run"] = {
            "id": str(run_row.id),
            "request_id": run_row.request_id,
            "status": run_row.status,
            "claims_count": run_row.claims_count,
            "query_scheme": run_row.query_scheme,
            "processing_time_ms": run_row.processing_time_ms,
        }

        # 2. claims
        claim_rows = list(session.scalars(
            select(ClaimRecord)
            .where(ClaimRecord.verification_id == v_uuid)
            .order_by(ClaimRecord.claim_index.asc())
        ).all())
        print(f"\n  - [claims] Found {len(claim_rows)} claim record(s) linked to run:")
        report["database_persistence"]["claims"] = []

        total_evidence_rows = 0
        total_signal_rows = 0
        total_provenance_rows = 0

        for cr in claim_rows:
            assert cr.verification_id == v_uuid, "Foreign key mismatch on claim"
            claim_info = {
                "id": str(cr.id),
                "claim_identifier": cr.claim_identifier,
                "claim_index": cr.claim_index,
                "claim_text": cr.claim_text,
                "status": cr.status,
                "category": cr.classification_category,
                "confidence": cr.classification_confidence,
            }
            print(f"      Claim #{cr.claim_index} (id={cr.id}, ident={cr.claim_identifier}): {cr.claim_text[:60]}... [status={cr.status}, cat={cr.classification_category}]")

            # 3. evidence_records for this claim
            ev_rows = list(session.scalars(
                select(EvidenceRecord)
                .where(EvidenceRecord.claim_id == cr.id)
                .order_by(EvidenceRecord.rank.asc())
            ).all())
            total_evidence_rows += len(ev_rows)
            claim_info["evidence_count"] = len(ev_rows)
            for ev in ev_rows:
                assert ev.claim_id == cr.id, "Foreign key mismatch on evidence"
                # 4. provenance_records for this evidence
                prov_rows = list(session.scalars(
                    select(ProvenanceRecord).where(ProvenanceRecord.evidence_record_id == ev.id)
                ).all())
                total_provenance_rows += len(prov_rows)

            # 5. verification_signals for this claim
            sig_rows = list(session.scalars(
                select(VerificationSignal)
                .where(VerificationSignal.claim_id == cr.id)
                .order_by(VerificationSignal.created_at.asc())
            ).all())
            total_signal_rows += len(sig_rows)
            claim_info["signal_count"] = len(sig_rows)
            claim_info["signal_names"] = [s.signal_name for s in sig_rows]
            print(f"        -> Evidence rows: {len(ev_rows)}, Signal rows: {len(sig_rows)} ({[s.signal_name for s in sig_rows]})")

            report["database_persistence"]["claims"].append(claim_info)

        # 6. external_search_logs
        search_rows = list(session.scalars(
            select(ExternalSearchLog).where(ExternalSearchLog.verification_id == v_uuid)
        ).all())
        print(f"\n  - [external_search_logs] Found {len(search_rows)} external search log(s)")
        print(f"  - Total Rows Persisted in Neon:")
        print(f"      verification_runs: 1")
        print(f"      claims: {len(claim_rows)}")
        print(f"      evidence_records: {total_evidence_rows}")
        print(f"      verification_signals: {total_signal_rows}")
        print(f"      provenance_records: {total_provenance_rows}")
        print(f"      external_search_logs: {len(search_rows)}")

        report["database_persistence"]["total_counts"] = {
            "verification_runs": 1,
            "claims": len(claim_rows),
            "evidence_records": total_evidence_rows,
            "verification_signals": total_signal_rows,
            "provenance_records": total_provenance_rows,
            "external_search_logs": len(search_rows),
        }

    # ── Phase 5: Verification History API Testing ──────────────────────────────
    print("\n[Phase 5] Testing All 5 Verification History API Endpoints...")

    # Endpoint 1: GET /api/v1/verifications
    r_list = client.get("/api/v1/verifications?limit=10&offset=0")
    assert r_list.status_code == 200, f"History list failed: {r_list.status_code}"
    list_data = r_list.json()
    print(f"  1. GET /api/v1/verifications -> HTTP 200 OK (total={list_data.get('total')}, items={len(list_data.get('items', []))})")
    assert list_data.get("total", 0) >= 1, "Expected total >= 1 in verifications list"
    # Verify our run is in the list
    matching_in_list = [item for item in list_data.get("items", []) if item["id"] == verification_id]
    assert len(matching_in_list) == 1, f"Run {verification_id} not found in history list"
    print(f"     Found run {verification_id} in list response (request_id={matching_in_list[0].get('request_id')})")
    report["history_api"]["get_verifications"] = {
        "status_code": 200,
        "total": list_data.get("total"),
        "found_run": True,
    }

    # Endpoint 2: GET /api/v1/verifications/{verification_id}
    r_run = client.get(f"/api/v1/verifications/{verification_id}")
    assert r_run.status_code == 200, f"History run detail failed: {r_run.status_code}"
    run_detail = r_run.json()
    print(f"  2. GET /api/v1/verifications/{verification_id} -> HTTP 200 OK")
    assert run_detail["id"] == verification_id
    assert run_detail["request_id"] == request_id
    assert run_detail["status"] == overall_status
    assert test_answer in run_detail["input_answer"]
    report["history_api"]["get_verification_detail"] = {
        "status_code": 200,
        "id": run_detail["id"],
        "status": run_detail["status"],
        "claims_count": run_detail["claims_count"],
    }

    # Endpoint 3: GET /api/v1/verifications/{verification_id}/claims
    r_claims = client.get(f"/api/v1/verifications/{verification_id}/claims")
    assert r_claims.status_code == 200, f"History run claims failed: {r_claims.status_code}"
    claims_history = r_claims.json()
    print(f"  3. GET /api/v1/verifications/{verification_id}/claims -> HTTP 200 OK ({len(claims_history)} claims)")
    assert len(claims_history) == len(claim_rows)
    # Check claim ordering by claim_index
    indices = [c["claim_index"] for c in claims_history]
    assert indices == sorted(indices), "Claims not sorted by claim_index"
    report["history_api"]["get_run_claims"] = {
        "status_code": 200,
        "count": len(claims_history),
        "claims": [{"id": c["id"], "index": c["claim_index"], "ident": c["claim_identifier"]} for c in claims_history],
    }

    # Endpoints 4 & 5: Evidence and Signals for each claim
    report["history_api"]["claims_detail"] = []
    for c in claims_history:
        c_id = c["id"]

        # Endpoint 4: GET /api/v1/claims/{claim_id}/evidence
        r_ev = client.get(f"/api/v1/claims/{c_id}/evidence")
        assert r_ev.status_code == 200, f"History claim evidence failed: {r_ev.status_code}"
        ev_history = r_ev.json()
        print(f"  4. GET /api/v1/claims/{c_id}/evidence -> HTTP 200 OK ({len(ev_history)} evidence records)")
        # Check ordering by rank
        ranks = [e["rank"] for e in ev_history]
        assert ranks == sorted(ranks), "Evidence not sorted by rank"

        # Endpoint 5: GET /api/v1/claims/{claim_id}/signals
        r_sig = client.get(f"/api/v1/claims/{c_id}/signals")
        assert r_sig.status_code == 200, f"History claim signals failed: {r_sig.status_code}"
        sig_history = r_sig.json()
        print(f"  5. GET /api/v1/claims/{c_id}/signals -> HTTP 200 OK ({len(sig_history)} signals)")
        # Check structured JSON details
        for s in sig_history:
            if s.get("details"):
                assert isinstance(s["details"], dict), f"Signal {s['signal_name']} details not a dict"

        report["history_api"]["claims_detail"].append({
            "claim_id": c_id,
            "evidence_count": len(ev_history),
            "evidence_ranks": ranks,
            "signal_count": len(sig_history),
            "signals": [{"name": s["signal_name"], "status": s["signal_status"], "has_details": bool(s.get("details"))} for s in sig_history],
        })

    # ── Phase 6: Edge Cases & Error Handling ───────────────────────────────────
    print("\n[Phase 6] Edge Case & Non-Destructive Validation...")

    # Non-existent UUID -> 404
    non_existent = str(uuid.uuid4())
    r_404_run = client.get(f"/api/v1/verifications/{non_existent}")
    assert r_404_run.status_code == 404, f"Expected 404, got {r_404_run.status_code}"
    print(f"  - GET /api/v1/verifications/{non_existent} -> HTTP 404 Not Found")

    r_404_claims = client.get(f"/api/v1/verifications/{non_existent}/claims")
    assert r_404_claims.status_code == 404, f"Expected 404, got {r_404_claims.status_code}"
    print(f"  - GET /api/v1/verifications/{non_existent}/claims -> HTTP 404 Not Found")

    r_404_ev = client.get(f"/api/v1/claims/{non_existent}/evidence")
    assert r_404_ev.status_code == 404, f"Expected 404, got {r_404_ev.status_code}"
    print(f"  - GET /api/v1/claims/{non_existent}/evidence -> HTTP 404 Not Found")

    r_404_sig = client.get(f"/api/v1/claims/{non_existent}/signals")
    assert r_404_sig.status_code == 404, f"Expected 404, got {r_404_sig.status_code}"
    print(f"  - GET /api/v1/claims/{non_existent}/signals -> HTTP 404 Not Found")

    # Invalid UUID string -> 422
    r_422 = client.get("/api/v1/verifications/not-a-valid-uuid")
    assert r_422.status_code == 422, f"Expected 422, got {r_422.status_code}"
    print("  - GET /api/v1/verifications/not-a-valid-uuid -> HTTP 422 Unprocessable Entity")

    report["edge_case_checks"] = {
        "missing_run_404": True,
        "missing_claims_404": True,
        "missing_evidence_404": True,
        "missing_signals_404": True,
        "malformed_uuid_422": True,
    }

    print("\n" + "=" * 80)
    print("ALL LIVE END-TO-END VALIDATION STAGES PASSED SUCCESSFULLY!")
    print("=" * 80)

    # Save results summary to disk for reference
    out_path = PROJECT_ROOT / "data" / "live_e2e_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to: {out_path}")

    return report


if __name__ == "__main__":
    run_validation()
