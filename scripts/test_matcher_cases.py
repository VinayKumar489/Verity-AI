"""Test BENCH-JAY-007 and BENCH-JAY-008 through VerificationService."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.services.verification_service import get_verification_service

bench_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
with open(bench_path, "r", encoding="utf-8") as f:
    records = {r["case_id"]: r for r in [json.loads(line) for line in f if line.strip()]}

service = get_verification_service()

for cid in ["BENCH-JAY-007", "BENCH-JAY-008"]:
    rec = records[cid]
    print(f"\nTesting {cid} ({rec['scheme']}):")
    print(f"Claim: {rec['claim_text']}")
    resp = service.verify_answer(
        answer=rec["claim_text"],
        scheme=rec["scheme"],
        reference_date=rec.get("reference_date"),
        persist=False,
    )
    print(f"  Response Status: {resp.status}")
    print(f"  Overall Decision: {resp.overall_decision.category if resp.overall_decision else None}")
    for c in resp.claims:
        print(f"    Claim: {c.claim_text}")
        print(f"    Status: {c.status}")
        print(f"    Decision: {c.final_decision.category if c.final_decision else None}")
        print(f"    Evidence Count: {c.evidence_count}")
