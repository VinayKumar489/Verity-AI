"""
scripts/run_step_11_5_5_1_recovery.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bounded failure recovery for the 10 DEV cases that failed in L4/L5 due to
InvalidConfidenceError (confidence=2.0). Executes L6 and L7 on ONLY those 10 cases
while preserving behavioral invariance on the 90 previously successful cases.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verity.config import get_settings
get_settings.cache_clear()

from verity.evaluation.benchmark_loader import filter_records, load_benchmark_jsonl
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, SplitType
from verity.llm.ollama_client import OllamaClient

FAILED_CASE_IDS = [
    "BENCH-CSS-008",
    "BENCH-PMA-002",
    "BENCH-PMA-005",
    "BENCH-PMA-014",
    "BENCH-PMK-004",
    "BENCH-PMK-009",
    "BENCH-PMK-012",
    "BENCH-PMK-013",
    "BENCH-PMU-009",
    "BENCH-PMU-010",
]

SHARED_C12_CACHE = ROOT / "cache" / "step_11_5_5_shared_dev"
MATCHER_CACHE = ROOT / "cache" / "ollama"
REPORTS = ROOT / "research" / "reports"
RESULTS_DIR = ROOT / "data" / "evaluation" / "results"


def make_runner(profile: str) -> EvaluationRunner:
    cfg = EvaluationRunConfig(
        dataset_path=str(ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"),
        split=SplitType.DEV,
        allow_test=False,
        top_n_evidence=3,
        compact_schema=True,
        enable_period_aware_numerical_consistency=True,
        enable_evidence_grounded_numeric_precedence=True,
        enable_critical_claim_aggregation=True,
        enable_ultra_compact_evidence_matching=True,
        enable_deterministic_numeric_fast_path=(profile == "L7"),
        enable_ultra_compact_reliability_recovery=True,
    )
    runner = EvaluationRunner(config=cfg)
    svc = runner.service
    c12_client = OllamaClient(cache_dir=SHARED_C12_CACHE)
    svc._llm_client = c12_client
    svc.claim_extractor.llm_client = c12_client
    svc.claim_classifier.llm_client = c12_client
    # Keep matcher client pointed at MATCHER_CACHE so initial call hits exact L4/L5 raw output
    # and repair/fallback calls execute freshly and cache cleanly for L7!
    svc.claim_matcher._client = OllamaClient(cache_dir=MATCHER_CACHE)
    return runner


def main() -> None:
    all_records = list(load_benchmark_jsonl(ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"))
    dev_map = {r.case_id: r for r in filter_records(all_records, split=SplitType.DEV)}
    target_records = [dev_map[cid] for cid in FAILED_CASE_IDS]

    recovery_out = REPORTS / "step_11_5_5_1_failed_case_recovery_results.jsonl"
    if recovery_out.exists():
        recovery_out.unlink()

    recovered_by_profile: dict[str, dict[str, dict[str, Any]]] = {"L6": {}, "L7": {}}

    for profile in ("L6", "L7"):
        runner = make_runner(profile)
        svc = runner.service
        matcher = svc.claim_matcher

        for idx, rec in enumerate(target_records, start=1):
            matcher._recovery_audit_log = []
            svc._fast_path_audit_log = []
            t0 = time.perf_counter()
            eval_rec = runner.evaluate_case(rec)
            wall_s = round(time.perf_counter() - t0, 3)

            rec_dict = json.loads(eval_rec.model_dump_json())
            rec_dict["recovery_profile"] = profile
            rec_dict["recovery_wall_s"] = wall_s
            rec_dict["recovery_audit_log"] = list(matcher._recovery_audit_log)
            rec_dict["fast_path_audit_log"] = list(svc._fast_path_audit_log)

            with recovery_out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec_dict) + "\n")

            recovered_by_profile[profile][rec.case_id] = json.loads(eval_rec.model_dump_json())
            methods = [x.get("recovery_method") for x in matcher._recovery_audit_log]
            print(
                f"[{profile}] {idx}/10 {rec.case_id}: status={eval_rec.execution_status.value} "
                f"pred={eval_rec.predicted_category.value if eval_rec.predicted_category else None} "
                f"(gold={rec.expected_category.value}) wall={wall_s:.2f}s methods={methods}",
                flush=True,
            )

    # Reconstruct composite 100-case L6 and L7 JSONLs without modifying L4/L5
    for base_prof, comp_prof in (("L4", "L6"), ("L5", "L7")):
        base_path = RESULTS_DIR / f"eval_dev_step_11_5_5_{base_prof}.jsonl"
        comp_path = RESULTS_DIR / f"eval_dev_step_11_5_5_1_{comp_prof}_composite.jsonl"
        base_recs = [json.loads(l) for l in base_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        comp_recs = []
        for r in base_recs:
            cid = r["case_id"]
            if cid in recovered_by_profile[comp_prof]:
                new_r = dict(recovered_by_profile[comp_prof][cid])
                new_r["composite_source"] = f"recovered_{comp_prof}"
                comp_recs.append(new_r)
            else:
                old_r = dict(r)
                old_r["composite_source"] = f"invariant_{base_prof}"
                comp_recs.append(old_r)
        comp_path.write_text("\n".join(json.dumps(x) for x in comp_recs) + "\n", encoding="utf-8")
        print(f"Wrote 100-case composite {comp_prof} to {comp_path}")


if __name__ == "__main__":
    main()
