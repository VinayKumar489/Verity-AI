"""
scripts/run_step_11_5_5_dev_eval.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Controlled sequential 100-case DEV evaluation for L4 and L5 using shared C1/C2/C3
(and C4 where L5 abstains) via an isolated shared cache directory.
Supports configuration-aware resume, periodic progress reporting, and zero TEST access.
"""
from __future__ import annotations

import argparse
import functools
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

SHARED_CACHE = PROJECT_ROOT / "cache" / "step_11_5_5_shared_dev"
SHARED_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["OLLAMA_CACHE_DIR"] = str(SHARED_CACHE)

from verity.config import get_settings
get_settings.cache_clear()

from verity.evaluation.benchmark_loader import filter_records, load_benchmark_jsonl
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig, SplitType
from verity.llm.ollama_client import OllamaClient
from scripts.run_step_11_5_3_controlled_smoke import _instrument_service


def build_config(profile: str, out_path: Path) -> EvaluationRunConfig:
    if profile not in ("L4", "L5"):
        raise ValueError(f"Unsupported profile: {profile}")
    return EvaluationRunConfig(
        dataset_path=str(PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"),
        split=SplitType.DEV,
        allow_test=False,
        output_path=str(out_path),
        resume=True,
        top_n_evidence=3,
        compact_schema=True,
        enable_period_aware_numerical_consistency=True,
        enable_evidence_grounded_numeric_precedence=True,
        enable_critical_claim_aggregation=True,
        enable_ultra_compact_evidence_matching=True,
        enable_deterministic_numeric_fast_path=(profile == "L5"),
    )


def load_completed_ids(path: Path, expected_fp: str) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            fp = (obj.get("config_fingerprint") or {}).get("fingerprint_hash")
            if fp and fp != expected_fp:
                raise RuntimeError(
                    f"Resume protection triggered on {path}: existing fingerprint {fp} != expected {expected_fp}"
                )
            cid = obj.get("case_id")
            if cid:
                done.add(cid)
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["L4", "L5"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_jsonl = PROJECT_ROOT / "data" / "evaluation" / "results" / f"eval_dev_step_11_5_5_{args.profile}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    telem_jsonl = PROJECT_ROOT / "research" / "reports" / f"step_11_5_5_{args.profile.lower()}_telemetry.jsonl"
    telem_jsonl.parent.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args.profile, out_jsonl)
    runner = EvaluationRunner(config=cfg)
    svc = runner.service
    # Ensure isolated shared cache on llm_client
    shared_client = OllamaClient(cache_dir=SHARED_CACHE)
    svc._llm_client = shared_client
    if hasattr(svc, "_claim_extractor") and svc._claim_extractor is not None:
        svc._claim_extractor.llm_client = shared_client
    if hasattr(svc, "_claim_classifier") and svc._claim_classifier is not None:
        svc._claim_classifier.llm_client = shared_client
    if hasattr(svc, "_claim_matcher") and svc._claim_matcher is not None:
        svc._claim_matcher.llm_client = shared_client

    fp_hash = runner.get_configuration_fingerprint()["fingerprint_hash"]
    print(f"[{args.profile}] Fingerprint={fp_hash} Cache={SHARED_CACHE}")

    all_records = list(load_benchmark_jsonl(cfg.dataset_path))
    all_records.sort(key=lambda r: r.case_id)
    dev_records = filter_records(all_records, split=SplitType.DEV)
    if len(dev_records) != 100:
        raise RuntimeError(f"Expected 100 DEV records, got {len(dev_records)}")
    if args.limit:
        dev_records = dev_records[: args.limit]

    done_ids = load_completed_ids(out_jsonl, fp_hash)
    done_telem = set()
    if telem_jsonl.is_file():
        with telem_jsonl.open("r", encoding="utf-8") as tf:
            for line in tf:
                if line.strip():
                    done_telem.add(json.loads(line)["case_id"])

    state: dict[str, Any] = {"llm_calls": [], "stage_times": {}}
    _instrument_service(svc, state)

    t_start = time.perf_counter()
    completed_this_run = 0
    failures = 0
    total = len(dev_records)

    for idx, rec in enumerate(dev_records, start=1):
        if rec.case_id in done_ids:
            continue

        state["llm_calls"] = []
        state["stage_times"] = {}
        svc._fast_path_audit_log = []

        t0 = time.perf_counter()
        eval_rec = runner.evaluate_case(rec)
        wall_s = time.perf_counter() - t0
        completed_this_run += 1

        if eval_rec.execution_status.value != "COMPLETED":
            failures += 1

        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(eval_rec.model_dump_json() + "\n")

        if rec.case_id not in done_telem:
            c4_calls = [c for c in state["llm_calls"] if c.get("stage") == "C4_match"]
            telem_entry = {
                "profile": args.profile,
                "case_id": rec.case_id,
                "scheme": rec.scheme,
                "gold_category": rec.expected_category.value,
                "predicted_category": eval_rec.predicted_category.value if eval_rec.predicted_category else None,
                "execution_status": eval_rec.execution_status.value,
                "wall_clock_s": round(wall_s, 3),
                "llm_call_count": len(state["llm_calls"]),
                "c4_call_count": len(c4_calls),
                "cache_hit_count": sum(1 for c in state["llm_calls"] if c.get("cache_hit")),
                "prompt_tokens": sum(c.get("prompt_eval_count", 0) for c in state["llm_calls"]),
                "output_tokens": sum(c.get("eval_count", 0) for c in state["llm_calls"]),
                "c4_prompt_tokens": sum(c.get("prompt_eval_count", 0) for c in c4_calls),
                "c4_output_tokens": sum(c.get("eval_count", 0) for c in c4_calls),
                "stage_times_s": dict(state["stage_times"]),
                "fast_path_audit": list(svc._fast_path_audit_log),
                "ram_avail_gb": round(psutil.virtual_memory().available / (1024**3), 2),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with telem_jsonl.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps(telem_entry) + "\n")

        done_count = len(done_ids) + completed_this_run
        elapsed = time.perf_counter() - t_start
        avg_s = elapsed / completed_this_run
        rem_s = avg_s * (total - done_count)
        ram_gb = psutil.virtual_memory().available / (1024**3)
        if completed_this_run % 5 == 0 or done_count == total or completed_this_run == 1:
            print(
                f"[{args.profile}] {done_count}/{total} ({100.0*done_count/total:.1f}%) "
                f"last={rec.case_id}({eval_rec.predicted_category.value if eval_rec.predicted_category else 'NONE'}) "
                f"elapsed={elapsed/60:.1f}m eta={rem_s/60:.1f}m failures={failures} ram_avail={ram_gb:.2f}GB",
                flush=True,
            )

    print(f"[{args.profile}] FINISHED {total}/{total} cases. failures={failures} out={out_jsonl}")


if __name__ == "__main__":
    main()
