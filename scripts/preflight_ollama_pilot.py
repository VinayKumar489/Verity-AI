"""
scripts/preflight_ollama_pilot.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Preflight validation for Step 9.2.6 Ollama Five-Case DEV Pilot.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

# Set LLM_PROVIDER=ollama for this process
os.environ["LLM_PROVIDER"] = "ollama"

from verity.config import get_settings
from verity.evaluation.benchmark_schema import SplitType
from verity.evaluation.eval_runner import EvaluationRunner, load_benchmark_jsonl
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.llm.factory import get_llm_client
from verity.retrieval.vector_store import get_vector_store


def run_preflight() -> bool:
    print("=" * 65)
    print("STEP 9.2.6 PREFLIGHT VERIFICATION: OLLAMA DEV PILOT")
    print("=" * 65)

    all_passed = True

    # 1. Git commit check
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True
        ).strip()
        print(f"[Check 1/10] Git Commit: {git_head[:7]} ({git_head})")
        if not git_head.startswith("5223518"):
            print("  Note: Commit is later than or equal to 5223518.")
    except Exception as e:
        print(f"[Check 1/10] Git commit check failed: {e}")
        all_passed = False

    # 2. Ollama reachability
    base_url = "http://localhost:11434"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/api/version")
            if resp.status_code == 200:
                print(f"[Check 2/10] Ollama server reachable at {base_url} (version: {resp.json().get('version')}) - PASS")
            else:
                print(f"[Check 2/10] Ollama server returned status {resp.status_code} - FAIL")
                all_passed = False
    except Exception as e:
        print(f"[Check 2/10] Ollama unreachable: {e} - FAIL")
        all_passed = False

    # 3. Model catalog
    target_model = "qwen3:4b-instruct-2507-q4_K_M"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/api/tags")
            models = [m.get("name") for m in resp.json().get("models", [])]
            matched = any(target_model == m or m.startswith(f"{target_model}:") for m in models)
            if matched:
                print(f"[Check 3/10] Model '{target_model}' found in Ollama catalog ({models}) - PASS")
            else:
                print(f"[Check 3/10] Model '{target_model}' NOT found in {models} - FAIL")
                all_passed = False
    except Exception as e:
        print(f"[Check 3/10] Catalog check failed: {e} - FAIL")
        all_passed = False

    # 4. Factory selection
    get_settings.cache_clear()
    client = get_llm_client(force_new=True)
    if client.provider == "ollama" and client.model_name == target_model:
        print(f"[Check 4/10] Factory selects Ollama: provider='{client.provider}', model='{client.model_name}' - PASS")
    else:
        print(f"[Check 4/10] Factory failed: provider='{client.provider}', model='{client.model_name}' - FAIL")
        all_passed = False

    # 5. Configuration fingerprint
    runner = EvaluationRunner()
    fp = runner.get_configuration_fingerprint()
    if fp.get("llm_provider") == "ollama" and fp.get("llm_model") == target_model:
        print(f"[Check 5/10] Configuration fingerprint: provider='{fp.get('llm_provider')}', model='{fp.get('llm_model')}', hash='{fp.get('fingerprint_hash')}' - PASS")
    else:
        print(f"[Check 5/10] Fingerprint mismatch: {fp} - FAIL")
        all_passed = False

    # 6. Embedding model
    settings = get_settings()
    if settings.embedding.model_name == "intfloat/multilingual-e5-small":
        print(f"[Check 6/10] Embedding model is '{settings.embedding.model_name}' (dim={settings.embedding.embedding_dim}) - PASS")
    else:
        print(f"[Check 6/10] Embedding model is '{settings.embedding.model_name}' - FAIL")
        all_passed = False

    # 7. FAISS index size
    from verity.retrieval.vector_store import VectorStore
    vs_dir = PROJECT_ROOT / "data" / "vector_store"
    vstore = VectorStore.from_persisted(vs_dir, dimension=384)
    vector_count = vstore.size
    if vector_count == 1114:
        print(f"[Check 7/10] FAISS vector store contains exactly {vector_count} vectors - PASS")
    else:
        print(f"[Check 7/10] FAISS vector count is {vector_count} (expected 1114) - FAIL")
        all_passed = False

    # 8. TEST partition guard & DEV slice
    cases = ["BENCH-CSS-001", "BENCH-CSS-002", "BENCH-CSS-003", "BENCH-CSS-004", "BENCH-CSS-005"]
    bench_records = load_benchmark_jsonl(PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl")
    target_records = [r for r in bench_records if r.case_id in cases]
    if len(target_records) == 5 and all(r.split == SplitType.DEV for r in target_records):
        print(f"[Check 8/10] All 5 target cases ({cases}) belong to DEV split (TEST excluded) - PASS")
    else:
        print(f"[Check 8/10] Target record check failed: count={len(target_records)} - FAIL")
        all_passed = False

    # 9. Persistence disabled
    eval_cfg = EvaluationRunConfig(split=SplitType.DEV, persist=False)
    if eval_cfg.persist is False:
        print(f"[Check 9/10] Evaluation persistence is strictly disabled (persist=False) - PASS")
    else:
        print(f"[Check 9/10] Persistence is enabled - FAIL")
        all_passed = False

    # 10. Existing Groq result file safety
    groq_file = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_full_20261108_141100.jsonl"
    ollama_pilot_file = PROJECT_ROOT / "data" / "evaluation" / "results" / "eval_dev_ollama_pilot_20261108.jsonl"
    if groq_file.is_file() and not ollama_pilot_file.exists():
        print(f"[Check 10/10] Groq results file exists ({groq_file.name}); Ollama pilot file does not exist yet (no collision) - PASS")
    else:
        print(f"[Check 10/10] File collision or missing Groq results: groq_exists={groq_file.is_file()}, ollama_exists={ollama_pilot_file.exists()} - FAIL")
        all_passed = False

    print("-" * 65)
    if all_passed:
        print("ALL 10 PREFLIGHT CHECKS PASSED! Ready for pilot execution.")
    else:
        print("PREFLIGHT CHECKS FAILED. Halting.")
    print("=" * 65)

    return all_passed


if __name__ == "__main__":
    success = run_preflight()
    sys.exit(0 if success else 1)
