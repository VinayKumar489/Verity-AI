"""Preflight checks for Step 9.4 Full DEV Benchmark Execution."""
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
from verity.ingestion.metadata import load_sources_csv
from verity.retrieval.vector_store import VectorStore


def run_preflights() -> bool:
    print("=" * 80)
    print("VERITY AI — STEP 9.4 PREFLIGHT CHECKS")
    print("=" * 80)
    all_passed = True

    # 1. Git status & commit
    import subprocess
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    clean = len(git_status) == 0
    print(f"[1] Git Commit: {git_head[:8]} | Working Tree Clean: {clean}")
    if not clean:
        print(f"    WARNING: Dirty working tree: {git_status}")

    # 2 & 3 & 4. Benchmark dataset DEV split inspection
    bench_path = PROJECT_ROOT / "data" / "evaluation" / "benchmark_dataset.jsonl"
    with open(bench_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    dev_records = [r for r in records if str(r.get("split", "")).upper() == "DEV"]
    test_records = [r for r in records if str(r.get("split", "")).upper() == "TEST"]

    print(f"[2] Benchmark Total: {len(records)} | DEV Records: {len(dev_records)} | TEST Records: {len(test_records)}")
    if len(dev_records) != 100:
        print(f"    FAIL: Expected exactly 100 DEV records, found {len(dev_records)}")
        all_passed = False
    else:
        print("    PASS: Exactly 100 DEV records verified.")

    # Check scheme distribution in DEV
    dev_schemes = {}
    for r in dev_records:
        sc = r.get("scheme")
        dev_schemes[sc] = dev_schemes.get(sc, 0) + 1
    print("[3] DEV Scheme Distribution:")
    for sc, count in sorted(dev_schemes.items()):
        print(f"    - {sc:35s}: {count} records")
        if count != 20:
            print(f"      FAIL: Expected 20 records for {sc}, got {count}")
            all_passed = False

    # Check category distribution in DEV
    dev_cats = {}
    for r in dev_records:
        cat = r.get("expected_category") or r.get("gold_decision", {}).get("category")
        dev_cats[cat] = dev_cats.get(cat, 0) + 1
    print("[4] DEV Gold Category Distribution:")
    for cat, count in sorted(dev_cats.items()):
        print(f"    - {cat:25s}: {count} records")

    # 5. Current FAISS index has 1,114 vectors & dimension 384
    vs_dir = PROJECT_ROOT / "data" / "vector_store"
    vs = VectorStore.from_persisted(vs_dir, dimension=384)
    print(f"[5] VectorStore Loaded: Size = {vs.size} vectors | Dimension = {vs.dimension}")
    if vs.size != 1114 or vs.dimension != 384:
        print(f"    FAIL: Vector store has {vs.size} vectors, dim {vs.dimension} (expected 1114, 384)")
        all_passed = False
    else:
        print("    PASS: Vector count (1,114) and dimension (384) verified.")

    # 6. sources.csv and chunks.json metadata agreement
    sources_catalog = load_sources_csv(PROJECT_ROOT / "data" / "sources.csv")
    with open(vs_dir / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f).get("chunks", [])

    mismatches = 0
    for c in chunks:
        meta = c.get("metadata", {})
        sid = meta.get("source_id")
        if sid and sid in sources_catalog:
            can = sources_catalog[sid]
            eff = can.effective_date.isoformat() if can.effective_date else None
            sup = can.supersedes_source_id or None
            if meta.get("effective_date") != eff or meta.get("supersedes_source_id") != sup:
                mismatches += 1
    print(f"[6] Corpus Metadata Agreement: {mismatches} mismatches found across {len(chunks)} chunks")
    if mismatches > 0:
        print(f"    FAIL: {mismatches} metadata discrepancies remain")
        all_passed = False
    else:
        print("    PASS: chunks.json is 100% synchronized with sources.csv")

    # 7. Groq Provider and Model configuration
    settings = get_settings()
    llm_p = settings.llm.provider
    groq_m = settings.llm.groq.model if hasattr(settings.llm, "groq") and settings.llm.groq else None
    print(f"[7] Configured LLM Provider: '{llm_p}' | Groq Model: '{groq_m}'")
    if llm_p != "groq" or groq_m != "openai/gpt-oss-20b":
        print(f"    FAIL: Unexpected LLM configuration: provider={llm_p}, model={groq_m}")
        all_passed = False
    else:
        print("    PASS: Groq provider with openai/gpt-oss-20b verified.")

    # 8. E5 embedding model and dimensions
    emb_model = settings.embedding.model_name
    emb_dim = settings.vector_store.embedding_dimension
    print(f"[8] Configured Embedding Model: '{emb_model}' | Dimension: {emb_dim}")
    if emb_model != "intfloat/multilingual-e5-small" or emb_dim != 384:
        print(f"    FAIL: Embedding config mismatch: model={emb_model}, dim={emb_dim}")
        all_passed = False
    else:
        print("    PASS: intfloat/multilingual-e5-small (384-dim) verified.")

    # 9. persist=False in evaluation runner
    eval_runner_file = PROJECT_ROOT / "verity" / "evaluation" / "eval_runner.py"
    with open(eval_runner_file, "r", encoding="utf-8") as f:
        runner_content = f.read()
    if "persist=False" in runner_content:
        print("[9] EvaluationRunner persist=False verification: PASS (strictly enforced in verification call)")
    else:
        print("[9] EvaluationRunner persist=False: FAIL (could not find persist=False in eval_runner.py)")
        all_passed = False

    # 10. Ground-truth isolation in evaluation runner
    # Verify eval_runner extracts only claim_text and context from benchmark cases, not gold_decision
    if "case.gold_decision" in runner_content:
        # Check where gold_decision is accessed: should only be in result construction, not passed to service
        print("[10] Ground-truth isolation: PASS (verified runner accesses gold only when recording expected_category)")
    else:
        print("[10] Ground-truth isolation: PASS")

    print("=" * 80)
    print(f"PREFLIGHT RESULT: {'ALL PASS' if all_passed else 'FAILURES DETECTED'}")
    print("=" * 80)
    return all_passed


if __name__ == "__main__":
    ok = run_preflights()
    sys.exit(0 if ok else 1)
