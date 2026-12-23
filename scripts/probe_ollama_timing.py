"""
Probe script to measure actual Ollama inference timings and native metrics
for C1 and C4 on BENCH-CSS-001 with a 240s timeout.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

from verity.config import get_settings
from verity.retrieval.vector_store import VectorStore
from verity.retrieval.retriever import EvidenceRetriever, retrieve_evidence
from verity.claims.extractor import ClaimExtractor
from verity.claims.matcher import _MATCHER_JSON_SCHEMA, _MATCHER_SYSTEM_INSTRUCTION
from verity.llm.ollama_client import OllamaClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("probe_ollama")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main() -> None:
    settings = get_settings()
    base_url = settings.llm.ollama.base_url
    model = settings.llm.ollama.model
    
    logger.info("Initializing probe for Ollama model=%s at %s", model, base_url)
    
    # 1. Probe C1 Claim Extraction with raw HTTP to capture all fields
    c1_claim = "Under the Central Sector Scheme of Scholarship for College and University Students (CSSS), a total of 82,000 fresh scholarships are awarded per annum."
    
    extractor = ClaimExtractor(llm_client=OllamaClient(model=model, base_url=base_url, timeout=240.0, max_retries=0))
    t0 = time.perf_counter()
    extracted = extractor.extract(c1_claim)
    t_c1 = time.perf_counter() - t0
    logger.info("C1 Extraction finished in %.2fs: %d claim(s)", t_c1, len(extracted))
    
    # Check last usage on extractor's client
    c1_usage = extractor._get_client().last_usage
    logger.info("C1 Usage from client: %s", c1_usage)
    
    # 2. Retrieve top-5 evidence passages from FAISS
    evidence_list = retrieve_evidence(claim=c1_claim, top_k=5)
    logger.info("Retrieved %d evidence passages", len(evidence_list))
    
    # 3. Formulate C4 prompt exactly as matcher.py does
    formatted_evidence = "\n\n".join(
        f"[Evidence {i}] (Source: {ev.scheme or 'Unknown'}, Page {ev.start_page}):\n{ev.evidence_text}"
        for i, ev in enumerate(evidence_list)
    )
    user_prompt = (
        f"Factual Claim:\n\"{extracted[0].claim_text}\"\n\n"
        f"Evidence Passages to evaluate ({len(evidence_list)} passages, indices 0 through {len(evidence_list) - 1}):\n"
        f"{formatted_evidence}\n\n"
        f"MANDATORY: Return a JSON object with 'matches' containing exactly {len(evidence_list)} items, "
        f"one for each index 0 through {len(evidence_list) - 1}. "
        f"Assign 'NOT_RELEVANT' to any passage that does not relate to the claim. Do not omit any index."
    )
    
    # 4. Directly call Ollama /api/chat with timeout=240.0 and capture full native response
    messages = [
        {"role": "system", "content": _MATCHER_SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_prompt},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": _MATCHER_JSON_SCHEMA,
        "options": {
            "temperature": 0.0,
            "num_predict": 4096,
        },
    }
    
    endpoint = f"{base_url}/api/chat"
    logger.info("Sending C4 matcher prompt (prompt length: %d chars) to %s with timeout=240.0s...", len(user_prompt), endpoint)
    
    t_c4_start = time.perf_counter()
    with httpx.Client(timeout=240.0) as client:
        resp = client.post(endpoint, json=payload)
    t_c4_elapsed = time.perf_counter() - t_c4_start
    
    logger.info("HTTP Status: %d, Elapsed: %.2fs", resp.status_code, t_c4_elapsed)
    if resp.status_code != 200:
        logger.error("Response body: %s", resp.text)
        return
        
    data = resp.json()
    msg_content = data.get("message", {}).get("content", "")
    
    prompt_eval_count = data.get("prompt_eval_count", 0)
    prompt_eval_duration_ns = data.get("prompt_eval_duration", 0)
    eval_count = data.get("eval_count", 0)
    eval_duration_ns = data.get("eval_duration", 0)
    total_duration_ns = data.get("total_duration", 0)
    load_duration_ns = data.get("load_duration", 0)
    
    prompt_eval_sec = prompt_eval_duration_ns / 1e9 if prompt_eval_duration_ns else 0
    eval_sec = eval_duration_ns / 1e9 if eval_duration_ns else 0
    total_sec = total_duration_ns / 1e9 if total_duration_ns else 0
    load_sec = load_duration_ns / 1e9 if load_duration_ns else 0
    
    prompt_eval_speed = (prompt_eval_count / prompt_eval_sec) if prompt_eval_sec > 0 else 0
    eval_speed = (eval_count / eval_sec) if eval_sec > 0 else 0
    
    print("\n" + "=" * 60)
    print("OLLAMA C4 MATCHING TIMING & METRICS REPORT")
    print("=" * 60)
    print(f"Model Name               : {model}")
    print(f"Total Wall Time (Python) : {t_c4_elapsed:.2f} s")
    print(f"Total Duration (Ollama)  : {total_sec:.2f} s ({total_duration_ns} ns)")
    print(f"Model Load Duration      : {load_sec:.3f} s ({load_duration_ns} ns)")
    print(f"Prompt Tokens (Count)    : {prompt_eval_count}")
    print(f"Prompt Eval Duration     : {prompt_eval_sec:.2f} s ({prompt_eval_duration_ns} ns)")
    print(f"Prompt Processing Speed  : {prompt_eval_speed:.2f} tokens/s")
    print(f"Output Tokens (Count)    : {eval_count}")
    print(f"Eval (Generation) Duration: {eval_sec:.2f} s ({eval_duration_ns} ns)")
    print(f"Generation Speed         : {eval_speed:.2f} tokens/s")
    print("-" * 60)
    print(f"Content preview (first 200 chars):\n{msg_content[:200]}")
    
    # Try parsing JSON
    try:
        parsed = json.loads(msg_content)
        matches = parsed.get("matches", [])
        print(f"Successfully parsed JSON: {len(matches)} matches returned.")
        for m in matches:
            print(f"  Index {m.get('index')}: {m.get('relationship')} (conf={m.get('confidence')})")
    except Exception as e:
        print(f"Failed to parse JSON: {e}")
        
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
