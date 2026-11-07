"""
scripts/smoke_test_groq.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Opt-in live smoke test for Groq LLM provider integration.

Performs:
1. Verification that GROQ_API_KEY is present in environment (never prints key).
2. Initialization of GroqClient with configured model (openai/gpt-oss-20b).
3. Test structured extraction request using standard extraction schema.
4. JSON parsing and schema validation.
5. Output of provider, model, latency, and success/failure summary.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

# Load local environment
load_dotenv(_PROJECT_ROOT / ".env")

from verity.config import get_settings
from verity.llm.base import LLMError
from verity.llm.groq_client import GroqClient, to_strict_json_schema


def main() -> int:
    print("=" * 65)
    print(" Verity AI · Groq LLM Provider Smoke Test")
    print("=" * 65)

    # 1. Credential Preflight
    settings = get_settings()
    api_key = settings.groq_api_key or os.getenv("GROQ_API_KEY", "")

    if not api_key:
        print("[FAIL] GROQ_API_KEY is not set in environment or .env file.")
        print("       Please configure GROQ_API_KEY to run live Groq validation.")
        return 1

    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***"
    print(f"[OK] GROQ_API_KEY detected: {masked_key} (length={len(api_key)})")

    # 2. Client Initialization
    active_model = settings.llm.groq.model
    base_url = settings.llm.groq.base_url
    print(f"[INFO] Initializing GroqClient with model='{active_model}'")
    print(f"[INFO] Endpoint: {base_url}/chat/completions")

    try:
        client = GroqClient(
            api_key=api_key,
            model=active_model,
            base_url=base_url,
            timeout=30.0,
        )
        print(f"[OK] Client initialized successfully: {client.provider} ({client.model_name})")
    except Exception as exc:
        print(f"[FAIL] Client initialization failed: {type(exc).__name__}: {exc}")
        return 1

    # 3. Submit Structured Request
    test_prompt = (
        "Extract all atomic factual claims from the following text:\n\n"
        "The National Solar Mission targets 100 GW of solar capacity by 2022."
    )
    system_instruction = (
        "Extract atomic factual claims and return valid JSON with a 'claims' array "
        "where each item has a 'claim_text' field."
    )
    schema = {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim_text": {"type": "string"},
                    },
                    "required": ["claim_text"],
                },
            },
        },
        "required": ["claims"],
    }

    print("\n[INFO] Submitting structured extraction request...")
    t0 = time.perf_counter()
    try:
        result = client.generate(
            prompt=test_prompt,
            json_mode=True,
            response_schema=schema,
            system_instruction=system_instruction,
        )
        elapsed_sec = time.perf_counter() - t0
        print(f"[OK] Request completed in {elapsed_sec:.2f}s")
    except LLMError as exc:
        elapsed_sec = time.perf_counter() - t0
        print(f"[FAIL] Groq API call failed after {elapsed_sec:.2f}s: [{type(exc).__name__}] {exc}")
        return 1
    except Exception as exc:
        elapsed_sec = time.perf_counter() - t0
        print(f"[FAIL] Unexpected error after {elapsed_sec:.2f}s: [{type(exc).__name__}] {exc}")
        return 1

    # 4. Validate Response Structure
    print("\n[INFO] Validating response format and schema...")
    if not isinstance(result, dict):
        print(f"[FAIL] Expected dict response, got {type(result).__name__}: {result!r}")
        return 1

    if "claims" not in result or not isinstance(result["claims"], list):
        print(f"[FAIL] Missing 'claims' array in response: {result}")
        return 1

    claims = result["claims"]
    print(f"[OK] Successfully extracted {len(claims)} claim(s):")
    for i, c in enumerate(claims):
        claim_text = c.get("claim_text", "")
        print(f"     [{i + 1}] {claim_text!r}")

    print("\n" + "=" * 65)
    print(" [SUCCESS] Groq LLM integration verified end-to-end!")
    print(f" Provider: {client.provider}")
    print(f" Model:    {client.model_name}")
    print(f" Latency:  {elapsed_sec:.2f}s")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
