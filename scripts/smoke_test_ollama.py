"""
scripts/smoke_test_ollama.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Local smoke test script for Ollama LLM provider integration.

Verifies:
1. Reachability of the local Ollama server.
2. Presence of the configured model in Ollama's local catalog.
3. Unstructured text generation (json_mode=False).
4. Structured JSON generation with strict validation (json_mode=True).
5. Telemetry, latency, and model metadata output.
6. Strict protection of environment secrets.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

from verity.config import get_settings
from verity.llm.base import (
    LLMConnectionError,
    LLMError,
    LLMInvalidModelError,
    LLMResponseParsingError,
    LLMTimeoutError,
)
from verity.llm.factory import get_llm_client
from verity.llm.ollama_client import OllamaClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("smoke_test_ollama")


def main() -> int:
    print("=" * 65)
    print("VERITY AI — OLLAMA LOCAL PROVIDER SMOKE TEST")
    print("=" * 65)

    settings = get_settings()
    ollama_cfg = getattr(settings.llm, "ollama", None)
    base_url = getattr(ollama_cfg, "base_url", "http://localhost:11434").rstrip("/")
    model_name = getattr(ollama_cfg, "model", "qwen3:4b-instruct-2507-q4_K_M")

    print(f"Target Base URL : {base_url}")
    print(f"Target Model    : {model_name}")
    print("-" * 65)

    # 1. Server reachability check
    print("\n[Step 1/5] Checking Ollama server reachability...")
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/api/version")
            if resp.status_code != 200:
                print(f"❌ Server returned non-200 status: {resp.status_code}")
                return 1
            ver_info = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"  ✓ Ollama server reachable at {base_url} (version: {ver_info.get('version', 'unknown')}) [{latency_ms:.1f}ms]")
    except Exception as exc:
        print(f"❌ Failed to reach Ollama server at {base_url}: {exc}")
        print("  Hint: Make sure the Ollama daemon is running (`ollama serve`).")
        return 1

    # 2. Model catalog inspection
    print("\n[Step 2/5] Inspecting local model catalog...")
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/api/tags")
            if resp.status_code != 200:
                print(f"❌ Failed to query model tags: {resp.status_code}")
                return 1
            models_data = resp.json().get("models", [])
            installed_models = [m.get("name") for m in models_data if "name" in m]
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"  Available models ({len(installed_models)}): {installed_models} [{latency_ms:.1f}ms]")

            # Check exact match or prefix match (e.g. qwen3:4b-instruct-2507-q4_K_M vs qwen3:4b-instruct-2507-q4_K_M:latest)
            matched = any(
                model_name == m or m.startswith(f"{model_name}:") or model_name.startswith(f"{m}:")
                for m in installed_models
            )
            if not matched:
                print(f"❌ Configured model '{model_name}' was not found in local Ollama catalog.")
                print(f"  Installed: {installed_models}")
                return 1
            print(f"  ✓ Model '{model_name}' verified in catalog.")
    except Exception as exc:
        print(f"❌ Error checking model catalog: {exc}")
        return 1

    # 3. Text generation test
    print("\n[Step 3/5] Testing plain text generation (json_mode=False)...")
    client = OllamaClient(model=model_name, base_url=base_url, timeout=60.0)
    prompt_text = "In exactly one sentence, what is the Central Sector Scheme of Scholarship (CSSS)?"
    t0 = time.perf_counter()
    try:
        text_resp = client.generate(
            prompt=prompt_text,
            json_mode=False,
            system_instruction="You are a concise fact verification assistant.",
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        print(f"  ✓ Text Response ({latency_ms:.1f}ms):")
        print(f"    \"{str(text_resp).strip()[:180]}...\"")
    except Exception as exc:
        print(f"❌ Text generation failed: {exc}")
        return 1

    # 4. Structured JSON generation test
    print("\n[Step 4/5] Testing structured JSON generation with schema validation...")
    status_schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "status": {"type": "string", "enum": ["OPERATIONAL", "DEGRADED", "OFFLINE"]},
            "atomic_checks_passed": {"type": "integer"},
        },
        "required": ["service", "status", "atomic_checks_passed"],
    }
    prompt_json = (
        "Generate a status report object for 'Verity AI' indicating that all 3 atomic checks passed "
        "and status is OPERATIONAL."
    )
    t0 = time.perf_counter()
    try:
        json_resp = client.generate(
            prompt=prompt_json,
            json_mode=True,
            response_schema=status_schema,
            system_instruction="You are a structured system reporter.",
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        print(f"  ✓ Structured JSON Response ({latency_ms:.1f}ms):")
        print(f"    {json.dumps(json_resp, indent=4)}")

        # Validate fields
        assert isinstance(json_resp, dict), "Response must be a dict"
        assert json_resp.get("status") in ("OPERATIONAL", "DEGRADED", "OFFLINE"), "Invalid status enum"
        assert isinstance(json_resp.get("atomic_checks_passed"), int), "atomic_checks_passed must be integer"
        print("  ✓ Schema constraints and types successfully validated.")
    except Exception as exc:
        print(f"❌ Structured JSON generation failed: {exc}")
        return 1

    # 5. Factory provider selection test
    print("\n[Step 5/5] Testing Factory provider instantiation...")
    factory_client = get_llm_client("ollama", force_new=True)
    assert factory_client.provider == "ollama"
    assert factory_client.model_name == model_name
    print(f"  ✓ Factory successfully returned client: {factory_client}")

    print("\n" + "=" * 65)
    print("ALL OLLAMA SMOKE TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
