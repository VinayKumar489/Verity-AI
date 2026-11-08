"""Probe Groq API to check current status/quota."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.llm.factory import get_llm_client
from verity.llm.base import LLMQuotaExhaustedError, LLMRateLimitError

client = get_llm_client()
print(f"Testing Groq client: model={getattr(client, '_model', None)}, base_url={getattr(client, '_base_url', None)}")

try:
    resp = client.generate(
        prompt='Respond with a JSON object containing the status: {"status": "READY"}',
    )
    print("SUCCESS! Groq API responded:", resp)
except LLMQuotaExhaustedError as q_exc:
    print("QUOTA EXHAUSTED:", q_exc)
except LLMRateLimitError as r_exc:
    print("RATE LIMITED:", r_exc)
except Exception as exc:
    print(f"ERROR [{type(exc).__name__}]:", exc)
