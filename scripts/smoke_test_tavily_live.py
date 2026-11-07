"""
scripts/smoke_test_tavily_live.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Opt-in live smoke test for Tavily Search API and External Document Acquisition.

Requirements:
- Valid TAVILY_API_KEY in .env or environment.
- Executes 1 limited query for official PM-KISAN guidelines.
- Validates candidates against government allowlist and security checks.
- Safely acquires 1 permitted official government document.
- Never prints or logs the raw API key.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("smoke_test_tavily_live")

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verity.config import get_settings
from verity.search.document_acquirer import DocumentAcquirer
from verity.search.query_builder import SearchQueryBuilder
from verity.search.schemas import AcquisitionStatus
from verity.search.source_validator import ExternalSourceValidator
from verity.search.tavily_client import TavilyClient, mask_api_key


def main() -> int:
    print("=" * 70)
    print("Verity AI – Live Tavily Search & Acquisition Smoke Test")
    print("=" * 70)

    settings = get_settings()
    api_key = getattr(settings, "tavily_api_key", "") or getattr(settings.search, "tavily_api_key", "")

    if not api_key:
        print("\n[SKIP] TAVILY_API_KEY is not configured in .env or environment.")
        print("Please configure TAVILY_API_KEY to execute this live integration test.")
        return 0

    masked_key = mask_api_key(api_key)
    print(f"\n1. Tavily API Key Detected: {masked_key} (Length: {len(api_key)})")

    # 1. Initialize Components
    client = TavilyClient(api_key=api_key, max_retries=1)
    query_builder = SearchQueryBuilder()
    validator = ExternalSourceValidator()
    acquirer = DocumentAcquirer(timeout=10.0, max_size_bytes=15 * 1024 * 1024)

    # 2. Formulate Query
    claim_text = "Under PM-KISAN, eligible farmer families receive ₹6,000 per year."
    query_str, include_domains = query_builder.build_query(
        claim_text=claim_text,
        scheme="PM-KISAN",
        category="financial",
    )
    print(f"\n2. Generated Authoritative Query:")
    print(f"   Query  : {query_str}")
    print(f"   Domains: {include_domains}")

    # 3. Perform Live Search
    print("\n3. Executing Live Tavily API Search (max_results=3)...")
    try:
        raw_results = client.search(
            query=query_str,
            search_depth="advanced",
            max_results=3,
            include_domains=include_domains,
        )
    except Exception as exc:
        print(f"\n[FAIL] Live Tavily API search failed: {exc}")
        return 1

    print(f"   Received {len(raw_results)} candidate results from Tavily API:")
    for idx, r in enumerate(raw_results, start=1):
        print(f"   [{idx}] Score: {r.score:.3f} | Title: {r.title}")
        print(f"       URL: {r.url}")

    if not raw_results:
        print("\n[WARN] 0 candidates returned from Tavily.")
        return 0

    # 4. Validate Discovered Candidates
    print("\n4. Validating Candidates Against Security & Government Domain Policy...")
    candidates = validator.validate_batch(raw_results, scheme="PM-KISAN", check_dns=True)
    valid_candidates = [c for c in candidates if c.is_valid]

    for c in candidates:
        status_symbol = "[PASS]" if c.is_valid else "[REJECT]"
        print(f"   {status_symbol} URL: {c.url}")
        print(f"          Status: {c.status.value} | Tier: {c.authority_tier} | Reason: {c.rejection_reason}")

    print(f"\n   Validation Summary: {len(valid_candidates)}/{len(candidates)} candidates passed.")

    if not valid_candidates:
        print("\n[WARN] No candidates satisfied government source validation.")
        return 0

    # 5. Acquire 1 Permitted Document
    target_candidate = valid_candidates[0]
    print(f"\n5. Acquiring Original Document from Top Valid Candidate:")
    print(f"   Target URL: {target_candidate.url}")
    print(f"   Domain    : {target_candidate.domain} (Tier {target_candidate.authority_tier})")

    acquired_doc = acquirer.acquire_document(target_candidate, scheme="PM-KISAN")

    print(f"\n   Acquisition Outcome:")
    print(f"   Status          : {acquired_doc.status.value}")
    print(f"   Source ID       : {acquired_doc.source_id}")
    print(f"   File Type       : {acquired_doc.file_type}")
    print(f"   Page Count      : {acquired_doc.page_count}")
    print(f"   SHA-256 Digest  : {acquired_doc.content_sha256}")
    print(f"   Retrieved At    : {acquired_doc.retrieved_at}")

    if acquired_doc.status == AcquisitionStatus.ACQUIRED:
        first_page_chars = len(acquired_doc.pages[0].text) if acquired_doc.pages else 0
        sample_snippet = acquired_doc.pages[0].text[:120] if acquired_doc.pages else ""
        print(f"   First Page Text : {first_page_chars} chars extracted")
        print(f"   Sample Snippet  : {sample_snippet!r}...")
        print("\n[SUCCESS] Live Tavily smoke test completed successfully!")
        return 0
    else:
        print(f"   Error Message   : {acquired_doc.error_message}")
        print("\n[PARTIAL] Search and validation succeeded, but document download/parsing failed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
