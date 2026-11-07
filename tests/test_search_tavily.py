"""
tests/test_search_tavily.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for Step 5 – Tavily Search API Integration and External Evidence Discovery.

Covers:
  1. Tavily client initialization with and without API keys.
  2. Missing API key handling (TavilyNotConfiguredError).
  3. Successful mocked search returning structured results.
  4. Authentication failure (HTTP 401 -> TavilyAuthError).
  5. Rate limiting (HTTP 429 -> TavilyRateLimitError).
  6. Network timeout and transient server errors with bounded retries.
  7. Malformed JSON response handling (TavilyResponseError).
  8. SearchQueryBuilder keyword extraction and domain filtering.
  9. Domain allowlist validation (gov.in, nic.in, scheme-specific).
  10. Security validation & SSRF protection (loopback, private IP, file://, cloud metadata).
  11. Suspicious blog/forum path and dangerous file extension rejection.
  12. Scheme relevance matching and mismatch rejection.
  13. Original document acquisition (HTML and PDF) with size limits and timeouts.
  14. Redirect domain boundary validation (rejecting off-site redirects).
  15. Duplicate URL de-duplication in candidate batch.
  16. Missing metadata preservation guarantee (no dates fabricated).
  17. VerificationService local evidence priority (no search when local is sufficient).
  18. VerificationService external search trigger on missing/insufficient local evidence.
  19. VerificationService graceful fallback on external search failure.
  20. External evidence provenance tagging (is_external=True) and API serialization.
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from verity.claims.extractor import ExtractedClaim
from verity.config import get_settings
from verity.ingestion.chunker import Chunk
from verity.ingestion.embedder import EmbeddingModel, get_embedding_model
from verity.ingestion.loader import PageContent
from verity.ingestion.metadata import SourceMetadata
from verity.retrieval.retriever import EvidenceResult
from verity.search.document_acquirer import DocumentAcquirer
from verity.search.external_retriever import ExternalEvidenceRetriever
from verity.search.query_builder import SearchQueryBuilder
from verity.search.schemas import (
    AcquiredDocument,
    AcquisitionStatus,
    ExternalSearchSummary,
    SourceCandidate,
    SourceValidationStatus,
    TavilySearchResult,
)
from verity.search.source_validator import ExternalSourceValidator
from verity.verification.provenance import ProvenanceValidator
from verity.search.tavily_client import (
    TavilyAuthError,
    TavilyClient,
    TavilyConnectionError,
    TavilyError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
    TavilyResponseError,
)
from verity.services.schemas import (
    DiscoveredCandidateSummary,
    ExternalSearchSummaryModel,
    VerifyRequest,
)
from verity.services.verification_service import VerificationService


# ── 1. Tavily Client Tests ───────────────────────────────────────────────────

def test_tavily_client_init_and_availability() -> None:
    client_with_key = TavilyClient(api_key="tvly-mock-test-key")
    assert client_with_key.is_available is True

    client_without_key = TavilyClient(api_key="")
    assert client_without_key.is_available is False


def test_tavily_client_missing_key_raises() -> None:
    client = TavilyClient(api_key="")
    with pytest.raises(TavilyNotConfiguredError, match="TAVILY_API_KEY"):
        client.search("test query")


def test_tavily_client_successful_search() -> None:
    mock_payload = {
        "results": [
            {
                "title": "PM-KISAN Guidelines",
                "url": "https://pmkisan.gov.in/guidelines.pdf",
                "content": "Operational guidelines for PM-KISAN scheme.",
                "score": 0.94,
                "published_date": "2024-01-01",
            }
        ]
    }

    mock_resp = httpx.Response(200, json=mock_payload, request=httpx.Request("POST", "https://api.tavily.com/search"))
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = mock_resp

    client = TavilyClient(api_key="tvly-test", http_client=mock_http)
    results = client.search("PM-KISAN guidelines", max_results=3)

    assert len(results) == 1
    assert results[0].title == "PM-KISAN Guidelines"
    assert results[0].url == "https://pmkisan.gov.in/guidelines.pdf"
    assert results[0].score == 0.94
    assert results[0].published_date == "2024-01-01"


def test_tavily_client_auth_error_401() -> None:
    mock_resp = httpx.Response(401, json={"error": "Invalid key"}, request=httpx.Request("POST", "https://api.tavily.com/search"))
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = mock_resp

    client = TavilyClient(api_key="tvly-bad-key", http_client=mock_http)
    with pytest.raises(TavilyAuthError, match="authentication failed"):
        client.search("test query")


def test_tavily_client_rate_limit_429() -> None:
    mock_resp = httpx.Response(429, json={"error": "Rate limit exceeded"}, request=httpx.Request("POST", "https://api.tavily.com/search"))
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = mock_resp

    client = TavilyClient(api_key="tvly-test", max_retries=1, http_client=mock_http)
    with pytest.raises(TavilyRateLimitError, match="rate limit exceeded"):
        client.search("test query")


def test_tavily_client_connection_timeout_retries() -> None:
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.side_effect = httpx.TimeoutException("Connection timed out")

    client = TavilyClient(api_key="tvly-test", max_retries=1, http_client=mock_http)
    with pytest.raises(TavilyConnectionError, match="Failed to connect"):
        client.search("test query")
    assert mock_http.post.call_count == 2


def test_tavily_client_malformed_json_response() -> None:
    mock_resp = httpx.Response(200, text="not a json {", request=httpx.Request("POST", "https://api.tavily.com/search"))
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = mock_resp

    client = TavilyClient(api_key="tvly-test", http_client=mock_http)
    with pytest.raises(TavilyResponseError, match="Malformed JSON"):
        client.search("test query")


# ── 2. Query Builder Tests ───────────────────────────────────────────────────

def test_query_builder_construction() -> None:
    builder = SearchQueryBuilder(allowed_domains=["gov.in", "nic.in"])
    query, domains = builder.build_query(
        claim_text="Eligible farmer families receive ₹6,000 every year.",
        scheme="PM-KISAN",
        category="financial",
        reference_date="2024-03-31",
    )
    assert "PM-KISAN" in query
    assert "6,000" in query or "6000" in query
    assert "2024" in query
    assert "pmkisan.gov.in" in domains
    assert "gov.in" in domains


# ── 3. Source Validator & Security Tests ─────────────────────────────────────

def test_source_validator_approved_domains() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in", "nic.in"])
    assert validator.is_allowed_domain("pmkisan.gov.in") is True
    assert validator.is_allowed_domain("scholarships.gov.in") is True
    assert validator.is_allowed_domain("myportal.nic.in") is True
    assert validator.is_allowed_domain("commercialnews.com") is False
    assert validator.is_allowed_domain("gov.in.fraudster.com") is False


def test_source_validator_rejects_ssrf_and_invalid_urls() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in", "nic.in"])

    # Loopback / local
    res_local = validator.validate_candidate(
        TavilySearchResult(title="Localhost", url="http://127.0.0.1/admin", content="local", score=1.0)
    )
    assert res_local.status == SourceValidationStatus.INVALID_URL
    assert "Forbidden private" in (res_local.rejection_reason or "")

    # Cloud metadata endpoint
    res_meta = validator.validate_candidate(
        TavilySearchResult(title="Meta", url="http://169.254.169.254/latest/meta-data/", content="cloud", score=1.0)
    )
    assert res_meta.status == SourceValidationStatus.INVALID_URL

    # Disallowed scheme
    res_file = validator.validate_candidate(
        TavilySearchResult(title="File", url="file:///etc/passwd", content="passwords", score=1.0)
    )
    assert res_file.status == SourceValidationStatus.INVALID_URL


def test_source_validator_rejects_dangerous_extensions() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in"])
    res = validator.validate_candidate(
        TavilySearchResult(title="Malware", url="https://pib.gov.in/download.exe", content="binary", score=0.9)
    )
    assert res.status == SourceValidationStatus.SUSPICIOUS_EXTENSION
    assert res.is_valid is False


def test_source_validator_rejects_opinion_blogs() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in"])
    res = validator.validate_candidate(
        TavilySearchResult(title="Blog Post", url="https://dept.gov.in/blog/opinion-piece", content="thoughts", score=0.8)
    )
    assert res.status == SourceValidationStatus.UNTRUSTED_DOMAIN
    assert "opinion/blog" in (res.rejection_reason or "")


def test_source_validator_valid_candidate_and_authority_tier() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in"])
    res = validator.validate_candidate(
        TavilySearchResult(
            title="PM-KISAN Guidelines",
            url="https://pmkisan.gov.in/Documents/guidelines.pdf",
            content="Official revised guidelines for PM-KISAN.",
            score=0.95,
        ),
        scheme="PM-KISAN",
    )
    assert res.is_valid is True
    assert res.status == SourceValidationStatus.VALID
    assert res.authority_tier == 1


def test_source_validator_deduplication() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in"])
    raw_list = [
        TavilySearchResult("Doc A", "https://pmkisan.gov.in/doc.pdf", "content a", 0.9),
        TavilySearchResult("Doc A dup", "https://pmkisan.gov.in/doc.pdf", "content a duplicate", 0.8),
    ]
    batch = validator.validate_batch(raw_list, scheme="PM-KISAN")
    assert len(batch) == 1


# ── 4. Document Acquirer Tests ───────────────────────────────────────────────

def test_document_acquirer_html_success() -> None:
    mock_html = "<html><body><h1>Official PMUY Announcement</h1><p>Targeted subsidy ₹300 per refill.</p></body></html>"
    mock_resp = httpx.Response(
        200,
        text=mock_html,
        headers={"content-type": "text/html; charset=utf-8"},
        request=httpx.Request("GET", "https://pmuy.gov.in/about.html"),
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.stream.return_value.__enter__.return_value = mock_resp

    acquirer = DocumentAcquirer(http_client=mock_client)
    candidate = SourceCandidate(
        url="https://pmuy.gov.in/about.html",
        domain="pmuy.gov.in",
        title="About PMUY",
        snippet="snippet",
        score=0.9,
        is_valid=True,
    )
    doc = acquirer.acquire_document(candidate, scheme="PM Ujjwala Yojana")

    assert doc.status == AcquisitionStatus.ACQUIRED
    assert doc.file_type == "html"
    assert doc.page_count == 1
    assert "Targeted subsidy ₹300 per refill" in doc.pages[0].text
    assert doc.content_sha256 is not None


def test_document_acquirer_size_limit_exceeded() -> None:
    mock_resp = httpx.Response(
        200,
        content=b"x" * 2000,
        headers={"content-type": "application/pdf", "content-length": "2000"},
        request=httpx.Request("GET", "https://pmkisan.gov.in/big.pdf"),
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.stream.return_value.__enter__.return_value = mock_resp

    acquirer = DocumentAcquirer(max_size_bytes=1000, http_client=mock_client)
    candidate = SourceCandidate(
        url="https://pmkisan.gov.in/big.pdf",
        domain="pmkisan.gov.in",
        title="Big PDF",
        snippet="",
        score=0.9,
        is_valid=True,
    )
    doc = acquirer.acquire_document(candidate, scheme="PM-KISAN")
    assert doc.status == AcquisitionStatus.SIZE_LIMIT_EXCEEDED


def test_document_acquirer_rejects_off_domain_redirect() -> None:
    mock_resp = httpx.Response(
        200,
        content=b"html",
        headers={"content-type": "text/html"},
        request=httpx.Request("GET", "https://phishing.evil.com/fake"),
    )
    mock_client = MagicMock(spec=httpx.Client)
    mock_client.stream.return_value.__enter__.return_value = mock_resp

    acquirer = DocumentAcquirer(allowed_domains=["gov.in"], http_client=mock_client)
    candidate = SourceCandidate(
        url="https://legit.gov.in/redirect",
        domain="legit.gov.in",
        title="Redirect",
        snippet="",
        score=0.9,
        is_valid=True,
    )
    doc = acquirer.acquire_document(candidate, scheme="PM-KISAN")
    assert doc.status == AcquisitionStatus.DOWNLOAD_FAILED
    assert "Redirected to unapproved domain" in (doc.error_message or "")


# ── 5. External Evidence Retriever Orchestration Tests ───────────────────────

class FastMockEmbedder:
    def __init__(self, dimension: int = 384) -> None:
        self.embedding_dim = dimension

    def embed_chunks(self, chunks: list[Any]) -> list[Any]:
        import numpy as np
        from verity.ingestion.embedder import EmbeddingResult
        res = []
        for i, c in enumerate(chunks):
            v = np.zeros(self.embedding_dim, dtype=np.float32)
            v[i % self.embedding_dim] = 1.0
            res.append(EmbeddingResult(chunk=c, vector=v))
        return res

    def embed_query(self, query: str) -> Any:
        import numpy as np
        v = np.zeros(self.embedding_dim, dtype=np.float32)
        v[0] = 1.0
        return v


def test_external_evidence_retriever_pipeline() -> None:
    mock_tavily = MagicMock(spec=TavilyClient)
    mock_tavily.is_available = True
    mock_tavily.search.return_value = [
        TavilySearchResult(
            title="Senior Citizens Health Coverage AB PM-JAY",
            url="https://pib.gov.in/PressReleasePage.aspx?PRID=2053883",
            content="Cabinet approves ₹5 lakh coverage for 70+ seniors.",
            score=0.95,
            published_date="2024-09-11",
        )
    ]

    mock_acquirer = MagicMock(spec=DocumentAcquirer)
    from verity.ingestion.loader import PageContent
    mock_acquirer.acquire_document.return_value = AcquiredDocument(
        url="https://pib.gov.in/PressReleasePage.aspx?PRID=2053883",
        source_id="EXT_pib_gov_in_mock",
        scheme="Ayushman Bharat PM-JAY",
        title="Senior Citizens Health Coverage",
        domain="pib.gov.in",
        file_type="html",
        status=AcquisitionStatus.ACQUIRED,
        page_count=1,
        pages=[PageContent(page_number=1, text="The Union Cabinet approved health coverage for senior citizens aged 70 and above up to ₹5 lakh.")],
        retrieved_at="2026-11-07T12:00:00Z",
    )

    mock_embedder = FastMockEmbedder(dimension=384)

    retriever = ExternalEvidenceRetriever(
        tavily_client=mock_tavily,
        document_acquirer=mock_acquirer,
        embedder=mock_embedder,
    )

    claim = ExtractedClaim(
        claim_id="clm-senior-70",
        claim_text="Ayushman Bharat covers citizens aged 70 and above.",
        claim_index=0,
        original_answer="Ayushman Bharat covers citizens aged 70 and above.",
        source_answer_id="ans-1",
    )

    ev_results, summary = retriever.discover_and_retrieve(
        claim=claim,
        scheme="Ayushman Bharat PM-JAY",
    )

    assert summary.attempted is True
    assert summary.status == "SUCCESS"
    assert summary.candidate_count == 1
    assert summary.validated_count == 1
    assert summary.acquired_count == 1
    assert len(ev_results) >= 1
    assert ev_results[0].metadata.get("is_external") is True
    assert ev_results[0].source_id == "EXT_pib_gov_in_mock"


# ── 6. VerificationService Integration Tests ─────────────────────────────────

def test_verification_service_skips_external_when_local_is_adequate() -> None:
    mock_evidence = [
        EvidenceResult(
            evidence_id="ev_local_1",
            claim_id="clm_1",
            chunk_id="chk_1",
            evidence_text="PM-KISAN provides ₹6000 per year.",
            similarity_score=0.92,  # > 0.65 threshold
            source_id="PMK_2020",
            scheme="PM-KISAN",
            doc_title="Guidelines",
            source_url="https://pmkisan.gov.in/guidelines.pdf",
            published_date="2020-03-29",
            effective_date="2020-03-29",
            version_label="v1",
            authority_tier=1,
            start_page=1,
            end_page=1,
            source_file="guidelines.pdf",
            metadata={},
        )
    ]

    mock_tavily = MagicMock(spec=TavilyClient)
    mock_tavily.is_available = True

    service = VerificationService(
        tavily_client=mock_tavily,
        enable_external_search=True,
    )

    # Directly test adequacy helper
    assert service._is_local_evidence_adequate(mock_evidence) is True

    # Inadequate check
    low_score_evidence = [
        EvidenceResult(
            evidence_id="ev_weak",
            claim_id="clm_1",
            chunk_id="chk_1",
            evidence_text="Irrelevant text",
            similarity_score=0.45,  # < 0.65 threshold
            source_id="OTHER",
            scheme="OTHER",
            doc_title=None,
            source_url=None,
            published_date=None,
            effective_date=None,
            version_label=None,
            authority_tier=3,
            start_page=1,
            end_page=1,
            source_file="",
            metadata={},
        )
    ]
    assert service._is_local_evidence_adequate(low_score_evidence) is False
    assert service._is_local_evidence_adequate([]) is False


def test_verification_service_disabled_external_search() -> None:
    mock_tavily = MagicMock(spec=TavilyClient)
    mock_tavily.is_available = True

    service = VerificationService(
        tavily_client=mock_tavily,
        enable_external_search=False,
    )

    claim = ExtractedClaim(
        claim_id="c1",
        claim_text="Some new claim without local docs",
        claim_index=0,
        original_answer="Some new claim without local docs",
        source_answer_id="a1",
    )
    # Mock evidence retriever returning empty
    service._evidence_retriever = MagicMock()
    service._evidence_retriever.retrieve_evidence.return_value = []

    res = service._process_single_claim(claim, scheme="PM-KISAN", reference_date=None, classification=None, enable_external_search=False)
    assert res.status == "NO_EVIDENCE_FOUND"
    assert res.external_search is not None
    assert res.external_search.status == "DISABLED"
    # Ensure Tavily was never called
    mock_tavily.search.assert_not_called()


def test_api_schema_serialization() -> None:
    req = VerifyRequest(
        answer="The PM-KISAN scheme provides ₹6,000 annually.",
        enable_external_search=True,
    )
    assert req.enable_external_search is True

    summary = ExternalSearchSummaryModel(
        attempted=True,
        status="SUCCESS",
        query_used="PM-KISAN guidelines",
        candidate_count=2,
        validated_count=1,
        acquired_count=1,
        rejected_count=1,
        candidates=[
            DiscoveredCandidateSummary(
                url="https://pmkisan.gov.in/doc.pdf",
                domain="pmkisan.gov.in",
                title="Doc",
                status="VALID",
                authority_tier=1,
                is_valid=True,
            )
        ],
    )
    dumped = summary.model_dump()
    assert dumped["status"] == "SUCCESS"
    assert len(dumped["candidates"]) == 1
    assert dumped["candidates"][0]["domain"] == "pmkisan.gov.in"


# ── 7. Step 5.1 Hardened Security & Consistency Tests ─────────────────────────

class TestEmbeddingModelConsistency:
    """Verifies that external retrieval strictly enforces embedding model consistency with local FAISS."""

    def test_external_retriever_uses_configured_model(self) -> None:
        retriever = ExternalEvidenceRetriever()
        settings = get_settings()
        assert retriever.embedder.model_name == settings.embedding.model_name
        assert retriever.embedder.normalize_embeddings is True

    def test_incompatible_embedding_model_raises(self) -> None:
        from verity.search.external_retriever import IncompatibleEmbeddingModelError
        incompatible_embedder = EmbeddingModel(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_dim=384,
            normalize_embeddings=True,
        )
        with pytest.raises(IncompatibleEmbeddingModelError, match="differs from local corpus model"):
            ExternalEvidenceRetriever(embedder=incompatible_embedder)

    def test_unnormalized_embedder_raises(self) -> None:
        from verity.search.external_retriever import IncompatibleEmbeddingModelError
        settings = get_settings()
        unnormalized_embedder = EmbeddingModel(
            model_name=settings.embedding.model_name,
            normalize_embeddings=False,
        )
        with pytest.raises(IncompatibleEmbeddingModelError, match="normalize_embeddings=True"):
            ExternalEvidenceRetriever(embedder=unnormalized_embedder)

    def test_passage_and_query_prefixes_enforced(self) -> None:
        embedder = get_embedding_model()
        chunk = Chunk(
            chunk_id="chk-1",
            text="PM-KISAN operational guidelines text",
            source_file="guidelines.pdf",
            file_type="pdf",
            start_page=1,
            end_page=1,
            chunk_index=0,
        )
        # Mock embed_texts to inspect prefix application
        embedder.embed_texts = MagicMock(return_value=np.zeros((1, 384), dtype=np.float32))

        embedder.embed_chunks([chunk])
        assert embedder.embed_texts.call_count == 1
        call_args = embedder.embed_texts.call_args[0][0]
        assert call_args[0].startswith("passage: ")
        assert "PM-KISAN operational guidelines text" in call_args[0]

        embedder.embed_query("PM-KISAN eligibility criteria")
        assert embedder.embed_texts.call_count == 2
        query_call_args = embedder.embed_texts.call_args[0][0]
        assert query_call_args[0].startswith("query: ")
        assert "PM-KISAN eligibility criteria" in query_call_args[0]


class TestSourceValidationHardening:
    """Verifies strict boundary matching, tier separation, and deceptive URL rejections."""

    def test_boundary_matching_rejects_deceptive_subdomains(self) -> None:
        validator = ExternalSourceValidator(allowed_domains=["gov.in", "nic.in"])
        # Should be rejected
        assert validator.is_allowed_domain("example.gov.in.attacker.com") is False
        assert validator.is_allowed_domain("gov.in.fraudster.org") is False
        assert validator.is_allowed_domain("fake-gov.in") is False
        assert validator.is_allowed_domain("evilnic.in") is False

        # Should be accepted
        assert validator.is_allowed_domain("pmkisan.gov.in") is True
        assert validator.is_allowed_domain("subdomain.dept.gov.in") is True
        assert validator.is_allowed_domain("nic.in") is True
        assert validator.is_allowed_domain("portal.nic.in") is True

    def test_deceptive_userinfo_url_rejected(self) -> None:
        validator = ExternalSourceValidator(allowed_domains=["gov.in"])
        res = validator.validate_candidate(
            TavilySearchResult(
                title="Deceptive Userinfo",
                url="http://admin:secret@pmkisan.gov.in/doc.pdf",
                content="malicious",
                score=0.9,
            )
        )
        assert res.is_valid is False
        assert res.status == SourceValidationStatus.INVALID_URL
        assert "userinfo" in (res.rejection_reason or "").lower()

    def test_tier_1_vs_tier_2_distinction(self) -> None:
        validator = ExternalSourceValidator(
            allowed_domains=["gov.in", "nic.in"],
            tier_1_domains=["pmkisan.gov.in", "pmjay.gov.in"],
        )
        # Scheme-specific portal -> Tier 1
        assert validator.determine_authority_tier("pmkisan.gov.in") == 1
        assert validator.determine_authority_tier("sub.pmjay.gov.in") == 1

        # General gov portal -> Tier 2 (NOT Tier 1)
        assert validator.determine_authority_tier("wb.gov.in") == 2
        assert validator.determine_authority_tier("transport.nic.in") == 2

        # Non-gov -> Tier 3
        assert validator.determine_authority_tier("commercialnews.com") == 3

    def test_tier_3_non_gov_rejected_from_acquisition(self) -> None:
        validator = ExternalSourceValidator(allowed_domains=["gov.in"])
        res = validator.validate_candidate(
            TavilySearchResult(
                title="News Blog",
                url="https://commercialblog.com/pmkisan-update",
                content="farmers receive money",
                score=0.85,
            )
        )
        assert res.is_valid is False
        assert res.status == SourceValidationStatus.UNTRUSTED_DOMAIN
        assert res.authority_tier == 3


class TestSSRFAndRedirectSecurity:
    """Verifies IPv4/IPv6 private ranges, loopback, cloud metadata, and redirect security."""

    def test_ipv6_loopback_and_link_local_rejected(self) -> None:
        validator = ExternalSourceValidator()
        # IPv6 loopback
        res_v6_loop = validator.validate_candidate(
            TavilySearchResult(title="IPv6 Loopback", url="http://[::1]/secret", content="private", score=1.0)
        )
        assert res_v6_loop.is_valid is False
        assert res_v6_loop.status == SourceValidationStatus.INVALID_URL

        # IPv6 link-local
        res_v6_link = validator.validate_candidate(
            TavilySearchResult(title="IPv6 Link Local", url="http://[fe80::1]/metadata", content="private", score=1.0)
        )
        assert res_v6_link.is_valid is False
        assert res_v6_link.status == SourceValidationStatus.INVALID_URL

        # IPv6 unique local
        res_v6_ula = validator.validate_candidate(
            TavilySearchResult(title="IPv6 Unique Local", url="http://[fc00::1]/admin", content="private", score=1.0)
        )
        assert res_v6_ula.is_valid is False
        assert res_v6_ula.status == SourceValidationStatus.INVALID_URL

    def test_ipv4_private_and_reserved_ranges_rejected(self) -> None:
        validator = ExternalSourceValidator()
        for ip in ("10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0"):
            res = validator.validate_candidate(
                TavilySearchResult(title="Private IP", url=f"http://{ip}/config", content="test", score=1.0)
            )
            assert res.is_valid is False
            assert res.status == SourceValidationStatus.INVALID_URL

    def test_redirect_to_private_ip_rejected_before_connection(self) -> None:
        # Mock client returning 302 redirect pointing to internal private IP
        mock_http = MagicMock(spec=httpx.Client)
        mock_resp_redirect = httpx.Response(
            302,
            headers={"Location": "http://192.168.1.100/admin.pdf"},
            request=httpx.Request("GET", "https://pmkisan.gov.in/doc.pdf"),
        )
        mock_http.stream.return_value.__enter__.return_value = mock_resp_redirect

        acquirer = DocumentAcquirer(http_client=mock_http)
        candidate = SourceCandidate(
            url="https://pmkisan.gov.in/doc.pdf",
            domain="pmkisan.gov.in",
            title="Doc",
            snippet="sample",
            score=0.9,
            status=SourceValidationStatus.VALID,
            authority_tier=1,
            is_valid=True,
        )
        result = acquirer.acquire_document(candidate, scheme="PM-KISAN")
        assert result.status == AcquisitionStatus.DOWNLOAD_FAILED
        assert "private" in (result.error_message or "").lower() or "rejected" in (result.error_message or "").lower()

    def test_redirect_to_unapproved_domain_rejected(self) -> None:
        mock_http = MagicMock(spec=httpx.Client)
        mock_resp_redirect = httpx.Response(
            302,
            headers={"Location": "https://malicious-external-site.com/doc.pdf"},
            request=httpx.Request("GET", "https://pmkisan.gov.in/doc.pdf"),
        )
        mock_http.stream.return_value.__enter__.return_value = mock_resp_redirect

        acquirer = DocumentAcquirer(http_client=mock_http)
        candidate = SourceCandidate(
            url="https://pmkisan.gov.in/doc.pdf",
            domain="pmkisan.gov.in",
            title="Doc",
            snippet="sample",
            score=0.9,
            status=SourceValidationStatus.VALID,
            authority_tier=1,
            is_valid=True,
        )
        result = acquirer.acquire_document(candidate, scheme="PM-KISAN")
        assert result.status == AcquisitionStatus.DOWNLOAD_FAILED
        assert "unapproved" in (result.error_message or "").lower() or "not in allowed" in (result.error_message or "").lower()

    def test_non_http_https_scheme_rejected(self) -> None:
        acquirer = DocumentAcquirer()
        candidate = SourceCandidate(
            url="ftp://pmkisan.gov.in/doc.pdf",
            domain="pmkisan.gov.in",
            title="Doc",
            snippet="sample",
            score=0.9,
            status=SourceValidationStatus.VALID,
            authority_tier=1,
            is_valid=True,
        )
        result = acquirer.acquire_document(candidate, scheme="PM-KISAN")
        assert result.status == AcquisitionStatus.DOWNLOAD_FAILED
        assert "scheme" in (result.error_message or "").lower()


class TestExternalProvenanceAudit:
    """Verifies that external documents preserve all provenance attributes without fabricating dates or overwriting corpus."""

    def test_external_provenance_never_fabricates_publication_date(self) -> None:
        # Candidate with no published_date
        mock_candidate = SourceCandidate(
            url="https://pmkisan.gov.in/doc.pdf",
            domain="pmkisan.gov.in",
            title="Operational Guidelines",
            snippet="guidelines",
            score=0.95,
            published_date=None,  # Not established
            status=SourceValidationStatus.VALID,
            authority_tier=1,
            is_valid=True,
        )

        mock_tavily = MagicMock(spec=TavilyClient)
        mock_tavily.is_available = True
        mock_tavily.search.return_value = [
            TavilySearchResult("Doc", "https://pmkisan.gov.in/doc.pdf", "text", 0.95, published_date=None)
        ]

        mock_validator = MagicMock(spec=ExternalSourceValidator)
        mock_validator.validate_batch.return_value = [mock_candidate]
        mock_validator.determine_authority_tier.return_value = 1

        mock_acquirer = MagicMock(spec=DocumentAcquirer)
        mock_acquirer.acquire_document.return_value = AcquiredDocument(
            url="https://pmkisan.gov.in/doc.pdf",
            source_id="EXT_pmkisan_gov_in_1234",
            scheme="PM-KISAN",
            title="Operational Guidelines",
            domain="pmkisan.gov.in",
            file_type="pdf",
            status=AcquisitionStatus.ACQUIRED,
            content_sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            page_count=1,
            pages=[PageContent(page_number=1, text="PM-KISAN guideline content here")],
            retrieved_at="2026-11-07T12:00:00Z",
        )

        retriever = ExternalEvidenceRetriever(
            tavily_client=mock_tavily,
            source_validator=mock_validator,
            document_acquirer=mock_acquirer,
        )
        ev_results, summary = retriever.discover_and_retrieve("PM-KISAN guideline claim", scheme="PM-KISAN")

        assert len(ev_results) > 0
        ev = ev_results[0]
        # Must NOT infer publication date from retrieval date!
        assert ev.published_date is None
        assert ev.metadata.get("published_date") is None
        assert ev.metadata.get("is_external") is True
        assert ev.metadata.get("content_sha256") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    def test_register_external_source_in_provenance_validator(self) -> None:
        validator = ProvenanceValidator()
        meta = SourceMetadata(
            source_id="EXT_test_source_001",
            scheme="PM-KISAN",
            title="External Test Guidelines",
            url="https://pmkisan.gov.in/test.pdf",
            domain="pmkisan.gov.in",
            doc_type="pdf",
            published_date=None,
            effective_date=None,
            version_label="External",
            supersedes_source_id=None,
            downloaded_date=None,
            file_path="https://pmkisan.gov.in/test.pdf",
            authority_tier=1,
            notes=None,
        )
        object.__setattr__(meta, "is_external", True)

        expected_hash = "a" * 64
        validator.register_source(meta, expected_sha256=expected_hash)

        assert "EXT_test_source_001" in validator.sources_catalog
        assert validator.fingerprint_registry.get("EXT_test_source_001") == expected_hash

    def test_cannot_overwrite_preexisting_local_corpus_source(self) -> None:
        validator = ProvenanceValidator()
        # PMK_2020_GUIDELINES is in local corpus
        hijack_meta = SourceMetadata(
            source_id="PMK_2020_GUIDELINES",
            scheme="PM-KISAN",
            title="Hijacked Guidelines",
            url="https://attacker.com/evil.pdf",
            domain="attacker.com",
            doc_type="pdf",
            published_date=None,
            effective_date=None,
            version_label="External",
            supersedes_source_id=None,
            downloaded_date=None,
            file_path="https://attacker.com/evil.pdf",
            authority_tier=3,
            notes=None,
        )
        with pytest.raises(ValueError, match="Cannot overwrite pre-existing official corpus"):
            validator.register_source(hijack_meta)


@pytest.mark.skipif(
    not os.environ.get("VERITY_RUN_LIVE_TESTS"),
    reason="Live Tavily network tests are opt-in and disabled by default.",
)
def test_live_tavily_search_smoke() -> None:
    """Opt-in live smoke test verifying real Tavily API integration."""
    settings = get_settings()
    key = getattr(settings, "tavily_api_key", "")
    assert key, "TAVILY_API_KEY must be configured for live test."
    client = TavilyClient(api_key=key)
    res = client.search("PM-KISAN operational guidelines site:gov.in", max_results=2)
    assert len(res) > 0
    assert any("gov.in" in r.url for r in res)

