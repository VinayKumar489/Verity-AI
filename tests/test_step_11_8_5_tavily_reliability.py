"""
tests/test_step_11_8_5_tavily_reliability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.8.5 deterministic regression tests (32 tests).
Uses REAL frozen EvidenceResult instances (never SimpleNamespace mocks for evidence)
to guarantee immutability safety, external provenance fidelity, scheme relevance
strictness, PDF size limits, failure semantics, and early-return metadata.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from verity.config import SearchConfig, get_settings
from verity.retrieval.retriever import EvidenceResult
from verity.search.document_acquirer import (
    DEFAULT_MAX_BYTES,
    DocumentAcquirer,
)
from verity.search.external_policy_service import ExternalPolicyEvidenceService
from verity.search.external_retriever import ExternalEvidenceRetriever
from verity.search.schemas import (
    AcquisitionStatus,
    ExternalSearchSummary,
    SourceCandidate,
    SourceValidationStatus,
    TavilySearchResult,
)
from verity.search.scheme_validation import (
    EXT_RUNTIME_PROFILE,
    RETRIEVAL_MODE_EXTERNAL,
    RETRIEVAL_MODE_LOCAL,
    ValidatedSchemeContext,
    extract_distinctive_scheme_tokens,
    matches_scheme_relevance,
)
from verity.search.source_validator import ExternalSourceValidator
from verity.search.tavily_client import (
    TavilyAuthError,
    TavilyConnectionError,
    TavilyRateLimitError,
)
from verity.services.assistant_service import (
    AssistantAuthError,
    AssistantQuotaError,
    AssistantService,
    AssistantTimeoutError,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _real_ev(
    chunk_id: str = "ext_chunk_1",
    scheme: str = "PM Vishwakarma",
    doc_title: str = "PM Vishwakarma Scheme Guidelines",
    source_url: str = "https://pmvishwakarma.gov.in/guidelines.pdf",
    text: str = "PM Vishwakarma provides collateral-free credit support to traditional artisans.",
    published_date: str | None = "2023-09-17",
    effective_date: str | None = None,
    authority_tier: int | None = 1,
    similarity_score: float = 0.87,
    metadata: dict[str, Any] | None = None,
) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=f"ev-c1-{chunk_id}",
        claim_id="c1",
        chunk_id=chunk_id,
        evidence_text=text,
        similarity_score=similarity_score,
        source_id="EXT_pmvishwakarma_gov_in_1234",
        scheme=scheme,
        doc_title=doc_title,
        source_url=source_url,
        published_date=published_date,
        effective_date=effective_date,
        version_label="External Discovered Document",
        authority_tier=authority_tier,
        start_page=1,
        end_page=1,
        source_file=source_url,
        metadata=dict(metadata or {}),
    )


def _ctx(
    scheme: str = "PM Vishwakarma",
    level: str = "CENTRAL",
    state: str | None = None,
) -> ValidatedSchemeContext:
    return ValidatedSchemeContext(
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        scheme="Other Government Scheme",
        effective_scheme_name=scheme,
        government_level=level,
        state=state,
        is_external_mode=True,
    )


def _make_fake_acquirer(
    payload: bytes,
    content_type: str = "application/pdf",
    headers: dict[str, str] | None = None,
    max_size_bytes: int = 1024,
) -> DocumentAcquirer:
    hdrs = {"content-type": content_type}
    if headers:
        hdrs.update(headers)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=hdrs, content=payload)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, follow_redirects=False)
    return DocumentAcquirer(max_size_bytes=max_size_bytes, http_client=client)


def _valid_cand(url: str = "https://pmvishwakarma.gov.in/doc.pdf") -> SourceCandidate:
    return SourceCandidate(
        url=url,
        domain="pmvishwakarma.gov.in",
        title="PM Vishwakarma Official Doc",
        snippet="PM Vishwakarma scheme details",
        score=0.95,
        status=SourceValidationStatus.VALID,
        authority_tier=1,
        is_valid=True,
    )


# ── 1–6: Immutable EvidenceResult & Provenance Stamping ───────────────────────

def test_01_evidence_result_remains_frozen_dataclass() -> None:
    ev = _real_ev()
    assert is_dataclass(ev)
    with pytest.raises(FrozenInstanceError):
        ev.scheme = "Mutated"  # type: ignore[misc]


def test_02_stamp_external_provenance_does_not_mutate_original() -> None:
    orig = _real_ev(metadata={"page_count": 12})
    stamped = ExternalPolicyEvidenceService._stamp_external_provenance(
        orig, _ctx(), "2026-12-22T14:00:00+00:00"
    )
    assert isinstance(stamped, EvidenceResult)
    assert stamped is not orig
    assert "is_external" not in orig.metadata
    assert orig.metadata == {"page_count": 12}
    assert stamped.metadata["is_external"] is True
    assert stamped.metadata["page_count"] == 12


def test_03_stamp_external_provenance_populates_all_required_fields() -> None:
    orig = _real_ev(published_date="2023-09-17", effective_date=None)
    stamped = ExternalPolicyEvidenceService._stamp_external_provenance(
        orig, _ctx("NTR Bharosa Pension Scheme", "STATE", "Andhra Pradesh"), "2026-12-22T14:00:00+00:00"
    )
    m = stamped.metadata
    assert m["retrieval_provider"] == "tavily"
    assert m["retrieval_mode"] == RETRIEVAL_MODE_EXTERNAL
    assert m["retrieval_timestamp"] == "2026-12-22T14:00:00+00:00"
    assert m["government_level"] == "STATE"
    assert m["state"] == "Andhra Pradesh"
    assert m["original_url"] == orig.source_url
    assert m["final_validated_url"] == orig.source_url
    assert m["domain"] == "pmvishwakarma.gov.in"
    assert len(m["document_content_hash"]) == 64
    assert stamped.effective_date is None  # never fabricated
    assert stamped.published_date == "2023-09-17"


def test_04_stamp_preserves_existing_content_sha256() -> None:
    orig = _real_ev(metadata={"content_sha256": "abc123deadbeef"})
    stamped = ExternalPolicyEvidenceService._stamp_external_provenance(
        orig, _ctx(), "2026-12-22T14:00:00+00:00"
    )
    assert stamped.metadata["document_content_hash"] == "abc123deadbeef"


def test_05_discover_pool_handles_multiple_real_frozen_results() -> None:
    fake_retriever = MagicMock()
    ev1 = _real_ev(chunk_id="c1", text="PM Vishwakarma offers Rs 15,000 toolkit incentive to artisans.")
    ev2 = _real_ev(chunk_id="c2", text="PM Vishwakarma also offers skill training and Rs 3 lakh credit.")
    summary = ExternalSearchSummary(
        attempted=True, status="SUCCESS", candidate_count=3, validated_count=2, rejected_count=1, acquired_count=2
    )
    fake_retriever.discover_and_retrieve.return_value = ([ev1, ev2], summary)
    svc = ExternalPolicyEvidenceService(retriever=fake_retriever)
    hits, tel = svc.discover_pool(query_text="eligibility", ctx=_ctx(), reference_date="2026-12-22", top_k=5)
    assert len(hits) == 2
    assert all(isinstance(h, EvidenceResult) and h.metadata.get("is_external") is True for h in hits)
    assert tel.candidates_discovered == 3
    assert tel.candidates_validated == 2
    assert tel.candidates_rejected == 1
    assert tel.documents_acquired == 2
    assert tel.failure_category is None


def test_06_external_evidence_deduplicates_duplicate_prefixes() -> None:
    fake_retriever = MagicMock()
    dup_text = "PM Vishwakarma provides financial support and training for traditional craftspeople."
    ev1 = _real_ev(chunk_id="c1", text=dup_text)
    ev2 = _real_ev(chunk_id="c2", text=dup_text)
    summary = ExternalSearchSummary(attempted=True, status="SUCCESS", candidate_count=2, validated_count=2, acquired_count=2)
    fake_retriever.discover_and_retrieve.return_value = ([ev1, ev2], summary)
    svc = ExternalPolicyEvidenceService(retriever=fake_retriever)
    hits, tel = svc.discover_pool(query_text="support", ctx=_ctx(), reference_date="2026-12-22", top_k=5)
    assert len(hits) == 1
    assert tel.passages_returned == 1


# ── 7–13: Scheme Relevance & Fictional Scheme Safety ──────────────────────────

def test_07_fictional_scheme_rejected_even_with_generic_words() -> None:
    unrelated_doc = (
        "National Student Welfare Scheme Financial Assistance Portal Government of India "
        "offers scholarships to eligible students across the country."
    )
    assert not matches_scheme_relevance(
        "National Blue Mango Student Welfare Scheme XZQ847",
        unrelated_doc,
    )


def test_08_code_token_required_for_exact_match() -> None:
    partial_doc = "National Blue Mango Student Welfare Scheme launched for meritorious students."
    assert not matches_scheme_relevance(
        "National Blue Mango Student Welfare Scheme XZQ847",
        partial_doc,
    )


def test_09_source_validator_rejects_unrelated_gov_result_for_fictional_scheme() -> None:
    validator = ExternalSourceValidator(allowed_domains=["gov.in", "nic.in"])
    res = TavilySearchResult(
        title="National Scholarship Portal for Students",
        url="https://scholarships.gov.in/home",
        content="National welfare scheme providing financial assistance to students.",
        score=0.9,
    )
    cand = validator.validate_candidate(res, scheme="National Blue Mango Student Welfare Scheme XZQ847")
    assert cand.is_valid is False
    assert cand.status == SourceValidationStatus.RELEVANCE_MISMATCH


def test_10_legitimate_central_scheme_matches() -> None:
    assert matches_scheme_relevance("PM Vishwakarma", "PM Vishwakarma Scheme Operational Guidelines 2023")
    assert matches_scheme_relevance(
        "Pradhan Mantri MUDRA Yojana",
        "Pradhan Mantri MUDRA Yojana (PMMY) Shishu Kishore Tarun loan categories",
    )


def test_11_legitimate_known_alias_matches() -> None:
    assert matches_scheme_relevance("PM-KISAN", "PM-KISAN Samman Nidhi instalment eligibility rules")
    assert matches_scheme_relevance("Ayushman Bharat PM-JAY", "Health coverage under PM-JAY")


def test_12_cross_state_scheme_rejected() -> None:
    fake_retriever = MagicMock()
    wrong_state_ev = _real_ev(
        scheme="NTR Bharosa Pension Scheme",
        doc_title="NTR Bharosa Pension Scheme - Telangana",
        text="NTR Bharosa Pension Scheme details for Telangana residents.",
    )
    summary = ExternalSearchSummary(attempted=True, status="SUCCESS", candidate_count=1, validated_count=1, acquired_count=1)
    fake_retriever.discover_and_retrieve.return_value = ([wrong_state_ev], summary)
    svc = ExternalPolicyEvidenceService(retriever=fake_retriever)
    hits, tel = svc.discover_pool(
        query_text="eligibility",
        ctx=_ctx("NTR Bharosa Pension Scheme", "STATE", "Andhra Pradesh"),
        reference_date="2026-12-22",
    )
    assert hits == []
    assert any("Excluded external passage" in w for w in tel.warnings)


def test_13_distinctive_tokens_strip_generic_terms() -> None:
    codes, dist = extract_distinctive_scheme_tokens("National Blue Mango Student Welfare Scheme XZQ847")
    assert codes == ["xzq847"]
    assert "blue" in dist and "mango" in dist and "xzq847" in dist
    assert "national" not in dist and "welfare" not in dist and "scheme" not in dist


# ── 14–21: Configurable PDF Size Limit & Streaming Safeguards ─────────────────

def test_14_default_max_document_bytes_is_25_mib() -> None:
    assert DEFAULT_MAX_BYTES == 26_214_400
    assert SearchConfig().max_document_bytes == 26_214_400


def test_15_pdf_exceeding_content_length_rejected() -> None:
    acq = _make_fake_acquirer(
        payload=b"%PDF-1.4 tiny",
        headers={"content-length": "5000"},
        max_size_bytes=1024,
    )
    doc = acq.acquire_document(_valid_cand(), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.SIZE_LIMIT_EXCEEDED


def test_16_pdf_exceeding_streamed_bytes_without_content_length_rejected() -> None:
    acq = _make_fake_acquirer(payload=b"%PDF-1.4 " + b"x" * 2048, max_size_bytes=512)
    doc = acq.acquire_document(_valid_cand(), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.SIZE_LIMIT_EXCEEDED


def test_17_pdf_exactly_at_limit_accepted_for_signature_check() -> None:
    payload = b"%PDF-1.4" + b"0" * 504  # exact 512 bytes
    acq = _make_fake_acquirer(payload=payload, headers={"content-length": "512"}, max_size_bytes=512)
    doc = acq.acquire_document(_valid_cand(), scheme="PM Vishwakarma")
    assert doc.status != AcquisitionStatus.SIZE_LIMIT_EXCEEDED


def test_18_malformed_content_length_handled_safely() -> None:
    acq = _make_fake_acquirer(
        payload=b"<html><body><p>PM Vishwakarma policy text</p></body></html>",
        content_type="text/html",
        headers={"content-length": "not-a-number"},
        max_size_bytes=4096,
    )
    doc = acq.acquire_document(_valid_cand("https://pmvishwakarma.gov.in/page.html"), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.ACQUIRED


def test_19_non_pdf_payload_with_pdf_mime_rejected_by_magic_header() -> None:
    acq = _make_fake_acquirer(payload=b"<html>Fake PDF</html>", content_type="application/pdf", max_size_bytes=4096)
    doc = acq.acquire_document(_valid_cand(), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.PARSE_ERROR
    assert "PDF signature" in (doc.error_message or "")


def test_20_unsupported_content_type_rejected() -> None:
    acq = _make_fake_acquirer(payload=b"binary", content_type="application/octet-stream", max_size_bytes=4096)
    doc = acq.acquire_document(_valid_cand("https://pmvishwakarma.gov.in/file.bin"), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.UNSUPPORTED_CONTENT_TYPE


def test_21_redirect_to_non_gov_domain_blocked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.example.com/payload.pdf"})

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    acq = DocumentAcquirer(http_client=client, max_size_bytes=4096)
    doc = acq.acquire_document(_valid_cand(), scheme="PM Vishwakarma")
    assert doc.status == AcquisitionStatus.DOWNLOAD_FAILED
    assert "not in allowed government domains" in (doc.error_message or "")


# ── 22–24: Bounded Candidate Fallback in ExternalEvidenceRetriever ────────────

def test_22_retriever_tries_next_valid_candidate_when_first_fails() -> None:
    tav = MagicMock()
    tav.is_available = True
    tav.search.return_value = [
        TavilySearchResult(title="PM Vishwakarma 1", url="https://pmvishwakarma.gov.in/1.pdf", content="PM Vishwakarma", score=0.9),
        TavilySearchResult(title="PM Vishwakarma 2", url="https://pmvishwakarma.gov.in/2.html", content="PM Vishwakarma", score=0.8),
    ]
    acq = MagicMock()
    fail_doc = MagicMock(status=AcquisitionStatus.SIZE_LIMIT_EXCEEDED, error_message="too large")
    ok_doc = MagicMock(
        status=AcquisitionStatus.ACQUIRED,
        url="https://pmvishwakarma.gov.in/2.html",
        source_id="EXT_2",
        scheme="PM Vishwakarma",
        title="PM Vishwakarma 2",
        domain="pmvishwakarma.gov.in",
        file_type="html",
        content_sha256="deadbeef",
        page_count=1,
        pages=[],
        retrieved_at="2026-12-22T14:00:00+00:00",
    )
    acq.acquire_document.side_effect = [fail_doc, ok_doc]
    retr = ExternalEvidenceRetriever(tavily_client=tav, document_acquirer=acq, max_external_docs=1)
    _evs, summary = retr.discover_and_retrieve(claim="eligibility", scheme="PM Vishwakarma")
    assert acq.acquire_document.call_count == 2
    assert summary.acquired_count == 1


# ── 23–28: Failure Semantics & External Early-Return Metadata ─────────────────

@pytest.mark.parametrize(
    "status_in,expected_cat",
    [
        ("AUTH_ERROR", "SEARCH_AUTHENTICATION_FAILED"),
        ("RATE_LIMITED", "SEARCH_QUOTA_EXCEEDED"),
        ("CONNECTION_ERROR", "SEARCH_UNAVAILABLE"),
        ("API_ERROR", "SEARCH_UNAVAILABLE"),
        ("ACQUISITION_FAILED", "DOCUMENT_ACQUISITION_FAILED"),
        ("CHUNKING_FAILED", "DOCUMENT_PROCESSING_FAILED"),
        ("EMBEDDING_ERROR", "DOCUMENT_PROCESSING_FAILED"),
        ("NO_CANDIDATES_FOUND", None),
        ("NO_VALID_GOV_SOURCES", None),
    ],
)
def test_23_failure_classification_mapping(status_in: str, expected_cat: str | None) -> None:
    assert ExternalPolicyEvidenceService._classify_summary_failure(status_in) == expected_cat


def test_24_assistant_preserves_external_metadata_on_acquisition_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings.search, "enabled", True)
    monkeypatch.setattr(settings.search, "assistant_enabled", True)
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-test-key")

    fake_ext_svc = MagicMock()
    tel = MagicMock(
        logical_search_calls=1,
        http_attempts=1,
        candidates_discovered=2,
        candidates_validated=2,
        candidates_rejected=0,
        documents_acquired=0,
        documents_failed=2,
        passages_returned=0,
        summary_status="ACQUISITION_FAILED",
        failure_category="DOCUMENT_ACQUISITION_FAILED",
        retrieval_timestamp="2026-12-22T14:00:00+00:00",
        warnings=["Could not acquire document from https://www.pib.gov.in/test"],
    )
    fake_ext_svc.discover_pool.return_value = ([], tel)

    svc = AssistantService(evidence_retriever=MagicMock(), temporal_validator=MagicMock(), source_reliability_assessor=MagicMock())
    resp = svc.generate_answer(
        question="Who is eligible for PM Vishwakarma?",
        scheme="Other Government Scheme",
        custom_scheme_name="PM Vishwakarma",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        enable_external_search=True,
        external_search_consent=True,
        provider="ollama",
        external_policy_service=fake_ext_svc,
    )
    assert resp.generation_status == "INSUFFICIENT_EVIDENCE"
    assert resp.retrieval_mode == RETRIEVAL_MODE_EXTERNAL
    assert resp.runtime_profile == EXT_RUNTIME_PROFILE
    assert resp.failure_category == "DOCUMENT_ACQUISITION_FAILED"
    assert resp.external_search_metadata is not None
    assert resp.external_search_metadata["discovery_attempted"] is True
    assert resp.external_search_metadata["candidates_discovered"] == 2
    assert resp.external_search_metadata["documents_failed"] == 2
    assert resp.citations == []


def test_25_assistant_maps_tavily_auth_quota_timeout_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings.search, "enabled", True)
    monkeypatch.setattr(settings.search, "assistant_enabled", True)
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-test-key")

    for exc_in, exc_out in [
        (TavilyAuthError("bad key"), AssistantAuthError),
        (TavilyRateLimitError("quota"), AssistantQuotaError),
        (TavilyConnectionError("timeout"), AssistantTimeoutError),
    ]:
        fake_ext = MagicMock()
        fake_ext.discover_pool.side_effect = exc_in
        svc = AssistantService(evidence_retriever=MagicMock(), temporal_validator=MagicMock(), source_reliability_assessor=MagicMock())
        with pytest.raises(exc_out):
            svc.generate_answer(
                question="Eligibility for PM Vishwakarma?",
                scheme="Other Government Scheme",
                custom_scheme_name="PM Vishwakarma",
                government_level="CENTRAL",
                retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
                enable_external_search=True,
                external_search_consent=True,
                provider="ollama",
                external_policy_service=fake_ext,
            )


def test_26_assistant_serializes_external_citation_from_immutable_evidence_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings.search, "enabled", True)
    monkeypatch.setattr(settings.search, "assistant_enabled", True)
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-test-key")

    orig = _real_ev()
    stamped = ExternalPolicyEvidenceService._stamp_external_provenance(orig, _ctx(), "2026-12-22T14:00:00+00:00")
    assert isinstance(stamped, EvidenceResult)

    fake_ext = MagicMock()
    tel = MagicMock(
        logical_search_calls=1, http_attempts=1, candidates_discovered=1,
        candidates_validated=1, candidates_rejected=0, documents_acquired=1,
        documents_failed=0, passages_returned=1, summary_status="SUCCESS",
        failure_category=None, retrieval_timestamp="2026-12-22T14:00:00+00:00", warnings=[],
    )
    fake_ext.discover_pool.return_value = ([stamped], tel)

    temp_val = MagicMock()
    temp_val.validate.return_value = MagicMock(temporal_status="VALID_AT_REFERENCE_DATE")
    rel_assessor = MagicMock()
    rel_assessor.assess_source.return_value = MagicMock(authority_tier=1)
    fake_llm = MagicMock()
    fake_llm.generate.return_value = {
        "status": "ANSWERED",
        "answer": "Traditional artisans receive collateral-free credit support.",
        "cited_indices": [0],
        "limitations": [],
    }
    fake_llm.last_usage = None

    svc = AssistantService(
        evidence_retriever=MagicMock(),
        temporal_validator=temp_val,
        source_reliability_assessor=rel_assessor,
    )
    monkeypatch.setattr(svc, "_get_provider_client", lambda *_a, **_k: fake_llm)
    resp = svc.generate_answer(
        question="What support does PM Vishwakarma provide?",
        scheme="Other Government Scheme",
        custom_scheme_name="PM Vishwakarma",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        enable_external_search=True,
        external_search_consent=True,
        provider="ollama",
        external_policy_service=fake_ext,
    )
    assert resp.generation_status == "COMPLETED"
    assert resp.retrieval_mode == RETRIEVAL_MODE_EXTERNAL
    assert resp.runtime_profile == EXT_RUNTIME_PROFILE
    assert len(resp.citations) == 1
    c = resp.citations[0]
    assert c.is_external is True
    assert c.retrieval_provider == "tavily"
    assert c.retrieval_mode == RETRIEVAL_MODE_EXTERNAL
    assert c.domain == "pmvishwakarma.gov.in"
    assert c.document_content_hash is not None


def test_27_local_c4_mode_never_invokes_external_policy_service() -> None:
    local_ev = _real_ev(scheme="PM-KISAN", doc_title="PM-KISAN Guidelines", source_url="https://pmkisan.gov.in/doc.pdf")
    local_retr = MagicMock()
    local_retr.retrieve_evidence.return_value = [local_ev]
    fake_ext = MagicMock()
    temp_val = MagicMock()
    temp_val.validate.return_value = MagicMock(temporal_status="VALID_AT_REFERENCE_DATE")
    rel_assessor = MagicMock()
    rel_assessor.assess_source.return_value = MagicMock(authority_tier=1)
    fake_llm = MagicMock()
    fake_llm.generate.return_value = {"status": "ANSWERED", "answer": "PM-KISAN supports farmers.", "cited_indices": [0], "limitations": []}
    fake_llm.last_usage = None

    svc = AssistantService(evidence_retriever=local_retr, temporal_validator=temp_val, source_reliability_assessor=rel_assessor)
    svc._get_provider_client = lambda *_a, **_k: fake_llm  # type: ignore[method-assign]
    resp = svc.generate_answer(
        question="What is PM-KISAN?",
        scheme="PM-KISAN",
        retrieval_mode=RETRIEVAL_MODE_LOCAL,
        provider="ollama",
        external_policy_service=fake_ext,
    )
    fake_ext.discover_pool.assert_not_called()
    assert resp.retrieval_mode == RETRIEVAL_MODE_LOCAL
    assert resp.runtime_profile == "O0"
    assert resp.citations[0].is_external is False


def test_28_dns_safety_still_blocks_private_ips() -> None:
    acq = DocumentAcquirer(max_size_bytes=4096)
    ok, reason = acq.validate_destination_url("http://127.0.0.1/secret.pdf")
    assert ok is False
    assert reason is not None
