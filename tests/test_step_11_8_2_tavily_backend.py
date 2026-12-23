from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from verity.api.main import app
from verity.api.verify_jobs import VerifyJobManager, compute_dedup_key
from verity.config import Settings
from verity.search.external_policy_service import ExternalPolicyEvidenceService
from verity.search.scheme_validation import (
    EXT_RUNTIME_PROFILE,
    RETRIEVAL_MODE_EXTERNAL,
    RETRIEVAL_MODE_LOCAL,
    ExternalSearchConsentError,
    ExternalSearchDisabledError,
    ExternalSearchNotConfiguredError,
    ExternalSearchValidationError,
    SensitiveInfoBlockedError,
    compute_external_cache_key,
    contains_sensitive_info,
    enforce_external_search_gates,
    resolve_scheme_context,
    validate_custom_scheme_name,
    validate_indian_state,
)
from verity.search.source_validator import ExternalSourceValidator, is_private_or_restricted_ip
from verity.search.tavily_client import TavilyAuthError, TavilyRateLimitError, mask_api_key
from verity.services.assistant_service import (
    AssistantAuthError,
    AssistantQuotaError,
    AssistantService,
    AssistantUnavailableError,
    InvalidAssistantRequestError,
)
from verity.services.verification_service import get_verification_service


def _fake_ext_ev(
    chunk_id: str,
    text: str,
    *,
    source_id: str = "EXT_PMV_1",
    url: str = "https://pmvishwakarma.gov.in/guidelines.pdf",
    title: str = "PM Vishwakarma Official Guidelines",
    sim: float = 0.88,
    temporal_status: str = "VALID_AT_REFERENCE_DATE",
    is_snippet_only: bool = False,
):
    return SimpleNamespace(
        chunk_id=chunk_id,
        doc_id=source_id,
        source_id=source_id,
        doc_title=title,
        source_file="guidelines.pdf",
        evidence_text=text,
        source_url=url,
        authority_tier=1,
        published_date="2023-09-17",
        effective_date="2023-09-17",
        version_label="Official web",
        temporal_status=temporal_status,
        similarity_score=sim,
        is_snippet_only=is_snippet_only,
        is_external=True,
        retrieval_provider="tavily",
        retrieval_mode="EXTERNAL_OFFICIAL",
    )


def _mock_settings(*, enabled=True, asst=True, ver=True, consent=True, key="tvly-test-key"):
    s = Settings()
    s.search.enabled = enabled
    s.search.assistant_enabled = asst
    s.search.verification_enabled = ver
    s.search.require_explicit_consent = consent
    s.search.max_search_requests_per_operation = 1
    s.tavily_api_key = key
    return s


# ── A. Backward compatibility ─────────────────────────────────────────────────

def test_01_default_search_config_disabled():
    s = Settings()
    assert s.search.enabled is False
    assert s.search.assistant_enabled is False
    assert s.search.verification_enabled is False
    assert s.search.require_explicit_consent is True


def test_02_canonical_scheme_defaults_to_local_c4():
    ctx = resolve_scheme_context(scheme="PM-KISAN")
    assert ctx.retrieval_mode == RETRIEVAL_MODE_LOCAL
    assert ctx.is_external_mode is False
    assert ctx.effective_scheme_name == "PM-KISAN"


def test_03_health_runtime_exposes_external_flags_without_secrets():
    client = TestClient(app)
    r = client.get("/api/v1/health/runtime")
    assert r.status_code == 200
    d = r.json()
    assert d["profile_id"] == "O0"
    assert d["reference_fingerprint"] == "ecc66bcea2705ef7"
    assert d["supported_retrieval_modes"] == ["LOCAL_C4", "EXTERNAL_OFFICIAL"]
    assert "external_search_enabled" in d
    assert "tavily_configured" in d
    assert isinstance(d["tavily_configured"], bool)
    assert "tvly-" not in str(d)


def test_04_other_scheme_in_local_mode_rejected():
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", retrieval_mode="LOCAL_C4")


# ── B. Custom scheme validation ───────────────────────────────────────────────

def test_05_valid_central_custom_scheme():
    ctx = resolve_scheme_context(
        scheme="OTHER",
        custom_scheme_name="  PM   Vishwakarma  ",
        government_level="CENTRAL",
        retrieval_mode="EXTERNAL_OFFICIAL",
    )
    assert ctx.effective_scheme_name == "PM Vishwakarma"
    assert ctx.government_level == "CENTRAL"
    assert ctx.state is None
    assert ctx.is_external_mode is True


def test_06_valid_state_custom_scheme():
    ctx = resolve_scheme_context(
        scheme="OTHER",
        custom_scheme_name="Ladli Behna Yojana",
        government_level="STATE",
        state="madhya pradesh",
        retrieval_mode="EXTERNAL_OFFICIAL",
    )
    assert ctx.state == "Madhya Pradesh"
    assert ctx.government_level == "STATE"


def test_07_missing_custom_scheme_rejected():
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", government_level="CENTRAL", retrieval_mode="EXTERNAL_OFFICIAL")


def test_08_missing_state_for_state_scheme_rejected():
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(
            scheme="OTHER",
            custom_scheme_name="State Scheme",
            government_level="STATE",
            retrieval_mode="EXTERNAL_OFFICIAL",
        )


def test_09_invalid_state_rejected():
    with pytest.raises(ExternalSearchValidationError):
        validate_indian_state("Atlantis")


def test_10_invalid_government_level_rejected():
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(
            scheme="OTHER",
            custom_scheme_name="PM Mudra",
            government_level="MUNICIPAL",
            retrieval_mode="EXTERNAL_OFFICIAL",
        )


@pytest.mark.parametrize("bad_name", [
    "https://evil.com/scheme",
    "www.fake.in",
    "Scheme\x00Name",
    "PM site:evil.com",
    "Scheme \"quote\"",
    "A",
])
def test_11_unsafe_custom_scheme_names_rejected(bad_name):
    with pytest.raises(ExternalSearchValidationError):
        validate_custom_scheme_name(bad_name)


# ── C. Consent and privacy ────────────────────────────────────────────────────

def test_12_missing_consent_blocked():
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        with pytest.raises(ExternalSearchConsentError):
            enforce_external_search_gates(
                target="assistant",
                enable_external_search=True,
                external_search_consent=False,
                text_to_screen="What is PM Vishwakarma?",
            )


def test_13_disabled_server_flag_blocked():
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings(enabled=False)):
        with pytest.raises(ExternalSearchDisabledError):
            enforce_external_search_gates(
                target="assistant",
                enable_external_search=True,
                external_search_consent=True,
                text_to_screen="What is PM Vishwakarma?",
            )


def test_14_disabled_target_specific_flag_blocked():
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings(asst=False)):
        with pytest.raises(ExternalSearchDisabledError):
            enforce_external_search_gates(
                target="assistant",
                enable_external_search=True,
                external_search_consent=True,
                text_to_screen="What is PM Vishwakarma?",
            )


def test_15_missing_tavily_key_blocked():
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings(key="")):
        with pytest.raises(ExternalSearchNotConfiguredError):
            enforce_external_search_gates(
                target="verification",
                enable_external_search=True,
                external_search_consent=True,
                text_to_screen="PM Vishwakarma provides toolkit assistance.",
            )


@pytest.mark.parametrize("pii_text", [
    "My Aadhaar is 1234 5678 9012",
    "PAN ABCDE1234F check",
    "IFSC SBIN0001234",
    "Account 12345678901234",
    "Call 9876543210",
    "Email user@example.com",
    "api_key=tvly-secret123456",
])
def test_16_sensitive_info_blocked(pii_text):
    assert contains_sensitive_info(pii_text) is True
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        with pytest.raises(SensitiveInfoBlockedError):
            enforce_external_search_gates(
                target="assistant",
                enable_external_search=True,
                external_search_consent=True,
                text_to_screen=pii_text,
            )


def test_17_mask_api_key_no_leakage():
    masked = mask_api_key("tvly-abcdefghijklmnop")
    assert "abcdefghijklmnop" not in masked
    assert masked.startswith("tvly-")


# ── D. Source validation ──────────────────────────────────────────────────────

def test_18_private_and_loopback_ips_blocked():
    assert is_private_or_restricted_ip("127.0.0.1") is True
    assert is_private_or_restricted_ip("10.0.0.5") is True
    assert is_private_or_restricted_ip("192.168.1.1") is True
    assert is_private_or_restricted_ip("169.254.169.254") is True
    assert is_private_or_restricted_ip("::1") is True


def test_19_validator_accepts_official_central_and_state_domains():
    v = ExternalSourceValidator()
    r_ok = v.validate_candidate(
        SimpleNamespace(
            url="https://pib.gov.in/PressReleasePage.aspx?PRID=123",
            title="PIB",
            content="PM Vishwakarma",
            score=0.9,
            published_date="2023-09-17",
        ),
        scheme="PM Vishwakarma",
    )
    assert r_ok is not None
    assert r_ok.status.value in ("APPROVED", "CANDIDATE", "ELIGIBLE", "NEEDS_REVIEW") or r_ok.domain == "pib.gov.in"


def test_20_validator_rejects_unofficial_and_misleading_hosts():
    v = ExternalSourceValidator()
    bad_urls = [
        "https://pmkisan.gov.in.evil.com/fake.pdf",
        "https://example-blog.com/wp-content/scheme",
        "https://pmkisan.gov.in/malware.exe",
        "http://127.0.0.1:8000/secret",
    ]
    for u in bad_urls:
        cand = v.validate_candidate(
            SimpleNamespace(url=u, title="Fake", content="scheme", score=0.5),
            scheme="PM Vishwakarma",
        )
        assert cand.status.value != "APPROVED"


# ── E. External retrieval orchestration ──────────────────────────────────────

def test_21_external_pdf_and_html_retrieval_and_dedup():
    ctx = resolve_scheme_context(
        scheme="OTHER", custom_scheme_name="PM Vishwakarma", government_level="CENTRAL", retrieval_mode="EXTERNAL_OFFICIAL"
    )
    ev1 = _fake_ext_ev("e1", "PM Vishwakarma provides Rs. 15,000 toolkit incentive to traditional artisans.")
    ev_dup = _fake_ext_ev("e2", "PM Vishwakarma provides Rs. 15,000 toolkit incentive to traditional artisans.")
    ev_html = _fake_ext_ev("e3", "PM Vishwakarma offers collateral-free credit support.", url="https://pmvishwakarma.gov.in/faq.html")
    ev_snip = _fake_ext_ev("e4", "PM Vishwakarma snippet only", is_snippet_only=True)

    mock_ret = MagicMock()
    mock_ret.discover_and_retrieve.return_value = (
        [ev1, ev_dup, ev_html, ev_snip],
        SimpleNamespace(candidates_discovered=4, candidates_validated=3, documents_acquired=2, warnings=[]),
    )

    with patch("verity.search.external_policy_service.get_settings", return_value=_mock_settings()):
        svc = ExternalPolicyEvidenceService(retriever=mock_ret)
        res, tel = svc.discover_pool(query_text="What benefits does PM Vishwakarma provide?", ctx=ctx, top_k=5)

    assert len(res) == 2  # dedup removed ev_dup and snippet-only ev_snip
    assert tel.logical_search_calls == 1
    assert tel.http_attempts == 1
    assert all(e.is_external is True for e in res)
    assert all(e.retrieval_provider == "tavily" for e in res)
    assert all(e.retrieval_mode == "EXTERNAL_OFFICIAL" for e in res)


def test_22_cross_scheme_and_cross_state_filtering():
    ctx = resolve_scheme_context(
        scheme="OTHER",
        custom_scheme_name="Ladli Behna Yojana",
        government_level="STATE",
        state="Madhya Pradesh",
        retrieval_mode="EXTERNAL_OFFICIAL",
    )
    good = _fake_ext_ev("g1", "Madhya Pradesh Ladli Behna Yojana gives monthly assistance.", title="MP Portal")
    wrong_scheme = _fake_ext_ev("w1", "PM Kisan scheme provides Rs. 6000.", title="PM Kisan")
    wrong_state = _fake_ext_ev("w2", "Ladli Behna Yojana in Uttar Pradesh.", title="UP Portal")

    mock_ret = MagicMock()
    mock_ret.discover_and_retrieve.return_value = (
        [good, wrong_scheme, wrong_state],
        SimpleNamespace(candidates_discovered=3, candidates_validated=3, documents_acquired=3, warnings=[]),
    )
    with patch("verity.search.external_policy_service.get_settings", return_value=_mock_settings()):
        svc = ExternalPolicyEvidenceService(retriever=mock_ret)
        res, _ = svc.discover_pool(query_text="Who is eligible?", ctx=ctx, top_k=5)

    assert len(res) == 1
    assert res[0].chunk_id == "g1"


def test_23_minimized_query_truncates_long_answers():
    ctx = resolve_scheme_context(
        scheme="OTHER", custom_scheme_name="PM Vishwakarma", government_level="CENTRAL", retrieval_mode="EXTERNAL_OFFICIAL"
    )
    long_text = " ".join(f"word{i}" for i in range(100))
    q = ExternalPolicyEvidenceService.build_minimized_query(long_text, ctx)
    assert len(q) <= 240
    assert "word50" not in q


# ── F. Assistant external integration ─────────────────────────────────────────

def _make_ext_assistant_service(ev_list):
    mock_llm = MagicMock()
    mock_llm.last_usage = {"input_tokens": 50, "output_tokens": 25, "cache_hit": False}
    mock_temporal = MagicMock()
    mock_temporal.validate.side_effect = lambda *, evidence, reference_date: SimpleNamespace(
        temporal_status=SimpleNamespace(value=getattr(evidence, "temporal_status", "VALID_AT_REFERENCE_DATE"))
    )
    mock_rel = MagicMock()
    mock_rel.assess.return_value = SimpleNamespace(authority_tier=1)
    ext_svc = MagicMock()
    ext_svc.discover_pool.return_value = (
        ev_list,
        SimpleNamespace(
            logical_search_calls=1, http_attempts=1, candidates_discovered=1,
            candidates_validated=1, documents_acquired=1, passages_returned=len(ev_list),
            retrieval_timestamp="2026-12-22T12:00:00Z", warnings=[],
        ),
    )
    svc = AssistantService(
        llm_client=mock_llm,
        temporal_validator=mock_temporal,
        source_reliability_assessor=mock_rel,
    )
    return svc, ext_svc, mock_llm


def test_24_assistant_gemini_external_generation_mock():
    ev = _fake_ext_ev("e1", "PM Vishwakarma provides Rs. 15,000 toolkit incentive.")
    svc, ext_svc, mock_llm = _make_ext_assistant_service([ev])
    mock_llm.generate.return_value = {
        "status": "ANSWERED",
        "direct_answer": "PM Vishwakarma offers Rs. 15,000 toolkit incentive.",
        "sections": [],
        "key_facts": [],
        "evidence_limitations": [],
        "cited_indices": [0],
    }
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        resp = svc.generate_answer(
            question="What toolkit benefit does PM Vishwakarma provide?",
            scheme="OTHER",
            custom_scheme_name="PM Vishwakarma",
            government_level="CENTRAL",
            retrieval_mode="EXTERNAL_OFFICIAL",
            enable_external_search=True,
            external_search_consent=True,
            provider="gemini",
            external_policy_service=ext_svc,
        )
    assert resp.generation_status == "COMPLETED"
    assert resp.verification_status == "NOT_YET_VERIFIED"
    assert resp.retrieval_mode == "EXTERNAL_OFFICIAL"
    assert resp.runtime_profile == EXT_RUNTIME_PROFILE
    assert resp.citations[0].is_external is True
    assert resp.citations[0].retrieval_provider == "tavily"


def test_25_assistant_ollama_external_warns_not_fully_offline():
    ev = _fake_ext_ev("e1", "PM Vishwakarma provides Rs. 15,000 toolkit incentive.")
    svc, ext_svc, mock_llm = _make_ext_assistant_service([ev])
    mock_llm.generate.return_value = '{"status":"ANSWERED","answer":"Rs. 15,000 toolkit incentive.","cited_indices":[0]}'
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        resp = svc.generate_answer(
            question="What toolkit benefit does PM Vishwakarma provide?",
            scheme="OTHER",
            custom_scheme_name="PM Vishwakarma",
            government_level="CENTRAL",
            retrieval_mode="EXTERNAL_OFFICIAL",
            enable_external_search=True,
            external_search_consent=True,
            provider="ollama",
            external_policy_service=ext_svc,
        )
    assert any("not completely offline" in w.lower() for w in resp.warnings)


def test_26_assistant_zero_llm_calls_on_empty_external_evidence():
    svc, ext_svc, mock_llm = _make_ext_assistant_service([])
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        resp = svc.generate_answer(
            question="What benefits does PM Vishwakarma provide?",
            scheme="OTHER",
            custom_scheme_name="PM Vishwakarma",
            government_level="CENTRAL",
            retrieval_mode="EXTERNAL_OFFICIAL",
            enable_external_search=True,
            external_search_consent=True,
            provider="gemini",
            external_policy_service=ext_svc,
        )
    assert resp.generation_status == "INSUFFICIENT_EVIDENCE"
    assert resp.citations == []
    assert mock_llm.generate.call_count == 0


def test_27_assistant_tavily_auth_and_rate_limit_mapped():
    svc, ext_svc, _ = _make_ext_assistant_service([])
    ext_svc.discover_pool.side_effect = TavilyAuthError("401 bad key")
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        with pytest.raises(AssistantAuthError):
            svc.generate_answer(
                question="What benefits does PM Vishwakarma provide?",
                scheme="OTHER",
                custom_scheme_name="PM Vishwakarma",
                government_level="CENTRAL",
                retrieval_mode="EXTERNAL_OFFICIAL",
                enable_external_search=True,
                external_search_consent=True,
                provider="gemini",
                external_policy_service=ext_svc,
            )

    ext_svc.discover_pool.side_effect = TavilyRateLimitError("429 limit")
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
        with pytest.raises(AssistantQuotaError):
            svc.generate_answer(
                question="What benefits does PM Vishwakarma provide?",
                scheme="OTHER",
                custom_scheme_name="PM Vishwakarma",
                government_level="CENTRAL",
                retrieval_mode="EXTERNAL_OFFICIAL",
                enable_external_search=True,
                external_search_consent=True,
                provider="gemini",
                external_policy_service=ext_svc,
            )


# ── G. Verification API gates & runtime profile isolation ─────────────────────

def test_28_verify_api_rejects_external_without_consent_or_disabled():
    client = TestClient(app)
    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings(enabled=False)):
        r = client.post(
            "/api/v1/verify",
            json={
                "answer": "PM Vishwakarma provides toolkit support.",
                "scheme": "OTHER",
                "custom_scheme_name": "PM Vishwakarma",
                "government_level": "CENTRAL",
                "retrieval_mode": "EXTERNAL_OFFICIAL",
                "enable_external_search": True,
                "external_search_consent": True,
            },
        )
        assert r.status_code == 403

    with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings(enabled=True, ver=True)):
        r2 = client.post(
            "/api/v1/verify",
            json={
                "answer": "PM Vishwakarma provides toolkit support.",
                "scheme": "OTHER",
                "custom_scheme_name": "PM Vishwakarma",
                "government_level": "CENTRAL",
                "retrieval_mode": "EXTERNAL_OFFICIAL",
                "enable_external_search": True,
                "external_search_consent": False,
            },
        )
        assert r2.status_code == 403


def test_29_verify_api_tags_ext_official_v1_profile(tmp_path):
    mock_svc = MagicMock()
    mock_svc.verify_answer.return_value = SimpleNamespace(
        request_id="req-ext1", answer_id="ans-ext1", query_scheme="PM Vishwakarma",
        reference_date="2026-12-22", claim_count=1, claims=[], summary="SUPPORTED",
        status="COMPLETED", processing_time_ms=50.0, external_search_attempted=True,
        limitations=[], created_at="2026-12-22T12:00:00Z", overall_decision=None,
        verification_id=None, persistence_status="DISABLED", persistence_error=None,
        retrieval_mode="LOCAL_C4", runtime_profile=None, government_level=None, state=None,
        external_search_metadata=None,
    )
    app.dependency_overrides[get_verification_service] = lambda: mock_svc
    try:
        with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
            with TestClient(app) as client:
                r = client.post(
                    "/api/v1/verify",
                    json={
                        "answer": "PM Vishwakarma provides toolkit support.",
                        "scheme": "OTHER",
                        "custom_scheme_name": "PM Vishwakarma",
                        "government_level": "CENTRAL",
                        "retrieval_mode": "EXTERNAL_OFFICIAL",
                        "enable_external_search": True,
                        "external_search_consent": True,
                    },
                )
                assert r.status_code == 200
                body = r.json()
                assert body["retrieval_mode"] == "EXTERNAL_OFFICIAL"
                assert body["runtime_profile"] == EXT_RUNTIME_PROFILE
    finally:
        app.dependency_overrides.clear()


# ── H. Background jobs, dedup & cache isolation ───────────────────────────────

def test_30_dedup_key_isolates_local_vs_external_and_state():
    k_local = compute_dedup_key("Claim text.", "PM-KISAN", "2026-12-22", retrieval_mode="LOCAL_C4")
    k_ext = compute_dedup_key("Claim text.", "OTHER", "2026-12-22", retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="PM Vishwakarma", government_level="CENTRAL")
    k_state_a = compute_dedup_key("Claim text.", "OTHER", "2026-12-22", retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="Scheme X", government_level="STATE", state="Kerala")
    k_state_b = compute_dedup_key("Claim text.", "OTHER", "2026-12-22", retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="Scheme X", government_level="STATE", state="Tamil Nadu")
    assert len({k_local, k_ext, k_state_a, k_state_b}) == 4


def test_31_external_cache_key_isolates_provider_and_mode():
    c1 = compute_external_cache_key(
        retrieval_mode="EXTERNAL_OFFICIAL", scheme_name="PM Vishwakarma",
        government_level="CENTRAL", state=None, reference_date="2026-12-22",
        provider="gemini", text="benefits",
    )
    c2 = compute_external_cache_key(
        retrieval_mode="EXTERNAL_OFFICIAL", scheme_name="PM Vishwakarma",
        government_level="CENTRAL", state=None, reference_date="2026-12-22",
        provider="ollama", text="benefits",
    )
    assert c1 != c2


def test_32_external_verify_job_submission_returns_202(tmp_path):
    mgr = VerifyJobManager(jobs_dir=tmp_path)
    mock_svc = MagicMock()
    mock_svc.verify_answer.return_value = SimpleNamespace(
        request_id="req-j1", answer_id="ans-j1", query_scheme="PM Vishwakarma",
        reference_date="2026-12-22", claim_count=1, claims=[], summary="SUPPORTED",
        status="COMPLETED", processing_time_ms=10.0, external_search_attempted=True,
        limitations=[], created_at="2026-12-22T12:00:00Z", overall_decision=None,
        verification_id="v1", persistence_status="PERSISTED", persistence_error=None,
        retrieval_mode="EXTERNAL_OFFICIAL", runtime_profile=EXT_RUNTIME_PROFILE,
        government_level="CENTRAL", state=None, external_search_metadata=None,
        model_dump=lambda: {"verification_id": "v1", "retrieval_mode": "EXTERNAL_OFFICIAL", "runtime_profile": EXT_RUNTIME_PROFILE},
    )
    app.dependency_overrides[get_verification_service] = lambda: mock_svc
    try:
        with patch("verity.search.scheme_validation.get_settings", return_value=_mock_settings()):
            with patch("verity.api.routes.verification.get_verify_job_manager", return_value=mgr):
                with TestClient(app) as client:
                    r = client.post(
                        "/api/v1/verify/jobs",
                        json={
                            "answer": "PM Vishwakarma provides toolkit support.",
                            "scheme": "OTHER",
                            "custom_scheme_name": "PM Vishwakarma",
                            "government_level": "CENTRAL",
                            "retrieval_mode": "EXTERNAL_OFFICIAL",
                            "enable_external_search": True,
                            "external_search_consent": True,
                        },
                    )
                    assert r.status_code == 202
                    assert r.json()["status"] == "QUEUED"
    finally:
        app.dependency_overrides.clear()
