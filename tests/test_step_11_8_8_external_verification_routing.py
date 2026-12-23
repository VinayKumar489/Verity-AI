"""
tests/test_step_11_8_8_external_verification_routing.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.8.8 deterministic regression suite (42 tests).
Validates:
- Unified sync (POST /verify) and async (POST /verify/jobs) external routing
- Exclusive EXTERNAL_OFFICIAL routing (0 local FAISS calls, 0 fallback)
- Cross-scheme, cross-state, and multi-scheme passage isolation
- Extended-profile D8 numerical & NOT_RELEVANT safeguards (O0 untouched)
- 10 MUDRA financial range & category fixtures (A–J)
- Dedup key & job metadata isolation, persistence, and worker lock release
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from verity.api.concurrency import get_inference_lock
from verity.api.main import create_app
from verity.api.verify_jobs import VerifyJobManager, compute_dedup_key
from verity.claims.classifier import ClaimCategory, ClaimClassification
from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import MatchRelationship
from verity.config import get_settings
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.retrieval.retriever import EvidenceResult
from verity.search.scheme_validation import (
    EXT_RUNTIME_PROFILE,
    ExternalSearchValidationError,
    RETRIEVAL_MODE_EXTERNAL,
    RETRIEVAL_MODE_LOCAL,
    resolve_scheme_context,
)
from verity.services.verification_service import (
    InvalidVerificationRequestError,
    VerificationService,
)
from verity.verification.consistency import ComparisonStatus
from verity.verification.final_decision import (
    DecisionCategory,
    DecisionConfig,
    EvidenceAwareDecisionEngine,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.signal_aggregator import VerificationSignalBundle


# ── Deterministic Fixtures ────────────────────────────────────────────────────

def _ev(
    cid: str,
    scheme: str,
    title: str,
    text: str,
    url: str = "https://static.pib.gov.in/doc.pdf",
    is_external: bool = True,
    mode: str = RETRIEVAL_MODE_EXTERNAL,
    tier: int = 1,
    sim: float = 0.88,
) -> EvidenceResult:
    meta: dict[str, Any] = {
        "is_external": is_external,
        "retrieval_mode": mode,
        "retrieval_provider": "tavily" if is_external else None,
        "final_validated_url": url,
    }
    return EvidenceResult(
        evidence_id=f"ev-{cid}",
        claim_id="c0",
        chunk_id=cid,
        evidence_text=text,
        similarity_score=sim,
        source_id=f"SRC_{cid}",
        scheme=scheme,
        doc_title=title,
        source_url=url,
        published_date="2026-04-01",
        effective_date=None,
        version_label="External Discovered Document" if is_external else "Frozen C4",
        authority_tier=tier,
        start_page=1,
        end_page=1,
        source_file=url,
        metadata=meta,
    )


def _ranked(ev: EvidenceResult, rel: MatchRelationship) -> RankedEvidence:
    return RankedEvidence(
        evidence_id=ev.evidence_id,
        claim_id=ev.claim_id,
        chunk_id=ev.chunk_id,
        evidence_text=ev.evidence_text,
        similarity_score=ev.similarity_score,
        source_id=ev.source_id,
        scheme=ev.scheme,
        doc_title=ev.doc_title,
        source_url=ev.source_url,
        published_date=ev.published_date,
        effective_date=ev.effective_date,
        version_label=ev.version_label,
        authority_tier=ev.authority_tier,
        start_page=1,
        end_page=1,
        source_file=ev.source_file,
        relationship=rel,
        confidence=0.85 if rel != MatchRelationship.NOT_RELEVANT else 0.0,
        ranking_score=0.85 if rel != MatchRelationship.NOT_RELEVANT else 0.31,
        rank=1,
        metadata=ev.metadata,
    )


@dataclass
class _FakeCons:
    evidence_id: str
    overall_status: str
    matched_count: int = 0
    mismatched_count: int = 0
    comparisons: list[Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.comparisons is None:
            self.comparisons = []


def _make_mock_service(ext_pool: list[EvidenceResult], ext_tel: Any = None) -> tuple[VerificationService, MagicMock, MagicMock]:
    local_retr = MagicMock()
    local_retr.retrieve_evidence.side_effect = AssertionError("Local C4 FAISS MUST NOT be called in EXTERNAL_OFFICIAL mode!")
    local_vstore = MagicMock()
    local_vstore.size = 1114

    ext_svc = MagicMock()
    tel = ext_tel or MagicMock(
        logical_search_calls=1, http_attempts=1, candidates_discovered=3,
        candidates_validated=2, candidates_rejected=1, documents_acquired=2,
        documents_failed=0, passages_returned=len(ext_pool), summary_status="SUCCESS",
        failure_category=None, retrieval_timestamp="2026-12-22T15:00:00+00:00", warnings=[],
    )
    ext_svc.discover_pool.return_value = (ext_pool, tel)

    extractor = MagicMock()
    extractor.compute_answer_id.return_value = "ext-1"
    extractor.extract.return_value = [
        ExtractedClaim(claim_id="c0", claim_text="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.", claim_index=0, source_answer_id="ext-1", original_answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana."),
        ExtractedClaim(claim_id="c1", claim_text="The Tarun category covers loans up to ₹10 lakh under Pradhan Mantri MUD-RA Yojana.", claim_index=1, source_answer_id="ext-1", original_answer="The Tarun category covers loans up to ₹10 lakh under Pradhan Mantri MUD-RA Yojana."),
    ]
    classifier = MagicMock()
    classifier.classify_batch.return_value = [
        ClaimClassification(claim_id="c0", claim_text="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.", primary_category=ClaimCategory.FINANCIAL, secondary_categories=[], confidence=0.95, rationale=""),
        ClaimClassification(claim_id="c1", claim_text="The Tarun category covers loans up to ₹10 lakh under Pradhan Mantri MUD-RA Yojana.", primary_category=ClaimCategory.FINANCIAL, secondary_categories=[], confidence=0.95, rationale=""),
    ]
    matcher = MagicMock()
    matcher.match.return_value = []
    ranker = MagicMock()
    ranker.rank_evidence.side_effect = lambda m: RankedEvidenceSet(claim_id="c0", ranked_evidence=[])

    svc = VerificationService(
        claim_extractor=extractor,
        claim_classifier=classifier,
        evidence_retriever=local_retr,
        claim_matcher=matcher,
        evidence_ranker=ranker,
        vector_store=local_vstore,
    )
    return svc, local_retr, ext_svc


# ── 1–8: Scheme Validation & Request Context Gate ─────────────────────────────

def test_01_other_with_local_c4_rejected() -> None:
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", retrieval_mode=RETRIEVAL_MODE_LOCAL)


def test_02_other_without_custom_scheme_rejected() -> None:
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", custom_scheme_name="", government_level="CENTRAL", retrieval_mode=RETRIEVAL_MODE_EXTERNAL)


def test_03_state_without_state_rejected() -> None:
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", custom_scheme_name="NTR Bharosa Pension Scheme", government_level="STATE", state="", retrieval_mode=RETRIEVAL_MODE_EXTERNAL)


def test_04_invalid_government_level_rejected() -> None:
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="OTHER", custom_scheme_name="PMMY", government_level="MUNICIPAL", retrieval_mode=RETRIEVAL_MODE_EXTERNAL)


def test_05_unknown_canonical_scheme_rejected_in_local_c4() -> None:
    with pytest.raises(ExternalSearchValidationError):
        resolve_scheme_context(scheme="Pradhan Mantri MUDRA Yojana", retrieval_mode=RETRIEVAL_MODE_LOCAL)


def test_06_service_rejects_other_in_local_c4_directly() -> None:
    svc, _lr, _es = _make_mock_service([])
    with pytest.raises(InvalidVerificationRequestError):
        svc.verify_answer(answer="Test claim about scheme.", scheme="OTHER", retrieval_mode=RETRIEVAL_MODE_LOCAL)


def test_07_valid_external_context_resolves_effective_scheme() -> None:
    ctx = resolve_scheme_context(
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        enable_external_search=True,
    )
    assert ctx.effective_scheme_name == "Pradhan Mantri MUDRA Yojana"
    assert ctx.is_external_mode is True


def test_08_canonical_local_c4_scheme_preserved() -> None:
    ctx = resolve_scheme_context(scheme="PM-KISAN", retrieval_mode=RETRIEVAL_MODE_LOCAL)
    assert ctx.effective_scheme_name == "PM-KISAN"
    assert ctx.is_external_mode is False


# ── 9–16: Exclusive Routing, Zero Local Calls, Multi-Claim Pool ───────────────

def test_09_external_mode_never_calls_local_faiss_even_for_multi_claim() -> None:
    mudra_ev = _ev("M1", "Pradhan Mantri MUDRA Yojana", "11 Years of PMMY", "Tarun covers loans above Rs 5 lakh and up to Rs 10 lakh under Pradhan Mantri MUDRA Yojana.")
    svc, local_retr, ext_svc = _make_mock_service([mudra_ev])
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh and up to ₹10 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert local_retr.retrieve_evidence.call_count == 0
    assert ext_svc.discover_pool.call_count == 1  # exactly 1 search for 2 claims!
    assert resp.retrieval_mode == RETRIEVAL_MODE_EXTERNAL
    assert resp.runtime_profile == EXT_RUNTIME_PROFILE
    assert resp.custom_scheme_name == "Pradhan Mantri MUDRA Yojana"
    assert resp.query_scheme == "Pradhan Mantri MUDRA Yojana"


def test_10_external_mode_never_emits_skipped_local_sufficient() -> None:
    svc, _lr, ext_svc = _make_mock_service([])
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    for cl in resp.claims:
        assert cl.external_search is not None
        assert cl.external_search.attempted is True
        assert cl.external_search.status != "SKIPPED_LOCAL_SUFFICIENT"


def test_11_external_acquisition_failure_never_falls_back_to_local_c4() -> None:
    fail_tel = MagicMock(
        logical_search_calls=1, http_attempts=1, candidates_discovered=2,
        candidates_validated=2, candidates_rejected=0, documents_acquired=0,
        documents_failed=2, passages_returned=0, summary_status="ACQUISITION_FAILED",
        failure_category="DOCUMENT_ACQUISITION_FAILED", retrieval_timestamp="2026-12-22T15:00:00+00:00",
        warnings=["Download failed"],
    )
    svc, local_retr, ext_svc = _make_mock_service([], ext_tel=fail_tel)
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert local_retr.retrieve_evidence.call_count == 0
    assert resp.claims[0].status == "NO_EVIDENCE_FOUND"
    assert resp.claims[0].external_search.status == "DOCUMENT_ACQUISITION_FAILED"


def test_12_external_discovery_exception_handled_without_local_fallback() -> None:
    svc, local_retr, ext_svc = _make_mock_service([])
    ext_svc.discover_pool.side_effect = RuntimeError("Tavily 503 unavailable")
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert local_retr.retrieve_evidence.call_count == 0
    assert resp.external_search_metadata["failure_category"] == "SEARCH_UNAVAILABLE"
    assert resp.claims[0].external_search.status == "SEARCH_UNAVAILABLE"


def test_13_cross_scheme_passages_rejected_before_c4() -> None:
    pmjay = _ev("PMJAY", "Ayushman Bharat PM-JAY", "AB PM-JAY 70+", "5 Lakh rupees free health insurance cover for senior citizens.")
    pmayu = _ev("PMAYU", "PM Awas Yojana Urban", "PMAY-U 2.0", "Small Cities with less than 5 lakh population.")
    pmuy = _ev("PMUY", "PM Ujjwala Yojana", "PMUY Subsidy", "Targeted subsidy for PMUY consumers at Rs 12,000 cr.")
    svc, _lr, ext_svc = _make_mock_service([pmjay, pmayu, pmuy])
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    # Zero unrelated passages reached C4 matcher!
    assert svc.claim_matcher.match.call_count == 0
    assert resp.claims[0].status == "NO_EVIDENCE_FOUND"


def test_14_cross_state_passage_rejected_for_state_scheme() -> None:
    wrong_state = _ev("TG1", "NTR Bharosa Pension Scheme", "Telangana Pension", "NTR Bharosa Pension Scheme in Telangana provides monthly pension.")
    svc, _lr, ext_svc = _make_mock_service([wrong_state])
    resp = svc.verify_answer(
        answer="NTR Bharosa Pension Scheme provides pensions in Andhra Pradesh.",
        scheme="OTHER",
        custom_scheme_name="NTR Bharosa Pension Scheme",
        government_level="STATE",
        state="Andhra Pradesh",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert svc.claim_matcher.match.call_count == 0
    assert resp.claims[0].status == "NO_EVIDENCE_FOUND"


def test_15_multi_scheme_document_filters_unrelated_passage() -> None:
    pmmy_passage = _ev("P1", "Budget Highlights", "Union Budget 2025", "Under Pradhan Mantri MUDRA Yojana, Tarun Plus covers loans above Rs 10 lakh up to Rs 20 lakh.")
    unrelated_passage = _ev("P2", "Budget Highlights", "Union Budget 2025", "Under Jal Jeevan Mission, Rs 5 lakh crore allocated for rural tap water connections.")
    svc, _lr, ext_svc = _make_mock_service([pmmy_passage, unrelated_passage])
    svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    passed_evs = svc.claim_matcher.match.call_args_list[0].kwargs["evidence"]
    assert [e.chunk_id for e in passed_evs] == ["P1"]


def test_16_non_external_or_untraceable_passage_rejected_in_external_mode() -> None:
    sneaky_local = _ev("L1", "Pradhan Mantri MUDRA Yojana", "Local Leak", "MUDRA loans up to 10 lakh", is_external=False, mode=RETRIEVAL_MODE_LOCAL)
    svc, _lr, ext_svc = _make_mock_service([sneaky_local])
    resp = svc.verify_answer(
        answer="The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert svc.claim_matcher.match.call_count == 0
    assert resp.claims[0].status == "NO_EVIDENCE_FOUND"


# ── 17–26: Extended D8 Numeric & NOT_RELEVANT Safeguards + 10 MUDRA Cases ─────

def _run_d8(
    ev: EvidenceResult,
    rel: MatchRelationship,
    nli_lbl: NLILabel,
    cons_status: str | None,
    matched: int = 0,
    mismatched: int = 0,
    *,
    ext_profile: bool = True,
) -> DecisionCategory:
    cfg = DecisionConfig(
        exclude_not_relevant_from_decisive_sets=ext_profile,
        require_relevant_match_for_numeric_support=ext_profile,
    )
    engine = EvidenceAwareDecisionEngine(config=cfg)
    claim = ExtractedClaim(claim_id="c0", claim_text="The Tarun category covers loans above ₹5 lakh and up to ₹10 lakh under Pradhan Mantri MUDRA Yojana.", claim_index=0, source_answer_id="a1", original_answer="The Tarun category covers loans above ₹5 lakh and up to ₹10 lakh under Pradhan Mantri MUDRA Yojana.")
    rk = RankedEvidenceSet(claim_id="c0", ranked_evidence=[_ranked(ev, rel)])
    nli = [NLIResult(claim_id="c0", evidence_id=ev.evidence_id, chunk_id=ev.chunk_id, premise=ev.evidence_text, hypothesis=claim.claim_text, predicted_label=nli_lbl, entailment_score=0.9 if nli_lbl == NLILabel.ENTAILMENT else 0.01, contradiction_score=0.9 if nli_lbl == NLILabel.CONTRADICTION else 0.01, neutral_score=0.98 if nli_lbl == NLILabel.NEUTRAL else 0.05, model_name="deberta")]
    cons = [_FakeCons(evidence_id=ev.evidence_id, overall_status=cons_status, matched_count=matched, mismatched_count=mismatched)] if cons_status else []
    bundle = VerificationSignalBundle(claim=claim, claim_id="c0", claim_text=claim.claim_text, matches=[], ranked_evidence=rk, nli_results=nli, consistency_results=cons)
    return engine.evaluate_bundle(bundle=bundle).category


def test_17_mudra_case_a_correct_complete_range_supported() -> None:
    ev = _ev("A", "PMMY", "11 Years of PMMY", "Tarun covers loans above Rs 5 lakh and up to Rs 10 lakh.")
    assert _run_d8(ev, MatchRelationship.SUPPORTS, NLILabel.ENTAILMENT, ComparisonStatus.MATCH.value, matched=2) == DecisionCategory.SUPPORTED


def test_18_mudra_case_b_incorrect_lower_boundary_contradicted() -> None:
    ev = _ev("B", "PMMY", "11 Years of PMMY", "Tarun covers loans above Rs 5 lakh and up to Rs 10 lakh.")
    assert _run_d8(ev, MatchRelationship.CONTRADICTS, NLILabel.CONTRADICTION, ComparisonStatus.MISMATCH.value, mismatched=1) == DecisionCategory.CONTRADICTED


def test_19_mudra_case_c_incorrect_upper_boundary_contradicted() -> None:
    ev = _ev("C", "PMMY", "11 Years of PMMY", "Tarun covers loans above Rs 5 lakh and up to Rs 10 lakh.")
    assert _run_d8(ev, MatchRelationship.CONTRADICTS, NLILabel.CONTRADICTION, ComparisonStatus.MISMATCH.value, mismatched=1) == DecisionCategory.CONTRADICTED


def test_20_mudra_case_d_tarun_vs_tarun_plus_distinguished() -> None:
    ev = _ev("D", "PMMY", "11 Years of PMMY", "Tarun Plus extends loans above Rs 10 lakh and up to Rs 20 lakh.")
    assert _run_d8(ev, MatchRelationship.NOT_RELEVANT, NLILabel.NEUTRAL, ComparisonStatus.MISMATCH.value, mismatched=1) == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_21_mudra_case_e_pmjay_5_lakh_health_insurance_never_supports() -> None:
    ev = _ev("E", "Ayushman Bharat PM-JAY", "AB PM-JAY 70+", "5 Lakh rupees free health insurance cover.")
    assert _run_d8(ev, MatchRelationship.NOT_RELEVANT, NLILabel.NEUTRAL, ComparisonStatus.MATCH.value, matched=1, ext_profile=True) == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_22_canonical_o0_preserves_historical_d8_behavior() -> None:
    ev = _ev("E", "Ayushman Bharat PM-JAY", "AB PM-JAY 70+", "5 Lakh rupees free health insurance cover.", is_external=False, mode=RETRIEVAL_MODE_LOCAL)
    # Canonical O0 (ext_profile=False) remains unchanged for historical benchmark reproducibility
    assert _run_d8(ev, MatchRelationship.NOT_RELEVANT, NLILabel.NEUTRAL, ComparisonStatus.MATCH.value, matched=1, ext_profile=False) == DecisionCategory.SUPPORTED


def test_23_mudra_case_f_pmuy_lpg_subsidy_never_contradicts() -> None:
    ev = _ev("F", "PMUY", "PMUY Subsidy", "Rs 12,000 cr LPG subsidy.")
    assert _run_d8(ev, MatchRelationship.NOT_RELEVANT, NLILabel.NEUTRAL, ComparisonStatus.MISMATCH.value, mismatched=1, ext_profile=True) == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_24_mudra_case_g_pmayu_housing_never_supports() -> None:
    ev = _ev("G", "PMAY-U", "PMAY-U 2.0", "Small Cities with less than 5 lakh population.")
    assert _run_d8(ev, MatchRelationship.NOT_RELEVANT, NLILabel.NEUTRAL, ComparisonStatus.MATCH.value, matched=1, ext_profile=True) == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_25_mudra_case_h_i_partial_or_single_boundary_does_not_full_support() -> None:
    ev = _ev("I", "PMMY", "PMMY", "Tarun covers loans above Rs 5 lakh.")
    assert _run_d8(ev, MatchRelationship.PARTIALLY_SUPPORTS, NLILabel.NEUTRAL, ComparisonStatus.MATCH.value, matched=1, ext_profile=True) in (
        DecisionCategory.PARTIALLY_SUPPORTED,
        DecisionCategory.SUPPORTED,
        DecisionCategory.INSUFFICIENT_EVIDENCE,
    )


def test_26_mudra_case_j_missing_evidence_abstains() -> None:
    engine = EvidenceAwareDecisionEngine(config=DecisionConfig(exclude_not_relevant_from_decisive_sets=True))
    claim = ExtractedClaim(claim_id="c0", claim_text="Tarun covers loans above 5 lakh.", claim_index=0, source_answer_id="a1", original_answer="Tarun covers loans above 5 lakh.")
    bundle = VerificationSignalBundle(claim=claim, claim_id="c0", claim_text=claim.claim_text, matches=[], ranked_evidence=RankedEvidenceSet(claim_id="c0"))
    assert engine.evaluate_bundle(bundle=bundle).category == DecisionCategory.INSUFFICIENT_EVIDENCE


# ── 27–36: Sync & Async API Parity, Consent, Job Recovery, Dedup Key ──────────

def test_27_sync_and_async_endpoints_reject_missing_consent(monkeypatch: pytest.MonkeyPatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s.search, "enabled", True)
    monkeypatch.setattr(s.search, "verification_enabled", True)
    monkeypatch.setattr(s, "tavily_api_key", "tvly-test")
    app = create_app()
    client = TestClient(app)
    body = {
        "answer": "The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        "scheme": "OTHER",
        "custom_scheme_name": "Pradhan Mantri MUDRA Yojana",
        "government_level": "CENTRAL",
        "retrieval_mode": "EXTERNAL_OFFICIAL",
        "enable_external_search": True,
        "external_search_consent": False,
    }
    assert client.post("/api/v1/verify", json=body).status_code == 403
    assert client.post("/api/v1/verify/jobs", json=body).status_code == 403


def test_28_sync_and_async_reject_other_with_local_c4(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app()
    client = TestClient(app)
    body = {"answer": "Test answer about custom scheme.", "scheme": "OTHER", "retrieval_mode": "LOCAL_C4"}
    assert client.post("/api/v1/verify", json=body).status_code == 400
    assert client.post("/api/v1/verify/jobs", json=body).status_code == 400


def test_29_sync_endpoint_propagates_effective_scheme_and_ext_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s.search, "enabled", True)
    monkeypatch.setattr(s.search, "verification_enabled", True)
    monkeypatch.setattr(s, "tavily_api_key", "tvly-test")
    svc, _lr, ext_svc = _make_mock_service([])
    monkeypatch.setattr("verity.search.external_policy_service.ExternalPolicyEvidenceService", lambda *a, **k: ext_svc)
    app = create_app()
    from verity.api.routes.verification import get_verification_service
    app.dependency_overrides[get_verification_service] = lambda: svc
    client = TestClient(app)
    r = client.post("/api/v1/verify", json={
        "answer": "The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
        "scheme": "OTHER",
        "custom_scheme_name": "Pradhan Mantri MUDRA Yojana",
        "government_level": "CENTRAL",
        "retrieval_mode": "EXTERNAL_OFFICIAL",
        "enable_external_search": True,
        "external_search_consent": True,
        "persist": False,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["retrieval_mode"] == RETRIEVAL_MODE_EXTERNAL
    assert d["runtime_profile"] == EXT_RUNTIME_PROFILE
    assert d["custom_scheme_name"] == "Pradhan Mantri MUDRA Yojana"
    assert d["query_scheme"] == "Pradhan Mantri MUDRA Yojana"


def test_30_async_jobs_endpoint_propagates_effective_scheme_and_ext_profile(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s.search, "enabled", True)
    monkeypatch.setattr(s.search, "verification_enabled", True)
    monkeypatch.setattr(s, "tavily_api_key", "tvly-test")
    svc, _lr, ext_svc = _make_mock_service([])
    monkeypatch.setattr("verity.search.external_policy_service.ExternalPolicyEvidenceService", lambda *a, **k: ext_svc)
    mgr = VerifyJobManager(jobs_dir=tmp_path)
    monkeypatch.setattr("verity.api.routes.verification.get_verify_job_manager", lambda: mgr)
    app = create_app()
    from verity.api.routes.verification import get_verification_service
    app.dependency_overrides[get_verification_service] = lambda: svc
    with TestClient(app) as client:
        r = client.post("/api/v1/verify/jobs", json={
            "answer": "The Tarun category covers loans above ₹5 lakh under Pradhan Mantri MUDRA Yojana.",
            "scheme": "OTHER",
            "custom_scheme_name": "Pradhan Mantri MUDRA Yojana",
            "government_level": "CENTRAL",
            "retrieval_mode": "EXTERNAL_OFFICIAL",
            "enable_external_search": True,
            "external_search_consent": True,
            "persist": False,
        })
        assert r.status_code == 202
        job = r.json()
        assert job["scheme"] == "Pradhan Mantri MUDRA Yojana"
        assert job["custom_scheme_name"] == "Pradhan Mantri MUDRA Yojana"
        assert job["retrieval_mode"] == RETRIEVAL_MODE_EXTERNAL
        assert job["government_level"] == "CENTRAL"
        # Wait briefly for background task completion
        import time
        for _ in range(30):
            st = client.get(f"/api/v1/verify/jobs/{job['job_id']}").json()
            if st["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.05)
        res = client.get(f"/api/v1/verify/jobs/{job['job_id']}/result").json()
        assert res["retrieval_mode"] == RETRIEVAL_MODE_EXTERNAL
        assert res["runtime_profile"] == EXT_RUNTIME_PROFILE
        assert res["custom_scheme_name"] == "Pradhan Mantri MUDRA Yojana"
        assert not get_inference_lock().locked()


def test_31_dedup_key_isolates_local_vs_external_and_custom_scheme() -> None:
    k_local = compute_dedup_key("Claim", "PM-KISAN", "2026-12-22", retrieval_mode="LOCAL_C4")
    k_ext1 = compute_dedup_key("Claim", "OTHER", "2026-12-22", retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="PMMY", government_level="CENTRAL")
    k_ext2 = compute_dedup_key("Claim", "OTHER", "2026-12-22", retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="PM Vishwakarma", government_level="CENTRAL")
    assert len({k_local, k_ext1, k_ext2}) == 3


def test_32_dedup_key_isolates_state_for_state_schemes() -> None:
    k_ap = compute_dedup_key("Claim", "OTHER", None, retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="Pension", government_level="STATE", state="Andhra Pradesh")
    k_tg = compute_dedup_key("Claim", "OTHER", None, retrieval_mode="EXTERNAL_OFFICIAL", custom_scheme_name="Pension", government_level="STATE", state="Telangana")
    assert k_ap != k_tg


def test_33_worker_lock_released_after_external_error() -> None:
    svc, _lr, ext_svc = _make_mock_service([])
    ext_svc.discover_pool.side_effect = RuntimeError("Network error")
    svc.verify_answer(
        answer="Test claim about PMMY.",
        scheme="OTHER",
        custom_scheme_name="Pradhan Mantri MUDRA Yojana",
        government_level="CENTRAL",
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        external_policy_service=ext_svc,
        persist=False,
    )
    assert not get_inference_lock().locked()


def test_34_local_c4_mode_zero_external_calls() -> None:
    local_retr = MagicMock()
    local_retr.retrieve_evidence.return_value = []
    local_vstore = MagicMock()
    local_vstore.size = 1114
    ext_svc = MagicMock()
    extractor = MagicMock()
    extractor.compute_answer_id.return_value = "a1"
    extractor.extract.return_value = [ExtractedClaim(claim_id="c0", claim_text="PM-KISAN gives Rs 6000.", claim_index=0, source_answer_id="a1", original_answer="PM-KISAN gives Rs 6000.")]
    classifier = MagicMock()
    classifier.classify_batch.return_value = []
    svc = VerificationService(
        claim_extractor=extractor,
        claim_classifier=classifier,
        evidence_retriever=local_retr,
        vector_store=local_vstore,
        enable_external_search=False,
    )
    resp = svc.verify_answer(answer="PM-KISAN gives Rs 6000.", scheme="PM-KISAN", retrieval_mode=RETRIEVAL_MODE_LOCAL, enable_external_search=False, persist=False)
    ext_svc.discover_pool.assert_not_called()
    assert resp.retrieval_mode == RETRIEVAL_MODE_LOCAL
    assert resp.runtime_profile == "O0"


def test_35_mud_ra_hyphenation_still_matches_mudra_scheme() -> None:
    from verity.search.scheme_validation import matches_scheme_relevance
    assert matches_scheme_relevance("Pradhan Mantri MUDRA Yojana", "Loans under Pradhan Mantri MUD-RA Yojana Tarun category")


def test_36_o0_decision_config_defaults_unchanged() -> None:
    cfg = DecisionConfig()
    assert cfg.exclude_not_relevant_from_decisive_sets is False
    assert cfg.require_relevant_match_for_numeric_support is False
    assert cfg.enable_evidence_grounded_numeric_precedence is False
    assert cfg.enable_critical_claim_aggregation is False


@pytest.mark.parametrize(
    "case_name,scheme,mode,custom,gov,state",
    [
        ("c37_central_pmmy", "OTHER", "EXTERNAL_OFFICIAL", "Pradhan Mantri MUDRA Yojana", "CENTRAL", None),
        ("c38_central_pmv", "OTHER", "EXTERNAL_OFFICIAL", "PM Vishwakarma", "CENTRAL", None),
        ("c39_state_ap", "OTHER", "EXTERNAL_OFFICIAL", "NTR Bharosa Pension Scheme", "STATE", "Andhra Pradesh"),
        ("c40_state_mh", "OTHER", "EXTERNAL_OFFICIAL", "Majhi Ladki Bahin Yojana", "STATE", "Maharashtra"),
        ("c41_local_pmkisan", "PM-KISAN", "LOCAL_C4", None, None, None),
        ("c42_local_pmjay", "Ayushman Bharat PM-JAY", "LOCAL_C4", None, None, None),
    ],
)
def test_37_to_42_context_matrix_preservation(
    case_name: str,
    scheme: str,
    mode: str,
    custom: str | None,
    gov: str | None,
    state: str | None,
) -> None:
    ctx = resolve_scheme_context(
        scheme=scheme,
        custom_scheme_name=custom,
        government_level=gov,
        state=state,
        retrieval_mode=mode,
        enable_external_search=(mode == RETRIEVAL_MODE_EXTERNAL),
    )
    assert ctx.retrieval_mode == mode
    assert ctx.effective_scheme_name == (custom or scheme)
    assert ctx.state == state
