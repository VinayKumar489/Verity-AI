"""
tests/test_step_11_8_13_evidence_integrity.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.8.13 deterministic regression tests covering:
- Multiple chunks from one document
- Same authority across mirrored domains (Maharashtra MSME + S3WaaS)
- Distinct S3WaaS authorities remain independent
- Identical documents (content_hash) across different URLs
- Two genuinely independent official authorities
- Unknown publisher identity
- Missing temporal metadata (no TEMPORALLY_CURRENT)
- Mixed temporal validity
- Historical (superseded) and future-effective evidence
- External evidence content_sha256 & external_search_logs persistence
- SSL user-friendly error message
- Local O0 backward compatibility
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.search.document_acquirer import DocumentAcquirer
from verity.search.schemas import SourceCandidate, SourceValidationStatus
from verity.services.persistence_coordinator import VerificationPersistenceCoordinator
from verity.services.schemas import (
    ClaimVerificationResult,
    ExternalSearchSummaryModel,
    RankedEvidenceSummary,
    VerifyResponse,
)
from verity.verification.final_decision import (
    DecisionConfig,
    DecisionReason,
    EvidenceAwareDecisionEngine,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.signal_aggregator import VerificationSignalBundle


def _ext_cfg() -> DecisionConfig:
    return replace(
        DecisionConfig(),
        exclude_not_relevant_from_decisive_sets=True,
        require_relevant_match_for_numeric_support=True,
        use_authority_aware_corroboration=True,
        require_confirmed_temporal_for_current_reason=True,
    )


def _rk(
    eid: str,
    cid: str,
    sid: str,
    title: str | None,
    url: str | None,
    tier: int = 2,
    content_hash: str | None = None,
) -> RankedEvidence:
    meta: dict[str, Any] = {"is_external": True}
    if content_hash:
        meta["document_content_hash"] = content_hash
    return RankedEvidence(
        claim_id="c0",
        evidence_id=eid,
        chunk_id=cid,
        rank=1,
        ranking_score=0.9,
        relationship=MatchRelationship.SUPPORTS,
        similarity_score=0.9,
        confidence=0.9,
        source_id=sid,
        scheme="Pradhan Mantri MUDRA Yojana",
        doc_title=title,
        source_url=url,
        authority_tier=tier,
        evidence_text="Tarun covers loans above Rs 5 lakh and up to Rs 10 lakh.",
        metadata=meta,
    )


class _Temp:
    def __init__(self, eid: str, status: str) -> None:
        self.evidence_id = eid
        self.temporal_status = status
        self.explanation = ""


class _Cons:
    def __init__(self, eid: str, status: str = "CONSISTENT", matched: int = 1) -> None:
        self.evidence_id = eid
        self.overall_status = status
        self.matched_count = matched
        self.mismatched_count = 0
        self.comparisons: list[Any] = []


def _eval(
    evs: list[RankedEvidence],
    temps: list[_Temp] | None = None,
    cfg: DecisionConfig | None = None,
) -> Any:
    c0 = ExtractedClaim("c0", "Tarun covers loans above 5 lakh.", 0, "a1", "Tarun covers loans above 5 lakh.")
    rk = RankedEvidenceSet(claim_id="c0", ranked_evidence=evs)
    nli = [NLIResult("c0", e.evidence_id, e.chunk_id, e.evidence_text, c0.claim_text, NLILabel.ENTAILMENT, 0.9, 0.02, 0.08, "m") for e in evs]
    cons = [_Cons(e.evidence_id) for e in evs]
    eng = EvidenceAwareDecisionEngine(config=cfg or _ext_cfg())
    return eng.evaluate_bundle(
        VerificationSignalBundle(
            claim=c0, claim_id="c0", claim_text=c0.claim_text, matches=[],
            ranked_evidence=rk, nli_results=nli, consistency_results=cons, temporal_results=temps,
        )
    )


def test_01_multiple_chunks_from_one_document_no_multi_source_bonus() -> None:
    evs = [
        _rk("e1", "c1", "EXT_msme", "PMMY | Commissionerate of MSME, Maharashtra | India", "https://msme.maharashtra.gov.in/pmmy"),
        _rk("e2", "c2", "EXT_msme", "PMMY | Commissionerate of MSME, Maharashtra | India", "https://msme.maharashtra.gov.in/pmmy"),
    ]
    dec = _eval(evs, [_Temp("e1", "VALID_AT_REFERENCE_DATE"), _Temp("e2", "VALID_AT_REFERENCE_DATE")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION not in dec.reasons
    assert dec.decision_strength == pytest.approx(0.70, abs=1e-4)


def test_02_same_authority_across_msme_and_s3waas_mirror_no_bonus() -> None:
    evs = [
        _rk("e1", "c1", "EXT_msme", "Pradhan Mantri Mudra Yojana | Commissionerate of MSME, Maharashtra | India", "https://msme.maharashtra.gov.in/scheme/pradhan-mantri-mudra-yojana"),
        _rk("e2", "c2", "EXT_s3w", "Pradhan Mantri MUDRA Yojana, PMMY | Commissionerate of MSME, Maharashtra | India", "https://s3fd5a3f16c2001a93d9d64a1ec1d6196e.s3waas.gov.in/scheme/pradhan-mantri-mudra-yojana-pmmy"),
    ]
    dec = _eval(evs, [_Temp("e1", "TEMPORAL_UNDETERMINED"), _Temp("e2", "TEMPORAL_UNDETERMINED")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION not in dec.reasons
    assert DecisionReason.TEMPORALLY_CURRENT not in dec.reasons
    assert dec.decision_strength == pytest.approx(0.70, abs=1e-4)


def test_03_different_s3waas_authorities_remain_independent() -> None:
    evs = [
        _rk("e1", "c1", "EXT_a", "Scheme | District Pune | India", "https://abc111.s3waas.gov.in/scheme"),
        _rk("e2", "c2", "EXT_b", "Scheme | Ministry of MSME | India", "https://def222.s3waas.gov.in/scheme"),
    ]
    dec = _eval(evs, [_Temp("e1", "VALID_AT_REFERENCE_DATE"), _Temp("e2", "VALID_AT_REFERENCE_DATE")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION in dec.reasons
    assert dec.decision_strength == pytest.approx(0.85, abs=1e-4)


def test_04_identical_content_hash_across_different_urls_collapses_to_one() -> None:
    evs = [
        _rk("e1", "c1", "EXT_a", "Doc A | Authority A", "https://a.gov.in/doc.pdf", content_hash="samehash123"),
        _rk("e2", "c2", "EXT_b", "Doc B | Authority B", "https://b.gov.in/doc.pdf", content_hash="samehash123"),
    ]
    dec = _eval(evs, [_Temp("e1", "VALID_AT_REFERENCE_DATE"), _Temp("e2", "VALID_AT_REFERENCE_DATE")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION not in dec.reasons
    assert dec.decision_strength == pytest.approx(0.70, abs=1e-4)


def test_05_two_genuinely_independent_official_authorities_get_bonus() -> None:
    evs = [
        _rk("e1", "c1", "EXT_pib", "11 Years of PMMY | PIB | India", "https://static.pib.gov.in/doc.pdf", tier=1, content_hash="h1"),
        _rk("e2", "c2", "EXT_msme", "PMMY | Commissionerate of MSME, Maharashtra | India", "https://msme.maharashtra.gov.in/pmmy", tier=2, content_hash="h2"),
    ]
    dec = _eval(evs, [_Temp("e1", "VALID_AT_REFERENCE_DATE"), _Temp("e2", "VALID_AT_REFERENCE_DATE")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION in dec.reasons
    assert DecisionReason.TEMPORALLY_CURRENT in dec.reasons
    assert dec.decision_strength == pytest.approx(0.93, abs=1e-4)


def test_06_unknown_publisher_identity_treated_conservatively() -> None:
    evs = [
        _rk("e1", "c1", "EXT_1", "Untitled", None),
        _rk("e2", "c2", "EXT_2", "Untitled 2", None),
    ]
    dec = _eval(evs, [_Temp("e1", "TEMPORAL_UNDETERMINED"), _Temp("e2", "TEMPORAL_UNDETERMINED")])
    assert DecisionReason.MULTI_SOURCE_CORROBORATION not in dec.reasons


def test_07_mixed_temporal_validity_preserves_warning_and_current_for_valid() -> None:
    evs = [
        _rk("e1", "c1", "EXT_pib", "PMMY | PIB | India", "https://pib.gov.in/1", tier=1, content_hash="h1"),
        _rk("e2", "c2", "EXT_msme", "PMMY | MSME MH | India", "https://msme.maharashtra.gov.in/1", tier=2, content_hash="h2"),
    ]
    dec = _eval(evs, [_Temp("e1", "VALID_AT_REFERENCE_DATE"), _Temp("e2", "TEMPORAL_UNDETERMINED")])
    assert DecisionReason.TEMPORALLY_CURRENT in dec.reasons
    assert any("lack verified publication or effective dates" in l for l in dec.limitations)


def test_08_superseded_and_future_evidence_excluded() -> None:
    evs = [_rk("e1", "c1", "EXT_1", "Old | PIB", "https://pib.gov.in/old"), _rk("e2", "c2", "EXT_2", "Future | PIB", "https://pib.gov.in/future")]
    dec = _eval(evs, [_Temp("e1", "SUPERSEDED"), _Temp("e2", "NOT_YET_EFFECTIVE")])
    assert dec.category.value == "INSUFFICIENT_EVIDENCE"


def test_09_persistence_coordinator_saves_content_sha256_and_search_log() -> None:
    coord = VerificationPersistenceCoordinator()
    c_repo = MagicMock()
    c_repo.create.return_value = MagicMock(id="cid-1")
    e_repo = MagicMock()
    e_repo.create.return_value = MagicMock(id="eid-1")
    s_repo = MagicMock()
    p_repo = MagicMock()
    search_repo = MagicMock()

    claim_res = ClaimVerificationResult(
        claim_id="c0",
        claim_text="Tarun covers loans above 5 lakh.",
        claim_index=0,
        status="COMPLETED",
        ranked_evidence=[
            RankedEvidenceSummary(
                evidence_id="ev-1", chunk_id="ch-1", rank=1, ranking_score=0.9,
                relationship="SUPPORTS", similarity_score=0.9, confidence=0.9,
                doc_title="PMMY", source_url="https://msme.maharashtra.gov.in/pmmy",
                is_external=True, content_sha256="deadbeef1234",
            )
        ],
        external_search=ExternalSearchSummaryModel(
            attempted=True, status="SUCCESS", query_used="Pradhan Mantri MUDRA Yojana",
            candidate_count=5, validated_count=5, acquired_count=2, rejected_count=0,
        ),
    )
    coord._persist_claim_and_children(
        claim_res=claim_res, run_id="run-1", query_scheme="Pradhan Mantri MUDRA Yojana",  # type: ignore[arg-type]
        c_repo=c_repo, e_repo=e_repo, s_repo=s_repo, p_repo=p_repo, search_repo=search_repo,
    )
    assert e_repo.create.call_args.kwargs["content_sha256"] == "deadbeef1234"
    assert search_repo.create.call_args.kwargs["query_text"] == "Pradhan Mantri MUDRA Yojana"
    assert search_repo.create.call_args.kwargs["candidates_discovered"] == 5


def test_10_ssl_certificate_error_produces_clean_message_with_tls_preserved() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate")

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    acq = DocumentAcquirer(http_client=client)
    cand = SourceCandidate(
        url="https://financialservices.gov.in/pradhan-mantri-mudra-yojana-pmmy",
        domain="financialservices.gov.in",
        title="PMMY",
        snippet="PMMY",
        score=0.9,
        status=SourceValidationStatus.VALID,
        authority_tier=1,
        is_valid=True,
    )
    doc = acq.acquire_document(cand, scheme="Pradhan Mantri MUDRA Yojana")
    assert "strict HTTPS verification was preserved" in (doc.error_message or "")


def test_11_local_o0_backward_compatibility_preserved() -> None:
    cfg = DecisionConfig()
    assert cfg.use_authority_aware_corroboration is False
    assert cfg.require_confirmed_temporal_for_current_reason is False
    evs = [
        _rk("e1", "c1", "SRC_1", "Doc 1", "https://pmkisan.gov.in/1"),
        _rk("e2", "c2", "SRC_2", "Doc 1", "https://pmkisan.gov.in/1"),
    ]
    dec = _eval(evs, [_Temp("e1", "TEMPORAL_UNDETERMINED"), _Temp("e2", "TEMPORAL_UNDETERMINED")], cfg=cfg)
    assert DecisionReason.MULTI_SOURCE_CORROBORATION in dec.reasons
    assert DecisionReason.TEMPORALLY_CURRENT in dec.reasons
