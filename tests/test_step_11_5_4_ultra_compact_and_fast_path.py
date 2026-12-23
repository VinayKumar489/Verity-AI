"""
tests/test_step_11_5_4_ultra_compact_and_fast_path.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.5.4 deterministic tests for:
- Ultra-compact C4 matcher schema (enable_ultra_compact_evidence_matching)
- 10-gate deterministic numerical fast path (enable_deterministic_numeric_fast_path)
- Safe abstention/fallback on complex, conditional, conflicting, or ineligible claims
- Distinct L2/L4/L5 configuration fingerprints & preservation of historical L1/C4.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from verity.claims.matcher import (
    ClaimEvidenceMatcher,
    InvalidRelationshipError,
    MatchRelationship,
    MatcherIncompleteError,
    MatcherParsingError,
)
from verity.config import get_settings
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceResult
from verity.services.verification_service import VerificationService
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    SourceIdentityStatus,
)
from verity.verification.source_reliability import AuthorityTier, ReliabilityLabel
from verity.verification.temporal import TemporalStatus


def _ev(eid: str, text: str, *, scheme: str = "PM-KISAN", source_id: str = "SRC-1") -> EvidenceResult:
    return EvidenceResult(
        evidence_id=eid,
        claim_id="c0",
        chunk_id=f"chk-{eid}",
        evidence_text=text,
        similarity_score=0.90,
        source_id=source_id,
        doc_title=f"Doc {source_id}",
        source_url="https://example.gov.in/doc",
        scheme=scheme,
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="v1",
        authority_tier=1,
        start_page=1,
        end_page=1,
        source_file="doc.pdf",
    )


def _mock_validators(
    svc: VerificationService,
    *,
    temporal_status: TemporalStatus = TemporalStatus.VALID_AT_REFERENCE_DATE,
    authority_tier: int = 1,
    identity_status: SourceIdentityStatus = SourceIdentityStatus.VERIFIED,
) -> None:
    svc._temporal_validator = SimpleNamespace(
        validate=lambda evidence, reference_date=None, claim=None: SimpleNamespace(
            temporal_status=temporal_status
        )
    )
    svc._source_reliability_assessor = SimpleNamespace(
        assess_source=lambda ev: SimpleNamespace(
            authority_tier=AuthorityTier(authority_tier),
            reliability_label=ReliabilityLabel.HIGH,
        )
    )
    svc._provenance_validator = SimpleNamespace(
        validate=lambda ev: SimpleNamespace(
            source_identity_status=identity_status,
            document_integrity_status=DocumentIntegrityStatus.MATCH,
            freshness_status=FreshnessStatus.FRESH,
        )
    )


# ── Ultra-Compact Matcher Tests ──────────────────────────────────────────────

def test_ultra_compact_parses_short_keys_and_reconstructs_rationale():
    mock_client = MagicMock()
    mock_client.generate.return_value = '{"m":[{"i":0,"r":"S","c":0.95},{"i":1,"r":"C","c":0.91},{"i":2,"r":"N","c":0.80}]}'
    matcher = ClaimEvidenceMatcher(llm_client=mock_client, ultra_compact=True)
    evs = [_ev("e0", "Rs. 6,000 per year."), _ev("e1", "Rs. 4,000 per year."), _ev("e2", "Unrelated text.")]
    matches = matcher.match("Scheme provides Rs. 6,000 per year.", evs)
    assert len(matches) == 3
    assert matches[0].relationship == MatchRelationship.SUPPORTS
    assert matches[1].relationship == MatchRelationship.CONTRADICTS
    assert matches[2].relationship == MatchRelationship.NOT_RELEVANT
    assert "Ultra-compact match:" in matches[0].rationale


def test_ultra_compact_rejects_invalid_and_incomplete_responses():
    mock_client = MagicMock()
    mock_client.generate.return_value = '{"m":[{"i":0,"r":"X","c":0.9}]}'
    matcher = ClaimEvidenceMatcher(llm_client=mock_client, ultra_compact=True)
    with pytest.raises(InvalidRelationshipError):
        matcher.match("Claim", [_ev("e0", "Text")])

    mock_client.generate.return_value = '{"bad": 1}'
    with pytest.raises(MatcherParsingError):
        matcher.match("Claim", [_ev("e0", "Text")])

    mock_client.generate.return_value = '{"m":[{"i":0,"r":"S","c":0.9}]}'
    with pytest.raises(MatcherIncompleteError):
        matcher.match("Claim", [_ev("e0", "A"), _ev("e1", "B")])


# ── 10-Gate Deterministic Numerical Fast Path Tests ──────────────────────────

def test_fast_path_activates_for_valid_and_contradicted_simple_monetary_claims():
    svc = VerificationService(llm_client=MagicMock(), enable_deterministic_numeric_fast_path=True)
    _mock_validators(svc)

    c_ok = SimpleNamespace(claim_id="c1", claim_text="Eligible families receive Rs. 6,000 per year.")
    evs = [_ev("e0", "Financial assistance of Rs. 6,000 per year is provided.")]
    res_ok = svc._try_deterministic_numeric_fast_path(c_ok, evs, scheme="PM-KISAN", reference_date="2024-06-01")
    assert res_ok is not None
    assert res_ok[0].relationship == MatchRelationship.SUPPORTS
    assert res_ok[0].metadata.get("derivation_mode") == "deterministic_numeric_fast_path"

    c_bad = SimpleNamespace(claim_id="c2", claim_text="Eligible families receive Rs. 12,000 per year.")
    res_bad = svc._try_deterministic_numeric_fast_path(c_bad, evs, scheme="PM-KISAN", reference_date="2024-06-01")
    assert res_bad is not None
    assert res_bad[0].relationship == MatchRelationship.CONTRADICTS


@pytest.mark.parametrize(
    "claim_text,ev_text,scheme,temporal,tier,ident",
    [
        # Conditional / exception clause
        ("Families receive Rs. 6,000 per year unless they pay income tax.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
        # Unambiguous scheme missing
        ("Families receive Rs. 6,000 per year.", "Rs. 6,000 per year.", None, TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
        # Non-numerical claim
        ("Beneficiaries must complete e-KYC.", "e-KYC is mandatory.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
        # Multi-currency claim
        ("Families receive Rs. 6,000 per year in three instalments of Rs. 2,000.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
        # Annual vs instalment mismatch (no comparable aligned period)
        ("Families receive Rs. 12,000 per year.", "Three equal instalments of Rs. 2,000 each.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
        # Future policy evidence
        ("Families receive Rs. 6,000 per year.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.NOT_YET_EFFECTIVE, 1, SourceIdentityStatus.VERIFIED),
        # Superseded policy evidence
        ("Families receive Rs. 6,000 per year.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.SUPERSEDED, 1, SourceIdentityStatus.VERIFIED),
        # Low authority Tier 3
        ("Families receive Rs. 6,000 per year.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 3, SourceIdentityStatus.VERIFIED),
        # Missing source identity
        ("Families receive Rs. 6,000 per year.", "Rs. 6,000 per year.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.MISSING_SOURCE),
        # Truncated / missing monetary value
        ("Families receive Rs. 6,000 per year.", "Income support for small and marginal farmers.", "PM-KISAN", TemporalStatus.VALID_AT_REFERENCE_DATE, 1, SourceIdentityStatus.VERIFIED),
    ],
)
def test_fast_path_abstains_on_ineligible_or_unsafe_cases(claim_text, ev_text, scheme, temporal, tier, ident):
    svc = VerificationService(llm_client=MagicMock(), enable_deterministic_numeric_fast_path=True)
    _mock_validators(svc, temporal_status=temporal, authority_tier=tier, identity_status=ident)
    claim = SimpleNamespace(claim_id="c-abs", claim_text=claim_text)
    res = svc._try_deterministic_numeric_fast_path(claim, [_ev("e0", ev_text)], scheme=scheme, reference_date="2024-06-01")
    assert res is None


def test_fast_path_abstains_on_conflicting_official_sources_and_cross_scheme():
    svc = VerificationService(llm_client=MagicMock(), enable_deterministic_numeric_fast_path=True)
    _mock_validators(svc)
    claim = SimpleNamespace(claim_id="c-conf", claim_text="Families receive Rs. 6,000 per year.")

    # Conflicting official sources (one matches, one mismatches) -> must abstain
    evs_conflict = [
        _ev("e0", "Assistance is Rs. 6,000 per year.", source_id="MIN-A"),
        _ev("e1", "Assistance is Rs. 8,000 per year.", source_id="MIN-B"),
    ]
    assert svc._try_deterministic_numeric_fast_path(claim, evs_conflict, scheme="PM-KISAN", reference_date="2024-06-01") is None

    # Cross-scheme evidence -> must abstain
    evs_cross = [_ev("e0", "Assistance is Rs. 6,000 per year.", scheme="PMUY")]
    assert svc._try_deterministic_numeric_fast_path(claim, evs_cross, scheme="PM-KISAN", reference_date="2024-06-01") is None


def test_l2_l4_l5_fingerprints_distinct_and_l1_preserved(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    get_settings.cache_clear()
    try:
        fp_l1 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l2 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l4 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l5 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True, enable_deterministic_numeric_fast_path=True)).get_configuration_fingerprint()["fingerprint_hash"]

        assert fp_l1 == "ecc66bcea2705ef7"
        assert len({fp_l1, fp_l2, fp_l4, fp_l5}) == 4
    finally:
        get_settings.cache_clear()


def test_fast_path_works_with_real_d3_d5_d6_validators():
    svc = VerificationService(llm_client=MagicMock(), enable_deterministic_numeric_fast_path=True)
    # Use real TemporalValidator, SourceReliabilityAssessor, ProvenanceValidator (no validator mocks)
    evs = [_ev("e0", "Eligible farmer families receive Rs. 6,000 per year.", source_id="SRC-REAL-TEST")]
    c_ok = SimpleNamespace(claim_id="c-real-1", claim_text="Eligible families receive Rs. 6,000 per year.")
    res_ok = svc._try_deterministic_numeric_fast_path(c_ok, evs, scheme="PM-KISAN", reference_date="2024-06-01")
    # Real D3/D5/D6 must execute cleanly without AttributeError (unregistered SRC-REAL-TEST safely abstains -> None)
    assert res_ok is None or res_ok[0].relationship == MatchRelationship.SUPPORTS
