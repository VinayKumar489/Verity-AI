"""
tests/test_step_11_5_5_1_matcher_reliability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.5.5.1 deterministic regression tests for ultra-compact matcher
reliability recovery, bounded repair, canonical compact fallback, and L6/L7 profiles.
"""
from __future__ import annotations

import json
import math
from unittest.mock import MagicMock

import pytest

from verity.claims.matcher import (
    ClaimEvidenceMatcher,
    InvalidConfidenceError,
    InvalidRelationshipError,
    MatchRelationship,
    MatcherIncompleteError,
    MatcherParsingError,
    _ULTRA_COMPACT_REPAIR_JSON_SCHEMA,
)
from verity.config import get_settings
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.retriever import EvidenceResult


def _ev(eid: str, text: str) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=eid,
        claim_id="c0",
        chunk_id=f"chk-{eid}",
        evidence_text=text,
        similarity_score=0.9,
        source_id="SRC-1",
        doc_title="Official Doc",
        source_url="https://example.gov.in/doc",
        scheme="PM-KISAN",
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="v1",
        authority_tier=1,
        start_page=1,
        end_page=1,
        source_file="doc.pdf",
    )


def test_valid_boundary_confidences_unchanged_and_zero_extra_calls():
    client = MagicMock()
    client.generate.return_value = json.dumps({"m": [{"i": 0, "r": "S", "c": 0.0}, {"i": 1, "r": "C", "c": 0.5}, {"i": 2, "r": "N", "c": 1.0}]})
    matcher = ClaimEvidenceMatcher(llm_client=client, ultra_compact=True, reliability_recovery=True)
    evs = [_ev("e0", "A"), _ev("e1", "B"), _ev("e2", "C")]
    out = matcher.match("Claim", evs)
    assert [m.confidence for m in out] == [0.0, 0.5, 1.0]
    assert [m.relationship for m in out] == [MatchRelationship.SUPPORTS, MatchRelationship.CONTRADICTS, MatchRelationship.NOT_RELEVANT]
    assert client.generate.call_count == 1
    assert matcher._recovery_audit_log == []


@pytest.mark.parametrize(
    "bad_payload,exc_type",
    [
        ({"m": [{"i": 0, "r": "S", "c": 2.0}]}, InvalidConfidenceError),
        ({"m": [{"i": 0, "r": "S", "c": -0.1}]}, InvalidConfidenceError),
        ({"m": [{"i": 0, "r": "S", "c": float("nan")}]}, InvalidConfidenceError),
        ({"m": [{"i": 0, "r": "S", "c": float("inf")}]}, InvalidConfidenceError),
        ({"m": [{"i": 0, "r": "S"}]}, MatcherParsingError),
        ({"m": [{"i": 0, "r": "S", "c": True}]}, MatcherParsingError),
        ({"m": [{"i": 0, "r": "S", "c": "high"}]}, MatcherParsingError),
        ({"m": [{"i": 5, "r": "S", "c": 0.8}]}, MatcherParsingError),
        ({"m": [{"i": 0, "r": "X", "c": 0.8}]}, InvalidRelationshipError),
        ({"m": []}, MatcherIncompleteError),
    ],
)
def test_invalid_outputs_rejected_without_clamping_or_fabrication(bad_payload, exc_type):
    client = MagicMock()
    client.generate.return_value = bad_payload
    matcher = ClaimEvidenceMatcher(llm_client=client, ultra_compact=True, reliability_recovery=False)
    with pytest.raises(exc_type):
        matcher.match("Claim", [_ev("e0", "Text")])


def test_bounded_repair_succeeds_with_constrained_schema():
    client = MagicMock()
    client.generate.side_effect = [
        {"m": [{"i": 0, "r": "S", "c": 0}, {"i": 1, "r": "N", "c": 1}, {"i": 2, "r": "S", "c": 2}]},
        {"m": [{"i": 0, "r": "S", "c": 0.9}, {"i": 1, "r": "N", "c": 0.8}, {"i": 2, "r": "S", "c": 0.85}]},
    ]
    matcher = ClaimEvidenceMatcher(llm_client=client, ultra_compact=True, reliability_recovery=True)
    evs = [_ev("e0", "A"), _ev("e1", "B"), _ev("e2", "C")]
    out = matcher.match("Claim", evs)
    assert client.generate.call_count == 2
    assert client.generate.call_args_list[1].kwargs["response_schema"] == _ULTRA_COMPACT_REPAIR_JSON_SCHEMA
    assert [m.confidence for m in out] == [0.9, 0.8, 0.85]
    assert matcher._recovery_audit_log[-1]["recovery_method"] == "bounded_schema_repair"
    assert matcher._recovery_audit_log[-1]["fallback_succeeded"] is True


def test_failed_repair_falls_back_to_canonical_compact_matcher():
    client = MagicMock()
    client.generate.side_effect = [
        {"m": [{"i": 0, "r": "S", "c": 2.0}]},
        {"m": [{"i": 0, "r": "S", "c": 3.0}]},
        {"matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 0.88, "rationale": "Exact match."}]},
    ]
    matcher = ClaimEvidenceMatcher(llm_client=client, compact_schema=True, ultra_compact=True, reliability_recovery=True)
    out = matcher.match("Claim", [_ev("e0", "A")])
    assert client.generate.call_count == 3
    assert out[0].relationship == MatchRelationship.SUPPORTS
    assert out[0].confidence == 0.88
    assert matcher._recovery_audit_log[-1]["recovery_method"] == "canonical_compact_fallback"
    assert matcher._recovery_audit_log[-1]["additional_llm_calls"] == 2
    assert matcher._recovery_audit_log[-1]["fallback_succeeded"] is True


def test_failed_fallback_raises_explicit_error_never_fabricates():
    client = MagicMock()
    client.generate.side_effect = [
        {"m": [{"i": 0, "r": "S", "c": 2.0}]},
        {"m": [{"i": 0, "r": "S", "c": 2.0}]},
        {"matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 2.5, "rationale": "Bad."}]},
    ]
    matcher = ClaimEvidenceMatcher(llm_client=client, compact_schema=True, ultra_compact=True, reliability_recovery=True)
    with pytest.raises(InvalidConfidenceError):
        matcher.match("Claim", [_ev("e0", "A")])
    assert matcher._recovery_audit_log[-1]["fallback_succeeded"] is False


def test_l6_l7_fingerprints_distinct_and_l1_l4_l5_preserved(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    get_settings.cache_clear()
    try:
        fp_l1 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l4 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l5 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True, enable_deterministic_numeric_fast_path=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l6 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True, enable_ultra_compact_reliability_recovery=True)).get_configuration_fingerprint()["fingerprint_hash"]
        fp_l7 = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True, enable_period_aware_numerical_consistency=True, enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True, enable_ultra_compact_evidence_matching=True, enable_deterministic_numeric_fast_path=True, enable_ultra_compact_reliability_recovery=True)).get_configuration_fingerprint()["fingerprint_hash"]

        assert fp_l1 == "ecc66bcea2705ef7"
        assert len({fp_l1, fp_l4, fp_l5, fp_l6, fp_l7}) == 5
    finally:
        get_settings.cache_clear()
