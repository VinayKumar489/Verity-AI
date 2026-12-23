"""
tests/test_step_11_5_2_corrective_c4_revised.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.5.2 deterministic regression tests for C4-Revised corrective switches:
- Period-aware D2 numerical consistency
- Evidence-grounded D8 numeric precedence
- Critical-claim overall aggregation
- Runtime profile reconciliation (top-3 + compact_schema) & fingerprint separation
- Deterministic replay of persisted failure trace 27d76238-b112-4226-94cc-000a7f68027a
Zero live LLM calls, zero DEV/TEST dataset access.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from verity.claims.matcher import MatchRelationship
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.ranker import RankedEvidence
from verity.retrieval.retriever import EvidenceResult
from verity.services.verification_service import VerificationService
from verity.verification.consistency import ComparisonStatus, ConsistencyChecker
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalysisResult,
    EvidenceConflict,
)
from verity.verification.final_decision import (
    ClaimDecision,
    DecisionCategory,
    DecisionConfig,
    DecisionReason,
    EvidenceAwareDecisionEngine,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.provenance import (
    DocumentIntegrityStatus,
    FreshnessStatus,
    ProvenanceValidationResult,
    SourceIdentityStatus,
)
from verity.verification.source_reliability import (
    AuthorityTier,
    ReliabilityLabel,
    SourceReliabilityResult,
)
from verity.verification.temporal import TemporalStatus, TemporalValidationResult


def _make_ev(
    eid: str,
    text: str,
    *,
    rel: str = "SUPPORTS",
    source_id: str = "SRC-1",
    temporal: TemporalStatus = TemporalStatus.VALID_AT_REFERENCE_DATE,
) -> tuple[RankedEvidence, TemporalValidationResult, SourceReliabilityResult, ProvenanceValidationResult]:
    re_obj = RankedEvidence(
        claim_id="c0",
        evidence_id=eid,
        chunk_id=f"chk-{eid}",
        rank=1,
        ranking_score=0.88,
        relationship=rel,
        similarity_score=0.88,
        confidence=0.90,
        source_id=source_id,
        scheme="SYNTHETIC-SCHEME",
        doc_title=f"Official Doc {source_id}",
        source_url="https://example.gov.in/doc",
        published_date="2022-01-01",
        effective_date="2022-01-01",
        version_label="v1",
        authority_tier=1,
        start_page=1,
        end_page=1,
        source_file="doc.pdf",
        evidence_text=text,
    )
    tv = TemporalValidationResult(
        claim_id="c0",
        evidence_id=eid,
        source_id=source_id,
        scheme="SYNTHETIC-SCHEME",
        reference_date="2024-06-01",
        published_date="2022-01-01",
        effective_date="2022-01-01",
        version_label="v1",
        supersedes_source_id=None,
        temporal_status=temporal,
        explanation=f"Temporal status {temporal.value}",
    )
    sr = SourceReliabilityResult(
        source_id=source_id,
        authority_tier=AuthorityTier(1),
        authority_label="PRIMARY_STATUTORY",
        source_type="guidelines",
        provenance_completeness="complete",
        metadata_integrity_status="verified",
        authority_score=0.95,
        provenance_score=0.95,
        overall_reliability_score=0.95,
        reliability_label=ReliabilityLabel.HIGH,
        warnings=(),
        explanation="Tier 1 official source",
        source_url="https://example.gov.in/doc",
        doc_title=f"Official Doc {source_id}",
        metadata={},
    )
    pv = ProvenanceValidationResult(
        source_id=source_id,
        evidence_id=eid,
        chunk_id=f"chk-{eid}",
        source_identity_status=SourceIdentityStatus.VERIFIED,
        traceability_status="complete",
        document_integrity_status=DocumentIntegrityStatus.MATCH,
        freshness_status=FreshnessStatus.FRESH,
        acquisition_age_days=10,
        source_verification_age_days=10,
        expected_fingerprint="sha256",
        actual_fingerprint="sha256",
        source_file="doc.pdf",
        page_number=1,
        warnings=(),
        explanation="Verified provenance",
        metadata={},
    )
    return re_obj, tv, sr, pv


# ── 1-8: D2 Numerical & Period-Aware Consistency ─────────────────────────────

def test_01_correct_annual_benefit():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Eligible families receive Rs. 6,000 per year.",
        "The scheme provides financial assistance of Rs. 6,000 per year.",
    )
    assert res.matched_count == 1
    assert res.mismatched_count == 0


def test_02_incorrect_annual_benefit():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Eligible families receive Rs. 12,000 per year.",
        "The scheme provides financial assistance of Rs. 6,000 per year.",
    )
    assert res.mismatched_count == 1
    assert res.matched_count == 0


def test_03_annual_vs_instalment_not_naively_paired():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Eligible families receive Rs. 12,000 per year.",
        "The benefit is transferred in three equal instalments of Rs. 2,000 each.",
    )
    # Period-aware mode prevents naive annual (Rs. 12,000/yr) vs instalment (Rs. 2,000/instalment) pairing
    assert res.mismatched_count == 0


def test_04_equivalent_monetary_representations():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Beneficiaries receive INR 6,000 per annum.",
        "Support of ₹6000 per year is provided.",
    )
    assert res.matched_count == 1
    assert res.mismatched_count == 0


def test_05_lakhs_and_crores_distinguished():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res_lakh = chk.check(
        "Coverage is Rs. 5,00,000 per family per year.",
        "Health cover of Rs. 5 lakh per family per year is provided.",
    )
    assert res_lakh.matched_count == 1

    res_crore = chk.check(
        "Beneficiaries receive Rs. 6,000 per year.",
        "The programme entails an annual budgetary outlay of Rs. 75,000 crore.",
    )
    assert res_crore.mismatched_count == 0


def test_06_unrelated_numbers_not_paired():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Assistance is Rs. 6,000 per year.",
        "Published on 15 March 2020 with 12 crore expected beneficiaries.",
    )
    assert res.mismatched_count == 0


def test_07_maximum_limit_vs_guaranteed_benefit():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Every applicant receives a guaranteed Rs. 5,00,000.",
        "Applicants receive financial support up to Rs. 5,00,000.",
    )
    assert res.mismatched_count == 1


def test_08_missing_monetary_value_in_truncated_evidence():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "Assistance is Rs. 12,000 per year.",
        "The scheme aims to supplement income of eligible families.",
    )
    assert res.mismatched_count == 0
    assert any(c.status == ComparisonStatus.CLAIM_VALUE_NOT_FOUND for c in res.comparisons)


# ── 9-14: D8 Evidence-Grounded Numeric Precedence ────────────────────────────

def test_09_10_nli_entailment_on_not_relevant_cannot_override_numeric_contradiction():
    ev0, tv0, sr0, pv0 = _make_ev("ev0", "Assistance is Rs. 6,000 per year.", rel="CONTRADICTS", source_id="S1")
    ev1, tv1, sr1, pv1 = _make_ev("ev1", "in three equal instalments...", rel="NOT_RELEVANT", source_id="S1")

    cons0 = ConsistencyChecker(enable_period_aware_numerical_consistency=True).check(
        "Assistance is Rs. 12,000 per year.", ev0.evidence_text
    )
    cons0 = type(cons0)(**{**cons0.__dict__, "evidence_id": "ev0"})
    cons1 = ConsistencyChecker(enable_period_aware_numerical_consistency=True).check(
        "Assistance is Rs. 12,000 per year.", ev1.evidence_text
    )
    cons1 = type(cons1)(**{**cons1.__dict__, "evidence_id": "ev1"})

    nli0 = NLIResult(claim_id="c0", evidence_id="ev0", chunk_id="chk-ev0", premise=ev0.evidence_text, hypothesis="Assistance is Rs. 12,000 per year.", predicted_label=NLILabel.CONTRADICTION, entailment_score=0.01, contradiction_score=0.98, neutral_score=0.01, model_name="nli")
    nli1 = NLIResult(claim_id="c0", evidence_id="ev1", chunk_id="chk-ev1", premise=ev1.evidence_text, hypothesis="Assistance is Rs. 12,000 per year.", predicted_label=NLILabel.ENTAILMENT, entailment_score=0.99, contradiction_score=0.005, neutral_score=0.005, model_name="nli")

    # Legacy C4 -> PARTIALLY_SUPPORTED
    eng_legacy = EvidenceAwareDecisionEngine(DecisionConfig())
    all_ev_l = eng_legacy.evaluate_evidence_eligibility([ev0, ev1], temporal_results=[tv0, tv1], source_reliability=[sr0, sr1], provenance_results=[pv0, pv1])
    elig_l = [e for e in all_ev_l if e.is_eligible]
    dec_legacy = eng_legacy.decide_claim(
        claim_id="c0", claim_text="Assistance is Rs. 12,000 per year.",
        eligible_evidence=elig_l, all_evaluated_evidence=all_ev_l, nli_results=[nli0, nli1],
        consistency_results=[cons0, cons1], temporal_results=[tv0, tv1],
    )
    assert dec_legacy.category == DecisionCategory.PARTIALLY_SUPPORTED

    # C4-Revised -> CONTRADICTED
    eng_rev = EvidenceAwareDecisionEngine(DecisionConfig(enable_evidence_grounded_numeric_precedence=True))
    all_ev_r = eng_rev.evaluate_evidence_eligibility([ev0, ev1], temporal_results=[tv0, tv1], source_reliability=[sr0, sr1], provenance_results=[pv0, pv1])
    elig_r = [e for e in all_ev_r if e.is_eligible]
    dec_rev = eng_rev.decide_claim(
        claim_id="c0", claim_text="Assistance is Rs. 12,000 per year.",
        eligible_evidence=elig_r, all_evaluated_evidence=all_ev_r, nli_results=[nli0, nli1],
        consistency_results=[cons0, cons1], temporal_results=[tv0, tv1],
    )
    assert dec_rev.category == DecisionCategory.CONTRADICTED
    assert DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH in dec_rev.reasons


def test_11_12_future_and_superseded_evidence_excluded():
    ev_fut, tv_fut, sr_fut, pv_fut = _make_ev("evf", "Future Rs. 12,000", rel="SUPPORTS", temporal=TemporalStatus.NOT_YET_EFFECTIVE)
    ev_sup, tv_sup, sr_sup, pv_sup = _make_ev("evs", "Old Rs. 4,000", rel="CONTRADICTS", temporal=TemporalStatus.SUPERSEDED)
    eng = EvidenceAwareDecisionEngine(DecisionConfig(enable_evidence_grounded_numeric_precedence=True))
    all_ev = eng.evaluate_evidence_eligibility([ev_fut, ev_sup], temporal_results=[tv_fut, tv_sup], source_reliability=[sr_fut, sr_sup], provenance_results=[pv_fut, pv_sup])
    elig = [e for e in all_ev if e.is_eligible]
    dec = eng.decide_claim(
        claim_id="c0", claim_text="Assistance is Rs. 6,000 per year.",
        eligible_evidence=elig, all_evaluated_evidence=all_ev,
        temporal_results=[tv_fut, tv_sup],
    )
    assert dec.category in (DecisionCategory.TEMPORALLY_UNDETERMINED, DecisionCategory.INSUFFICIENT_EVIDENCE)


def test_13_cross_scheme_state_topup_not_paired():
    chk = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
    res = chk.check(
        "The central scheme provides Rs. 6,000 per year.",
        "The State Government provides a state top-up of Rs. 4,000 per year.",
    )
    assert res.mismatched_count == 0


def test_14_genuine_official_source_conflicts_preserved():
    ev1, tv1, sr1, pv1 = _make_ev("ev1", "Official amount Rs. 6,000.", rel="SUPPORTS", source_id="MIN-A")
    ev2, tv2, sr2, pv2 = _make_ev("ev2", "Official amount Rs. 8,000.", rel="CONTRADICTS", source_id="MIN-B")
    ca = ContradictionAnalysisResult(
        claim_id="c0",
        analysis_status="CONFLICTS_DETECTED",
        conflict_count=1,
        unresolved_count=1,
        evidence_ids=("ev1", "ev2"),
        conflicts=[
            EvidenceConflict(
                conflict_id="cf1", claim_id="c0",
                conflict_type=ConflictType.NUMERICAL_CONFLICT,
                severity=ConflictSeverity.HIGH,
                evidence_ids=("ev1", "ev2"),
                source_ids=("MIN-A", "MIN-B"),
                descriptions=("Rs. 6,000", "Rs. 8,000"),
                conflicting_values=("6000", "8000"),
                reference_date="2024-06-01",
                temporal_statuses=("VALID_AT_REFERENCE_DATE", "VALID_AT_REFERENCE_DATE"),
                explanation="MIN-A and MIN-B state conflicting amounts.",
            )
        ],
    )
    eng = EvidenceAwareDecisionEngine(DecisionConfig(enable_evidence_grounded_numeric_precedence=True))
    all_ev = eng.evaluate_evidence_eligibility([ev1, ev2], temporal_results=[tv1, tv2], source_reliability=[sr1, sr2], provenance_results=[pv1, pv2])
    elig = [e for e in all_ev if e.is_eligible]
    dec = eng.decide_claim(
        claim_id="c0", claim_text="Amount is Rs. 6,000.",
        eligible_evidence=elig, all_evaluated_evidence=all_ev, temporal_results=[tv1, tv2],
        contradiction_result=ca,
    )
    assert dec.category == DecisionCategory.CONFLICTING_EVIDENCE


# ── 15-19: Critical-Claim Aggregation & Legacy Preservation ──────────────────

def _cd(cid: str, text: str, cat: DecisionCategory, reasons: tuple[DecisionReason, ...] = ()) -> ClaimDecision:
    return ClaimDecision(claim_id=cid, claim_text=text, category=cat, decision_strength=0.75, reasons=reasons)


def test_15_contradicted_essential_claim_with_supported_secondary_detail():
    claims = [
        _cd("c0", "The PM-KISAN scheme provides Rs. 12,000 per year.", DecisionCategory.CONTRADICTED, (DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH,)),
        _cd("c1", "The PM-KISAN assistance is provided in three equal instalments.", DecisionCategory.SUPPORTED, (DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)),
    ]
    eng_rev = EvidenceAwareDecisionEngine(DecisionConfig(enable_critical_claim_aggregation=True))
    assert eng_rev.decide_overall(claims).category == DecisionCategory.CONTRADICTED


def test_16_17_independent_mixed_claims_and_ambiguous_criticality_stay_partial():
    claims_indep = [
        _cd("c0", "Scheme Alpha provides Rs. 12,000.", DecisionCategory.CONTRADICTED, (DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH,)),
        _cd("c1", "Scheme Beta covers maternity hospitalisation.", DecisionCategory.SUPPORTED, (DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)),
    ]
    eng_rev = EvidenceAwareDecisionEngine(DecisionConfig(enable_critical_claim_aggregation=True))
    assert eng_rev.decide_overall(claims_indep).category == DecisionCategory.PARTIALLY_SUPPORTED


def test_18_missing_and_insufficient_evidence():
    eng = EvidenceAwareDecisionEngine(DecisionConfig(enable_evidence_grounded_numeric_precedence=True))
    dec = eng.decide_claim(claim_id="c0", claim_text="Some unsupported claim.", eligible_evidence=[], all_evaluated_evidence=[])
    assert dec.category == DecisionCategory.INSUFFICIENT_EVIDENCE


def test_19_legacy_behavior_when_switches_disabled():
    claims = [
        _cd("c0", "The PM-KISAN scheme provides Rs. 12,000 per year.", DecisionCategory.CONTRADICTED, (DecisionReason.NUMERICAL_OR_FACTUAL_MISMATCH,)),
        _cd("c1", "The PM-KISAN assistance is provided in three equal instalments.", DecisionCategory.SUPPORTED, (DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,)),
    ]
    eng_legacy = EvidenceAwareDecisionEngine(DecisionConfig())
    assert eng_legacy.decide_overall(claims).category == DecisionCategory.PARTIALLY_SUPPORTED


# ── 20: Runtime Profile & Fingerprints ───────────────────────────────────────

def test_20_runtime_profile_and_fingerprints():
    runner_hist = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True))
    runner_rev = EvaluationRunner(
        config=EvaluationRunConfig(
            top_n_evidence=3,
            compact_schema=True,
            enable_period_aware_numerical_consistency=True,
            enable_evidence_grounded_numeric_precedence=True,
            enable_critical_claim_aggregation=True,
        )
    )
    fp_hist = runner_hist.get_configuration_fingerprint()
    fp_rev = runner_rev.get_configuration_fingerprint()
    assert fp_hist["fingerprint_hash"] != fp_rev["fingerprint_hash"]
    assert fp_rev["enable_evidence_grounded_numeric_precedence"] is True

    svc = VerificationService(llm_client=MagicMock(), matcher_compact_schema=True, top_n_evidence=3)
    assert svc.claim_matcher.compact_schema is True
    assert svc.evidence_retriever.default_top_k == 3


# ── 21: Deterministic Replay of Persisted Failure 27d76238 ───────────────────

def test_21_replay_persisted_browser_failure_27d76238():
    trace_path = Path("research/reports/step_11_5_1_case_forensic_trace.json")
    trace = json.loads(trace_path.read_text(encoding="utf-8"))

    c0_entry = trace["claims"][0]
    c0_text = c0_entry["claim"]["claim_text"]
    ranked0 = []
    temp0 = []
    rel0 = []
    prov0 = []
    nli0 = []
    cons0 = []

    nli_sigs = [s for s in c0_entry["signals"] if s["signal_name"] == "NLI"]
    for idx, ev in enumerate(c0_entry["evidence"]):
        eid = ev.get("evidence_identifier") or f"ev-{idx}"
        re_obj = RankedEvidence(
            claim_id="c0",
            evidence_id=eid,
            chunk_id=ev.get("chunk_id") or f"chk-{idx}",
            rank=ev["rank"],
            ranking_score=ev.get("composite_score") or 0.85,
            relationship=ev.get("relationship_type") or MatchRelationship.NOT_RELEVANT.value,
            similarity_score=ev.get("similarity_score") or 0.85,
            confidence=ev.get("confidence") or 0.9,
            source_id=ev["source_id"],
            scheme=ev.get("scheme_name"),
            doc_title=ev.get("source_title"),
            source_url=ev.get("source_url") or "https://example.gov.in/doc",
            published_date="2020-03-29",
            effective_date="2020-03-29",
            version_label="v1",
            authority_tier=1,
            start_page=ev.get("page_number") or 1,
            end_page=ev.get("end_page") or 1,
            source_file="doc.pdf",
            evidence_text=ev["passage_quote"],
        )
        _, tv_i, sr_i, pv_i = _make_ev(eid, ev["passage_quote"], rel=re_obj.relationship, source_id=ev["source_id"])
        ranked0.append(re_obj)
        temp0.append(tv_i)
        rel0.append(sr_i)
        prov0.append(pv_i)
        if idx < len(nli_sigs):
            det = nli_sigs[idx].get("details") or {}
            lbl = NLILabel(det.get("predicted_label", "NEUTRAL"))
            nli0.append(NLIResult(claim_id="c0", evidence_id=eid, chunk_id=re_obj.chunk_id, premise=ev["passage_quote"], hypothesis=c0_text, predicted_label=lbl, entailment_score=float(det.get("entailment_score", 0.0)), contradiction_score=float(det.get("contradiction_score", 0.0)), neutral_score=float(det.get("neutral_score", 1.0)), model_name="nli"))

        c_res = ConsistencyChecker(enable_period_aware_numerical_consistency=True).check(c0_text, ev["passage_quote"])
        cons0.append(type(c_res)(**{**c_res.__dict__, "evidence_id": eid}))

    c1_decision = _cd("c1", trace["claims"][1]["claim"]["claim_text"], DecisionCategory.SUPPORTED, (DecisionReason.CORROBORATED_BY_OFFICIAL_SOURCE,))

    # Legacy C4 replay -> PARTIALLY_SUPPORTED
    eng_legacy = EvidenceAwareDecisionEngine(DecisionConfig())
    all_l = eng_legacy.evaluate_evidence_eligibility(ranked0, temporal_results=temp0, source_reliability=rel0, provenance_results=prov0)
    elig_l = [e for e in all_l if e.is_eligible]
    d0_legacy = eng_legacy.decide_claim("c0", c0_text, elig_l, all_l, nli_results=nli0, consistency_results=cons0, temporal_results=temp0)
    overall_legacy = eng_legacy.decide_overall([d0_legacy, c1_decision])
    assert d0_legacy.category == DecisionCategory.PARTIALLY_SUPPORTED
    assert overall_legacy.category == DecisionCategory.PARTIALLY_SUPPORTED

    # C4-Revised replay -> CONTRADICTED
    eng_rev = EvidenceAwareDecisionEngine(DecisionConfig(enable_evidence_grounded_numeric_precedence=True, enable_critical_claim_aggregation=True))
    all_r = eng_rev.evaluate_evidence_eligibility(ranked0, temporal_results=temp0, source_reliability=rel0, provenance_results=prov0)
    elig_r = [e for e in all_r if e.is_eligible]
    d0_rev = eng_rev.decide_claim("c0", c0_text, elig_r, all_r, nli_results=nli0, consistency_results=cons0, temporal_results=temp0)
    overall_rev = eng_rev.decide_overall([d0_rev, c1_decision])
    assert d0_rev.category == DecisionCategory.CONTRADICTED
    assert overall_rev.category == DecisionCategory.CONTRADICTED
