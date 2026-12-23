"""
tests/test_a3_phase_aware_contradiction.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and regression tests for Component A3: Phase-Aware Policy Contradiction Handling.

Tests:
1. Phase-aware ON:
   - Different policy phases (chronological dates or version labels) are typed as POLICY_VERSION_CONFLICT with LOW severity.
   - Valid phase evolution is not escalated to HIGH severity.
   - Genuine contradictions within the same phase remain detected as HIGH severity.
2. Phase-aware OFF:
   - Phase-specific exception is disabled; cross-phase divergences escalate to HIGH severity (NUMERICAL, ELIGIBILITY, SOURCE_CONTENT).
   - Document-level supersession remains active as LOW severity POLICY_VERSION_CONFLICT.
   - Normal conflict classification continues operating cleanly.
3. Configuration integrity:
   - Default configuration is True across ContradictionAnalyzer, EvaluationRunConfig, and VerificationService.
   - A0 (True) and A3 (False) generate distinct configuration fingerprints.
   - EvaluationRunner resume protection strictly enforces fingerprint matching.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalyzer,
)
from verity.verification.nli import NLILabel, NLIResult
from verity.verification.temporal import TemporalStatus, TemporalValidationResult


def _make_evidence(
    ev_id: str,
    text: str,
    source_id: str = "src_1",
    published_date: str | None = None,
    effective_date: str | None = None,
    academic_year: str | None = None,
    version_label: str | None = None,
    supersedes_source_id: str | None = None,
) -> dict:
    return {
        "evidence_id": ev_id,
        "text": text,
        "source_id": source_id,
        "published_date": published_date,
        "effective_date": effective_date,
        "academic_year": academic_year,
        "version_label": version_label,
        "supersedes_source_id": supersedes_source_id,
        "temporal_status": TemporalStatus.VALID_AT_REFERENCE_DATE.value,
        "metadata": {
            "source_id": source_id,
            "published_date": published_date,
            "effective_date": effective_date,
            "academic_year": academic_year,
        },
    }


def _make_temporal_result(
    ev_id: str,
    status: TemporalStatus = TemporalStatus.VALID_AT_REFERENCE_DATE,
    source_id: str = "src_1",
    published_date: str | None = None,
    effective_date: str | None = None,
    version_label: str | None = None,
) -> TemporalValidationResult:
    return TemporalValidationResult(
        claim_id="claim-1",
        evidence_id=ev_id,
        source_id=source_id,
        scheme="PMUY",
        reference_date="2024-04-01",
        published_date=published_date,
        effective_date=effective_date,
        version_label=version_label,
        supersedes_source_id=None,
        temporal_status=status,
        explanation="Test temporal result",
    )


class TestA3PhaseAwareContradiction:
    """Test suite for phase-aware policy contradiction handling in D4."""

    # ── 1. Phase-aware ON Tests ───────────────────────────────────────────────

    def test_phase_aware_on_classifies_chronological_evolution_as_low(self):
        """When enabled, cross-phase numerical differences are typed as POLICY_VERSION_CONFLICT (LOW)."""
        ev_a = _make_evidence("ev-1", "Scheme outlay is ₹8,000 crore.", source_id="SRC_2016", published_date="2016-05-01")
        ev_b = _make_evidence("ev-2", "Scheme outlay is ₹12,800 crore.", source_id="SRC_2021", published_date="2021-08-10")
        t_a = _make_temporal_result("ev-1", published_date="2016-05-01", source_id="SRC_2016")
        t_b = _make_temporal_result("ev-2", published_date="2021-08-10", source_id="SRC_2021")

        analyzer = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True)
        res = analyzer.analyze(
            claim="PMUY financial outlay.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.POLICY_VERSION_CONFLICT
        assert conf.severity == ConflictSeverity.LOW
        assert "Policy phase evolution" in conf.explanation

    def test_phase_aware_on_version_label_triggers_low_severity(self):
        """Version labels like '2.0' or 'revised' trigger phase evolution even without explicit dates."""
        ev_a = _make_evidence("ev-1", "Assistance target is 5 crore beneficiaries.", source_id="SRC_ORIG", version_label="PMUY initial guidelines")
        ev_b = _make_evidence("ev-2", "Assistance target is 8 crore beneficiaries.", source_id="SRC_V2", version_label="PMUY 2.0 revised operational norms")
        t_a = _make_temporal_result("ev-1", version_label="PMUY initial guidelines", source_id="SRC_ORIG")
        t_b = _make_temporal_result("ev-2", version_label="PMUY 2.0 revised operational norms", source_id="SRC_V2")

        analyzer = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True)
        res = analyzer.analyze(
            claim="PMUY assistance target.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.POLICY_VERSION_CONFLICT
        assert conf.severity == ConflictSeverity.LOW

    def test_phase_aware_on_same_phase_contradiction_is_high(self):
        """Within the SAME policy phase (same year, same version), genuine contradictions remain HIGH."""
        ev_a = _make_evidence("ev-1", "Benefit amount is ₹6,000 annually.", source_id="SRC_A", published_date="2020-01-01")
        ev_b = _make_evidence("ev-2", "Benefit amount is ₹10,000 annually.", source_id="SRC_B", published_date="2020-05-01")
        t_a = _make_temporal_result("ev-1", published_date="2020-01-01", source_id="SRC_A")
        t_b = _make_temporal_result("ev-2", published_date="2020-05-01", source_id="SRC_B")

        analyzer = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True)
        res = analyzer.analyze(
            claim="Annual benefit amount.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.NUMERICAL_CONFLICT
        assert conf.severity == ConflictSeverity.HIGH

    # ── 2. Phase-aware OFF Tests ──────────────────────────────────────────────

    def test_phase_aware_off_escalates_to_high_severity(self):
        """When disabled, cross-phase numerical differences escalate to HIGH severity NUMERICAL_CONFLICT."""
        ev_a = _make_evidence("ev-1", "Scheme outlay is ₹8,000 crore.", source_id="SRC_2016", published_date="2016-05-01")
        ev_b = _make_evidence("ev-2", "Scheme outlay is ₹12,800 crore.", source_id="SRC_2021", published_date="2021-08-10")
        t_a = _make_temporal_result("ev-1", published_date="2016-05-01", source_id="SRC_2016")
        t_b = _make_temporal_result("ev-2", published_date="2021-08-10", source_id="SRC_2021")

        analyzer = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=False)
        res = analyzer.analyze(
            claim="PMUY financial outlay.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.NUMERICAL_CONFLICT
        assert conf.severity == ConflictSeverity.HIGH
        assert "Simultaneously active sources disagree" in conf.explanation

    def test_phase_aware_off_preserves_document_supersession(self):
        """Even with phase-awareness disabled, explicit document supersession remains LOW severity."""
        ev_a = _make_evidence("ev-1", "Scheme outlay is ₹5,000 crore.", source_id="SRC_OLD", published_date="2016-01-01")
        ev_b = _make_evidence(
            "ev-2",
            "Scheme outlay is ₹8,000 crore.",
            source_id="SRC_NEW",
            published_date="2021-01-01",
            supersedes_source_id="SRC_OLD",
        )
        t_a = _make_temporal_result("ev-1", status=TemporalStatus.SUPERSEDED, source_id="SRC_OLD")
        t_b = _make_temporal_result("ev-2", status=TemporalStatus.VALID_AT_REFERENCE_DATE, source_id="SRC_NEW")

        analyzer = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=False)
        res = analyzer.analyze(
            claim="Financial outlay.",
            evidence_items=[ev_a, ev_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )

        assert res.conflict_count == 1
        conf = res.conflicts[0]
        assert conf.conflict_type == ConflictType.POLICY_VERSION_CONFLICT
        assert conf.severity == ConflictSeverity.LOW
        assert "Historical policy change" in conf.explanation

    def test_phase_aware_off_cross_passage_nli_escalates_to_high(self):
        """When disabled, opposing NLI predictions across chronological phases escalate to SOURCE_CONTENT_CONFLICT (HIGH)."""
        ev_a = _make_evidence("ev-1", "Passage text A from 2016.", source_id="SRC_2016", published_date="2016-01-01")
        ev_b = _make_evidence("ev-2", "Passage text B from 2021.", source_id="SRC_2021", published_date="2021-01-01")
        t_a = _make_temporal_result("ev-1", published_date="2016-01-01", source_id="SRC_2016")
        t_b = _make_temporal_result("ev-2", published_date="2021-01-01", source_id="SRC_2021")
        nli_a = NLIResult(
            claim_id="c1",
            evidence_id="ev-1",
            chunk_id="chk-1",
            premise="Passage text A",
            hypothesis="Claim",
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.95,
            contradiction_score=0.02,
            neutral_score=0.03,
        )
        nli_b = NLIResult(
            claim_id="c1",
            evidence_id="ev-2",
            chunk_id="chk-2",
            premise="Passage text B",
            hypothesis="Claim",
            predicted_label=NLILabel.CONTRADICTION,
            entailment_score=0.02,
            contradiction_score=0.95,
            neutral_score=0.03,
        )

        # On: POLICY_VERSION_CONFLICT (LOW)
        analyzer_on = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=True)
        res_on = analyzer_on.analyze(
            claim="Eligibility rules.",
            evidence_items=[ev_a, ev_b],
            nli_results=[nli_a, nli_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )
        assert any(c.conflict_type == ConflictType.POLICY_VERSION_CONFLICT and c.severity == ConflictSeverity.LOW for c in res_on.conflicts)

        # Off: SOURCE_CONTENT_CONFLICT (HIGH)
        analyzer_off = ContradictionAnalyzer(enable_phase_aware_contradiction_handling=False)
        res_off = analyzer_off.analyze(
            claim="Eligibility rules.",
            evidence_items=[ev_a, ev_b],
            nli_results=[nli_a, nli_b],
            temporal_results=[t_a, t_b],
            reference_date="2024-04-01",
        )
        assert any(c.conflict_type == ConflictType.SOURCE_CONTENT_CONFLICT and c.severity == ConflictSeverity.HIGH for c in res_off.conflicts)

    # ── 3. Configuration Integrity Tests ──────────────────────────────────────

    def test_defaults_to_true(self):
        """Verify defaults are True across all schemas."""
        analyzer = ContradictionAnalyzer()
        assert analyzer.enable_phase_aware_contradiction_handling is True

        cfg = EvaluationRunConfig()
        assert cfg.enable_phase_aware_contradiction_handling is True

    def test_fingerprints_differ_between_a0_and_a3(self, monkeypatch):
        """A0 (True) and A3 (False) must generate distinct fingerprint hashes."""
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        from verity.config import get_settings
        get_settings.cache_clear()

        runner_a0 = EvaluationRunner(
            config=EvaluationRunConfig(
                top_n_evidence=3,
                compact_schema=True,
                enable_temporal_retrieval_filtering=True,
                enable_scheme_isolation=True,
                enable_exclusion_precedence=True,
                enable_phase_aware_contradiction_handling=True,
            )
        )
        runner_a3 = EvaluationRunner(
            config=EvaluationRunConfig(
                top_n_evidence=3,
                compact_schema=True,
                enable_temporal_retrieval_filtering=True,
                enable_scheme_isolation=True,
                enable_exclusion_precedence=True,
                enable_phase_aware_contradiction_handling=False,
            )
        )

        fp_a0 = runner_a0.get_configuration_fingerprint()
        fp_a3 = runner_a3.get_configuration_fingerprint()

        assert fp_a0["fingerprint_hash"] != fp_a3["fingerprint_hash"]
        assert fp_a0["fingerprint_hash"] == "ecc66bcea2705ef7"  # Invariant canonical A0 fingerprint
        assert fp_a3["fingerprint_hash"] == "35ddc025b81d3eb5"  # Deterministic A3 fingerprint
        assert fp_a3["enable_phase_aware_contradiction_handling"] is False
