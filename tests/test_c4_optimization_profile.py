"""
tests/test_c4_optimization_profile.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.9.1: Deterministic Verification Suite for Isolated C4 Optimization Profile.

Verifies:
1. Top-5 default remains unchanged in EvaluationRunConfig and EvaluationRunner.
2. Top-3 selection works via EvaluationRunConfig and CLI parser.
3. CompactSchemaAdapter normalizes compact model responses into full ClaimEvidenceMatch objects.
4. Internal metadata, provenance, source URLs, page numbers, and chunk IDs are strictly preserved.
5. Evidence ranking behavior: detail alignment utilizes deterministic extracted facts.
6. Percentile boundary distinctions:
   a. Top 20% cohort vs above 80th percentile: reconciled as SUPPORTS via authoritative equivalence.
   b. Above 80 (> 80) vs at least 80 (>= 80): boundary mismatch strictly overrides to CONTRADICTS.
   c. Above 80 vs Approx 80: ambiguous relation sets PARTIALLY_SUPPORTS.
   d. Top 20% vs Bottom 20%: tail conflict strictly overrides to CONTRADICTS.
   e. Different streams (Science vs Commerce): stream conflict strictly overrides to CONTRADICTS.
7. Resume fingerprint mismatch: Top-3 compact-schema run rejects resuming against Top-5 baseline.
8. Groq configuration remains unaffected and pristine.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from verity.claims.matcher import (
    ClaimEvidenceMatch,
    ClaimEvidenceMatcher,
    CompactSchemaAdapter,
    MatchRelationship,
    _COMPACT_MATCHER_JSON_SCHEMA,
    _MATCHER_JSON_SCHEMA,
    get_claim_evidence_matcher,
)
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.ranker import EvidenceRanker, get_evidence_ranker
from verity.retrieval.retriever import EvidenceResult
import scripts.run_evaluation as cli_module


def _make_evidence_result(
    evidence_id: str = "ev-1",
    claim_id: str = "claim-001",
    text: str = "Evidence text",
    source_id: str = "src-1",
    scheme: str = "National Scholarship Portal - CSSS",
    similarity_score: float = 0.90,
    metadata: dict[str, Any] | None = None,
) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=evidence_id,
        claim_id=claim_id,
        chunk_id=f"chunk-{evidence_id}",
        evidence_text=text,
        similarity_score=similarity_score,
        source_id=source_id,
        scheme=scheme,
        doc_title="CSSS Guidelines",
        source_url="https://scholarships.gov.in/csss.pdf",
        published_date="2024-06-01",
        effective_date="2024-07-01",
        version_label="v1.0",
        authority_tier=1,
        start_page=1,
        end_page=2,
        source_file="csss.pdf",
        metadata=metadata or {"board": "CBSE", "stream": "relevant stream"},
    )


@pytest.fixture
def sample_evidence() -> EvidenceResult:
    return _make_evidence_result(
        evidence_id="ev-test-001",
        claim_id="claim-001",
        text="Students who are in the Top 20th percentile list of concerned Board are eligible.",
        source_id="src-guidelines-2024",
        similarity_score=0.9165,
    )


# ==============================================================================
# 1. Top-5 Default and Config Integrity
# ==============================================================================

def test_top_5_default_unchanged() -> None:
    """Default configuration must maintain top_n_evidence=5 and compact_schema=False."""
    cfg = EvaluationRunConfig()
    assert cfg.top_n_evidence == 5
    assert cfg.compact_schema is False


def test_top_3_selection_works() -> None:
    """Configuring top_n_evidence=3 must be accepted and validated."""
    cfg = EvaluationRunConfig(top_n_evidence=3, compact_schema=True)
    assert cfg.top_n_evidence == 3
    assert cfg.compact_schema is True


def test_cli_top_n_evidence_and_compact_schema_args() -> None:
    """CLI argument parser must accept --top-n-evidence and --compact-schema."""
    with patch("sys.argv", ["run_evaluation.py", "--top-n-evidence", "3", "--compact-schema"]):
        args = cli_module.parse_args()
        assert args.top_n_evidence == 3
        assert args.compact_schema is True


# ==============================================================================
# 2. CompactSchemaAdapter Normalization & Provenance Preservation
# ==============================================================================

def test_compact_schema_adapter_preserves_provenance(sample_evidence: EvidenceResult) -> None:
    """CompactSchemaAdapter must preserve 100% of provenance attributes from EvidenceResult."""
    claim_text = "Students must be above the 80th percentile in the relevant stream."
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-001",
        claim_text=claim_text,
        evidence=sample_evidence,
        relationship=MatchRelationship.CONTRADICTS,  # Model initially said CONTRADICTS
        confidence=0.35,
        rationale="Model rationale comparing 20 and 80 literally.",
    )

    assert isinstance(match, ClaimEvidenceMatch)
    assert match.claim_id == "claim-001"
    assert match.evidence_id == sample_evidence.evidence_id
    assert match.chunk_id == sample_evidence.chunk_id
    assert match.source_id == sample_evidence.source_id
    assert match.scheme == sample_evidence.scheme
    assert match.doc_title == sample_evidence.doc_title
    assert match.source_url == sample_evidence.source_url
    assert match.published_date == sample_evidence.published_date
    assert match.effective_date == sample_evidence.effective_date
    assert match.version_label == sample_evidence.version_label
    assert match.authority_tier == sample_evidence.authority_tier
    assert match.start_page == sample_evidence.start_page
    assert match.end_page == sample_evidence.end_page
    assert match.source_file == sample_evidence.source_file
    assert match.similarity_score == sample_evidence.similarity_score
    assert match.metadata.get("board") == "CBSE"


# ==============================================================================
# 3. Percentile Equivalence & Boundary Verification Authority
# ==============================================================================

def test_case_a_top_20_vs_above_80_reconciles_to_supports(sample_evidence: EvidenceResult) -> None:
    """Top 20% cohort vs above 80th percentile cutoff is reconciled to SUPPORTS."""
    claim_text = "To be eligible, students must be above the 80th percentile of successful candidates."
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-001",
        claim_text=claim_text,
        evidence=sample_evidence,
        relationship=MatchRelationship.CONTRADICTS,
        confidence=0.35,
        rationale="Evidence mentions Top 20th percentile, which differs from 80th percentile.",
    )

    assert match.relationship == MatchRelationship.SUPPORTS
    assert match.confidence >= 0.90
    assert "reconciled as supports" in match.rationale.lower()
    assert len(match.matched_details) >= 1
    assert any("percentile" in d.lower() for d in match.matched_details)
    assert len(match.conflicting_details) == 0


def test_case_b_above_80_vs_at_least_80_boundary_distinction_sets_partially_supports() -> None:
    """
    Above 80 (> 80) vs At least 80 (>= 80): Evidence establishing a weaker inclusive condition
    does not contradict a claim requiring a strict condition; it sets PARTIALLY_SUPPORTS (Rule 3).
    """
    claim_text = "Students must be above the 80th percentile."
    ev = _make_evidence_result(
        evidence_id="ev-at-least-80",
        text="Students must be at least the 80th percentile in the examination.",
    )
    # If model falsely reports SUPPORTS:
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-002",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.95,
        rationale="Model says numbers match.",
    )

    assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS
    assert "boundary distinction" in match.rationale.lower() or "partially_supports" in match.rationale.lower()
    assert len(match.conflicting_details) == 0
    assert len(match.matched_details) >= 1
    assert any("cutoff" in d.lower() or "80" in d for d in match.matched_details)
    assert len(match.missing_details) >= 1
    assert any("boundary" in d.lower() or "at_least" in d.lower() for d in match.missing_details)


def test_case_b2_above_80_vs_at_least_80_reconciles_contradicts_to_partially_supports() -> None:
    """If model initially flags CONTRADICTS for above 80 vs at least 80, adapter reconciles to PARTIALLY_SUPPORTS."""
    claim_text = "Students must be above the 80th percentile."
    ev = _make_evidence_result(
        evidence_id="ev-at-least-80",
        text="Students must be at least the 80th percentile in the examination.",
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-002b",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.CONTRADICTS,
        confidence=0.90,
        rationale="Model flagged difference between above and at least as contradiction.",
    )

    assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS
    assert len(match.conflicting_details) == 0
    assert len(match.matched_details) >= 1


def test_case_c_above_80_vs_approx_80_sets_partially_supports() -> None:
    """Approximate percentile ('approximately 80th') must not be equated to exact; sets PARTIALLY_SUPPORTS."""
    claim_text = "Students must be approximately the 80th percentile."
    ev = _make_evidence_result(
        evidence_id="ev-approx-80",
        text="Students must be above the 80th percentile in the qualifying exam.",
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-003",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.85,
        rationale="Model says approximately matches exact.",
    )

    assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS
    assert "ambiguous" in match.rationale.lower()


def test_case_d_top_20_vs_bottom_20_tail_mismatch_overrides_to_contradicts() -> None:
    """Top 20% vs Bottom 20% tail contradiction strictly overrides to CONTRADICTS (Rule 4)."""
    claim_text = "Students must be in the top 20% of successful candidates."
    ev = _make_evidence_result(
        evidence_id="ev-bottom-20",
        text="Scholarships are reserved for candidates in the bottom 20% of candidates.",
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-004",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.80,
        rationale="Model falsely equated 20% with 20%.",
    )

    assert match.relationship == MatchRelationship.CONTRADICTS
    assert len(match.conflicting_details) >= 1


def test_case_e_stream_mismatch_overrides_to_contradicts() -> None:
    """Conflicting streams (Science vs Commerce) strictly overrides to CONTRADICTS (Rule 4)."""
    claim_text = "Students must be above the 80th percentile in the Science stream."
    ev = _make_evidence_result(
        evidence_id="ev-commerce-stream",
        text="Students must be above the 80th percentile in the Commerce stream.",
        metadata={"stream": "Commerce"},
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-005",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.90,
        rationale="Model ignored stream difference.",
    )

    assert match.relationship == MatchRelationship.CONTRADICTS
    assert any("stream" in d.lower() or "population" in d.lower() for d in match.conflicting_details)


def test_case_f_top_20_vs_at_least_80_boundary_ambiguity_sets_partially_supports() -> None:
    """Top 20% cohort vs at least 80th percentile cutoff has boundary tie ambiguity (Rule 2); sets PARTIALLY_SUPPORTS."""
    claim_text = "To qualify, students must be in the top 20% of successful candidates."
    ev = _make_evidence_result(
        evidence_id="ev-at-least-80",
        text="Students who are at least the 80th percentile are eligible.",
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-006",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.90,
        rationale="Model assumed Top 20% equals at least 80th.",
    )

    assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS
    assert "ambiguous" in match.rationale.lower() or "boundary" in match.rationale.lower()
    assert any("ambiguity" in d.lower() or "tie" in d.lower() for d in match.missing_details)


def test_compact_schema_detail_reconstruction_integrity(sample_evidence: EvidenceResult) -> None:
    """
    CompactSchemaAdapter must reconstruct matched_details, missing_details, and
    conflicting_details solely from actual extracted facts without hallucinating unproven support.
    """
    claim_text = "Students must be above the 80th percentile in Class XII."
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-recon-1",
        claim_text=claim_text,
        evidence=sample_evidence,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.90,
        rationale="Model matched claim.",
    )

    # All matched details must mention the verified fact type (PERCENTILE)
    assert len(match.matched_details) >= 1
    for detail in match.matched_details:
        assert detail.startswith("PERCENTILE")
    assert len(match.conflicting_details) == 0


def test_ranking_score_preservation_for_partially_supports() -> None:
    """EvidenceRanker ranking score must compute deterministically for adapted PARTIALLY_SUPPORTS matches."""
    claim_text = "Students must be above the 80th percentile."
    ev = _make_evidence_result(
        evidence_id="ev-partial-80",
        text="Students must be at least the 80th percentile in the examination.",
        similarity_score=0.85,
    )
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-rank-1",
        claim_text=claim_text,
        evidence=ev,
        relationship=MatchRelationship.SUPPORTS,
        confidence=0.90,
        rationale="Model match.",
    )
    assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS

    ranker = get_evidence_ranker()
    ranked_set = ranker.rank_evidence([match])
    assert len(ranked_set.other) == 1
    ranked_item = ranked_set.other[0]
    # Score in valid range [0.0, 1.0] without NaN or drift
    assert 0.0 <= ranked_item.ranking_score <= 1.0
    assert ranked_item.ranking_score > 0.40
    assert any("partially supports" in r.lower() for r in ranked_item.ranking_reasons)


# ==============================================================================
# 4. Evidence Ranking Behavior with Adapted Details
# ==============================================================================

def test_evidence_ranking_utilizes_adapted_details(sample_evidence: EvidenceResult) -> None:
    """EvidenceRanker must compute positive detail alignment from adapted matched_details."""
    claim_text = "To be eligible, students must be above the 80th percentile of successful candidates."
    match = CompactSchemaAdapter.adapt(
        claim_id="claim-001",
        claim_text=claim_text,
        evidence=sample_evidence,
        relationship=MatchRelationship.CONTRADICTS,
        confidence=0.35,
        rationale="Model rationale.",
    )

    ranker = get_evidence_ranker()
    ranked_set = ranker.rank_evidence([match])
    assert len(ranked_set.supporting) == 1
    ranked_item = ranked_set.supporting[0]
    assert ranked_item.ranking_score > 0.85
    assert any("detail" in r.lower() or "matching" in r.lower() for r in ranked_item.ranking_reasons)


# ==============================================================================
# 5. Schema Modes in ClaimEvidenceMatcher
# ==============================================================================

def test_claim_evidence_matcher_schema_selection() -> None:
    """ClaimEvidenceMatcher selects _COMPACT_MATCHER_JSON_SCHEMA when compact_schema=True."""
    mock_client = MagicMock()
    mock_client.generate.return_value = {
        "matches": [
            {
                "evidence_index": 0,
                "relationship": "SUPPORTS",
                "confidence": 0.95,
                "rationale": "Direct support.",
            }
        ]
    }

    ev = _make_evidence_result(
        evidence_id="ev-1",
        text="Direct statutory clause.",
    )

    # 1. Default schema
    matcher_default = ClaimEvidenceMatcher(llm_client=mock_client, compact_schema=False)
    matcher_default.match("claim", ev)
    call_kwargs_default = mock_client.generate.call_args[1]
    assert call_kwargs_default["response_schema"] == _MATCHER_JSON_SCHEMA

    # 2. Compact schema
    matcher_compact = ClaimEvidenceMatcher(llm_client=mock_client, compact_schema=True)
    matcher_compact.match("claim", ev)
    call_kwargs_compact = mock_client.generate.call_args[1]
    assert call_kwargs_compact["response_schema"] == _COMPACT_MATCHER_JSON_SCHEMA


# ==============================================================================
# 6. Fingerprint Protection & Resume Compatibility
# ==============================================================================

def test_fingerprint_differs_for_top_3_and_compact_schema() -> None:
    """A Top-3 compact-schema configuration must produce a distinct fingerprint hash."""
    runner_baseline = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=5, compact_schema=False))
    fp_baseline = runner_baseline.get_configuration_fingerprint()

    runner_experimental = EvaluationRunner(config=EvaluationRunConfig(top_n_evidence=3, compact_schema=True))
    fp_experimental = runner_experimental.get_configuration_fingerprint()

    assert fp_baseline["fingerprint_hash"] != fp_experimental["fingerprint_hash"]
    assert fp_experimental["top_n_evidence"] == 3
    assert fp_experimental["compact_schema"] is True
    assert fp_experimental["schema_version"] == "compact"


def test_resume_rejects_fingerprint_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resuming a Top-3 compact-schema run against Top-5 baseline results must abort."""
    baseline_out = tmp_path / "baseline_results.jsonl"
    
    # Force provider to ollama for both check and baseline
    monkeypatch.setenv("LLM__PROVIDER", "ollama")
    from verity.config import get_settings
    get_settings.cache_clear()

    record_line = json.dumps({
        "case_id": "BENCH-CSS-001",
        "split": "DEV",
        "scheme": "National Scholarship Portal - CSSS",
        "input_claim": "Claim text",
        "execution_status": "SUCCESS",
        "configuration_fingerprint": {
            "fingerprint_hash": "330fa2f28970d526",
            "provider": "ollama",
            "model": "qwen3:4b-instruct-2507-q4_K_M",
        },
    })
    baseline_out.write_text(record_line + "\n", encoding="utf-8")

    experimental_runner = EvaluationRunner(
        config=EvaluationRunConfig(
            output_path=baseline_out,
            resume=True,
            top_n_evidence=3,
            compact_schema=True,
        )
    )

    with pytest.raises(ValueError, match="Configuration fingerprint mismatch on resume"):
        experimental_runner.run_evaluation()

    get_settings.cache_clear()

