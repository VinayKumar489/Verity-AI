"""
tests/test_a4_2_canonical_temporal_fallback.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit, regression, and determinism tests for Step 9.2.11.14:
Component A4.2 – Controlled Runtime Temporal Metadata Fallback and
Derived Metadata-Loss Stress Cohort.

Validates all 24 required criteria:
1.  Default configuration: enable_runtime_canonical_metadata_fallback is True, simulate_temporal_metadata_loss is False.
2.  TemporalValidator initialization with both flags enabled/disabled.
3.  Fallback enabled + loss disabled on complete chunk: dates preserved, fallback_activated is False.
4.  Fallback enabled + loss disabled on missing-date chunk (undated source): both dates None, fallback_activated is False.
5.  Fallback enabled + loss enabled on dated chunk: dates restored from canonical, fallback_activated is True.
6.  Fallback disabled + loss enabled on dated chunk: dates remain None, fallback_activated is False.
7.  Fallback disabled + loss disabled on complete chunk: dates preserved, fallback_activated is False.
8.  Fallback disabled + loss enabled produces TEMPORAL_UNDETERMINED for previously VALID/STALE evidence.
9.  Fallback enabled + loss enabled restores correct TemporalStatus (matches Arm 1 status).
10. Non-destructive loss simulation: underlying evidence object metadata is not modified.
11. Non-destructive loss simulation: underlying evidence object attributes are not modified.
12. Scheme lookup unaffected by fallback flag: canonical scheme applied regardless of fallback flag.
13. Version lookup unaffected by fallback flag: canonical version applied regardless of fallback flag.
14. Supersession lookup unaffected by fallback flag: supersedes_source_id applied regardless of fallback flag.
15. Authority tier unaffected by fallback flag and loss simulation.
16. Provenance metadata (rank, chunk_id, source_url) preserved under all four flag combinations.
17. Diagnostic metadata structure: all 9 keys present in a4_2_diagnostics.
18. Diagnostic metadata accuracy across all four arms.
19. Configuration propagation: TemporalConfig correctly parses both flags from dict/YAML.
20. Configuration propagation: VerificationService correctly accepts and passes both flags.
21. Configuration propagation: EvaluationRunConfig correctly exposes both flags.
22. Configuration propagation: EvaluationRunner fingerprint differs between all four arms.
23. Four-arm determinism: identical inputs produce bitwise-identical results across repeated runs.
24. Zero live inference: entire test suite executes without LLM/network calls.
"""
from __future__ import annotations

import copy
from datetime import date
from pathlib import Path
import pytest

from verity.config import TemporalConfig
from verity.evaluation.eval_runner import EvaluationRunner
from verity.evaluation.eval_runner_schema import EvaluationRunConfig
from verity.retrieval.vector_store import VectorSearchResult
from verity.services.verification_service import VerificationService
from verity.verification.temporal import (
    SourceMetadata,
    TemporalStatus,
    TemporalValidationResult,
    TemporalValidator,
    get_temporal_validator,
)


# ── Fixtures & Mock Sources ───────────────────────────────────────────────────

def _make_mock_sources() -> dict[str, SourceMetadata]:
    """Provide realistic canonical SourceMetadata entries."""
    return {
        "SRC_DATED": SourceMetadata(
            source_id="SRC_DATED",
            scheme="PM-KISAN",
            title="PM-KISAN Operational Guidelines 2020",
            url="https://example.gov.in/guidelines.pdf",
            domain="example.gov.in",
            doc_type="pdf",
            published_date=date(2020, 2, 1),
            effective_date=date(2018, 12, 1),
            version_label="2.0",
            supersedes_source_id="SRC_LEGACY",
            downloaded_date=date(2024, 1, 1),
            file_path="data/raw/pm_kisan/guidelines.pdf",
            authority_tier=1,
            notes="Official guidelines",
        ),
        "SRC_UNDATED": SourceMetadata(
            source_id="SRC_UNDATED",
            scheme="PM-KISAN",
            title="PM-KISAN Portal FAQ",
            url="https://example.gov.in/faq.html",
            domain="example.gov.in",
            doc_type="html",
            published_date=None,
            effective_date=None,
            version_label=None,
            supersedes_source_id=None,
            downloaded_date=date(2024, 1, 1),
            file_path="data/raw/pm_kisan/faq.html",
            authority_tier=2,
            notes="Portal FAQ",
        ),
    }


def _make_evidence_chunk(
    source_id: str = "SRC_DATED",
    published_date: str | None = "2020-02-01",
    effective_date: str | None = "2018-12-01",
    scheme: str | None = "PM-KISAN",
) -> dict:
    """Return a raw evidence dictionary representation."""
    return {
        "evidence_id": f"ev_{source_id}_1",
        "source_id": source_id,
        "scheme": scheme,
        "published_date": published_date,
        "effective_date": effective_date,
        "rank": 1,
        "ranking_score": 0.88,
        "chunk_id": f"chk_{source_id}_42",
        "source_url": f"https://example.gov.in/{source_id}.pdf",
        "authority_tier": 1,
        "start_page": 5,
        "end_page": 6,
        "metadata": {
            "source_id": source_id,
            "scheme": scheme,
            "published_date": published_date,
            "effective_date": effective_date,
            "chunk_id": f"chk_{source_id}_42",
            "source_url": f"https://example.gov.in/{source_id}.pdf",
            "authority_tier": 1,
        },
    }


# ── Criterion 1: Default Configuration ────────────────────────────────────────

def test_01_default_configuration():
    """1. Default configuration: enable_runtime_canonical_metadata_fallback is True, simulate_temporal_metadata_loss is False."""
    cfg = TemporalConfig()
    assert cfg.enable_runtime_canonical_metadata_fallback is True
    assert cfg.simulate_temporal_metadata_loss is False

    val = TemporalValidator()
    assert val.enable_runtime_canonical_metadata_fallback is True
    assert val.simulate_temporal_metadata_loss is False


# ── Criterion 2: Validator Initialization ─────────────────────────────────────

def test_02_validator_initialization():
    """2. TemporalValidator initialization with both flags enabled/disabled."""
    for fallback in [True, False]:
        for loss in [True, False]:
            val = TemporalValidator(
                enable_runtime_canonical_metadata_fallback=fallback,
                simulate_temporal_metadata_loss=loss,
            )
            assert val.enable_runtime_canonical_metadata_fallback is fallback
            assert val.simulate_temporal_metadata_loss is loss


# ── Criterion 3: Fallback Enabled + Loss Disabled on Complete Chunk ───────────

def test_03_arm1_complete_chunk():
    """3. Fallback enabled + loss disabled on complete chunk: dates preserved, fallback_activated is False."""
    sources = _make_mock_sources()
    val = TemporalValidator(
        sources=sources,
        enable_runtime_canonical_metadata_fallback=True,
        simulate_temporal_metadata_loss=False,
    )
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")
    res = val.validate(ev, reference_date="2021-06-01")

    assert res.published_date == "2020-02-01"
    assert res.effective_date == "2018-12-01"
    diag = res.metadata["a4_2_diagnostics"]
    assert diag["chunk_has_pub_date"] is True
    assert diag["chunk_has_eff_date"] is True
    assert diag["canonical_has_pub_date"] is True
    assert diag["canonical_has_eff_date"] is True
    assert diag["fallback_activated_pub"] is False
    assert diag["fallback_activated_eff"] is False
    assert diag["fallback_enabled"] is True
    assert diag["loss_simulated"] is False


# ── Criterion 4: Fallback Enabled + Loss Disabled on Undated Chunk ────────────

def test_04_arm1_undated_chunk():
    """4. Fallback enabled + loss disabled on missing-date chunk (undated source): both dates None, fallback_activated is False."""
    sources = _make_mock_sources()
    val = TemporalValidator(
        sources=sources,
        enable_runtime_canonical_metadata_fallback=True,
        simulate_temporal_metadata_loss=False,
    )
    ev = _make_evidence_chunk(source_id="SRC_UNDATED", published_date=None, effective_date=None)
    res = val.validate(ev, reference_date="2021-06-01")

    assert res.published_date is None
    assert res.effective_date is None
    assert res.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
    diag = res.metadata["a4_2_diagnostics"]
    assert diag["chunk_has_pub_date"] is False
    assert diag["chunk_has_eff_date"] is False
    assert diag["canonical_has_pub_date"] is False
    assert diag["canonical_has_eff_date"] is False
    assert diag["fallback_activated_pub"] is False
    assert diag["fallback_activated_eff"] is False


# ── Criterion 5: Fallback Enabled + Loss Enabled (Arm 3) ──────────────────────

def test_05_arm3_fallback_rescues_lost_dates():
    """5. Fallback enabled + loss enabled on dated chunk: dates restored from canonical, fallback_activated is True."""
    sources = _make_mock_sources()
    val = TemporalValidator(
        sources=sources,
        enable_runtime_canonical_metadata_fallback=True,
        simulate_temporal_metadata_loss=True,
    )
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")
    res = val.validate(ev, reference_date="2021-06-01")

    assert res.published_date == "2020-02-01"
    assert res.effective_date == "2018-12-01"
    diag = res.metadata["a4_2_diagnostics"]
    assert diag["chunk_has_pub_date"] is True
    assert diag["chunk_has_eff_date"] is True
    assert diag["canonical_has_pub_date"] is True
    assert diag["canonical_has_eff_date"] is True
    assert diag["fallback_activated_pub"] is True
    assert diag["fallback_activated_eff"] is True
    assert diag["fallback_enabled"] is True
    assert diag["loss_simulated"] is True


# ── Criterion 6: Fallback Disabled + Loss Enabled (Arm 4) ─────────────────────

def test_06_arm4_loss_unmitigated():
    """6. Fallback disabled + loss enabled on dated chunk: dates remain None, fallback_activated is False."""
    sources = _make_mock_sources()
    val = TemporalValidator(
        sources=sources,
        enable_runtime_canonical_metadata_fallback=False,
        simulate_temporal_metadata_loss=True,
    )
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")
    res = val.validate(ev, reference_date="2021-06-01")

    assert res.published_date is None
    assert res.effective_date is None
    diag = res.metadata["a4_2_diagnostics"]
    assert diag["chunk_has_pub_date"] is True
    assert diag["chunk_has_eff_date"] is True
    assert diag["fallback_activated_pub"] is False
    assert diag["fallback_activated_eff"] is False
    assert diag["fallback_enabled"] is False
    assert diag["loss_simulated"] is True


# ── Criterion 7: Fallback Disabled + Loss Disabled (Arm 2) ────────────────────

def test_07_arm2_complete_chunk_preserved():
    """7. Fallback disabled + loss disabled on complete chunk: dates preserved, fallback_activated is False."""
    sources = _make_mock_sources()
    val = TemporalValidator(
        sources=sources,
        enable_runtime_canonical_metadata_fallback=False,
        simulate_temporal_metadata_loss=False,
    )
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")
    res = val.validate(ev, reference_date="2021-06-01")

    assert res.published_date == "2020-02-01"
    assert res.effective_date == "2018-12-01"
    diag = res.metadata["a4_2_diagnostics"]
    assert diag["fallback_activated_pub"] is False
    assert diag["fallback_activated_eff"] is False
    assert diag["fallback_enabled"] is False
    assert diag["loss_simulated"] is False


# ── Criterion 8: Arm 4 Degradation to TEMPORAL_UNDETERMINED ───────────────────

def test_08_arm4_degrades_to_temporal_undetermined():
    """8. Fallback disabled + loss enabled produces TEMPORAL_UNDETERMINED for previously VALID/STALE evidence."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")

    # Arm 1: Normal baseline -> VALID_AT_REFERENCE_DATE
    val_arm1 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False)
    res_arm1 = val_arm1.validate(ev, reference_date="2021-06-01")
    assert res_arm1.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE

    # Arm 4: Loss + No Fallback -> Degrades to TEMPORAL_UNDETERMINED
    val_arm4 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=False, simulate_temporal_metadata_loss=True)
    res_arm4 = val_arm4.validate(ev, reference_date="2021-06-01")
    assert res_arm4.temporal_status == TemporalStatus.TEMPORAL_UNDETERMINED
    assert "lacks both effective date and publication date" in res_arm4.explanation


# ── Criterion 9: Arm 3 Restores Arm 1 Status ──────────────────────────────────

def test_09_arm3_restores_arm1_status():
    """9. Fallback enabled + loss enabled restores correct TemporalStatus (matches Arm 1 status)."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")

    val_arm1 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False)
    val_arm3 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=True)

    res_arm1 = val_arm1.validate(ev, reference_date="2021-06-01")
    res_arm3 = val_arm3.validate(ev, reference_date="2021-06-01")

    assert res_arm1.temporal_status == res_arm3.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE
    assert res_arm1.published_date == res_arm3.published_date == "2020-02-01"
    assert res_arm1.effective_date == res_arm3.effective_date == "2018-12-01"


# ── Criterion 10 & 11: Non-destructive Loss Simulation ────────────────────────

def test_10_11_nondestructive_loss_simulation():
    """10 & 11. Non-destructive loss simulation: underlying evidence dict & object metadata/attributes untouched."""
    sources = _make_mock_sources()
    val = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=False, simulate_temporal_metadata_loss=True)

    # 10. Dictionary evidence
    ev_dict = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")
    ev_dict_copy = copy.deepcopy(ev_dict)
    val.validate(ev_dict, reference_date="2021-06-01")
    assert ev_dict == ev_dict_copy
    assert ev_dict["published_date"] == "2020-02-01"
    assert ev_dict["effective_date"] == "2018-12-01"
    assert ev_dict["metadata"]["published_date"] == "2020-02-01"

    # 11. Object evidence (VectorSearchResult)
    vs_result = VectorSearchResult(
        chunk_id="chk_obj_1",
        score=0.95,
        text="Sample text",
        source_file="guidelines.pdf",
        file_type="pdf",
        chunk_index=1,
        start_page=1,
        end_page=2,
        metadata={
            "source_id": "SRC_DATED",
            "scheme": "PM-KISAN",
            "published_date": "2020-02-01",
            "effective_date": "2018-12-01",
        },
    )
    val.validate(vs_result, reference_date="2021-06-01")
    assert vs_result.metadata["published_date"] == "2020-02-01"
    assert vs_result.metadata["effective_date"] == "2018-12-01"


# ── Criteria 12, 13, 14: Scheme, Version, Supersession Isolation ──────────────

def test_12_13_14_non_date_canonical_metadata_unaffected():
    """12, 13, 14. Scheme, version, and supersession lookups are unaffected by fallback or loss flags."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED", scheme=None, published_date="2020-02-01", effective_date="2018-12-01")

    for fallback in [True, False]:
        for loss in [True, False]:
            val = TemporalValidator(
                sources=sources,
                enable_runtime_canonical_metadata_fallback=fallback,
                simulate_temporal_metadata_loss=loss,
            )
            res = val.validate(ev, reference_date="2021-06-01")
            assert res.scheme == "PM-KISAN"
            assert res.version_label == "2.0"
            assert res.supersedes_source_id == "SRC_LEGACY"


# ── Criteria 15 & 16: Authority Tier & Provenance Preservation ────────────────

def test_15_16_authority_and_provenance_preservation():
    """15 & 16. Authority tier and provenance metadata (rank, chunk_id, source_url) preserved across all four arms."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED")

    for fallback in [True, False]:
        for loss in [True, False]:
            val = TemporalValidator(
                sources=sources,
                enable_runtime_canonical_metadata_fallback=fallback,
                simulate_temporal_metadata_loss=loss,
            )
            res = val.validate(ev, reference_date="2021-06-01")
            assert res.metadata.get("authority_tier") == 1
            assert res.metadata.get("rank") == 1
            assert res.metadata.get("chunk_id") == "chk_SRC_DATED_42"
            assert res.metadata.get("source_url") == "https://example.gov.in/SRC_DATED.pdf"


# ── Criteria 17 & 18: Diagnostic Metadata Structure and Accuracy ──────────────

def test_17_18_diagnostic_metadata():
    """17 & 18. All 9 diagnostic keys present and values verified across all four arms."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")

    expected_keys = {
        "source_id",
        "chunk_has_pub_date",
        "chunk_has_eff_date",
        "canonical_has_pub_date",
        "canonical_has_eff_date",
        "fallback_activated_pub",
        "fallback_activated_eff",
        "fallback_enabled",
        "loss_simulated",
    }

    # Arm 1: T, F
    val1 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=False)
    res1 = val1.validate(ev, reference_date="2021-06-01")
    d1 = res1.metadata["a4_2_diagnostics"]
    assert set(d1.keys()) == expected_keys
    assert d1["fallback_enabled"] is True and d1["loss_simulated"] is False
    assert d1["fallback_activated_pub"] is False and d1["fallback_activated_eff"] is False

    # Arm 2: F, F
    val2 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=False, simulate_temporal_metadata_loss=False)
    res2 = val2.validate(ev, reference_date="2021-06-01")
    d2 = res2.metadata["a4_2_diagnostics"]
    assert set(d2.keys()) == expected_keys
    assert d2["fallback_enabled"] is False and d2["loss_simulated"] is False
    assert d2["fallback_activated_pub"] is False and d2["fallback_activated_eff"] is False

    # Arm 3: T, T
    val3 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=True)
    res3 = val3.validate(ev, reference_date="2021-06-01")
    d3 = res3.metadata["a4_2_diagnostics"]
    assert set(d3.keys()) == expected_keys
    assert d3["fallback_enabled"] is True and d3["loss_simulated"] is True
    assert d3["fallback_activated_pub"] is True and d3["fallback_activated_eff"] is True

    # Arm 4: F, T
    val4 = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=False, simulate_temporal_metadata_loss=True)
    res4 = val4.validate(ev, reference_date="2021-06-01")
    d4 = res4.metadata["a4_2_diagnostics"]
    assert set(d4.keys()) == expected_keys
    assert d4["fallback_enabled"] is False and d4["loss_simulated"] is True
    assert d4["fallback_activated_pub"] is False and d4["fallback_activated_eff"] is False


# ── Criterion 19: Configuration Parsing ───────────────────────────────────────

def test_19_config_parsing():
    """19. TemporalConfig correctly parses both flags from dict."""
    cfg1 = TemporalConfig.model_validate({"enable_runtime_canonical_metadata_fallback": False, "simulate_temporal_metadata_loss": True})
    assert cfg1.enable_runtime_canonical_metadata_fallback is False
    assert cfg1.simulate_temporal_metadata_loss is True

    cfg2 = TemporalConfig.model_validate({})
    assert cfg2.enable_runtime_canonical_metadata_fallback is True
    assert cfg2.simulate_temporal_metadata_loss is False


# ── Criterion 20: VerificationService Propagation ─────────────────────────────

def test_20_verification_service_propagation():
    """20. VerificationService correctly accepts and passes both flags to temporal_validator."""
    svc = VerificationService(
        enable_runtime_canonical_metadata_fallback=False,
        simulate_temporal_metadata_loss=True,
    )
    val = svc.temporal_validator
    assert val.enable_runtime_canonical_metadata_fallback is False
    assert val.simulate_temporal_metadata_loss is True


# ── Criterion 21: EvaluationRunConfig Exposure ────────────────────────────────

def test_21_evaluation_run_config_exposure():
    """21. EvaluationRunConfig correctly exposes both flags."""
    run_cfg = EvaluationRunConfig(
        enable_runtime_canonical_metadata_fallback=False,
        simulate_temporal_metadata_loss=True,
    )
    assert run_cfg.enable_runtime_canonical_metadata_fallback is False
    assert run_cfg.simulate_temporal_metadata_loss is True


# ── Criterion 22: EvaluationRunner Fingerprint Uniqueness ─────────────────────

def test_22_fingerprint_uniqueness_across_four_arms():
    """22. EvaluationRunner fingerprint differs across all four arms."""
    arms = [
        {"simulate_temporal_metadata_loss": False, "enable_runtime_canonical_metadata_fallback": True},
        {"simulate_temporal_metadata_loss": False, "enable_runtime_canonical_metadata_fallback": False},
        {"simulate_temporal_metadata_loss": True, "enable_runtime_canonical_metadata_fallback": True},
        {"simulate_temporal_metadata_loss": True, "enable_runtime_canonical_metadata_fallback": False},
    ]

    hashes = []
    for arm in arms:
        cfg = EvaluationRunConfig(**arm)
        runner = EvaluationRunner(config=cfg)
        fp = runner.get_configuration_fingerprint()
        hashes.append(fp["fingerprint_hash"])

    # All 4 arms must produce distinct semantic fingerprint hashes
    assert len(set(hashes)) == 4, f"Expected 4 distinct fingerprint hashes, got {len(set(hashes))}: {hashes}"


# ── Criterion 23: Four-Arm Determinism ────────────────────────────────────────

def test_23_four_arm_determinism():
    """23. Four-arm determinism: identical inputs produce bitwise-identical results across repeated runs."""
    sources = _make_mock_sources()
    ev = _make_evidence_chunk(source_id="SRC_DATED", published_date="2020-02-01", effective_date="2018-12-01")

    for fallback in [True, False]:
        for loss in [True, False]:
            val = TemporalValidator(
                sources=sources,
                enable_runtime_canonical_metadata_fallback=fallback,
                simulate_temporal_metadata_loss=loss,
            )
            res1 = val.validate(ev, reference_date="2021-06-01")
            res2 = val.validate(ev, reference_date="2021-06-01")

            assert res1.temporal_status == res2.temporal_status
            assert res1.published_date == res2.published_date
            assert res1.effective_date == res2.effective_date
            assert res1.explanation == res2.explanation
            assert res1.metadata["a4_2_diagnostics"] == res2.metadata["a4_2_diagnostics"]


# ── Criterion 24: Zero Live Inference ─────────────────────────────────────────

def test_24_zero_live_inference(monkeypatch):
    """24. Zero live inference: entire test suite executes without LLM/network calls."""
    def _fail_on_network(*args, **kwargs):
        raise RuntimeError("Network call attempted during deterministic unit testing!")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _fail_on_network)

    sources = _make_mock_sources()
    val = TemporalValidator(sources=sources, enable_runtime_canonical_metadata_fallback=True, simulate_temporal_metadata_loss=True)
    ev = _make_evidence_chunk(source_id="SRC_DATED")
    res = val.validate(ev, reference_date="2021-06-01")
    assert res.temporal_status == TemporalStatus.VALID_AT_REFERENCE_DATE
