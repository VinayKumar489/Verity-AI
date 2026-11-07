"""
tests/test_nli.py
~~~~~~~~~~~~~~~~~
Unit and integration tests for verity/verification/nli.py (D1 NLI Module).

All core tests mock the underlying tokenizer and model to run 100% offline,
deterministically, and in milliseconds. An optional integration test runs
with the live HuggingFace model only when RUN_INTEGRATION=1 is set.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
import torch

from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
from verity.schemas import Claim, NLIRelation
from verity.verification.nli import (
    NLIConfigError,
    NLIError,
    NLIInferenceError,
    NLIInputError,
    NLILabel,
    NLIModelError,
    NLIResult,
    NLIVerifier,
    get_nli_verifier,
    resolve_label_indices,
    verify_evidence,
    verify_nli,
    verify_nli_batch,
)


# ── Test Helpers & Mocks ──────────────────────────────────────────────────────

class MockTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        premises: list[str],
        hypotheses: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "premises": premises,
                "hypotheses": hypotheses,
                "padding": padding,
                "truncation": truncation,
                "max_length": max_length,
            }
        )
        n = len(premises)
        return {
            "input_ids": torch.zeros((n, 8), dtype=torch.long),
            "attention_mask": torch.ones((n, 8), dtype=torch.long),
        }


class MockModelConfig:
    def __init__(self, id2label: dict | None = None) -> None:
        self.id2label = id2label or {0: "contradiction", 1: "neutral", 2: "entailment"}


class MockModel:
    def __init__(
        self,
        logits: torch.Tensor | list[torch.Tensor] | None = None,
        id2label: dict | None = None,
    ) -> None:
        self.config = MockModelConfig(id2label)
        self.device = "cpu"
        self._logits = logits
        self._call_count = 0
        self.calls: list[dict] = []

    def to(self, device: str) -> "MockModel":
        self.device = device
        return self

    def eval(self) -> "MockModel":
        return self

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._logits is not None:
            if isinstance(self._logits, list):
                res = self._logits[self._call_count]
                self._call_count += 1
                return res
            return self._logits

        input_ids = kwargs.get("input_ids")
        n = input_ids.shape[0] if input_ids is not None else 1
        # Default: high entailment [contra, neutral, entail] = [-2.0, -1.0, 5.0]
        return torch.tensor([[-2.0, -1.0, 5.0]] * n)


def _make_verifier(
    logits: torch.Tensor | list[torch.Tensor] | None = None,
    id2label: dict | None = None,
    batch_size: int = 16,
    max_length: int = 512,
    device: str = "cpu",
) -> tuple[NLIVerifier, MockModel, MockTokenizer]:
    model = MockModel(logits=logits, id2label=id2label)
    tokenizer = MockTokenizer()
    verifier = NLIVerifier(
        model_name="test-model",
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        model=model,
        tokenizer=tokenizer,
    )
    return verifier, model, tokenizer


# ── Test Suite ────────────────────────────────────────────────────────────────

class TestNLILabelAndSchemas:
    def test_nli_label_values(self):
        assert NLILabel.ENTAILMENT.value == "ENTAILMENT"
        assert NLILabel.CONTRADICTION.value == "CONTRADICTION"
        assert NLILabel.NEUTRAL.value == "NEUTRAL"

    def test_label_to_nli_relation_mapping(self):
        assert NLILabel.ENTAILMENT.to_nli_relation() == NLIRelation.ENTAIL
        assert NLILabel.CONTRADICTION.to_nli_relation() == NLIRelation.CONTRADICT
        assert NLILabel.NEUTRAL.to_nli_relation() == NLIRelation.NEUTRAL

    def test_nli_result_dataclass_and_confidence(self):
        res = NLIResult(
            claim_id="c1",
            evidence_id="e1",
            chunk_id="chk1",
            premise="Under PM-KISAN, eligible farmers get Rs. 6000.",
            hypothesis="PM-KISAN provides Rs. 6000 per year.",
            predicted_label=NLILabel.ENTAILMENT,
            entailment_score=0.95,
            contradiction_score=0.02,
            neutral_score=0.03,
            model_name="test-model",
            metadata={"source": "pmkisan.gov.in"},
        )
        assert res.confidence == 0.95
        assert res.metadata["source"] == "pmkisan.gov.in"

        # Canonical schema conversion
        canonical = res.to_canonical_schema()
        assert canonical.relation == NLIRelation.ENTAIL
        assert math.isclose(canonical.score, 0.95)

        # Dictionary serialization
        d = res.to_dict()
        assert d["claim_id"] == "c1"
        assert d["predicted_label"] == "ENTAILMENT"
        assert d["confidence"] == 0.95

    def test_nli_result_confidence_for_each_label(self):
        res_c = NLIResult(
            claim_id="c2",
            evidence_id="e2",
            chunk_id="chk2",
            premise="Income taxpayers are excluded.",
            hypothesis="Income taxpayers are eligible.",
            predicted_label=NLILabel.CONTRADICTION,
            entailment_score=0.01,
            contradiction_score=0.92,
            neutral_score=0.07,
        )
        assert res_c.confidence == 0.92
        assert res_c.to_canonical_schema().relation == NLIRelation.CONTRADICT

        res_n = NLIResult(
            claim_id="c3",
            evidence_id="e3",
            chunk_id="chk3",
            premise="The meeting was held on Tuesday.",
            hypothesis="The scheme was launched in 2019.",
            predicted_label=NLILabel.NEUTRAL,
            entailment_score=0.1,
            contradiction_score=0.1,
            neutral_score=0.8,
        )
        assert res_n.confidence == 0.8
        assert res_n.to_canonical_schema().relation == NLIRelation.NEUTRAL


class TestLabelIndexResolution:
    def test_standard_mnli_format(self):
        # 0: contradiction, 1: neutral, 2: entailment
        id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
        mapping = resolve_label_indices(id2label)
        assert mapping[NLILabel.CONTRADICTION] == 0
        assert mapping[NLILabel.NEUTRAL] == 1
        assert mapping[NLILabel.ENTAILMENT] == 2

    def test_alternative_snli_format(self):
        # 0: entailment, 1: neutral, 2: contradiction
        id2label = {"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}
        mapping = resolve_label_indices(id2label)
        assert mapping[NLILabel.ENTAILMENT] == 0
        assert mapping[NLILabel.NEUTRAL] == 1
        assert mapping[NLILabel.CONTRADICTION] == 2

    def test_custom_label_strings(self):
        id2label = {10: "LABEL_ENTAILS", 20: "contradicts_claim", 30: "neither_neutral"}
        mapping = resolve_label_indices(id2label)
        assert mapping[NLILabel.ENTAILMENT] == 10
        assert mapping[NLILabel.CONTRADICTION] == 20
        assert mapping[NLILabel.NEUTRAL] == 30

    def test_missing_id2label_raises(self):
        with pytest.raises(NLIModelError, match="missing 'id2label'"):
            resolve_label_indices(None)

    def test_unrecognizable_labels_raises(self):
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with pytest.raises(NLIModelError, match="Could not resolve NLI labels"):
            resolve_label_indices(id2label)


class TestNLIInferencePredictions:
    def test_entailment_prediction(self):
        # [contra, neutral, entail] = [-3.0, 0.0, 5.0] -> high entailment
        logits = torch.tensor([[-3.0, 0.0, 5.0]])
        verifier, _, _ = _make_verifier(logits=logits)
        res = verifier.verify(
            premise="Eligible farmers receive financial benefit of Rs. 6,000 per year.",
            hypothesis="Eligible farmers receive Rs. 6,000 annually.",
        )
        assert res.predicted_label == NLILabel.ENTAILMENT
        assert res.entailment_score > 0.95
        assert res.contradiction_score < 0.05
        assert math.isclose(res.entailment_score + res.contradiction_score + res.neutral_score, 1.0, rel_tol=1e-5)

    def test_contradiction_prediction(self):
        # [contra, neutral, entail] = [6.0, 0.0, -3.0] -> high contradiction
        logits = torch.tensor([[6.0, 0.0, -3.0]])
        verifier, _, _ = _make_verifier(logits=logits)
        res = verifier.verify(
            premise="The scheme is strictly limited to small and marginal farmers.",
            hypothesis="Large commercial corporate farms are eligible for the scheme.",
        )
        assert res.predicted_label == NLILabel.CONTRADICTION
        assert res.contradiction_score > 0.95
        assert res.entailment_score < 0.05

    def test_neutral_prediction(self):
        # [contra, neutral, entail] = [-2.0, 4.0, -1.0] -> high neutral
        logits = torch.tensor([[-2.0, 4.0, -1.0]])
        verifier, _, _ = _make_verifier(logits=logits)
        res = verifier.verify(
            premise="The scheme guidelines were released by the Ministry of Agriculture.",
            hypothesis="The scheme budget for next year will be increased by 20 percent.",
        )
        assert res.predicted_label == NLILabel.NEUTRAL
        assert res.neutral_score > 0.90

    def test_premise_hypothesis_direction(self):
        """
        Direction test:
        Premise must be the evidence passage (first argument),
        Hypothesis must be the factual claim (second argument).
        """
        logits = torch.tensor([[0.0, 0.0, 3.0]])
        verifier, _, tokenizer = _make_verifier(logits=logits)
        premise_text = "Official Guideline: ₹6,000 paid in 3 equal installments."
        hypothesis_text = "The payment is made in three installments."

        res = verifier.verify(premise=premise_text, hypothesis=hypothesis_text)
        assert res.premise == premise_text
        assert res.hypothesis == hypothesis_text

        # Verify tokenizer received premises as first argument, hypotheses as second
        call_args = tokenizer.calls[0]
        assert call_args["premises"] == [premise_text]
        assert call_args["hypotheses"] == [hypothesis_text]

    def test_probabilities_sum_to_one(self):
        # Mixed logits
        logits = torch.tensor([[1.2, 0.5, 2.1]])
        verifier, _, _ = _make_verifier(logits=logits)
        res = verifier.verify(premise="Some evidence", hypothesis="Some claim")
        prob_sum = res.entailment_score + res.contradiction_score + res.neutral_score
        assert math.isclose(prob_sum, 1.0, abs_tol=1e-6)
        assert 0.0 <= res.entailment_score <= 1.0
        assert 0.0 <= res.contradiction_score <= 1.0
        assert 0.0 <= res.neutral_score <= 1.0


class TestBatchingAndOrderPreservation:
    def test_batch_inference_and_order(self):
        # 4 items with batch_size=2 -> 2 batches
        # Batch 1: [contra, neutral, entail] -> Item 0 entailment, Item 1 contradiction
        # Batch 2: Item 2 neutral, Item 3 entailment
        logits_b1 = torch.tensor([[-2.0, 0.0, 4.0], [5.0, 0.0, -2.0]])
        logits_b2 = torch.tensor([[0.0, 5.0, -1.0], [-1.0, 0.0, 3.0]])

        verifier, _, tokenizer = _make_verifier(
            logits=[logits_b1, logits_b2],
            batch_size=2,
        )

        pairs = [
            ("Premise 0", "Hypothesis 0"),
            ("Premise 1", "Hypothesis 1"),
            ("Premise 2", "Hypothesis 2"),
            ("Premise 3", "Hypothesis 3"),
        ]
        claim_ids = ["c0", "c1", "c2", "c3"]
        evidence_ids = ["e0", "e1", "e2", "e3"]
        chunk_ids = ["k0", "k1", "k2", "k3"]
        metadatas = [{"idx": 0}, {"idx": 1}, {"idx": 2}, {"idx": 3}]

        results = verifier.verify_batch(
            pairs=pairs,
            claim_ids=claim_ids,
            evidence_ids=evidence_ids,
            chunk_ids=chunk_ids,
            metadatas=metadatas,
        )

        assert len(results) == 4
        assert [r.claim_id for r in results] == ["c0", "c1", "c2", "c3"]
        assert [r.evidence_id for r in results] == ["e0", "e1", "e2", "e3"]
        assert [r.chunk_id for r in results] == ["k0", "k1", "k2", "k3"]
        assert [r.metadata["idx"] for r in results] == [0, 1, 2, 3]

        assert results[0].predicted_label == NLILabel.ENTAILMENT
        assert results[1].predicted_label == NLILabel.CONTRADICTION
        assert results[2].predicted_label == NLILabel.NEUTRAL
        assert results[3].predicted_label == NLILabel.ENTAILMENT

        assert len(tokenizer.calls) == 2
        assert tokenizer.calls[0]["premises"] == ["Premise 0", "Premise 1"]
        assert tokenizer.calls[1]["premises"] == ["Premise 2", "Premise 3"]

    def test_empty_batch_returns_empty_list(self):
        verifier, _, _ = _make_verifier()
        assert verifier.verify_batch([]) == []


class TestInputValidationAndErrors:
    def test_empty_premise_raises_input_error(self):
        verifier, _, _ = _make_verifier()
        with pytest.raises(NLIInputError, match="Premise must be a non-empty string"):
            verifier.verify(premise="   ", hypothesis="Some claim")

    def test_empty_hypothesis_raises_input_error(self):
        verifier, _, _ = _make_verifier()
        with pytest.raises(NLIInputError, match="Hypothesis must be a non-empty string"):
            verifier.verify(premise="Some evidence", hypothesis="")

    def test_non_string_inputs_raise_input_error(self):
        verifier, _, _ = _make_verifier()
        with pytest.raises(NLIInputError):
            verifier.verify(premise=None, hypothesis="claim")  # type: ignore[arg-type]
        with pytest.raises(NLIInputError):
            verifier.verify(premise="evidence", hypothesis=123)  # type: ignore[arg-type]

    def test_mismatched_metadata_lengths_raise_input_error(self):
        verifier, _, _ = _make_verifier()
        pairs = [("P1", "H1"), ("P2", "H2")]
        with pytest.raises(NLIInputError, match="Metadata sequences must match"):
            verifier.verify_batch(pairs=pairs, claim_ids=["c1"])  # only 1 claim id for 2 pairs

    def test_nan_logits_raises_inference_error(self):
        logits = torch.tensor([[float("nan"), 0.0, 1.0]])
        verifier, _, _ = _make_verifier(logits=logits)
        with pytest.raises(NLIInferenceError, match="Non-finite.*NaN"):
            verifier.verify(premise="evidence", hypothesis="claim")

    def test_inf_logits_raises_inference_error(self):
        logits = torch.tensor([[float("inf"), 0.0, 1.0]])
        verifier, _, _ = _make_verifier(logits=logits)
        with pytest.raises(NLIInferenceError, match="Non-finite.*Inf"):
            verifier.verify(premise="evidence", hypothesis="claim")

    def test_config_validation(self):
        with pytest.raises(NLIConfigError, match="batch_size must be positive"):
            NLIVerifier(batch_size=0)
        with pytest.raises(NLIConfigError, match="max_length must be positive"):
            NLIVerifier(max_length=-1)

    def test_truncation_passed_to_tokenizer(self):
        verifier, _, tokenizer = _make_verifier(max_length=256)
        verifier.verify(premise="Long evidence text " * 50, hypothesis="Claim text")
        assert tokenizer.calls[0]["truncation"] is True
        assert tokenizer.calls[0]["max_length"] == 256


class TestLazyLoadingAndModelFailures:
    @patch("transformers.AutoTokenizer.from_pretrained")
    @patch("transformers.AutoModelForSequenceClassification.from_pretrained")
    def test_lazy_loading_occurs_on_first_verify(self, mock_model_cls, mock_tokenizer_cls):
        mock_tok = MockTokenizer()
        mock_mod = MockModel()
        mock_tokenizer_cls.return_value = mock_tok
        mock_model_cls.return_value = mock_mod

        verifier = NLIVerifier(model_name="custom/nli-model")
        assert verifier._model is None
        assert verifier._tokenizer is None

        # Verify triggers loading
        verifier.verify(premise="Some evidence", hypothesis="Some claim")
        assert verifier._model is not None
        assert verifier._tokenizer is not None
        mock_tokenizer_cls.assert_called_once_with("custom/nli-model")
        mock_model_cls.assert_called_once_with("custom/nli-model")

    @patch("transformers.AutoTokenizer.from_pretrained", side_effect=RuntimeError("Download failed"))
    def test_tokenizer_load_failure_raises_model_error(self, _):
        verifier = NLIVerifier()
        with pytest.raises(NLIModelError, match="Failed to load tokenizer"):
            verifier.verify(premise="evidence", hypothesis="claim")

    @patch("transformers.AutoTokenizer.from_pretrained", return_value=MockTokenizer())
    @patch("transformers.AutoModelForSequenceClassification.from_pretrained", side_effect=RuntimeError("Weights corrupted"))
    def test_model_load_failure_raises_model_error(self, _, __):
        verifier = NLIVerifier()
        with pytest.raises(NLIModelError, match="Failed to load model"):
            verifier.verify(premise="evidence", hypothesis="claim")


class TestC5AndC4EvidenceIntegration:
    def test_verify_evidence_with_ranked_evidence(self):
        logits = torch.tensor([[-2.0, -1.0, 5.0]])
        verifier, _, _ = _make_verifier(logits=logits)

        claim = Claim(id="claim-101", text="Beneficiaries receive ₹6,000 annually.", source_answer_id="ans-1")
        evidence = RankedEvidence(
            claim_id="claim-101",
            evidence_id="ev-201",
            chunk_id="chunk-301",
            rank=1,
            ranking_score=0.92,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.88,
            confidence=0.95,
            ranking_reasons=["Direct financial amount match"],
            source_id="pmkisan-guidelines",
            scheme="PM-KISAN",
            doc_title="PM-KISAN Operational Guidelines",
            source_url="https://pmkisan.gov.in/docs.pdf",
            published_date="2020-01-01",
            effective_date="2019-02-01",
            version_label="v2.1",
            authority_tier=1,
            evidence_text="The scheme provides an annual financial benefit of ₹6,000.",
            metadata={"department": "Agriculture"},
        )

        results = verifier.verify_evidence(claim=claim, evidence=evidence)
        assert len(results) == 1
        res = results[0]
        assert res.claim_id == "claim-101"
        assert res.evidence_id == "ev-201"
        assert res.chunk_id == "chunk-301"
        assert res.premise == "The scheme provides an annual financial benefit of ₹6,000."
        assert res.hypothesis == "Beneficiaries receive ₹6,000 annually."
        assert res.predicted_label == NLILabel.ENTAILMENT

        # Provenance preservation in metadata
        assert res.metadata["rank"] == 1
        assert res.metadata["ranking_score"] == 0.92
        assert res.metadata["scheme"] == "PM-KISAN"
        assert res.metadata["doc_title"] == "PM-KISAN Operational Guidelines"
        assert res.metadata["department"] == "Agriculture"

    def test_verify_evidence_with_ranked_evidence_set(self):
        logits = torch.tensor([[-2.0, 0.0, 4.0], [4.0, 0.0, -2.0]])
        verifier, _, _ = _make_verifier(logits=logits, batch_size=5)

        claim = ExtractedClaim(
            claim_id="c-ext-1",
            claim_text="Land ownership is mandatory.",
            claim_index=0,
            original_answer="Land ownership is mandatory for PM-KISAN.",
            source_answer_id="ans-ext",
        )

        ev1 = RankedEvidence(
            claim_id="c-ext-1",
            evidence_id="e-1",
            chunk_id="chk-1",
            rank=1,
            ranking_score=0.9,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.85,
            confidence=0.9,
            evidence_text="Applicant must be a landholder farmer family.",
        )
        ev2 = RankedEvidence(
            claim_id="c-ext-1",
            evidence_id="e-2",
            chunk_id="chk-2",
            rank=2,
            ranking_score=0.8,
            relationship=MatchRelationship.CONTRADICTS,
            similarity_score=0.75,
            confidence=0.85,
            evidence_text="Tenants and sharecroppers without land are also considered.",
        )

        ev_set = RankedEvidenceSet(
            claim_id="c-ext-1",
            ranked_evidence=[ev1, ev2],
            supporting=[ev1],
            contradicting=[ev2],
        )

        results = verifier.verify_evidence(claim=claim, evidence=ev_set)
        assert len(results) == 2
        assert results[0].predicted_label == NLILabel.ENTAILMENT
        assert results[1].predicted_label == NLILabel.CONTRADICTION
        assert results[0].premise == ev1.evidence_text
        assert results[1].premise == ev2.evidence_text

    def test_verify_evidence_with_claim_evidence_match(self):
        logits = torch.tensor([[5.0, 0.0, -3.0]])
        verifier, _, _ = _make_verifier(logits=logits)

        match = ClaimEvidenceMatch(
            match_id="m-1",
            claim_id="c-match-1",
            evidence_id="e-match-1",
            chunk_id="chk-match-1",
            claim_text="All rural citizens are eligible.",
            evidence_text="Only farmers with cultivable land up to 2 hectares were eligible initially.",
            relationship=MatchRelationship.CONTRADICTS,
            confidence=0.92,
            rationale="Evidence specifies strict landholding condition.",
            source_id="pmkisan-old",
            scheme="PM-KISAN",
        )

        results = verifier.verify_evidence(claim="All rural citizens are eligible.", evidence=match)
        assert len(results) == 1
        res = results[0]
        assert res.predicted_label == NLILabel.CONTRADICTION
        assert res.evidence_id == "e-match-1"
        assert res.chunk_id == "chk-match-1"
        assert res.metadata["scheme"] == "PM-KISAN"

    def test_verify_evidence_invalid_inputs(self):
        verifier, _, _ = _make_verifier()
        with pytest.raises(NLIInputError, match="Claim text must be a non-empty string"):
            verifier.verify_evidence(claim="", evidence=[])

        with pytest.raises(NLIInputError, match="Evidence cannot be None"):
            verifier.verify_evidence(claim="Valid claim", evidence=None)


class TestSingletonAndTopLevelFunctions:
    def test_singleton_get_nli_verifier(self):
        v1 = get_nli_verifier(reset=True)
        v2 = get_nli_verifier()
        assert v1 is v2

    def test_verify_nli_functional_api(self):
        verifier, _, _ = _make_verifier()
        res = verify_nli(
            premise="Government subsidy is 50%.",
            hypothesis="Subsidy is 50 percent.",
            claim_id="c-func",
            evidence_id="e-func",
            verifier=verifier,
        )
        assert res.predicted_label == NLILabel.ENTAILMENT
        assert res.claim_id == "c-func"
        assert res.evidence_id == "e-func"

    def test_verify_nli_batch_functional_api(self):
        verifier, _, _ = _make_verifier()
        results = verify_nli_batch(
            pairs=[("P1", "H1"), ("P2", "H2")],
            claim_ids=["c1", "c2"],
            verifier=verifier,
        )
        assert len(results) == 2
        assert results[0].claim_id == "c1"
        assert results[1].claim_id == "c2"

    def test_verify_evidence_functional_api(self):
        verifier, _, _ = _make_verifier()
        ev = RankedEvidence(
            claim_id="c1",
            evidence_id="e1",
            chunk_id="k1",
            rank=1,
            ranking_score=0.9,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.8,
            confidence=0.85,
            evidence_text="Evidence text.",
        )
        results = verify_evidence(claim="Claim text.", evidence=ev, verifier=verifier)
        assert len(results) == 1
        assert results[0].premise == "Evidence text."
        assert results[0].hypothesis == "Claim text."


# ── Optional Live Integration Test ────────────────────────────────────────────

@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Live NLI model download requires RUN_INTEGRATION=1",
)
class TestLiveNLIIntegration:  # pragma: no cover
    def test_real_nli_model_execution(self):
        verifier = NLIVerifier(
            model_name="cross-encoder/nli-deberta-v3-small",
            batch_size=2,
            device="cpu",
        )
        res = verifier.verify(
            premise="The PM-KISAN scheme gives Rs 6,000 per year to eligible farmers.",
            hypothesis="Eligible farmers receive financial support under PM-KISAN.",
        )
        assert res.predicted_label == NLILabel.ENTAILMENT
        assert res.confidence > 0.5
