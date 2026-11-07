"""
verity/verification/nli.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
D1 – Natural Language Inference (NLI) Verification Module.

Evaluates the logical relationship between a factual claim (hypothesis) and an
official evidence passage (premise) using a pretrained sequence classification
model running locally on CPU.

Direction of Inference
----------------------
- Premise   : The retrieved official evidence passage (e.g. from an Indian government scheme document).
- Hypothesis: The factual claim extracted from an LLM-generated answer.

NLI Output Labels
-----------------
- ENTAILMENT    : The premise provides sufficient information to logically conclude the hypothesis is true.
- CONTRADICTION : The premise directly conflicts with the hypothesis (e.g. numbers, dates, rules).
- NEUTRAL       : The premise neither confirms nor refutes the hypothesis.

Design Principles
-----------------
- **CPU Execution**: Defaults to CPU execution with lightweight pretrained models
  (e.g. ``cross-encoder/nli-deberta-v3-small``), suitable for Windows x64.
- **Dynamic Label Mapping**: Inspects ``model.config.id2label`` to accurately align
  label indices regardless of model checkpoint training configurations.
- **Lazy Loading**: Weights and tokenizers are loaded on first use or injected for tests.
- **Probability Normalization**: Applies softmax over logits and validates that
  probabilities sum to 1.0 (within numerical tolerance). Catches non-finite outputs.
- **Complements C4/C5**: Accepts C5 ``RankedEvidence`` / ``RankedEvidenceSet``, C4 ``ClaimEvidenceMatch``,
  or raw string pairs while preserving provenance, IDs, and metadata without overwriting prior scores.

Public API
----------
  NLILabel                – Three-way NLI relationship enum (ENTAILMENT, CONTRADICTION, NEUTRAL).
  NLIResult               – Frozen dataclass with prediction, probabilities, and provenance.
  NLIVerifier             – NLI verification engine with lazy model loading and batch support.
  NLIError                – Base exception for NLI failures.
  NLIModelError           – Raised on model loading, weight resolution, or label mapping failures.
  NLIInferenceError       – Raised on forward-pass, tokenization, or NaN/Inf failures.
  NLIInputError           – Raised on empty or invalid premises/hypotheses.
  NLIConfigError          – Raised on invalid verifier configuration parameters.
  resolve_label_indices   – Helper to extract label mapping from model config.
  verify_nli              – Evaluate a single (premise, hypothesis) pair.
  verify_nli_batch        – Evaluate multiple pairs in batch.
  verify_evidence         – High-level bridge from C5/C4 evidence to NLI predictions.
  get_nli_verifier        – Process-level singleton factory.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from verity.schemas import NLIRelation, NLIResult as CanonicalNLIResult

if TYPE_CHECKING:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from verity.claims.extractor import ExtractedClaim
    from verity.claims.matcher import ClaimEvidenceMatch
    from verity.retrieval.ranker import RankedEvidence, RankedEvidenceSet
    from verity.schemas import Claim

logger = logging.getLogger(__name__)


# ── Labels ────────────────────────────────────────────────────────────────────

class NLILabel(str, Enum):
    """
    Standard three-way Natural Language Inference relationship.
    """

    ENTAILMENT = "ENTAILMENT"
    CONTRADICTION = "CONTRADICTION"
    NEUTRAL = "NEUTRAL"

    def to_nli_relation(self) -> NLIRelation:
        """Convert to canonical schema NLIRelation enum."""
        mapping = {
            NLILabel.ENTAILMENT: NLIRelation.ENTAIL,
            NLILabel.CONTRADICTION: NLIRelation.CONTRADICT,
            NLILabel.NEUTRAL: NLIRelation.NEUTRAL,
        }
        return mapping[self]


# ── Exceptions ────────────────────────────────────────────────────────────────

class NLIError(Exception):
    """Base exception for NLI verification failures."""


class NLIModelError(NLIError):
    """Raised when model loading, weight resolution, or label mapping fails."""


class NLIInferenceError(NLIError):
    """Raised when tokenization, forward pass, or output calculation fails."""


class NLIInputError(NLIError):
    """Raised when input premise/hypothesis is empty, invalid, or mismatched."""


class NLIConfigError(NLIError):
    """Raised when NLI configuration parameters are invalid."""


# ── Label Mapping Resolver ────────────────────────────────────────────────────

def resolve_label_indices(id2label: Mapping[int | str, str] | None) -> dict[NLILabel, int]:
    """
    Resolve model output indices corresponding to ENTAILMENT, CONTRADICTION, and NEUTRAL.

    HuggingFace NLI models have varying id2label conventions (e.g. MNLI vs. SNLI vs. CrossEncoder).
    This function dynamically detects label positions based on string content.

    Parameters
    ----------
    id2label : Mapping of class index (int or str) to label name.

    Returns
    -------
    dict[NLILabel, int]
        Mapping from NLILabel enum to logit index.

    Raises
    ------
    NLIModelError
        If id2label is missing or cannot be unambiguously mapped to all three NLI labels.
    """
    if not id2label:
        raise NLIModelError("Model configuration is missing 'id2label' mapping.")

    resolved: dict[NLILabel, int] = {}
    for raw_idx, label_str in id2label.items():
        try:
            idx = int(raw_idx)
        except (ValueError, TypeError):
            continue

        norm = str(label_str).strip().lower()
        if "entail" in norm:
            resolved[NLILabel.ENTAILMENT] = idx
        elif "contra" in norm:
            resolved[NLILabel.CONTRADICTION] = idx
        elif "neutr" in norm:
            resolved[NLILabel.NEUTRAL] = idx

    missing = [
        label.value
        for label in (NLILabel.ENTAILMENT, NLILabel.CONTRADICTION, NLILabel.NEUTRAL)
        if label not in resolved
    ]
    if missing:
        raise NLIModelError(
            f"Could not resolve NLI labels {missing} from model id2label mapping: {id2label}"
        )

    return resolved


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NLIResult:
    """
    Rich, immutable representation of an NLI verification outcome.

    Attributes
    ----------
    claim_id            : ID of the evaluated claim.
    evidence_id         : ID of the evidence passage.
    chunk_id            : ID of the underlying corpus chunk.
    premise             : Verbatim evidence text evaluated (from official government source).
    hypothesis          : Verbatim claim text evaluated.
    predicted_label     : Predicted NLILabel (ENTAILMENT, CONTRADICTION, NEUTRAL).
    entailment_score    : Softmax probability of entailment in [0.0, 1.0].
    contradiction_score : Softmax probability of contradiction in [0.0, 1.0].
    neutral_score       : Softmax probability of neutral in [0.0, 1.0].
    model_name          : Name or identifier of the NLI model.
    metadata            : Preserved provenance and pipeline metadata dictionary.
    """

    claim_id: str
    evidence_id: str
    chunk_id: str
    premise: str
    hypothesis: str
    predicted_label: NLILabel
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    model_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        """Confidence score corresponding to the predicted label."""
        if self.predicted_label == NLILabel.ENTAILMENT:
            return self.entailment_score
        elif self.predicted_label == NLILabel.CONTRADICTION:
            return self.contradiction_score
        elif self.predicted_label == NLILabel.NEUTRAL:
            return self.neutral_score
        return 0.0

    def to_canonical_schema(self) -> CanonicalNLIResult:
        """Convert to canonical verity.schemas.NLIResult model."""
        return CanonicalNLIResult(
            relation=self.predicted_label.to_nli_relation(),
            score=self.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "claim_id": self.claim_id,
            "evidence_id": self.evidence_id,
            "chunk_id": self.chunk_id,
            "premise": self.premise,
            "hypothesis": self.hypothesis,
            "predicted_label": self.predicted_label.value,
            "confidence": self.confidence,
            "entailment_score": self.entailment_score,
            "contradiction_score": self.contradiction_score,
            "neutral_score": self.neutral_score,
            "model_name": self.model_name,
            "metadata": dict(self.metadata),
        }


# ── NLI Verification Engine ───────────────────────────────────────────────────

class NLIVerifier:
    """
    NLI inference engine for evaluating factual claims against government evidence.

    Parameters
    ----------
    model_name : HuggingFace model identifier.
    batch_size : Number of pairs processed in a single forward pass.
    max_length : Maximum token length for premise + hypothesis pair.
    device     : PyTorch execution device ("cpu" by default).
    model      : Optional pre-loaded model instance (useful for testing/injection).
    tokenizer  : Optional pre-loaded tokenizer instance (useful for testing/injection).
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        device: str = "cpu",
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        if batch_size <= 0:
            raise NLIConfigError(f"batch_size must be positive, got {batch_size}")
        if max_length <= 0:
            raise NLIConfigError(f"max_length must be positive, got {max_length}")

        self.model_name = model_name or "cross-encoder/nli-deberta-v3-small"
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model = model
        self._tokenizer = tokenizer
        self._label_indices: dict[NLILabel, int] | None = None

        if self._model is not None:
            self._init_label_indices()

    # ── Lazy Model Loading ────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Load tokenizer and model on first call if not already initialized."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer  # local import
            try:
                logger.info("Loading NLI tokenizer for '%s'", self.model_name)
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except Exception as exc:
                raise NLIModelError(f"Failed to load tokenizer '{self.model_name}': {exc}") from exc

        if self._model is None:
            from transformers import AutoModelForSequenceClassification  # local import
            try:
                logger.info("Loading NLI model '%s' on device '%s'", self.model_name, self.device)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                self._model.to(self.device)
                self._model.eval()
            except Exception as exc:
                raise NLIModelError(f"Failed to load model '{self.model_name}': {exc}") from exc

        if self._label_indices is None:
            self._init_label_indices()

    def _init_label_indices(self) -> None:
        """Extract and validate label mapping from model config."""
        config = getattr(self._model, "config", None)
        id2label = getattr(config, "id2label", None)
        self._label_indices = resolve_label_indices(id2label)

    # ── Internal Inference ────────────────────────────────────────────────────

    def _predict_batch(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
    ) -> list[tuple[NLILabel, float, float, float]]:
        """
        Execute forward pass for aligned lists of premises and hypotheses.
        Returns list of (predicted_label, entail_score, contra_score, neutral_score).
        """
        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._label_indices is not None

        try:
            encoded = self._tokenizer(
                list(premises),
                list(hypotheses),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
        except Exception as exc:
            raise NLIInferenceError(f"Tokenization failed: {exc}") from exc

        # Move tensors to target device
        if hasattr(encoded, "to"):
            encoded = encoded.to(self.device)
        elif isinstance(encoded, dict):
            encoded = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in encoded.items()}

        import torch

        try:
            with torch.no_grad():
                outputs = self._model(**encoded)
                logits = getattr(outputs, "logits", outputs)
        except Exception as exc:
            raise NLIInferenceError(f"Model forward pass failed: {exc}") from exc

        if hasattr(logits, "isnan") and logits.isnan().any():
            raise NLIInferenceError("Non-finite (NaN) values encountered in model logits.")
        if hasattr(logits, "isinf") and logits.isinf().any():
            raise NLIInferenceError("Non-finite (Inf) values encountered in model logits.")

        probs_tensor = torch.softmax(logits, dim=-1)
        probs_array = probs_tensor.detach().cpu().numpy()

        results: list[tuple[NLILabel, float, float, float]] = []
        e_idx = self._label_indices[NLILabel.ENTAILMENT]
        c_idx = self._label_indices[NLILabel.CONTRADICTION]
        n_idx = self._label_indices[NLILabel.NEUTRAL]

        for row in probs_array:
            e_score = float(row[e_idx])
            c_score = float(row[c_idx])
            n_score = float(row[n_idx])

            if math.isnan(e_score) or math.isnan(c_score) or math.isnan(n_score):
                raise NLIInferenceError("Non-finite probability encountered after softmax.")

            total = e_score + c_score + n_score
            if total <= 0:
                raise NLIInferenceError("Sum of probabilities is zero or negative.")

            # Renormalize to guarantee sum exactly 1.0 within floating precision
            e_score = e_score / total
            c_score = c_score / total
            n_score = n_score / total

            scores = {
                NLILabel.ENTAILMENT: e_score,
                NLILabel.CONTRADICTION: c_score,
                NLILabel.NEUTRAL: n_score,
            }
            # Deterministic selection with priority order on ties: ENTAILMENT > CONTRADICTION > NEUTRAL
            predicted_label = max(
                (NLILabel.ENTAILMENT, NLILabel.CONTRADICTION, NLILabel.NEUTRAL),
                key=lambda lbl: scores[lbl],
            )
            results.append((predicted_label, e_score, c_score, n_score))

        return results

    # ── Public Verification APIs ──────────────────────────────────────────────

    def verify(
        self,
        premise: str,
        hypothesis: str,
        claim_id: str = "",
        evidence_id: str = "",
        chunk_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> NLIResult:
        """
        Evaluate NLI relationship for a single premise (evidence) and hypothesis (claim).

        Direction
        ---------
        premise    : Official government document text.
        hypothesis : Factual claim statement.

        Raises
        ------
        NLIInputError
            If premise or hypothesis is not a non-empty string.
        """
        if not isinstance(premise, str) or not premise.strip():
            raise NLIInputError(f"Premise must be a non-empty string, got: {premise!r}")
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise NLIInputError(f"Hypothesis must be a non-empty string, got: {hypothesis!r}")

        batch_results = self.verify_batch(
            pairs=[(premise, hypothesis)],
            claim_ids=[claim_id],
            evidence_ids=[evidence_id],
            chunk_ids=[chunk_id],
            metadatas=[metadata or {}],
        )
        return batch_results[0]

    def verify_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        claim_ids: Sequence[str] | None = None,
        evidence_ids: Sequence[str] | None = None,
        chunk_ids: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> list[NLIResult]:
        """
        Evaluate NLI relationship for multiple (premise, hypothesis) pairs in batches.

        Parameters
        ----------
        pairs        : Sequence of (premise, hypothesis) string tuples.
        claim_ids    : Optional sequence of claim identifiers.
        evidence_ids : Optional sequence of evidence identifiers.
        chunk_ids    : Optional sequence of chunk identifiers.
        metadatas    : Optional sequence of metadata dicts.

        Returns
        -------
        list[NLIResult]
            List of results matching input pair order.
        """
        if not pairs:
            return []

        n = len(pairs)
        c_ids = list(claim_ids) if claim_ids is not None else [""] * n
        e_ids = list(evidence_ids) if evidence_ids is not None else [""] * n
        k_ids = list(chunk_ids) if chunk_ids is not None else [""] * n
        m_datas = list(metadatas) if metadatas is not None else [{} for _ in range(n)]

        if len(c_ids) != n or len(e_ids) != n or len(k_ids) != n or len(m_datas) != n:
            raise NLIInputError(
                f"Metadata sequences must match the number of pairs ({n}). "
                f"Got claim_ids={len(c_ids)}, evidence_ids={len(e_ids)}, "
                f"chunk_ids={len(k_ids)}, metadatas={len(m_datas)}."
            )

        for i, (p, h) in enumerate(pairs):
            if not isinstance(p, str) or not p.strip():
                raise NLIInputError(f"Pair {i}: Premise must be a non-empty string, got: {p!r}")
            if not isinstance(h, str) or not h.strip():
                raise NLIInputError(f"Pair {i}: Hypothesis must be a non-empty string, got: {h!r}")

        all_results: list[NLIResult] = []

        for batch_start in range(0, n, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n)
            batch_pairs = pairs[batch_start:batch_end]
            premises = [p[0] for p in batch_pairs]
            hypotheses = [p[1] for p in batch_pairs]

            batch_preds = self._predict_batch(premises, hypotheses)

            for j, (lbl, pe, pc, pn) in enumerate(batch_preds):
                idx = batch_start + j
                all_results.append(
                    NLIResult(
                        claim_id=c_ids[idx],
                        evidence_id=e_ids[idx],
                        chunk_id=k_ids[idx],
                        premise=premises[j],
                        hypothesis=hypotheses[j],
                        predicted_label=lbl,
                        entailment_score=pe,
                        contradiction_score=pc,
                        neutral_score=pn,
                        model_name=self.model_name,
                        metadata=dict(m_datas[idx]),
                    )
                )

        return all_results

    def verify_evidence(
        self,
        claim: Any,
        evidence: Any,
    ) -> list[NLIResult]:
        """
        Evaluate NLI relationships between a claim and retrieved/ranked evidence passages.

        Accepts:
        - claim: Claim model, ExtractedClaim, or plain text string.
        - evidence: RankedEvidenceSet, RankedEvidence, ClaimEvidenceMatch, EvidencePassage,
          or sequences thereof.

        Direction
        ---------
        Premise    : Evidence passage text (official government document).
        Hypothesis : Claim text (statement being verified).
        """
        cid, ctext = _extract_claim_info(claim)
        if not ctext or not ctext.strip():
            raise NLIInputError(f"Claim text must be a non-empty string, got: {claim!r}")

        if evidence is None:
            raise NLIInputError("Evidence cannot be None.")

        # Extract list of evidence items
        if hasattr(evidence, "ranked_evidence"):  # RankedEvidenceSet
            items = list(evidence.ranked_evidence)
        elif isinstance(evidence, (list, tuple)):
            items = list(evidence)
        else:
            items = [evidence]

        if not items:
            return []

        pairs: list[tuple[str, str]] = []
        c_ids: list[str] = []
        e_ids: list[str] = []
        k_ids: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for item in items:
            text = (
                getattr(item, "evidence_text", None)
                or getattr(item, "text", None)
            )
            if not isinstance(text, str) or not text.strip():
                raise NLIInputError(f"Evidence item missing valid passage text: {item!r}")

            pairs.append((text, ctext))

            item_cid = cid or getattr(item, "claim_id", "")
            item_eid = getattr(item, "evidence_id", None) or getattr(item, "id", "")
            item_kid = getattr(item, "chunk_id", None) or ""

            # Preserve metadata and key ranking/provenance fields
            meta = dict(getattr(item, "metadata", {}))
            for key in (
                "rank",
                "ranking_score",
                "relationship",
                "similarity_score",
                "confidence",
                "source_id",
                "scheme",
                "doc_title",
                "source_url",
                "published_date",
                "effective_date",
                "version_label",
                "authority_tier",
                "start_page",
                "end_page",
                "source_file",
            ):
                val = getattr(item, key, None)
                if val is not None and key not in meta:
                    meta[key] = val

            c_ids.append(str(item_cid))
            e_ids.append(str(item_eid))
            k_ids.append(str(item_kid))
            metadatas.append(meta)

        return self.verify_batch(
            pairs=pairs,
            claim_ids=c_ids,
            evidence_ids=e_ids,
            chunk_ids=k_ids,
            metadatas=metadatas,
        )


# ── Claim Info Extractor Helper ───────────────────────────────────────────────

def _extract_claim_info(claim: Any) -> tuple[str, str]:
    """Helper to extract (claim_id, claim_text) from various claim representations."""
    if isinstance(claim, str):
        return ("", claim)

    text = getattr(claim, "claim_text", None) or getattr(claim, "text", None) or ""
    cid = getattr(claim, "claim_id", None) or getattr(claim, "id", None) or ""
    return (str(cid), str(text))


# ── Global Singleton & Convenience Functions ──────────────────────────────────

_DEFAULT_VERIFIER: NLIVerifier | None = None


def get_nli_verifier(
    model_name: str | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    device: str | None = None,
    reset: bool = False,
) -> NLIVerifier:
    """
    Return the singleton NLIVerifier instance configured from default settings.
    """
    global _DEFAULT_VERIFIER
    if reset or _DEFAULT_VERIFIER is None:
        from verity.config import get_settings
        cfg = get_settings().nli
        _DEFAULT_VERIFIER = NLIVerifier(
            model_name=model_name or cfg.model_name,
            batch_size=batch_size if batch_size is not None else cfg.batch_size,
            max_length=max_length if max_length is not None else cfg.max_length,
            device=device or cfg.device,
        )
    return _DEFAULT_VERIFIER


def verify_nli(
    premise: str,
    hypothesis: str,
    claim_id: str = "",
    evidence_id: str = "",
    chunk_id: str = "",
    metadata: dict[str, Any] | None = None,
    verifier: NLIVerifier | None = None,
) -> NLIResult:
    """
    Convenience function to evaluate NLI relationship for a single pair.
    """
    v = verifier or get_nli_verifier()
    return v.verify(
        premise=premise,
        hypothesis=hypothesis,
        claim_id=claim_id,
        evidence_id=evidence_id,
        chunk_id=chunk_id,
        metadata=metadata,
    )


def verify_nli_batch(
    pairs: Sequence[tuple[str, str]],
    claim_ids: Sequence[str] | None = None,
    evidence_ids: Sequence[str] | None = None,
    chunk_ids: Sequence[str] | None = None,
    metadatas: Sequence[dict[str, Any]] | None = None,
    verifier: NLIVerifier | None = None,
) -> list[NLIResult]:
    """
    Convenience function to evaluate NLI relationship for multiple pairs in batch.
    """
    v = verifier or get_nli_verifier()
    return v.verify_batch(
        pairs=pairs,
        claim_ids=claim_ids,
        evidence_ids=evidence_ids,
        chunk_ids=chunk_ids,
        metadatas=metadatas,
    )


def verify_evidence(
    claim: Any,
    evidence: Any,
    verifier: NLIVerifier | None = None,
) -> list[NLIResult]:
    """
    Convenience function to evaluate NLI relationship between a claim and evidence.
    """
    v = verifier or get_nli_verifier()
    return v.verify_evidence(claim=claim, evidence=evidence)
