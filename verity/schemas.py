"""
verity/schemas.py
~~~~~~~~~~~~~~~~~
Canonical Pydantic v2 data models for the entire Verity AI pipeline.

Five final verification labels
-------------------------------
Supported        – all checked claims are backed by authoritative evidence.
Refuted          – at least one claim is directly contradicted by evidence.
Insufficient     – too little evidence to reach a verdict.
Conflicting      – evidence sources give irreconcilably different information.
Outdated         – the claim was once true but the evidence is now superseded.

NLI only produces a *raw relation* (Entail / Contradict / Neutral).
The final Label is assigned by the Source+Temporal Validation stage.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl, field_validator


# ── 1. Final verification label ───────────────────────────────────────────────

class Label(str, Enum):
    """The five and only five verdicts Verity AI may output."""

    SUPPORTED = "Supported"
    REFUTED = "Refuted"
    INSUFFICIENT = "Insufficient"
    CONFLICTING = "Conflicting"
    OUTDATED = "Outdated"


# ── 2. NLI relation (raw output of the NLI stage — NOT a final label) ─────────

class NLIRelation(str, Enum):
    """
    Three-way output of the Natural Language Inference model.
    This relation is *never* shown to the end-user directly;
    it is an intermediate signal consumed by Source+Temporal Validation.
    """

    ENTAIL = "entail"
    CONTRADICT = "contradict"
    NEUTRAL = "neutral"


# ── 3. Claim ──────────────────────────────────────────────────────────────────

class Claim(BaseModel):
    """
    A single atomic factual assertion extracted from the LLM answer.

    Attributes
    ----------
    id:               Unique identifier (UUID by default).
    text:             The claim text in English.
    source_answer_id: ID of the LLM answer this claim was extracted from.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., min_length=5, description="Atomic factual claim text")
    source_answer_id: str = Field(..., description="ID of the originating LLM answer")

    model_config = {"frozen": True}


# ── 4. EvidencePassage ────────────────────────────────────────────────────────

class EvidencePassage(BaseModel):
    """
    A retrieved text passage that may support or refute a claim.

    Retrieval scores
    ----------------
    retrieval_score : Raw BM25 / dense hybrid score (pre-rerank).
    rerank_score    : Score assigned by the cross-encoder reranker.

    Authority / temporal fields
    ---------------------------
    authority_score : 0.0–1.0; boosted for gov.in / nic.in domains.
    published_date  : When the document was first published.
    effective_date  : When the policy / scheme described became active.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., min_length=1, description="Raw passage text")
    doc_id: str = Field(..., description="Parent document identifier")
    doc_title: str = Field(default="", description="Human-readable document title")
    url: Optional[str] = Field(default=None, description="Canonical URL of the source")
    domain: Optional[str] = Field(default=None, description="Registered domain (e.g. 'nic.in')")
    page: Optional[int] = Field(default=None, ge=1, description="Page number inside the document")
    published_date: Optional[date] = Field(default=None, description="Document publication date")
    effective_date: Optional[date] = Field(default=None, description="Policy effective / gazette date")
    authority_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Domain authority signal")
    retrieval_score: float = Field(default=0.0, description="Pre-rerank hybrid retrieval score")
    rerank_score: float = Field(default=0.0, description="Cross-encoder rerank score")


# ── 5. NLIResult ─────────────────────────────────────────────────────────────

class NLIResult(BaseModel):
    """
    Raw output of the NLI model for one (claim, passage) pair.

    relation : Three-way label (entail / contradict / neutral).
    score    : Confidence probability in [0, 1].
    """

    relation: NLIRelation
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence in the relation")


# ── 6. ClaimVerdict ───────────────────────────────────────────────────────────

class ClaimVerdict(BaseModel):
    """
    Final verification outcome for a single claim, produced after
    Source + Temporal Validation has resolved the raw NLI signals.

    Attributes
    ----------
    claim          : The claim being judged.
    label          : One of the five final Label values.
    confidence     : Overall confidence in [0, 1].
    evidence       : Ranked evidence passages used to reach the verdict.
    reasoning      : Free-text explanation (English).
    temporal_flags : Any temporal issues detected (e.g. 'evidence pre-dates policy').
    """

    claim: Claim
    label: Label
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[EvidencePassage] = Field(default_factory=list)
    reasoning: str = Field(default="", description="Human-readable reasoning")
    temporal_flags: list[str] = Field(
        default_factory=list,
        description="Temporal issues found during validation",
    )


# ── 7. ProvenanceRecord ───────────────────────────────────────────────────────

class ProvenanceRecord(BaseModel):
    """
    Full provenance trail for a single claim verdict, persisted for auditing.

    exact_quote : The verbatim passage excerpt that most directly supports the verdict.
    """

    claim_id: str
    source: str = Field(..., description="Evidence retrieval source (e.g. 'rag', 'web_search')")
    document: str = Field(..., description="Document title or URL")
    passage_id: str
    exact_quote: str = Field(..., min_length=1, description="Verbatim excerpt from the evidence")
    verdict: Label
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── 8. VerificationReport ─────────────────────────────────────────────────────

class VerificationReport(BaseModel):
    """
    Top-level output artifact of one Verity AI pipeline run.

    run_id     : UUID for this verification run (for idempotency / logging).
    query      : The original user question submitted to the LLM.
    llm_answer : The raw LLM-generated answer being fact-checked.
    verdicts   : Per-claim verdicts (one per extracted claim).
    summary    : Overall human-readable summary of the run.
    """

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    query: str = Field(..., min_length=1)
    llm_answer: str = Field(..., min_length=1)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    summary: str = Field(default="", description="Overall verification summary")

    @field_validator("verdicts")
    @classmethod
    def at_least_one_verdict(cls, v: list[ClaimVerdict]) -> list[ClaimVerdict]:
        # Allow empty list during construction; full runs must populate this.
        return v
