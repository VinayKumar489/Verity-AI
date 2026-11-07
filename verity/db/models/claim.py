"""
verity/db/models/claim.py
~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for individual claims extracted from an answer.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.evidence import EvidenceRecord
    from verity.db.models.signal import VerificationSignal
    from verity.db.models.verification import VerificationRun


class ClaimRecord(Base):
    """
    Represents an atomic factual statement extracted from the input answer text.

    Pairs the claim with its classification, retrieved evidence, and verification signals.
    """
    __tablename__ = "claims"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the claim record.",
    )
    verification_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("verification_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="Foreign key to the parent verification session.",
    )
    claim_identifier: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        doc="Pipeline-assigned claim identifier string (e.g. 'claim-001').",
    )
    claim_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        doc="Extracted natural language proposition text.",
    )
    claim_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        doc="Zero-based ordinal index indicating sequence in the original answer.",
    )
    claim_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="factual",
        doc="Syntactic or communicative claim type (e.g. 'factual', 'opinion', 'procedural').",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="VERIFIED",
        doc="Claim processing state (e.g. 'VERIFIED', 'NO_EVIDENCE_FOUND', 'STAGE_FAILED').",
    )
    classification_category: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        doc="C2 predicted semantic category (e.g. 'financial', 'eligibility', 'governance').",
    )
    classification_confidence: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Heuristic confidence score of the C2 classifier in [0.0, 1.0].",
    )
    classification_rationale: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Explanatory justification produced by the classification module.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when this claim record was persisted.",
    )

    # Relationships
    verification_run: Mapped["VerificationRun"] = relationship(
        back_populates="claims",
        doc="Parent verification execution run.",
    )
    evidence_records: Mapped[list["EvidenceRecord"]] = relationship(
        back_populates="claim",
        cascade="all, delete-orphan",
        order_by="EvidenceRecord.rank",
        doc="Retrieved and ranked evidence passages evaluating this claim.",
    )
    verification_signals: Mapped[list["VerificationSignal"]] = relationship(
        back_populates="claim",
        cascade="all, delete-orphan",
        doc="Independent verification module results (D1–D7) evaluating this claim.",
    )

    __table_args__ = (
        Index("ix_claims_verification_id_index", verification_id, claim_index),
    )

    def __repr__(self) -> str:
        snippet = self.claim_text[:40] + "..." if len(self.claim_text) > 40 else self.claim_text
        return (
            f"<ClaimRecord(id={self.id}, identifier={self.claim_identifier!r}, "
            f"category={self.classification_category!r}, text={snippet!r})>"
        )

