"""
verity/db/models/signal.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for verification signals (D1–D7).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, JSON, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.claim import ClaimRecord


class VerificationSignal(Base):
    """
    Represents an atomic verification assessment output produced by a specific verification
    module (e.g., NLI, CONSISTENCY, TEMPORAL, CONTRADICTION, SOURCE_RELIABILITY, PROVENANCE, SYNTHESIS).

    Preserves granular diagnostic features and structured evaluation payloads.
    """
    __tablename__ = "verification_signals"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the verification signal record.",
    )
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("claims.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="Foreign key to the claim evaluated by this signal.",
    )
    signal_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        doc="Identifier of the producing module (e.g., 'NLI', 'CONSISTENCY', 'TEMPORAL', 'SYNTHESIS').",
    )
    signal_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="SUCCESS",
        doc="Module execution status (e.g., 'SUCCESS', 'SKIPPED', 'FAILED', 'NOT_APPLICABLE').",
    )
    confidence: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Normalized heuristic confidence score for the signal in [0.0, 1.0].",
    )
    details: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=True,
        doc="Structured module-specific diagnostic payload (e.g., extracted facts, dates, scores).",
    )
    explanation: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Human-readable rationale or diagnostic message summarizing the signal outcome.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when this signal record was persisted.",
    )

    # Relationships
    claim: Mapped["ClaimRecord"] = relationship(
        back_populates="verification_signals",
        doc="Claim record evaluated by this verification signal.",
    )

    __table_args__ = (
        Index("ix_verification_signals_claim_signal", claim_id, signal_name),
    )

    def __repr__(self) -> str:
        return (
            f"<VerificationSignal(id={self.id}, claim_id={self.claim_id}, "
            f"signal_name={self.signal_name!r}, status={self.signal_status!r}, confidence={self.confidence})>"
        )
