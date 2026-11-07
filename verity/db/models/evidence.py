"""
verity/db/models/evidence.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for evidence passages supporting or refuting claims.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.claim import ClaimRecord
    from verity.db.models.provenance import ProvenanceRecord


class EvidenceRecord(Base):
    """
    Represents an evidence passage retrieved from local FAISS or external web discovery.

    Associated with a specific claim, containing ranking metrics, source attribution,
    and passage text.
    """
    __tablename__ = "evidence_records"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the evidence record.",
    )
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("claims.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="Foreign key to the claim this evidence evaluates.",
    )
    evidence_identifier: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        doc="Pipeline-assigned evidence identifier (e.g. 'ev-001').",
    )
    chunk_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        nullable=True,
        index=True,
        doc="Corpus or document chunk identifier.",
    )
    source_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
        doc="Source document identifier (e.g. 'pm-kisan-guidelines').",
    )
    source_title: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        doc="Title of the source document.",
    )
    source_url: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Canonical web URL or file origin path.",
    )
    scheme_name: Mapped[Optional[str]] = mapped_column(
        String(128),
        nullable=True,
        index=True,
        doc="Government scheme or policy domain name.",
    )
    rank: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        doc="Relevance rank within the claim's retrieved evidence set (1-based).",
    )
    page_number: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        doc="Starting page number in the source document.",
    )
    end_page: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        doc="Ending page number in the source document.",
    )
    similarity_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Dense embedding similarity score in [0.0, 1.0].",
    )
    composite_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Composite ranked score produced by C5 ranker.",
    )
    confidence: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Confidence score of the evidence match.",
    )
    relationship_type: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        doc="NLI / alignment label: 'SUPPORTS', 'CONTRADICTS', or 'NEUTRAL'.",
    )
    is_external: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        doc="True if discovered via external web search fallback; False if from local corpus.",
    )
    content_sha256: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        doc="Cryptographic SHA-256 hash of the evidence passage or source document.",
    )
    passage_quote: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        doc="Exact text excerpt extracted as evidence.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when this evidence record was persisted.",
    )

    # Relationships
    claim: Mapped["ClaimRecord"] = relationship(
        back_populates="evidence_records",
        doc="Claim record evaluated by this evidence.",
    )
    provenance_records: Mapped[list["ProvenanceRecord"]] = relationship(
        back_populates="evidence_record",
        cascade="all, delete-orphan",
        doc="Provenance and freshness audit records for this evidence passage.",
    )

    __table_args__ = (
        Index("ix_evidence_records_claim_rank", claim_id, rank),
    )

    def __repr__(self) -> str:
        return (
            f"<EvidenceRecord(id={self.id}, claim_id={self.claim_id}, "
            f"source_id={self.source_id!r}, rank={self.rank}, external={self.is_external})>"
        )
