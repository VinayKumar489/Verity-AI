"""
verity/db/models/provenance.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for evidence provenance and source integrity records.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Date, DateTime, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.evidence import EvidenceRecord


class ProvenanceRecord(Base):
    """
    Represents provenance metadata and verification audit logs for an evidence passage.

    Tracks cryptographic checksums, official authority tiers, publication/effective dates,
    and temporal freshness validation results.
    """
    __tablename__ = "provenance_records"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the provenance record.",
    )
    evidence_record_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("evidence_records.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="Foreign key to the associated evidence record.",
    )
    source_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
        doc="Identifier of the source document or official publication.",
    )
    original_url: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Canonical official web address where the source document was published.",
    )
    content_sha256: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        doc="Cryptographic SHA-256 hash of the retrieved document content.",
    )
    retrieved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Timestamp when the source document or passage was retrieved.",
    )
    downloaded_date: Mapped[Optional[date]] = mapped_column(
        Date,
        nullable=True,
        doc="Calendar date when document was ingested or downloaded.",
    )
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Official document publication or gazette date.",
    )
    effective_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Effective date of the policy, rule, or circular.",
    )
    authority_tier: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        doc="Assigned official authority tier (e.g. 1=Apex Official, 2=Subordinate, 3=Secondary).",
    )
    integrity_status: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        doc="Content hash validation status (e.g., 'VERIFIED', 'MISMATCH', 'UNKNOWN').",
    )
    provenance_status: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        doc="Source provenance validation assessment (e.g., 'VALID', 'UNVERIFIED', 'INSUFFICIENT').",
    )
    freshness_status: Mapped[Optional[str]] = mapped_column(
        String(32),
        nullable=True,
        doc="Temporal freshness assessment (e.g., 'CURRENT', 'OUTDATED', 'SUPERSEDED').",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when this provenance record was created.",
    )

    # Relationships
    evidence_record: Mapped["EvidenceRecord"] = relationship(
        back_populates="provenance_records",
        doc="Parent evidence record linked to this provenance audit.",
    )

    def __repr__(self) -> str:
        return (
            f"<ProvenanceRecord(id={self.id}, evidence_record_id={self.evidence_record_id}, "
            f"source_id={self.source_id!r}, provenance_status={self.provenance_status!r})>"
        )
