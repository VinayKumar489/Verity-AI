"""
verity/db/models/verification.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for verification runs.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Date, DateTime, Float, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.claim import ClaimRecord
    from verity.db.models.external_search import ExternalSearchLog


class VerificationRun(Base):
    """
    Represents an end-to-end claim verification execution session over an LLM answer.

    Tracks execution state, request parameters, processing latency, and overall outcome.
    """
    __tablename__ = "verification_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the verification execution.",
    )
    request_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        unique=True,
        index=True,
        doc="Client or API gateway request tracking identifier.",
    )
    source_answer_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        nullable=True,
        index=True,
        doc="Deterministic hash or caller-provided ID of the input answer text.",
    )
    query_scheme: Mapped[Optional[str]] = mapped_column(
        String(128),
        nullable=True,
        doc="Optional targeted government scheme name (e.g. 'PM-KISAN').",
    )
    reference_date: Mapped[Optional[date]] = mapped_column(
        Date,
        nullable=True,
        doc="Optional reference date for temporal policy validation (YYYY-MM-DD).",
    )
    input_answer: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        doc="Raw LLM-generated answer text submitted for verification.",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PROCESSING",
        index=True,
        doc="Session lifecycle status (e.g., 'PROCESSING', 'COMPLETED', 'FAILED').",
    )
    claims_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        doc="Total number of factual claims extracted and evaluated in this run.",
    )
    processing_time_ms: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        doc="Total pipeline processing wall-clock time in milliseconds.",
    )
    summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="High-level narrative synthesis of verification findings across claims.",
    )
    processing_error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Sanitized diagnostic error summary if the session encountered a failure.",
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when the verification workflow started.",
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Timestamp when the verification workflow concluded.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
        doc="Timestamp when this database record was created.",
    )

    # Relationships
    claims: Mapped[list["ClaimRecord"]] = relationship(
        back_populates="verification_run",
        cascade="all, delete-orphan",
        order_by="ClaimRecord.claim_index",
        doc="Ordered list of individual factual claims extracted from the answer.",
    )
    external_search_logs: Mapped[list["ExternalSearchLog"]] = relationship(
        back_populates="verification_run",
        cascade="all, delete-orphan",
        doc="Audit logs of external web search discovery fallback attempts.",
    )

    __table_args__ = (
        Index("ix_verification_runs_created_at_desc", created_at.desc()),
    )

    def __repr__(self) -> str:
        return (
            f"<VerificationRun(id={self.id}, request_id={self.request_id!r}, "
            f"status={self.status!r}, claims={self.claims_count})>"
        )

