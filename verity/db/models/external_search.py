"""
verity/db/models/external_search.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x ORM model for external search audit logs.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, JSON, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from verity.db.base import Base

if TYPE_CHECKING:
    from verity.db.models.verification import VerificationRun


class ExternalSearchLog(Base):
    """
    Audit log of external web search discovery fallback invocations (e.g., Tavily Search).

    Records search queries, trigger rationale, discovery counts, acquired document stats,
    and provider metadata.
    """
    __tablename__ = "external_search_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
        doc="Unique primary key identifier for the external search log entry.",
    )
    verification_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("verification_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        doc="Foreign key to the parent verification session.",
    )
    claim_identifier: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        doc="Identifier of the specific claim that triggered discovery (if applicable).",
    )
    query_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        doc="Search query formulated and dispatched to the external search provider.",
    )
    provider: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="tavily",
        doc="External search API provider identifier (e.g., 'tavily').",
    )
    search_triggered: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        doc="Indicates whether external search was actively executed or skipped.",
    )
    trigger_reason: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        doc="Heuristic explanation of why external search was invoked (e.g. 'insufficient_local_evidence').",
    )
    candidates_discovered: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        doc="Total count of candidate URLs returned by the search provider.",
    )
    documents_acquired: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        doc="Count of candidate URLs successfully downloaded, verified, and parsed.",
    )
    search_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="SUCCESS",
        doc="Search execution outcome (e.g., 'SUCCESS', 'FAILED', 'DISABLED', 'EMPTY').",
    )
    search_metadata: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=True,
        doc="Structured metadata including candidate domains, response times, and filter statistics.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        doc="Timestamp when this search log entry was created.",
    )

    # Relationships
    verification_run: Mapped["VerificationRun"] = relationship(
        back_populates="external_search_logs",
        doc="Parent verification execution run.",
    )

    def __repr__(self) -> str:
        return (
            f"<ExternalSearchLog(id={self.id}, verification_id={self.verification_id}, "
            f"provider={self.provider!r}, status={self.search_status!r}, candidates={self.candidates_discovered})>"
        )
