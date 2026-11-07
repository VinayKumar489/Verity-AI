"""
verity/db/repositories/verification_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for VerificationRun entities.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from verity.db.models.verification import VerificationRun
from verity.db.repositories.base import BaseRepository


class VerificationRepository(BaseRepository[VerificationRun]):
    """
    CRUD repository for verification execution sessions.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, VerificationRun)

    def create(
        self,
        input_answer: str,
        request_id: Optional[str] = None,
        source_answer_id: Optional[str] = None,
        query_scheme: Optional[str] = None,
        reference_date: Optional[date] = None,
        status: str = "PROCESSING",
        claims_count: int = 0,
        processing_time_ms: Optional[float] = None,
        summary: Optional[str] = None,
        processing_error: Optional[str] = None,
    ) -> VerificationRun:
        """
        Create and record a new verification execution session.

        Parameters
        ----------
        input_answer       : Raw LLM text to verify.
        request_id         : Optional API/gateway request tracking identifier.
        source_answer_id   : Optional unique hash or external answer ID.
        query_scheme       : Optional targeted scheme domain (e.g. 'PM-KISAN').
        reference_date     : Optional policy reference date.
        status             : Initial lifecycle state ('PROCESSING').
        claims_count       : Initial claims extracted count.
        processing_time_ms : Total duration in milliseconds (if known).
        summary            : Narrative synthesis summary.
        processing_error   : Sanitized error diagnostic if failed.

        Returns
        -------
        VerificationRun : Flushed record with assigned UUID and creation timestamps.
        """
        run = VerificationRun(
            input_answer=input_answer,
            request_id=request_id,
            source_answer_id=source_answer_id,
            query_scheme=query_scheme,
            reference_date=reference_date,
            status=status,
            claims_count=claims_count,
            processing_time_ms=processing_time_ms,
            summary=summary,
            processing_error=processing_error,
            started_at=datetime.now(timezone.utc),
        )
        return self.add(run)

    def get_by_request_id(self, request_id: str) -> Optional[VerificationRun]:
        """
        Retrieve a verification run by its client/API request tracking identifier.

        Parameters
        ----------
        request_id : Client request tracking string.

        Returns
        -------
        Optional[VerificationRun] : Matching run or None.
        """
        stmt = select(VerificationRun).where(VerificationRun.request_id == request_id)
        return self.session.scalars(stmt).first()

    def list_runs(
        self,
        limit: int = 50,
        offset: int = 0,
        status: Optional[str] = None,
    ) -> list[VerificationRun]:
        """
        List verification sessions ordered by creation date descending.

        Parameters
        ----------
        limit  : Maximum number of rows to return (default 50).
        offset : Number of rows to skip (default 0).
        status : Optional filter by lifecycle status (e.g. 'COMPLETED').

        Returns
        -------
        list[VerificationRun] : Ordered list of verification runs.
        """
        stmt = select(VerificationRun)
        if status is not None:
            stmt = stmt.where(VerificationRun.status == status)

        stmt = stmt.order_by(VerificationRun.created_at.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt).all())

    def count_runs(self, status: Optional[str] = None) -> int:
        """
        Count total verification runs, optionally filtered by status.

        Parameters
        ----------
        status : Optional lifecycle status filter.

        Returns
        -------
        int : Total count.
        """
        stmt = select(func.count()).select_from(VerificationRun)
        if status is not None:
            stmt = stmt.where(VerificationRun.status == status)
        count_val = self.session.scalar(stmt)
        return int(count_val or 0)

    def update_status(
        self,
        run_id: uuid.UUID | str,
        status: str,
        processing_error: Optional[str] = None,
    ) -> Optional[VerificationRun]:
        """
        Update session status and optional diagnostic error message.

        Parameters
        ----------
        run_id           : Run UUID or string UUID.
        status           : New lifecycle state (e.g. 'FAILED', 'COMPLETED').
        processing_error : Optional sanitized error message.

        Returns
        -------
        Optional[VerificationRun] : Updated run or None if not found.
        """
        run = self.get_by_id(run_id)
        if run is None:
            return None
        run.status = status
        if processing_error is not None:
            run.processing_error = processing_error
        self.session.flush()
        return run

    def complete_run(
        self,
        run_id: uuid.UUID | str,
        processing_time_ms: float,
        summary: Optional[str] = None,
        claims_count: Optional[int] = None,
        status: str = "COMPLETED",
    ) -> Optional[VerificationRun]:
        """
        Mark a verification run as completed with execution metrics.

        Parameters
        ----------
        run_id             : Run UUID or string UUID.
        processing_time_ms : Total duration in milliseconds.
        summary            : Narrative synthesis summary.
        claims_count       : Final count of verified claims.
        status             : Outcome status ('COMPLETED').

        Returns
        -------
        Optional[VerificationRun] : Completed run or None if not found.
        """
        run = self.get_by_id(run_id)
        if run is None:
            return None

        run.status = status
        run.processing_time_ms = processing_time_ms
        run.completed_at = datetime.now(timezone.utc)
        if summary is not None:
            run.summary = summary
        if claims_count is not None:
            run.claims_count = claims_count

        self.session.flush()
        return run

    def delete_run(self, run_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete a verification run by ID (cascades to all child claims, etc.).

        Parameters
        ----------
        run_id : Run UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(run_id)
