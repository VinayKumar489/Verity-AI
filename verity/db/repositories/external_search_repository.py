"""
verity/db/repositories/external_search_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for ExternalSearchLog entities.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.db.models.external_search import ExternalSearchLog
from verity.db.repositories.base import BaseRepository


class ExternalSearchRepository(BaseRepository[ExternalSearchLog]):
    """
    CRUD repository for external web search discovery audit logs.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, ExternalSearchLog)

    def create(
        self,
        verification_id: uuid.UUID | str,
        query_text: str,
        claim_identifier: Optional[str] = None,
        provider: str = "tavily",
        search_triggered: bool = True,
        trigger_reason: Optional[str] = None,
        candidates_discovered: int = 0,
        documents_acquired: int = 0,
        search_status: str = "SUCCESS",
        search_metadata: Optional[dict[str, Any]] = None,
    ) -> ExternalSearchLog:
        """
        Record an external search attempt.

        Parameters
        ----------
        verification_id       : Parent verification run UUID.
        query_text            : Search query formulated and dispatched.
        claim_identifier      : Target claim identifier (if claim-specific).
        provider              : Provider name ('tavily').
        search_triggered      : True if search was executed.
        trigger_reason        : Reason for fallback discovery.
        candidates_discovered : Number of candidate URLs discovered.
        documents_acquired    : Number of documents parsed.
        search_status         : Search outcome ('SUCCESS', 'EMPTY', 'FAILED').
        search_metadata       : Structured metadata (never including API keys/secrets).

        Returns
        -------
        ExternalSearchLog : Flushed record with UUID.
        """
        v_uid = self._ensure_uuid(verification_id)
        log_entry = ExternalSearchLog(
            verification_id=v_uid,
            query_text=query_text,
            claim_identifier=claim_identifier,
            provider=provider,
            search_triggered=search_triggered,
            trigger_reason=trigger_reason,
            candidates_discovered=candidates_discovered,
            documents_acquired=documents_acquired,
            search_status=search_status,
            search_metadata=search_metadata,
        )
        return self.add(log_entry)

    def list_by_verification_id(
        self,
        verification_id: uuid.UUID | str,
    ) -> list[ExternalSearchLog]:
        """
        List all search audit logs for a verification run.

        Parameters
        ----------
        verification_id : Verification session UUID.

        Returns
        -------
        list[ExternalSearchLog] : Search logs ordered by created_at ascending.
        """
        v_uid = self._ensure_uuid(verification_id)
        stmt = (
            select(ExternalSearchLog)
            .where(ExternalSearchLog.verification_id == v_uid)
            .order_by(ExternalSearchLog.created_at.asc())
        )
        return list(self.session.scalars(stmt).all())

    def delete_search_log(self, search_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete a search audit log by ID.

        Parameters
        ----------
        search_id : Search log UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(search_id)
