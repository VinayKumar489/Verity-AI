"""
verity/db/repositories/signal_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for VerificationSignal entities.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.db.models.signal import VerificationSignal
from verity.db.repositories.base import BaseRepository


class VerificationSignalRepository(BaseRepository[VerificationSignal]):
    """
    CRUD repository for verification module assessment signals (D1–D7).
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, VerificationSignal)

    def create(
        self,
        claim_id: uuid.UUID | str,
        signal_name: str,
        signal_status: str = "SUCCESS",
        confidence: Optional[float] = None,
        details: Optional[dict[str, Any]] = None,
        explanation: Optional[str] = None,
    ) -> VerificationSignal:
        """
        Record an assessment signal produced by a verification module.

        Parameters
        ----------
        claim_id      : Target claim UUID.
        signal_name   : Module identifier (e.g. 'NLI', 'CONSISTENCY', 'TEMPORAL').
        signal_status : Module execution status (e.g. 'SUCCESS', 'SKIPPED').
        confidence    : Heuristic score in [0.0, 1.0].
        details       : Granular structured diagnostic JSON payload.
        explanation   : Explanatory rationale text.

        Returns
        -------
        VerificationSignal : Flushed record with UUID.
        """
        c_uid = self._ensure_uuid(claim_id)
        signal = VerificationSignal(
            claim_id=c_uid,
            signal_name=signal_name,
            signal_status=signal_status,
            confidence=confidence,
            details=details,
            explanation=explanation,
        )
        return self.add(signal)

    def create_many(
        self,
        signals: Sequence[dict[str, Any] | VerificationSignal],
    ) -> list[VerificationSignal]:
        """
        Batch record multiple assessment signals.

        Parameters
        ----------
        signals : Sequence of dictionaries or VerificationSignal instances.

        Returns
        -------
        list[VerificationSignal] : Flushed signal records.
        """
        entities: list[VerificationSignal] = []
        for item in signals:
            if isinstance(item, VerificationSignal):
                entities.append(item)
            else:
                c_uid = self._ensure_uuid(item["claim_id"])
                sig = VerificationSignal(
                    claim_id=c_uid,
                    signal_name=item["signal_name"],
                    signal_status=item.get("signal_status", "SUCCESS"),
                    confidence=item.get("confidence"),
                    details=item.get("details"),
                    explanation=item.get("explanation"),
                )
                entities.append(sig)

        return self.add_all(entities)

    def list_by_claim_id(
        self,
        claim_id: uuid.UUID | str,
    ) -> list[VerificationSignal]:
        """
        List all verification signals evaluating a claim.

        Parameters
        ----------
        claim_id : Claim UUID.

        Returns
        -------
        list[VerificationSignal] : Signals for this claim.
        """
        c_uid = self._ensure_uuid(claim_id)
        stmt = (
            select(VerificationSignal)
            .where(VerificationSignal.claim_id == c_uid)
            .order_by(VerificationSignal.created_at.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_by_claim_and_signal_name(
        self,
        claim_id: uuid.UUID | str,
        signal_name: str,
    ) -> Optional[VerificationSignal]:
        """
        Retrieve a specific signal for a claim by module name.

        Parameters
        ----------
        claim_id    : Claim UUID.
        signal_name : Module identifier (e.g. 'NLI', 'TEMPORAL').

        Returns
        -------
        Optional[VerificationSignal] : Matching signal or None.
        """
        c_uid = self._ensure_uuid(claim_id)
        stmt = select(VerificationSignal).where(
            VerificationSignal.claim_id == c_uid,
            VerificationSignal.signal_name == signal_name,
        )
        return self.session.scalars(stmt).first()

    def delete_signal(self, signal_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete a verification signal by ID.

        Parameters
        ----------
        signal_id : Signal UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(signal_id)
