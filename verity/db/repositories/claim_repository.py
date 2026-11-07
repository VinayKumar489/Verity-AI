"""
verity/db/repositories/claim_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for ClaimRecord entities.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.db.models.claim import ClaimRecord
from verity.db.repositories.base import BaseRepository


class ClaimRepository(BaseRepository[ClaimRecord]):
    """
    CRUD repository for atomic extracted factual claims.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, ClaimRecord)

    def create(
        self,
        verification_id: uuid.UUID | str,
        claim_identifier: str,
        claim_text: str,
        claim_index: int = 0,
        claim_type: str = "factual",
        status: str = "VERIFIED",
        classification_category: Optional[str] = None,
        classification_confidence: Optional[float] = None,
        classification_rationale: Optional[str] = None,
    ) -> ClaimRecord:
        """
        Create and record an individual claim.

        Parameters
        ----------
        verification_id           : Parent verification session UUID.
        claim_identifier          : Pipeline-assigned ID (e.g. 'claim-001').
        claim_text                : Natural language claim proposition text.
        claim_index               : Zero-based sequence index.
        claim_type                : Claim communicative type ('factual').
        status                    : Claim verification status.
        classification_category   : C2 predicted category.
        classification_confidence : C2 confidence score.
        classification_rationale  : C2 rationale text.

        Returns
        -------
        ClaimRecord : Flushed record with UUID.
        """
        v_uid = self._ensure_uuid(verification_id)
        claim = ClaimRecord(
            verification_id=v_uid,
            claim_identifier=claim_identifier,
            claim_text=claim_text,
            claim_index=claim_index,
            claim_type=claim_type,
            status=status,
            classification_category=classification_category,
            classification_confidence=classification_confidence,
            classification_rationale=classification_rationale,
        )
        return self.add(claim)

    def create_many(
        self,
        claims: Sequence[dict[str, Any] | ClaimRecord],
    ) -> list[ClaimRecord]:
        """
        Create multiple claims in a single batch operation.

        Parameters
        ----------
        claims : Sequence of dictionaries of attributes or ClaimRecord instances.

        Returns
        -------
        list[ClaimRecord] : Flushed claim records.
        """
        records: list[ClaimRecord] = []
        for item in claims:
            if isinstance(item, ClaimRecord):
                records.append(item)
            else:
                v_uid = self._ensure_uuid(item["verification_id"])
                rec = ClaimRecord(
                    verification_id=v_uid,
                    claim_identifier=item["claim_identifier"],
                    claim_text=item["claim_text"],
                    claim_index=item.get("claim_index", len(records)),
                    claim_type=item.get("claim_type", "factual"),
                    status=item.get("status", "VERIFIED"),
                    classification_category=item.get("classification_category"),
                    classification_confidence=item.get("classification_confidence"),
                    classification_rationale=item.get("classification_rationale"),
                )
                records.append(rec)

        return self.add_all(records)

    def list_by_verification_id(
        self,
        verification_id: uuid.UUID | str,
    ) -> list[ClaimRecord]:
        """
        List all claims associated with a verification run, ordered by original sequence.

        Parameters
        ----------
        verification_id : Verification session UUID.

        Returns
        -------
        list[ClaimRecord] : Claims sorted by claim_index ascending.
        """
        v_uid = self._ensure_uuid(verification_id)
        stmt = (
            select(ClaimRecord)
            .where(ClaimRecord.verification_id == v_uid)
            .order_by(ClaimRecord.claim_index.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_by_identifier(
        self,
        verification_id: uuid.UUID | str,
        claim_identifier: str,
    ) -> Optional[ClaimRecord]:
        """
        Retrieve a specific claim within a run by its pipeline identifier.

        Parameters
        ----------
        verification_id  : Verification run UUID.
        claim_identifier : Claim identifier string (e.g. 'claim-001').

        Returns
        -------
        Optional[ClaimRecord] : Matching record or None.
        """
        v_uid = self._ensure_uuid(verification_id)
        stmt = select(ClaimRecord).where(
            ClaimRecord.verification_id == v_uid,
            ClaimRecord.claim_identifier == claim_identifier,
        )
        return self.session.scalars(stmt).first()

    def delete_claim(self, claim_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete a claim by ID (cascades to evidence and signals).

        Parameters
        ----------
        claim_id : Claim UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(claim_id)
