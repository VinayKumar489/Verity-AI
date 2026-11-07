"""
verity/db/repositories/provenance_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for ProvenanceRecord entities.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.db.models.provenance import ProvenanceRecord
from verity.db.repositories.base import BaseRepository


class ProvenanceRepository(BaseRepository[ProvenanceRecord]):
    """
    CRUD repository for evidence provenance, source authority, and freshness records.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, ProvenanceRecord)

    def create(
        self,
        evidence_record_id: uuid.UUID | str,
        source_id: str,
        original_url: Optional[str] = None,
        content_sha256: Optional[str] = None,
        retrieved_at: Optional[datetime] = None,
        downloaded_date: Optional[date] = None,
        published_at: Optional[datetime] = None,
        effective_at: Optional[datetime] = None,
        authority_tier: Optional[int] = None,
        integrity_status: Optional[str] = None,
        provenance_status: Optional[str] = None,
        freshness_status: Optional[str] = None,
    ) -> ProvenanceRecord:
        """
        Record provenance metadata and integrity validation for an evidence passage.

        Parameters
        ----------
        evidence_record_id : Linked evidence record UUID.
        source_id          : Source document identifier.
        original_url       : Canonical official URL.
        content_sha256     : Cryptographic content hash.
        retrieved_at       : Passage retrieval timestamp.
        downloaded_date    : Document download date.
        published_at       : Publication timestamp.
        effective_at       : Effective start timestamp.
        authority_tier     : Authority tier (1=Apex, 2=Subordinate).
        integrity_status   : Checksum integrity state ('VERIFIED', 'MISMATCH').
        provenance_status  : Provenance assessment state ('VALID', 'UNVERIFIED').
        freshness_status   : Temporal freshness state ('CURRENT', 'OUTDATED').

        Returns
        -------
        ProvenanceRecord : Flushed record with UUID.
        """
        e_uid = self._ensure_uuid(evidence_record_id)
        prov = ProvenanceRecord(
            evidence_record_id=e_uid,
            source_id=source_id,
            original_url=original_url,
            content_sha256=content_sha256,
            retrieved_at=retrieved_at,
            downloaded_date=downloaded_date,
            published_at=published_at,
            effective_at=effective_at,
            authority_tier=authority_tier,
            integrity_status=integrity_status,
            provenance_status=provenance_status,
            freshness_status=freshness_status,
        )
        return self.add(prov)

    def create_many(
        self,
        records: Sequence[dict[str, Any] | ProvenanceRecord],
    ) -> list[ProvenanceRecord]:
        """
        Batch record multiple provenance records.

        Parameters
        ----------
        records : Sequence of dictionaries or ProvenanceRecord instances.

        Returns
        -------
        list[ProvenanceRecord] : Flushed provenance records.
        """
        entities: list[ProvenanceRecord] = []
        for item in records:
            if isinstance(item, ProvenanceRecord):
                entities.append(item)
            else:
                e_uid = self._ensure_uuid(item["evidence_record_id"])
                p = ProvenanceRecord(
                    evidence_record_id=e_uid,
                    source_id=item["source_id"],
                    original_url=item.get("original_url"),
                    content_sha256=item.get("content_sha256"),
                    retrieved_at=item.get("retrieved_at"),
                    downloaded_date=item.get("downloaded_date"),
                    published_at=item.get("published_at"),
                    effective_at=item.get("effective_at"),
                    authority_tier=item.get("authority_tier"),
                    integrity_status=item.get("integrity_status"),
                    provenance_status=item.get("provenance_status"),
                    freshness_status=item.get("freshness_status"),
                )
                entities.append(p)

        return self.add_all(entities)

    def list_by_evidence_id(
        self,
        evidence_record_id: uuid.UUID | str,
    ) -> list[ProvenanceRecord]:
        """
        List all provenance records linked to a specific evidence passage.

        Parameters
        ----------
        evidence_record_id : Evidence record UUID.

        Returns
        -------
        list[ProvenanceRecord] : Matching provenance records.
        """
        e_uid = self._ensure_uuid(evidence_record_id)
        stmt = (
            select(ProvenanceRecord)
            .where(ProvenanceRecord.evidence_record_id == e_uid)
            .order_by(ProvenanceRecord.created_at.asc())
        )
        return list(self.session.scalars(stmt).all())

    def list_by_source_id(
        self,
        source_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ProvenanceRecord]:
        """
        List provenance records matching a source document identifier.

        Parameters
        ----------
        source_id : Document source identifier.
        limit     : Pagination limit (default 50).
        offset    : Pagination offset (default 0).

        Returns
        -------
        list[ProvenanceRecord] : Matching records.
        """
        stmt = (
            select(ProvenanceRecord)
            .where(ProvenanceRecord.source_id == source_id)
            .order_by(ProvenanceRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all())

    def get_by_evidence_and_source(
        self,
        evidence_record_id: uuid.UUID | str,
        source_id: str,
    ) -> Optional[ProvenanceRecord]:
        """
        Retrieve a specific provenance record for an evidence item and source.

        Parameters
        ----------
        evidence_record_id : Evidence record UUID.
        source_id          : Source document identifier.

        Returns
        -------
        Optional[ProvenanceRecord] : Matching record or None.
        """
        e_uid = self._ensure_uuid(evidence_record_id)
        stmt = select(ProvenanceRecord).where(
            ProvenanceRecord.evidence_record_id == e_uid,
            ProvenanceRecord.source_id == source_id,
        )
        return self.session.scalars(stmt).first()

    def delete_provenance(self, prov_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete a provenance record by ID.

        Parameters
        ----------
        prov_id : Provenance UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(prov_id)
