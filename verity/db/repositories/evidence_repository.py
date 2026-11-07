"""
verity/db/repositories/evidence_repository.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Repository for EvidenceRecord entities.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from verity.db.models.evidence import EvidenceRecord
from verity.db.repositories.base import BaseRepository


class EvidenceRepository(BaseRepository[EvidenceRecord]):
    """
    CRUD repository for retrieved local and external evidence records.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, EvidenceRecord)

    def create(
        self,
        claim_id: uuid.UUID | str,
        source_id: str,
        passage_quote: str,
        evidence_identifier: Optional[str] = None,
        chunk_id: Optional[str] = None,
        source_title: Optional[str] = None,
        source_url: Optional[str] = None,
        scheme_name: Optional[str] = None,
        rank: int = 1,
        page_number: Optional[int] = None,
        end_page: Optional[int] = None,
        similarity_score: Optional[float] = None,
        composite_score: Optional[float] = None,
        confidence: Optional[float] = None,
        relationship_type: Optional[str] = None,
        is_external: bool = False,
        content_sha256: Optional[str] = None,
    ) -> EvidenceRecord:
        """
        Create and record an evidence passage.

        Parameters
        ----------
        claim_id            : Target claim UUID.
        source_id           : Source document identifier.
        passage_quote       : Text excerpt of the evidence.
        evidence_identifier : Pipeline evidence ID (e.g. 'ev-001').
        chunk_id            : Document chunk ID.
        source_title        : Document title.
        source_url          : Canonical source URL or local path.
        scheme_name         : Government scheme name.
        rank                : Relevance rank within claim (1-based).
        page_number         : Starting page.
        end_page            : Ending page.
        similarity_score    : Dense embedding similarity score.
        composite_score     : Composite score from C5 ranker.
        confidence          : Match confidence.
        relationship_type   : NLI alignment label ('SUPPORTS', 'CONTRADICTS', 'NEUTRAL').
        is_external         : True if from external web search; False if local corpus.
        content_sha256      : SHA-256 integrity checksum.

        Returns
        -------
        EvidenceRecord : Flushed record with UUID.
        """
        c_uid = self._ensure_uuid(claim_id)
        evidence = EvidenceRecord(
            claim_id=c_uid,
            source_id=source_id,
            passage_quote=passage_quote,
            evidence_identifier=evidence_identifier,
            chunk_id=chunk_id,
            source_title=source_title,
            source_url=source_url,
            scheme_name=scheme_name,
            rank=rank,
            page_number=page_number,
            end_page=end_page,
            similarity_score=similarity_score,
            composite_score=composite_score,
            confidence=confidence,
            relationship_type=relationship_type,
            is_external=is_external,
            content_sha256=content_sha256,
        )
        return self.add(evidence)

    def create_many(
        self,
        records: Sequence[dict[str, Any] | EvidenceRecord],
    ) -> list[EvidenceRecord]:
        """
        Create multiple evidence records in a single batch operation.

        Parameters
        ----------
        records : Sequence of dictionaries or EvidenceRecord instances.

        Returns
        -------
        list[EvidenceRecord] : Flushed evidence records.
        """
        entities: list[EvidenceRecord] = []
        for item in records:
            if isinstance(item, EvidenceRecord):
                entities.append(item)
            else:
                c_uid = self._ensure_uuid(item["claim_id"])
                ev = EvidenceRecord(
                    claim_id=c_uid,
                    source_id=item["source_id"],
                    passage_quote=item["passage_quote"],
                    evidence_identifier=item.get("evidence_identifier"),
                    chunk_id=item.get("chunk_id"),
                    source_title=item.get("source_title"),
                    source_url=item.get("source_url"),
                    scheme_name=item.get("scheme_name"),
                    rank=item.get("rank", len(entities) + 1),
                    page_number=item.get("page_number"),
                    end_page=item.get("end_page"),
                    similarity_score=item.get("similarity_score"),
                    composite_score=item.get("composite_score"),
                    confidence=item.get("confidence"),
                    relationship_type=item.get("relationship_type"),
                    is_external=item.get("is_external", False),
                    content_sha256=item.get("content_sha256"),
                )
                entities.append(ev)

        return self.add_all(entities)

    def list_by_claim_id(
        self,
        claim_id: uuid.UUID | str,
        is_external: Optional[bool] = None,
    ) -> list[EvidenceRecord]:
        """
        List all evidence items for a claim ordered by rank ascending.

        Parameters
        ----------
        claim_id    : Claim UUID.
        is_external : Optional filter (True=external only, False=local only, None=all).

        Returns
        -------
        list[EvidenceRecord] : Evidence items sorted by rank ascending.
        """
        c_uid = self._ensure_uuid(claim_id)
        stmt = select(EvidenceRecord).where(EvidenceRecord.claim_id == c_uid)
        if is_external is not None:
            stmt = stmt.where(EvidenceRecord.is_external == is_external)

        stmt = stmt.order_by(EvidenceRecord.rank.asc())
        return list(self.session.scalars(stmt).all())

    def list_by_source_id(
        self,
        source_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[EvidenceRecord]:
        """
        List evidence passages derived from a specific document source.

        Parameters
        ----------
        source_id : Source document identifier string.
        limit     : Pagination limit (default 50).
        offset    : Pagination offset (default 0).

        Returns
        -------
        list[EvidenceRecord] : Matching evidence records.
        """
        stmt = (
            select(EvidenceRecord)
            .where(EvidenceRecord.source_id == source_id)
            .order_by(EvidenceRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_chunk_id(self, chunk_id: str) -> list[EvidenceRecord]:
        """
        List evidence passages corresponding to a specific corpus chunk.

        Parameters
        ----------
        chunk_id : Chunk identifier string.

        Returns
        -------
        list[EvidenceRecord] : Matching evidence records.
        """
        stmt = select(EvidenceRecord).where(EvidenceRecord.chunk_id == chunk_id)
        return list(self.session.scalars(stmt).all())

    def delete_evidence(self, evidence_id: uuid.UUID | str) -> bool:
        """
        Explicitly delete an evidence record by ID (cascades to provenance).

        Parameters
        ----------
        evidence_id : Evidence UUID or string UUID.

        Returns
        -------
        bool : True if deleted; False if not found.
        """
        return self.delete_by_id(evidence_id)
