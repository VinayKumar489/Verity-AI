"""
verity/services/persistence_coordinator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Coordinates database persistence of verification runs and related entities.

Orchestrates calls across all six repositories (VerificationRun, ClaimRecord,
EvidenceRecord, VerificationSignal, ExternalSearchLog, ProvenanceRecord)
under a single caller-managed database transaction without committing independently.
"""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session

from verity.db.repositories import (
    ClaimRepository,
    EvidenceRepository,
    ExternalSearchRepository,
    ProvenanceRepository,
    VerificationRepository,
    VerificationSignalRepository,
)
from verity.services.schemas import ClaimVerificationResult, VerifyResponse

logger = logging.getLogger(__name__)


class VerificationPersistenceCoordinator:
    """
    Coordinates relational persistence of completed verification sessions.

    Maps VerifyResponse data structures to the 6 SQLAlchemy ORM models using repositories.
    All operations flush to the provided Session without issuing commits.
    """

    @staticmethod
    def _parse_iso_date(date_str: Optional[str]) -> Optional[date]:
        """Safely parse an ISO date string (YYYY-MM-DD) into a date object."""
        if not date_str or not str(date_str).strip():
            return None
        try:
            return date.fromisoformat(str(date_str).strip()[:10])
        except Exception:
            return None

    @staticmethod
    def _parse_iso_datetime(dt_str: Optional[str]) -> Optional[datetime]:
        """Safely parse an ISO datetime string into a timezone-aware datetime."""
        if not dt_str or not str(dt_str).strip():
            return None
        try:
            d = datetime.fromisoformat(str(dt_str).strip().replace("Z", "+00:00"))
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            return d
        except Exception:
            return None

    def persist_verification_run(
        self,
        session: Session,
        response: VerifyResponse,
        clean_answer: str,
        query_scheme: Optional[str] = None,
        reference_date: Optional[date] = None,
    ) -> uuid.UUID:
        """
        Persist a complete verification session graph under the active transaction.

        Parameters
        ----------
        session        : Active SQLAlchemy session (transaction managed by caller).
        response       : Populated VerifyResponse from verification pipeline.
        clean_answer   : Input answer text verified.
        query_scheme   : Optional target scheme name.
        reference_date : Optional reference date.

        Returns
        -------
        uuid.UUID : Primary key UUID of the persisted VerificationRun.
        """
        v_repo = VerificationRepository(session)
        c_repo = ClaimRepository(session)
        e_repo = EvidenceRepository(session)
        s_repo = VerificationSignalRepository(session)
        p_repo = ProvenanceRepository(session)
        search_repo = ExternalSearchRepository(session)

        # ── 1. Idempotency Check on request_id ────────────────────────────────
        if response.request_id:
            existing = v_repo.get_by_request_id(response.request_id)
            if existing is not None:
                logger.info(
                    "Verification run for request_id '%s' already exists (id=%s). "
                    "Returning existing run ID without duplicating records.",
                    response.request_id,
                    existing.id,
                )
                return existing.id

        # ── 2. Persist VerificationRun ────────────────────────────────────────
        ref_date = reference_date or self._parse_iso_date(response.reference_date)
        run = v_repo.create(
            input_answer=clean_answer,
            request_id=response.request_id,
            source_answer_id=response.answer_id,
            query_scheme=query_scheme or response.query_scheme,
            reference_date=ref_date,
            status=response.status,
            claims_count=response.claim_count,
            processing_time_ms=response.processing_time_ms,
            summary=response.summary,
        )

        # ── 3. Persist Claims, Evidence, Signals, Provenance, and Search ──────
        for claim_res in response.claims:
            self._persist_claim_and_children(
                claim_res=claim_res,
                run_id=run.id,
                query_scheme=query_scheme or response.query_scheme,
                c_repo=c_repo,
                e_repo=e_repo,
                s_repo=s_repo,
                p_repo=p_repo,
                search_repo=search_repo,
            )

        return run.id

    def _persist_claim_and_children(
        self,
        claim_res: ClaimVerificationResult,
        run_id: uuid.UUID,
        query_scheme: Optional[str],
        c_repo: ClaimRepository,
        e_repo: EvidenceRepository,
        s_repo: VerificationSignalRepository,
        p_repo: ProvenanceRepository,
        search_repo: ExternalSearchRepository,
    ) -> None:
        """Persist a single claim and all child evidence, signals, search, and provenance."""
        # ── Claim ─────────────────────────────────────────────────────────────
        category = claim_res.classification.primary_category if claim_res.classification else None
        confidence = claim_res.classification.confidence if claim_res.classification else None
        rationale = claim_res.classification.rationale if claim_res.classification else None

        claim_rec = c_repo.create(
            verification_id=run_id,
            claim_identifier=claim_res.claim_id[:64] if len(claim_res.claim_id) > 64 else claim_res.claim_id,
            claim_text=claim_res.claim_text,
            claim_index=claim_res.claim_index,
            claim_type="factual",
            status=claim_res.status[:32] if len(claim_res.status) > 32 else claim_res.status,
            classification_category=category[:64] if category and len(category) > 64 else category,
            classification_confidence=confidence,
            classification_rationale=rationale,
        )

        # ── Evidence Records ──────────────────────────────────────────────────
        ev_id_to_record_id: dict[str, uuid.UUID] = {}
        for ev in claim_res.ranked_evidence:
            raw_source = ev.doc_title or ev.evidence_id
            source_id = raw_source[:128] if len(raw_source) > 128 else raw_source
            ev_ident = ev.evidence_id[:64] if ev.evidence_id and len(ev.evidence_id) > 64 else ev.evidence_id
            source_title = ev.doc_title[:255] if ev.doc_title and len(ev.doc_title) > 255 else ev.doc_title
            chunk_id = ev.chunk_id[:128] if ev.chunk_id and len(ev.chunk_id) > 128 else ev.chunk_id
            scheme_name = query_scheme[:128] if query_scheme and len(query_scheme) > 128 else query_scheme
            rel_type = ev.relationship[:32] if ev.relationship and len(ev.relationship) > 32 else ev.relationship

            ev_rec = e_repo.create(
                claim_id=claim_rec.id,
                source_id=source_id,
                passage_quote=ev.evidence_text,
                evidence_identifier=ev_ident,
                chunk_id=chunk_id,
                source_title=source_title,
                source_url=ev.source_url,
                scheme_name=scheme_name,
                rank=ev.rank,
                page_number=ev.start_page,
                end_page=ev.end_page,
                similarity_score=ev.similarity_score,
                composite_score=ev.ranking_score,
                confidence=ev.confidence,
                relationship_type=rel_type,
                is_external=ev.is_external,
                content_sha256=getattr(ev, "content_sha256", None),
            )
            ev_id_to_record_id[ev.evidence_id] = ev_rec.id

        # ── Provenance Records ────────────────────────────────────────────────
        if claim_res.provenance_validation:
            for pv in claim_res.provenance_validation:
                ev_rec_id = ev_id_to_record_id.get(pv.evidence_id or "")
                if ev_rec_id is not None:
                    # Find associated ranked evidence metadata for dates/authority
                    matching_ev = next(
                        (e for e in claim_res.ranked_evidence if e.evidence_id == pv.evidence_id),
                        None,
                    )
                    pub_dt = self._parse_iso_datetime(matching_ev.published_date) if matching_ev else None
                    eff_dt = self._parse_iso_datetime(matching_ev.effective_date) if matching_ev else None
                    auth_tier = matching_ev.authority_tier if matching_ev else None
                    orig_url = matching_ev.source_url if matching_ev else None

                    raw_prov_source = pv.source_id or (matching_ev.doc_title if matching_ev else "unknown")
                    prov_source_id = raw_prov_source[:128] if len(raw_prov_source) > 128 else raw_prov_source

                    p_repo.create(
                        evidence_record_id=ev_rec_id,
                        source_id=prov_source_id,
                        original_url=orig_url,
                        published_at=pub_dt,
                        effective_at=eff_dt,
                        authority_tier=auth_tier,
                        integrity_status=pv.document_integrity_status[:32] if pv.document_integrity_status else None,
                        provenance_status=pv.source_identity_status[:32] if pv.source_identity_status else None,
                        freshness_status=pv.freshness_status[:32] if pv.freshness_status else None,
                    )

        # ── Verification Signals (D1–D7) ──────────────────────────────────────
        self._persist_claim_signals(claim_res=claim_res, claim_id=claim_rec.id, s_repo=s_repo)

        # ── External Search Log ───────────────────────────────────────────────
        if claim_res.external_search and claim_res.external_search.attempted:
            search_meta = {
                "validated_count": claim_res.external_search.validated_count,
                "rejected_count": claim_res.external_search.rejected_count,
                "failure_category": getattr(claim_res.external_search, "failure_category", None),
                "warnings": claim_res.external_search.warnings,
            }
            search_repo.create(
                verification_id=run_id,
                claim_identifier=claim_res.claim_id,
                query_text=claim_res.external_search.query_used or f"Search for {claim_res.claim_id}",
                provider="tavily",
                search_triggered=True,
                trigger_reason=claim_res.external_search.status,
                candidates_discovered=claim_res.external_search.candidate_count,
                documents_acquired=claim_res.external_search.acquired_count,
                search_status=claim_res.external_search.status,
                search_metadata=search_meta,
            )

    def _persist_claim_signals(
        self,
        claim_res: ClaimVerificationResult,
        claim_id: uuid.UUID,
        s_repo: VerificationSignalRepository,
    ) -> None:
        """Persist modular verification assessment outputs (D1–D7) for a claim."""
        # D1: NLI
        for nli in claim_res.nli_results:
            top_score = max(nli.entailment_score, nli.contradiction_score, nli.neutral_score)
            s_repo.create(
                claim_id=claim_id,
                signal_name="NLI",
                signal_status="SUCCESS",
                confidence=top_score,
                details={
                    "evidence_id": nli.evidence_id,
                    "predicted_label": nli.predicted_label,
                    "entailment_score": nli.entailment_score,
                    "contradiction_score": nli.contradiction_score,
                    "neutral_score": nli.neutral_score,
                    "model_name": nli.model_name,
                },
                explanation=f"NLI label: {nli.predicted_label} (entailment: {nli.entailment_score:.3f})",
            )

        # D2: Numerical / Rule-Based Consistency
        for c_res in claim_res.consistency_results:
            s_repo.create(
                claim_id=claim_id,
                signal_name="CONSISTENCY",
                signal_status=c_res.overall_status,
                confidence=1.0 if c_res.overall_status == "CONSISTENT" else 0.5,
                details={
                    "evidence_id": c_res.evidence_id,
                    "matched_count": c_res.matched_count,
                    "mismatched_count": c_res.mismatched_count,
                    "comparisons": [comp.model_dump() for comp in c_res.comparisons],
                },
                explanation=(
                    f"Consistency: {c_res.overall_status} "
                    f"(matches: {c_res.matched_count}, mismatches: {c_res.mismatched_count})"
                ),
            )

        # D3: Temporal Validation
        for t_res in claim_res.temporal_results:
            s_repo.create(
                claim_id=claim_id,
                signal_name="TEMPORAL",
                signal_status=t_res.temporal_status,
                confidence=1.0 if "VALID" in t_res.temporal_status else 0.5,
                details={
                    "evidence_id": t_res.evidence_id,
                    "reference_date": t_res.reference_date,
                    "effective_date": t_res.effective_date,
                    "published_date": t_res.published_date,
                    "version_label": t_res.version_label,
                },
                explanation=t_res.explanation,
            )

        # D4: Cross-Evidence Contradiction Analysis
        if claim_res.contradiction_analysis is not None:
            ca = claim_res.contradiction_analysis
            s_repo.create(
                claim_id=claim_id,
                signal_name="CONTRADICTION",
                signal_status=ca.analysis_status,
                confidence=1.0,
                details={
                    "conflict_count": ca.conflict_count,
                    "unresolved_count": ca.unresolved_count,
                    "conflicts": [c.model_dump() for c in ca.conflicts],
                },
                explanation=f"Cross-evidence conflicts: {ca.conflict_count} ({ca.unresolved_count} unresolved)",
            )

        # D5: Source Reliability
        for sr in claim_res.source_reliability:
            s_repo.create(
                claim_id=claim_id,
                signal_name="SOURCE_RELIABILITY",
                signal_status=sr.reliability_label,
                confidence=sr.composite_score,
                details={
                    "source_id": sr.source_id,
                    "authority_tier": sr.authority_tier,
                    "document_type": sr.document_type,
                    "domain": sr.domain,
                },
                explanation=f"Authority Tier {sr.authority_tier} ({sr.reliability_label})",
            )

        # D6: Provenance Validation
        for pv in claim_res.provenance_validation:
            s_repo.create(
                claim_id=claim_id,
                signal_name="PROVENANCE",
                signal_status=pv.source_identity_status,
                confidence=1.0 if pv.source_identity_status == "VERIFIED" else 0.5,
                details={
                    "evidence_id": pv.evidence_id,
                    "source_id": pv.source_id,
                    "traceability_status": pv.traceability_status,
                    "document_integrity_status": pv.document_integrity_status,
                    "freshness_status": pv.freshness_status,
                },
                explanation=(
                    f"Traceability: {pv.traceability_status}, "
                    f"Integrity: {pv.document_integrity_status}, "
                    f"Freshness: {pv.freshness_status}"
                ),
            )

        # D7: Verification Signal Aggregation / Synthesis
        if claim_res.synthesis is not None:
            synth = claim_res.synthesis
            s_repo.create(
                claim_id=claim_id,
                signal_name="SYNTHESIS",
                signal_status="SUCCESS",
                confidence=1.0,
                details={
                    "supporting_count": synth.supporting_count,
                    "contradicting_count": synth.contradicting_count,
                    "other_count": synth.other_count,
                    "disagreements_count": synth.disagreements_count,
                    "missing_signals": synth.missing_signals,
                    "warnings": synth.warnings,
                },
                explanation=(
                    f"Signal synthesis: {synth.supporting_count} supporting, "
                    f"{synth.contradicting_count} contradicting, "
                    f"{synth.disagreements_count} disagreements"
                ),
            )

        # D8: Final Decision
        if claim_res.final_decision is not None:
            fd = claim_res.final_decision
            s_repo.create(
                claim_id=claim_id,
                signal_name="FINAL_DECISION",
                signal_status=fd.category[:32] if len(fd.category) > 32 else fd.category,
                confidence=fd.decision_strength,
                details=fd.model_dump(),
                explanation=fd.explanation[:1000] if len(fd.explanation) > 1000 else fd.explanation,
            )

