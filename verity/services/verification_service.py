"""
verity/services/verification_service.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Verification Service Layer for Verity AI.
Orchestrates claim extraction (C1), classification (C2), evidence retrieval (C3),
matching (C4), ranking (C5), and verification modules (D1–D7) without producing
unwarranted factual decisions.
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence
from uuid import uuid4

from verity.services.schemas import (
    ClaimDecisionSummary,
    ClaimVerificationResult,
    ClassificationSummary,
    ConflictItemSummary,
    ConsistencySummary,
    ContradictionSummary,
    DiscoveredCandidateSummary,
    ExternalSearchSummaryModel,
    FactComparisonSummary,
    NLISummary,
    OverallDecisionSummary,
    ProvenanceRecordSummary,
    ProvenanceSummary,
    RankedEvidenceSummary,
    SourceReliabilitySummary,
    SynthesisSummary,
    TemporalSummary,
    VerifyResponse,
)

if TYPE_CHECKING:
    from verity.claims.classifier import ClaimClassification, ClaimClassifier
    from verity.claims.extractor import ClaimExtractor, ExtractedClaim
    from verity.claims.matcher import ClaimEvidenceMatcher
    from verity.ingestion.embedder import EmbeddingModel
    from verity.llm.gemini_client import GeminiClient
    from verity.retrieval.ranker import EvidenceRanker, RankedEvidenceSet
    from verity.retrieval.retriever import EvidenceResult, EvidenceRetriever
    from verity.retrieval.vector_store import VectorStore
    from verity.search.external_retriever import ExternalEvidenceRetriever
    from verity.search.tavily_client import TavilyClient
    from verity.verification.consistency import ConsistencyChecker
    from verity.verification.contradiction import ContradictionAnalyzer
    from verity.verification.nli import NLIVerifier
    from verity.verification.provenance import ProvenanceValidator
    from verity.verification.signal_aggregator import SignalAggregator
    from verity.verification.source_reliability import SourceReliabilityAssessor
    from verity.verification.temporal import TemporalValidator

logger = logging.getLogger(__name__)


# ── Service Exceptions ────────────────────────────────────────────────────────

class VerificationServiceError(Exception):
    """Base exception for all verification service failures."""


class InvalidVerificationRequestError(VerificationServiceError):
    """Raised when request payload or parameters are invalid."""


class ClaimExtractionFailureError(VerificationServiceError):
    """Raised when atomic claim extraction fails critically."""


class EvidenceRetrievalFailureError(VerificationServiceError):
    """Raised when evidence retrieval encounters an unrecoverable failure."""


# ── Verification Service Implementation ───────────────────────────────────────

class VerificationService:
    """
    Coordinates C1–C5 and D1–D7 modules to fact-check LLM answers claim by claim.

    All sub-components support constructor dependency injection.
    When omitted, components are lazily instantiated using runtime configuration.
    """

    def __init__(
        self,
        gemini_client: Any | None = None,
        llm_client: Any | None = None,
        embedder: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
        claim_extractor: ClaimExtractor | None = None,
        claim_classifier: ClaimClassifier | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        claim_matcher: ClaimEvidenceMatcher | None = None,
        evidence_ranker: EvidenceRanker | None = None,
        nli_verifier: NLIVerifier | None = None,
        consistency_checker: ConsistencyChecker | None = None,
        temporal_validator: TemporalValidator | None = None,
        contradiction_analyzer: ContradictionAnalyzer | None = None,
        source_reliability_assessor: SourceReliabilityAssessor | None = None,
        provenance_validator: ProvenanceValidator | None = None,
        signal_aggregator: SignalAggregator | None = None,
        tavily_client: TavilyClient | None = None,
        external_retriever: ExternalEvidenceRetriever | None = None,
        enable_external_search: bool | None = None,
        persistence_coordinator: Any | None = None,
        decision_engine: Any | None = None,
    ) -> None:
        self._gemini_client = gemini_client
        self._llm_client = llm_client
        self._embedder = embedder
        self._vector_store = vector_store
        self._claim_extractor = claim_extractor
        self._claim_classifier = claim_classifier
        self._evidence_retriever = evidence_retriever
        self._claim_matcher = claim_matcher
        self._evidence_ranker = evidence_ranker
        self._nli_verifier = nli_verifier
        self._consistency_checker = consistency_checker
        self._temporal_validator = temporal_validator
        self._contradiction_analyzer = contradiction_analyzer
        self._source_reliability_assessor = source_reliability_assessor
        self._provenance_validator = provenance_validator
        self._signal_aggregator = signal_aggregator
        self._tavily_client = tavily_client
        self._external_retriever = external_retriever
        self._enable_external_search = enable_external_search
        self._persistence_coordinator = persistence_coordinator
        self._decision_engine = decision_engine

    # ── Lazy Component Accessors ──────────────────────────────────────────────

    @property
    def llm_client(self) -> Any:
        if self._llm_client is None:
            if self._gemini_client is not None:
                self._llm_client = self._gemini_client
            else:
                from verity.llm.factory import get_llm_client
                self._llm_client = get_llm_client()
        return self._llm_client

    @property
    def gemini_client(self) -> Any:
        # Backward-compatible property alias
        return self.llm_client

    @property
    def claim_extractor(self) -> ClaimExtractor:
        if self._claim_extractor is None:
            from verity.claims.extractor import ClaimExtractor
            self._claim_extractor = ClaimExtractor(llm_client=self.llm_client)
        return self._claim_extractor

    @property
    def claim_classifier(self) -> ClaimClassifier:
        if self._claim_classifier is None:
            from verity.claims.classifier import ClaimClassifier
            self._claim_classifier = ClaimClassifier(llm_client=self.llm_client)
        return self._claim_classifier

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            from verity.config import get_settings
            from verity.retrieval.vector_store import VectorStore, get_vector_store

            cfg = get_settings().vector_store
            persisted_dir = Path(cfg.storage_path)
            index_path = persisted_dir / "faiss.index"
            meta_path = persisted_dir / "chunks.json"

            if index_path.exists() and meta_path.exists():
                try:
                    self._vector_store = VectorStore.from_persisted(
                        persisted_dir, dimension=cfg.embedding_dimension
                    )
                except Exception as exc:
                    logger.warning("Could not load persisted FAISS vector store at %s: %s", persisted_dir, exc)
                    self._vector_store = get_vector_store()
            else:
                self._vector_store = get_vector_store()
        return self._vector_store

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from verity.ingestion.embedder import get_embedding_model
            self._embedder = get_embedding_model()
        return self._embedder

    @property
    def evidence_retriever(self) -> EvidenceRetriever:
        if self._evidence_retriever is None:
            from verity.config import get_settings
            from verity.retrieval.retriever import EvidenceRetriever

            cfg = get_settings().vector_store
            self._evidence_retriever = EvidenceRetriever(
                vector_store=self.vector_store,
                embedder=self._embedder,
                default_top_k=cfg.default_top_k,
            )
        return self._evidence_retriever

    @property
    def claim_matcher(self) -> ClaimEvidenceMatcher:
        if self._claim_matcher is None:
            from verity.claims.matcher import ClaimEvidenceMatcher
            self._claim_matcher = ClaimEvidenceMatcher(llm_client=self.llm_client)
        return self._claim_matcher

    @property
    def evidence_ranker(self) -> EvidenceRanker:
        if self._evidence_ranker is None:
            from verity.retrieval.ranker import get_evidence_ranker
            self._evidence_ranker = get_evidence_ranker()
        return self._evidence_ranker

    @property
    def nli_verifier(self) -> NLIVerifier:
        if self._nli_verifier is None:
            from verity.verification.nli import get_nli_verifier
            self._nli_verifier = get_nli_verifier()
        return self._nli_verifier

    @property
    def consistency_checker(self) -> ConsistencyChecker:
        if self._consistency_checker is None:
            from verity.verification.consistency import get_consistency_checker
            self._consistency_checker = get_consistency_checker()
        return self._consistency_checker

    @property
    def temporal_validator(self) -> TemporalValidator:
        if self._temporal_validator is None:
            from verity.verification.temporal import get_temporal_validator
            self._temporal_validator = get_temporal_validator()
        return self._temporal_validator

    @property
    def contradiction_analyzer(self) -> ContradictionAnalyzer:
        if self._contradiction_analyzer is None:
            from verity.verification.contradiction import get_contradiction_analyzer
            self._contradiction_analyzer = get_contradiction_analyzer()
        return self._contradiction_analyzer

    @property
    def source_reliability_assessor(self) -> SourceReliabilityAssessor:
        if self._source_reliability_assessor is None:
            from verity.verification.source_reliability import get_source_reliability_assessor
            self._source_reliability_assessor = get_source_reliability_assessor()
        return self._source_reliability_assessor

    @property
    def provenance_validator(self) -> ProvenanceValidator:
        if self._provenance_validator is None:
            from verity.verification.provenance import get_provenance_validator
            self._provenance_validator = get_provenance_validator()
        return self._provenance_validator

    @property
    def signal_aggregator(self) -> SignalAggregator:
        if self._signal_aggregator is None:
            from verity.verification.signal_aggregator import get_signal_aggregator
            self._signal_aggregator = get_signal_aggregator()
        return self._signal_aggregator

    @property
    def tavily_client(self) -> Any:
        if self._tavily_client is None:
            from verity.search.tavily_client import TavilyClient
            self._tavily_client = TavilyClient()
        return self._tavily_client

    @property
    def external_retriever(self) -> Any:
        if self._external_retriever is None:
            from verity.search.external_retriever import ExternalEvidenceRetriever
            self._external_retriever = ExternalEvidenceRetriever(
                tavily_client=self.tavily_client,
                embedder=self.embedder,
            )
        return self._external_retriever

    @property
    def persistence_coordinator(self) -> Any:
        if self._persistence_coordinator is None:
            from verity.services.persistence_coordinator import VerificationPersistenceCoordinator
            self._persistence_coordinator = VerificationPersistenceCoordinator()
        return self._persistence_coordinator

    @property
    def decision_engine(self) -> Any:
        if self._decision_engine is None:
            from verity.verification.final_decision import get_decision_engine
            self._decision_engine = get_decision_engine()
        return self._decision_engine

    def _is_local_evidence_adequate(self, local_evidence: list[EvidenceResult]) -> bool:
        """Check if local vector store evidence meets minimum relevance threshold."""
        if not local_evidence:
            return False
        from verity.config import get_settings
        cfg = get_settings().search
        min_thresh = getattr(cfg, "min_local_similarity_threshold", 0.65)
        return any(ev.similarity_score >= min_thresh for ev in local_evidence)

    # ── Main Orchestration Workflow ───────────────────────────────────────────

    def verify_answer(
        self,
        answer: str,
        scheme: str | None = None,
        reference_date: str | None = None,
        source_answer_id: str | None = None,
        enable_external_search: bool | None = None,
        persist: bool | None = None,
        db_session: Any | None = None,
    ) -> VerifyResponse:
        """
        Execute end-to-end verification pipeline over an LLM answer.
        """
        start_time = time.perf_counter()

        if not isinstance(answer, str) or len(answer.strip()) < 5:
            raise InvalidVerificationRequestError(
                "Answer text must be a valid non-empty string with at least 5 characters."
            )

        clean_answer = answer.strip()
        ans_id = source_answer_id or self.claim_extractor.compute_answer_id(clean_answer)
        request_id = f"req-{uuid4().hex[:12]}"
        limitations: list[str] = []

        # Check local vector store availability
        vstore = self.vector_store
        if vstore.size == 0:
            limitations.append(
                "Local vector store contains 0 indexed chunks; no local document passages could be retrieved."
            )

        # ── Step 1: C1 Claim Extraction ─────────────────────────────────────────
        try:
            extracted_claims = self.claim_extractor.extract(
                answer=clean_answer,
                source_answer_id=ans_id,
            )
        except Exception as exc:
            logger.error("Claim extraction failed for answer %s: %s", ans_id, exc)
            raise ClaimExtractionFailureError(f"Claim extraction stage failed: {exc}") from exc

        if not extracted_claims:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            resp = VerifyResponse(
                request_id=request_id,
                answer_id=ans_id,
                query_scheme=scheme,
                reference_date=reference_date,
                claim_count=0,
                claims=[],
                summary="No verifiable atomic factual claims were identified in the answer.",
                status="NO_CLAIMS_EXTRACTED",
                processing_time_ms=round(elapsed_ms, 2),
                limitations=limitations,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            return self._handle_persistence(
                response=resp,
                clean_answer=clean_answer,
                scheme=scheme,
                persist=persist,
                db_session=db_session,
            )

        # ── Step 2: C2 Claim Classification ─────────────────────────────────────
        classifications_by_id: dict[str, ClaimClassification] = {}
        try:
            classified_list = self.claim_classifier.classify_claims(extracted_claims)
            for cl in classified_list:
                classifications_by_id[cl.claim_id] = cl
        except Exception as exc:
            logger.warning("Claim classification stage encountered an issue: %s", exc)
            limitations.append("Claim classification was partially or fully unavailable.")

        # ── Steps 3–12: Per-Claim Verification Loop (Isolated) ─────────────────
        claim_results: list[ClaimVerificationResult] = []

        for c_idx, claim_obj in enumerate(extracted_claims):
            try:
                res = self._process_single_claim(
                    claim_obj=claim_obj,
                    scheme=scheme,
                    reference_date=reference_date,
                    classification=classifications_by_id.get(claim_obj.claim_id),
                    enable_external_search=enable_external_search,
                )
                claim_results.append(res)
            except Exception as exc:
                logger.exception("Verification failed for claim '%s': %s", claim_obj.claim_id, exc)
                # Claim isolation: error in one claim does not corrupt others
                stage_status = "STAGE_FAILED"
                from verity.claims.matcher import MatcherError, MatcherIncompleteError
                if isinstance(exc, MatcherIncompleteError):
                    stage_status = "MATCHER_INCOMPLETE"
                elif isinstance(exc, MatcherError):
                    stage_status = "MATCHER_FAILED"

                claim_results.append(
                    ClaimVerificationResult(
                        claim_id=claim_obj.claim_id,
                        claim_text=claim_obj.claim_text,
                        claim_index=c_idx,
                        status=stage_status,
                        error_message=f"Processing failed for this claim: [{type(exc).__name__}] {exc}",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        summary_text = (
            f"Extracted {len(extracted_claims)} factual claims. "
            f"Evaluated against local official document corpus with multi-stage verification."
        )

        # ── Overall D8 Decision Aggregation across Claims ─────────────────────
        overall_decision_model = None
        claim_decisions = []
        for cr in claim_results:
            if cr.final_decision is not None:
                from verity.verification.final_decision import ClaimDecision, DecisionCategory, DecisionReason
                try:
                    claim_decisions.append(
                        ClaimDecision(
                            claim_id=cr.claim_id,
                            claim_text=cr.claim_text,
                            category=DecisionCategory(cr.final_decision.category),
                            decision_strength=cr.final_decision.decision_strength,
                            reasons=tuple(DecisionReason(r) for r in cr.final_decision.reasons),
                            supporting_evidence_ids=tuple(cr.final_decision.supporting_evidence_ids),
                            contradicting_evidence_ids=tuple(cr.final_decision.contradicting_evidence_ids),
                            key_quotes=tuple(cr.final_decision.key_quotes),
                            temporal_considerations=tuple(cr.final_decision.temporal_considerations),
                            source_reliability_notes=tuple(cr.final_decision.source_reliability_notes),
                            unresolved_conflicts=tuple(cr.final_decision.unresolved_conflicts),
                            limitations=tuple(cr.final_decision.limitations),
                            explanation=cr.final_decision.explanation,
                        )
                    )
                except Exception as build_exc:
                    logger.debug("Could not map claim decision for overall aggregation: %s", build_exc)

        if claim_decisions:
            try:
                overall_res = self.decision_engine.decide_overall(claim_decisions)
                overall_decision_model = OverallDecisionSummary(
                    category=overall_res.category.value,
                    decision_strength=overall_res.decision_strength,
                    claims_breakdown=overall_res.claims_breakdown,
                    total_claims=overall_res.total_claims,
                    summary=overall_res.summary,
                    unresolved_conflicts_count=overall_res.unresolved_conflicts_count,
                    limitations=list(overall_res.limitations),
                )
                summary_text = f"{overall_res.summary} {summary_text}"
            except Exception as overall_exc:
                logger.warning("Overall decision aggregation failed: %s", overall_exc)

        external_attempted = any(
            getattr(c, "external_search", None) is not None and c.external_search.attempted
            for c in claim_results
        )

        completed_resp = VerifyResponse(
            request_id=request_id,
            answer_id=ans_id,
            query_scheme=scheme,
            reference_date=reference_date,
            claim_count=len(extracted_claims),
            claims=claim_results,
            summary=summary_text,
            status="COMPLETED",
            processing_time_ms=round(elapsed_ms, 2),
            external_search_attempted=external_attempted,
            limitations=limitations,
            created_at=datetime.now(timezone.utc).isoformat(),
            overall_decision=overall_decision_model,
        )
        return self._handle_persistence(
            response=completed_resp,
            clean_answer=clean_answer,
            scheme=scheme,
            persist=persist,
            db_session=db_session,
        )

    def _handle_persistence(
        self,
        response: VerifyResponse,
        clean_answer: str,
        scheme: str | None,
        persist: bool | None,
        db_session: Any | None,
    ) -> VerifyResponse:
        """
        Manage transaction lifecycle and database persistence for a completed VerifyResponse.

        Executes only if persistence is requested or configured.
        Catches and records database errors without disrupting the factual verification outcome.
        """
        from verity.config import get_settings

        # Resolve whether to persist
        should_persist = persist if persist is not None else get_settings().database.persist_runs

        if not should_persist:
            response.persistence_status = "NOT_REQUESTED"
            return response

        # Path A: Session injected from caller / test
        if db_session is not None:
            try:
                v_id = self.persistence_coordinator.persist_verification_run(
                    session=db_session,
                    response=response,
                    clean_answer=clean_answer,
                    query_scheme=scheme,
                )
                db_session.commit()
                response.verification_id = str(v_id)
                response.persistence_status = "PERSISTED"
            except Exception as exc:
                db_session.rollback()
                logger.error("Database persistence failed with injected session: %s", exc)
                response.persistence_status = "FAILED"
                response.persistence_error = f"Database persistence failure: {exc}"
            return response

        # Path B: Obtain a session from application session factory
        try:
            from verity.db.session import get_session_factory
            session_factory = get_session_factory()
            session = session_factory()
        except Exception as exc:
            logger.warning("Database persistence requested but session factory is unavailable: %s", exc)
            response.persistence_status = "FAILED"
            response.persistence_error = f"Database unconfigured or connection unavailable: {exc}"
            return response

        try:
            v_id = self.persistence_coordinator.persist_verification_run(
                session=session,
                response=response,
                clean_answer=clean_answer,
                query_scheme=scheme,
            )
            session.commit()
            response.verification_id = str(v_id)
            response.persistence_status = "PERSISTED"
        except Exception as exc:
            session.rollback()
            logger.error("Database transaction failed during verification persistence: %s", exc)
            response.persistence_status = "FAILED"
            response.persistence_error = f"Database persistence failure: {exc}"
        finally:
            session.close()

        return response

    # ── Single Claim Processing (C3–D7) ───────────────────────────────────────

    def _process_single_claim(
        self,
        claim_obj: ExtractedClaim,
        scheme: str | None,
        reference_date: str | None,
        classification: ClaimClassification | None,
        enable_external_search: bool | None = None,
    ) -> ClaimVerificationResult:
        from verity.retrieval.ranker import RankedEvidenceSet
        from verity.verification.signal_aggregator import VerificationSignalBundle

        cid = claim_obj.claim_id
        ctext = claim_obj.claim_text

        # Classification summary model
        classification_summary = None
        if classification:
            classification_summary = ClassificationSummary(
                primary_category=classification.primary_category.value,
                secondary_categories=[c.value for c in classification.secondary_categories],
                confidence=float(classification.confidence),
                rationale=classification.rationale,
            )

        # ── C3 Evidence Retrieval (Local Vector Store) ──────────────────────────
        try:
            evidence_results: list[EvidenceResult] = self.evidence_retriever.retrieve_evidence(
                claim=claim_obj,
                scheme=scheme,
            )
        except Exception as exc:
            logger.error("Evidence retrieval failed for claim '%s': %s", cid, exc)
            raise EvidenceRetrievalFailureError(f"C3 Evidence retrieval failed: {exc}") from exc

        # ── Optional Tavily Search Fallback ─────────────────────────────────────
        from verity.config import get_settings
        search_cfg = get_settings().search
        global_search_enabled = getattr(search_cfg, "enabled", True)

        search_permitted = (
            enable_external_search
            if enable_external_search is not None
            else (self._enable_external_search if self._enable_external_search is not None else global_search_enabled)
        )

        external_summary_model: Optional[ExternalSearchSummaryModel] = None

        if not self._is_local_evidence_adequate(evidence_results) and search_permitted and self.tavily_client.is_available:
            logger.info("Local evidence for claim '%s' is insufficient/absent; attempting Tavily external discovery.", cid)
            try:
                primary_cat = classification.primary_category.value if classification else None
                ext_evidence, ext_summary = self.external_retriever.discover_and_retrieve(
                    claim=claim_obj,
                    scheme=scheme,
                    category=primary_cat,
                    reference_date=reference_date,
                )
                evidence_results = list(evidence_results) + list(ext_evidence)

                # Register acquired external sources and fingerprints with D5 & D6
                from verity.ingestion.metadata import SourceMetadata, _parse_date
                for adoc in getattr(ext_summary, "acquired_documents", []):
                    try:
                        cand = next((c for c in ext_summary.candidates if c.url == adoc.url), None)
                        pub_date = None
                        if cand and cand.published_date:
                            pub_date = _parse_date(cand.published_date[:10], "published_date", adoc.source_id)
                        dl_date = (
                            _parse_date(adoc.retrieved_at[:10], "downloaded_date", adoc.source_id)
                            if adoc.retrieved_at else None
                        )
                        tier = getattr(cand, "authority_tier", 2) or 2
                        ext_src_meta = SourceMetadata(
                            source_id=adoc.source_id,
                            scheme=adoc.scheme,
                            title=adoc.title,
                            url=adoc.url,
                            domain=adoc.domain,
                            doc_type=adoc.file_type,
                            published_date=pub_date,
                            effective_date=None,
                            version_label="External Discovered Document",
                            supersedes_source_id=None,
                            downloaded_date=dl_date,
                            file_path=adoc.url,
                            authority_tier=tier,
                            notes=f"Externally acquired via Tavily Search on {adoc.retrieved_at}",
                        )
                        object.__setattr__(ext_src_meta, "is_external", True) if hasattr(ext_src_meta, "__dataclass_fields__") and getattr(ext_src_meta, "__dataclass_params__", None) and ext_src_meta.__dataclass_params__.frozen else setattr(ext_src_meta, "is_external", True)

                        if hasattr(self.provenance_validator, "register_source"):
                            self.provenance_validator.register_source(ext_src_meta, expected_sha256=adoc.content_sha256)
                        if hasattr(self.source_reliability_assessor, "register_source"):
                            self.source_reliability_assessor.register_source(ext_src_meta)
                    except Exception as reg_exc:
                        logger.debug("Could not register external source %s in validator: %s", adoc.source_id, reg_exc)

                candidate_models = [
                    DiscoveredCandidateSummary(
                        url=c.url,
                        domain=c.domain,
                        title=c.title,
                        status=c.status.value if hasattr(c.status, "value") else str(c.status),
                        authority_tier=c.authority_tier,
                        rejection_reason=c.rejection_reason,
                        is_valid=c.is_valid,
                    )
                    for c in ext_summary.candidates
                ]
                external_summary_model = ExternalSearchSummaryModel(
                    attempted=True,
                    status=ext_summary.status,
                    query_used=ext_summary.query_used,
                    candidate_count=ext_summary.candidate_count,
                    validated_count=ext_summary.validated_count,
                    acquired_count=ext_summary.acquired_count,
                    rejected_count=ext_summary.rejected_count,
                    candidates=candidate_models,
                    warnings=ext_summary.warnings,
                )
            except Exception as ext_exc:
                logger.warning("External evidence discovery encountered an error for claim '%s': %s", cid, ext_exc)
                external_summary_model = ExternalSearchSummaryModel(
                    attempted=True,
                    status="FAILED",
                    warnings=[f"External retrieval failed: {ext_exc}"],
                )
        elif not self._is_local_evidence_adequate(evidence_results) and not self.tavily_client.is_available:
            external_summary_model = ExternalSearchSummaryModel(
                attempted=False,
                status="NOT_CONFIGURED",
                warnings=["Local evidence was insufficient, but TAVILY_API_KEY is not configured."],
            )
        elif not self._is_local_evidence_adequate(evidence_results) and not search_permitted:
            external_summary_model = ExternalSearchSummaryModel(
                attempted=False,
                status="DISABLED",
                warnings=["Local evidence was insufficient, but external search was disabled."],
            )
        else:
            external_summary_model = ExternalSearchSummaryModel(
                attempted=False,
                status="SKIPPED_LOCAL_SUFFICIENT",
            )

        if not evidence_results:
            # Vector store had 0 results and no external evidence acquired
            empty_ranked_set = RankedEvidenceSet(claim_id=cid)
            bundle = VerificationSignalBundle(
                claim=claim_obj,
                claim_id=cid,
                claim_text=ctext,
                matches=[],
                ranked_evidence=empty_ranked_set,
            )
            synthesis = self.signal_aggregator.aggregate(bundle)
            synthesis_summary = self._build_synthesis_summary(synthesis)

            # ── D8 Evidence-Aware Final Decision Engine (Empty Evidence) ──────
            final_decision_model = None
            try:
                claim_decision = self.decision_engine.evaluate_bundle(
                    bundle=bundle,
                    reference_date=reference_date,
                )
                final_decision_model = ClaimDecisionSummary(
                    category=claim_decision.category.value,
                    decision_strength=claim_decision.decision_strength,
                    reasons=[r.value for r in claim_decision.reasons],
                    supporting_evidence_ids=list(claim_decision.supporting_evidence_ids),
                    contradicting_evidence_ids=list(claim_decision.contradicting_evidence_ids),
                    key_quotes=list(claim_decision.key_quotes),
                    temporal_considerations=list(claim_decision.temporal_considerations),
                    source_reliability_notes=list(claim_decision.source_reliability_notes),
                    unresolved_conflicts=list(claim_decision.unresolved_conflicts),
                    limitations=list(claim_decision.limitations),
                    explanation=claim_decision.explanation,
                )
            except Exception as d8_exc:
                logger.warning("D8 Final decision engine failed for empty claim '%s': %s", cid, d8_exc)

            return ClaimVerificationResult(
                claim_id=cid,
                claim_text=ctext,
                claim_index=claim_obj.claim_index,
                status="NO_EVIDENCE_FOUND",
                classification=classification_summary,
                evidence_count=0,
                synthesis=synthesis_summary,
                final_decision=final_decision_model,
                external_search=external_summary_model,
            )

        # ── C4 Claim-Evidence Matching ──────────────────────────────────────────
        matches = self.claim_matcher.match(claim=claim_obj, evidence=evidence_results)

        # ── C5 Evidence Ranking ─────────────────────────────────────────────────
        ranked_set: RankedEvidenceSet = self.evidence_ranker.rank_evidence(matches)
        ranked_evidence_list = list(ranked_set.ranked_evidence)

        # ── D1 Natural Language Inference ───────────────────────────────────────
        nli_results = None
        try:
            nli_results = self.nli_verifier.verify_evidence(
                claim=claim_obj,
                evidence=ranked_set,
            )
        except Exception as exc:
            logger.warning("D1 NLI failed for claim '%s': %s", cid, exc)

        # ── D2 Numerical Consistency ────────────────────────────────────────────
        consistency_results = []
        for ev in ranked_evidence_list:
            try:
                res = self.consistency_checker.check(claim=claim_obj, evidence=ev)
                consistency_results.append(res)
            except Exception as exc:
                logger.warning("D2 Consistency check failed for evidence '%s': %s", ev.evidence_id, exc)

        # ── D3 Temporal Validation ──────────────────────────────────────────────
        temporal_results = []
        for ev in ranked_evidence_list:
            try:
                res = self.temporal_validator.validate(
                    evidence=ev,
                    reference_date=reference_date,
                    claim=claim_obj,
                )
                temporal_results.append(res)
            except Exception as exc:
                logger.warning("D3 Temporal validation failed for evidence '%s': %s", ev.evidence_id, exc)

        # ── D4 Cross-Evidence Contradiction Analysis ───────────────────────────
        contradiction_result = None
        try:
            contradiction_result = self.contradiction_analyzer.analyze(
                claim=claim_obj,
                evidence_items=ranked_evidence_list,
                nli_results=nli_results or [],
                consistency_results=consistency_results,
                temporal_results=temporal_results,
                reference_date=reference_date,
            )
        except Exception as exc:
            logger.warning("D4 Contradiction analysis failed for claim '%s': %s", cid, exc)

        # ── D5 Source Reliability Assessment ───────────────────────────────────
        source_reliability_results = []
        seen_sources: set[str] = set()
        for ev in ranked_evidence_list:
            src_key = ev.source_id or ev.chunk_id
            if src_key in seen_sources:
                continue
            seen_sources.add(src_key)
            try:
                assessor = self.source_reliability_assessor
                assess_fn = getattr(assessor, "assess_source", getattr(assessor, "assess", None))
                res = assess_fn(ev)
                source_reliability_results.append(res)
            except Exception as exc:
                logger.warning("D5 Source reliability assessment failed for '%s': %s", src_key, exc)

        # ── D6 Source Freshness & Provenance Validation ─────────────────────────
        provenance_results = []
        for ev in ranked_evidence_list:
            try:
                res = self.provenance_validator.validate(ev)
                provenance_results.append(res)
            except Exception as exc:
                logger.warning("D6 Provenance validation failed for '%s': %s", ev.evidence_id, exc)

        # ── D7 Signal Aggregation & Synthesis ───────────────────────────────────
        bundle = VerificationSignalBundle(
            claim=claim_obj,
            claim_id=cid,
            claim_text=ctext,
            matches=matches,
            ranked_evidence=ranked_set,
            nli_results=nli_results,
            consistency_results=consistency_results,
            temporal_results=temporal_results,
            contradiction_result=contradiction_result,
            source_reliability_results=source_reliability_results,
            provenance_results=provenance_results,
        )
        synthesis = self.signal_aggregator.aggregate(bundle)

        # ── Build Provenance Trail ──────────────────────────────────────────────
        provenance_trail: list[ProvenanceRecordSummary] = []
        for ev in ranked_evidence_list:
            provenance_trail.append(
                ProvenanceRecordSummary(
                    claim_id=cid,
                    evidence_id=ev.evidence_id,
                    source=ev.source_id or ev.scheme or "official_corpus",
                    document=ev.doc_title or ev.source_file or "official_document",
                    passage_id=ev.chunk_id,
                    page=ev.start_page,
                    exact_quote=ev.evidence_text[:300] if len(ev.evidence_text) > 300 else ev.evidence_text,
                )
            )

        # ── Build Summaries ─────────────────────────────────────────────────────
        ranked_evidence_summaries = [
            RankedEvidenceSummary(
                evidence_id=ev.evidence_id,
                chunk_id=ev.chunk_id,
                rank=ev.rank,
                ranking_score=round(ev.ranking_score, 4),
                relationship=ev.relationship.value,
                similarity_score=round(ev.similarity_score, 4),
                confidence=round(ev.confidence, 4),
                doc_title=ev.doc_title,
                source_url=ev.source_url,
                published_date=ev.published_date,
                effective_date=ev.effective_date,
                version_label=ev.version_label,
                authority_tier=ev.authority_tier,
                start_page=ev.start_page,
                end_page=ev.end_page,
                evidence_text=ev.evidence_text,
                is_external=bool(ev.metadata.get("is_external", False)),
                ranking_reasons=ev.ranking_reasons,
            )
            for ev in ranked_evidence_list
        ]

        nli_summaries = []
        if nli_results:
            nli_summaries = [
                NLISummary(
                    evidence_id=n.evidence_id,
                    predicted_label=n.predicted_label.value,
                    entailment_score=round(n.entailment_score, 4),
                    contradiction_score=round(n.contradiction_score, 4),
                    neutral_score=round(n.neutral_score, 4),
                    model_name=n.model_name,
                )
                for n in nli_results
            ]

        consistency_summaries = []
        for c in consistency_results:
            eid_val = getattr(c, "evidence_id", "") or "ev-unspecified"
            st_val = getattr(c, "overall_status", "UNKNOWN")
            m_cnt = getattr(c, "matched_count", 0)
            mis_cnt = getattr(c, "mismatched_count", 0)
            comps = []
            for fc in getattr(c, "comparisons", []):
                comps.append(
                    FactComparisonSummary(
                        comparison_id=str(getattr(fc, "comparison_id", "")),
                        comparison_type=str(getattr(fc, "comparison_type", "")),
                        status=fc.status.value if hasattr(getattr(fc, "status", None), "value") else str(getattr(fc, "status", "UNKNOWN")),
                        explanation=str(getattr(fc, "explanation", "")),
                    )
                )
            consistency_summaries.append(
                ConsistencySummary(
                    evidence_id=str(eid_val),
                    overall_status=str(st_val),
                    matched_count=int(m_cnt),
                    mismatched_count=int(mis_cnt),
                    comparisons=comps,
                )
            )

        temporal_summaries = [
            TemporalSummary(
                evidence_id=t.evidence_id,
                temporal_status=t.temporal_status.value if hasattr(t.temporal_status, "value") else str(t.temporal_status),
                explanation=t.explanation,
                reference_date=t.reference_date,
                effective_date=t.effective_date,
                published_date=t.published_date,
                version_label=t.version_label,
            )
            for t in temporal_results
        ]

        contradiction_summary = None
        if contradiction_result:
            contradiction_summary = ContradictionSummary(
                analysis_status=contradiction_result.analysis_status,
                conflict_count=contradiction_result.conflict_count,
                unresolved_count=contradiction_result.unresolved_count,
                conflicts=[
                    ConflictItemSummary(
                        conflict_id=cf.conflict_id,
                        evidence_id_a=(
                            cf.evidence_ids[0]
                            if getattr(cf, "evidence_ids", None) and len(cf.evidence_ids) > 0
                            else getattr(cf, "evidence_id_a", "ev-a")
                        ),
                        evidence_id_b=(
                            cf.evidence_ids[1]
                            if getattr(cf, "evidence_ids", None) and len(cf.evidence_ids) > 1
                            else getattr(cf, "evidence_id_b", "ev-b")
                        ),
                        conflict_type=cf.conflict_type.value if hasattr(cf.conflict_type, "value") else str(cf.conflict_type),
                        severity=cf.severity.value if hasattr(cf.severity, "value") else str(cf.severity),
                        explanation=cf.explanation,
                    )
                    for cf in contradiction_result.conflicts
                ],
            )

        source_reliability_summaries = []
        for sr in source_reliability_results:
            tier_val = getattr(sr, "authority_tier", 0)
            if hasattr(tier_val, "value"):
                tier_val = tier_val.value
            rel_label = getattr(sr, "reliability_label", "MODERATE")
            if hasattr(rel_label, "value"):
                rel_label = rel_label.value
            score_val = getattr(sr, "overall_reliability_score", None)
            if score_val is None:
                score_val = getattr(sr, "composite_score", 0.0)
            doc_type_val = getattr(sr, "source_type", None) or getattr(sr, "document_type", "unknown")
            if hasattr(doc_type_val, "value"):
                doc_type_val = doc_type_val.value
            meta_dict = getattr(sr, "metadata", {}) or {}
            dom_val = meta_dict.get("domain") or getattr(sr, "domain", None)
            source_reliability_summaries.append(
                SourceReliabilitySummary(
                    source_id=sr.source_id,
                    authority_tier=int(tier_val) if tier_val is not None else 0,
                    reliability_label=str(rel_label),
                    composite_score=round(float(score_val), 4),
                    document_type=str(doc_type_val),
                    domain=dom_val,
                )
            )

        provenance_summaries = []
        for p in provenance_results:
            id_st = p.source_identity_status.value if hasattr(p.source_identity_status, "value") else str(p.source_identity_status)
            tr_st = p.traceability_status.value if hasattr(p.traceability_status, "value") else str(p.traceability_status)
            doc_st = p.document_integrity_status.value if hasattr(p.document_integrity_status, "value") else str(p.document_integrity_status)
            fr_st = p.freshness_status.value if hasattr(p.freshness_status, "value") else str(p.freshness_status)
            provenance_summaries.append(
                ProvenanceSummary(
                    evidence_id=p.evidence_id,
                    source_id=p.source_id,
                    source_identity_status=id_st,
                    traceability_status=tr_st,
                    document_integrity_status=doc_st,
                    freshness_status=fr_st,
                )
            )

        synthesis_summary = self._build_synthesis_summary(synthesis)

        # ── D8 Evidence-Aware Final Decision Engine ───────────────────────────
        final_decision_model = None
        try:
            claim_decision = self.decision_engine.evaluate_bundle(
                bundle=bundle,
                reference_date=reference_date,
            )
            final_decision_model = ClaimDecisionSummary(
                category=claim_decision.category.value,
                decision_strength=claim_decision.decision_strength,
                reasons=[r.value for r in claim_decision.reasons],
                supporting_evidence_ids=list(claim_decision.supporting_evidence_ids),
                contradicting_evidence_ids=list(claim_decision.contradicting_evidence_ids),
                key_quotes=list(claim_decision.key_quotes),
                temporal_considerations=list(claim_decision.temporal_considerations),
                source_reliability_notes=list(claim_decision.source_reliability_notes),
                unresolved_conflicts=list(claim_decision.unresolved_conflicts),
                limitations=list(claim_decision.limitations),
                explanation=claim_decision.explanation,
            )
        except Exception as d8_exc:
            logger.warning("D8 Final decision engine failed for claim '%s': %s", cid, d8_exc)

        return ClaimVerificationResult(
            claim_id=cid,
            claim_text=ctext,
            claim_index=claim_obj.claim_index,
            status="COMPLETED",
            classification=classification_summary,
            evidence_count=len(ranked_evidence_list),
            ranked_evidence=ranked_evidence_summaries,
            nli_results=nli_summaries,
            consistency_results=consistency_summaries,
            temporal_results=temporal_summaries,
            contradiction_analysis=contradiction_summary,
            source_reliability=source_reliability_summaries,
            provenance_validation=provenance_summaries,
            synthesis=synthesis_summary,
            final_decision=final_decision_model,
            provenance_trail=provenance_trail,
            external_search=external_summary_model,
        )

    @staticmethod
    def _build_synthesis_summary(synthesis: Any) -> SynthesisSummary:
        from verity.verification.signal_aggregator import ClaimEvidenceSynthesis

        if not isinstance(synthesis, ClaimEvidenceSynthesis):
            return SynthesisSummary(
                total_evidence_count=0,
                supporting_count=0,
                contradicting_count=0,
                other_count=0,
                disagreements_count=0,
            )

        supporting_cnt = len(synthesis.supporting_evidence)
        contradicting_cnt = len(synthesis.contradicting_evidence)
        other_cnt = (
            len(synthesis.partially_supporting_evidence)
            + len(synthesis.not_relevant_evidence)
            + len(synthesis.insufficient_evidence)
        )
        total_cnt = supporting_cnt + contradicting_cnt + other_cnt

        disagreements_data = [
            {
                "disagreement_type": d.disagreement_type.value if hasattr(d.disagreement_type, "value") else str(d.disagreement_type),
                "severity": d.severity.value if hasattr(d.severity, "value") else str(d.severity),
                "involved_modules": d.involved_modules,
                "evidence_id": d.evidence_id,
                "explanation": d.explanation,
            }
            for d in synthesis.disagreements
        ]

        return SynthesisSummary(
            total_evidence_count=total_cnt,
            supporting_count=supporting_cnt,
            contradicting_count=contradicting_cnt,
            other_count=other_cnt,
            disagreements_count=len(synthesis.disagreements),
            disagreements=disagreements_data,
            missing_signals=dict(synthesis.missing_signals),
            warnings=list(synthesis.warnings),
        )


# ── Process Singleton / Factory ───────────────────────────────────────────────

_verification_service: VerificationService | None = None


def get_verification_service() -> VerificationService:
    """Return process-level singleton instance of VerificationService."""
    global _verification_service
    if _verification_service is None:
        _verification_service = VerificationService()
    return _verification_service
