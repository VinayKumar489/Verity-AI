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
        enable_phase_aware_contradiction_handling: bool | None = None,
        enable_runtime_canonical_metadata_fallback: bool | None = None,
        simulate_temporal_metadata_loss: bool | None = None,
        enable_period_aware_numerical_consistency: bool | None = None,
        enable_evidence_grounded_numeric_precedence: bool | None = None,
        enable_critical_claim_aggregation: bool | None = None,
        enable_ultra_compact_evidence_matching: bool | None = None,
        enable_deterministic_numeric_fast_path: bool | None = None,
        enable_ultra_compact_reliability_recovery: bool | None = None,
        matcher_compact_schema: bool | None = None,
        top_n_evidence: int | None = None,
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
        self._enable_phase_aware_contradiction_handling = enable_phase_aware_contradiction_handling
        self._enable_runtime_canonical_metadata_fallback = enable_runtime_canonical_metadata_fallback
        self._simulate_temporal_metadata_loss = simulate_temporal_metadata_loss
        self._enable_period_aware_numerical_consistency = enable_period_aware_numerical_consistency
        self._enable_evidence_grounded_numeric_precedence = enable_evidence_grounded_numeric_precedence
        self._enable_critical_claim_aggregation = enable_critical_claim_aggregation
        self._enable_ultra_compact_evidence_matching = enable_ultra_compact_evidence_matching
        self._enable_deterministic_numeric_fast_path = enable_deterministic_numeric_fast_path
        self._enable_ultra_compact_reliability_recovery = enable_ultra_compact_reliability_recovery
        self._matcher_compact_schema = matcher_compact_schema
        self._top_n_evidence = top_n_evidence
        self._fast_path_audit_log: list[dict[str, Any]] = []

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
            ret_cfg = get_settings().retrieval
            effective_top_k = self._top_n_evidence if self._top_n_evidence is not None else cfg.default_top_k
            self._evidence_retriever = EvidenceRetriever(
                vector_store=self.vector_store,
                embedder=self._embedder,
                default_top_k=effective_top_k,
                enable_temporal_retrieval_filtering=ret_cfg.enable_temporal_retrieval_filtering,
                enable_scheme_isolation=getattr(ret_cfg, "enable_scheme_isolation", True),
            )
        return self._evidence_retriever

    @property
    def claim_matcher(self) -> ClaimEvidenceMatcher:
        if self._claim_matcher is None:
            from verity.claims.matcher import ClaimEvidenceMatcher
            from verity.config import get_settings
            compact = (
                self._matcher_compact_schema
                if self._matcher_compact_schema is not None
                else getattr(get_settings().evidence, "compact_schema", False)
            )
            ultra_compact = (
                self._enable_ultra_compact_evidence_matching
                if self._enable_ultra_compact_evidence_matching is not None
                else getattr(get_settings().decision, "enable_ultra_compact_evidence_matching", False)
            )
            reliability_recovery = (
                self._enable_ultra_compact_reliability_recovery
                if self._enable_ultra_compact_reliability_recovery is not None
                else getattr(get_settings().decision, "enable_ultra_compact_reliability_recovery", False)
            )
            self._claim_matcher = ClaimEvidenceMatcher(
                llm_client=self.llm_client,
                compact_schema=compact,
                ultra_compact=ultra_compact,
                reliability_recovery=reliability_recovery,
            )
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
            from verity.config import get_settings
            from verity.verification.consistency import get_consistency_checker
            period_aware = (
                self._enable_period_aware_numerical_consistency
                if self._enable_period_aware_numerical_consistency is not None
                else getattr(get_settings().decision, "enable_period_aware_numerical_consistency", False)
            )
            self._consistency_checker = get_consistency_checker(
                enable_period_aware_numerical_consistency=period_aware
            )
        return self._consistency_checker

    @property
    def temporal_validator(self) -> TemporalValidator:
        if self._temporal_validator is None:
            from verity.verification.temporal import get_temporal_validator
            kwargs = {}
            if self._enable_runtime_canonical_metadata_fallback is not None:
                kwargs["enable_runtime_canonical_metadata_fallback"] = self._enable_runtime_canonical_metadata_fallback
            if self._simulate_temporal_metadata_loss is not None:
                kwargs["simulate_temporal_metadata_loss"] = self._simulate_temporal_metadata_loss
            self._temporal_validator = get_temporal_validator(**kwargs)
        return self._temporal_validator

    @property
    def contradiction_analyzer(self) -> ContradictionAnalyzer:
        if self._contradiction_analyzer is None:
            from verity.verification.contradiction import get_contradiction_analyzer
            kwargs = {}
            if self._enable_phase_aware_contradiction_handling is not None:
                kwargs["enable_phase_aware_contradiction_handling"] = self._enable_phase_aware_contradiction_handling
            self._contradiction_analyzer = get_contradiction_analyzer(**kwargs)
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
            from verity.config import get_settings
            from verity.verification.final_decision import DecisionConfig, EvidenceAwareDecisionEngine, get_decision_engine
            if (
                self._enable_evidence_grounded_numeric_precedence is not None
                or self._enable_critical_claim_aggregation is not None
            ):
                cfg = get_settings().decision
                d_cfg = DecisionConfig(
                    min_similarity_threshold=cfg.min_similarity_threshold,
                    min_entailment_threshold=cfg.min_entailment_threshold,
                    min_contradiction_threshold=cfg.min_contradiction_threshold,
                    min_reliability_score=cfg.min_reliability_score,
                    allow_future_evidence=cfg.allow_future_evidence,
                    allow_superseded_evidence=cfg.allow_superseded_evidence,
                    high_severity_conflict_blocks_support=cfg.high_severity_conflict_blocks_support,
                    enable_exclusion_precedence=getattr(cfg, "enable_exclusion_precedence", True),
                    enable_evidence_grounded_numeric_precedence=(
                        self._enable_evidence_grounded_numeric_precedence
                        if self._enable_evidence_grounded_numeric_precedence is not None
                        else getattr(cfg, "enable_evidence_grounded_numeric_precedence", False)
                    ),
                    enable_critical_claim_aggregation=(
                        self._enable_critical_claim_aggregation
                        if self._enable_critical_claim_aggregation is not None
                        else getattr(cfg, "enable_critical_claim_aggregation", False)
                    ),
                )
                self._decision_engine = EvidenceAwareDecisionEngine(config=d_cfg)
            else:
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
        retrieval_scheme: str | None = None,
        progress_callback: Any | None = None,
        retrieval_mode: str | None = None,
        custom_scheme_name: str | None = None,
        government_level: str | None = None,
        state: str | None = None,
        external_policy_service: Any | None = None,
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

        from verity.search.scheme_validation import (
            EXT_RUNTIME_PROFILE,
            RETRIEVAL_MODE_EXTERNAL,
            RETRIEVAL_MODE_LOCAL,
            ValidatedSchemeContext,
            matches_scheme_relevance,
        )

        eff_mode = (retrieval_mode or RETRIEVAL_MODE_LOCAL).strip().upper()
        is_ext_mode = eff_mode == RETRIEVAL_MODE_EXTERNAL
        eff_scheme = (custom_scheme_name or scheme or "").strip() or None
        if not is_ext_mode and (scheme or "").strip().upper() == "OTHER":
            raise InvalidVerificationRequestError(
                "scheme='OTHER' requires retrieval_mode='EXTERNAL_OFFICIAL' and a custom_scheme_name."
            )
        if is_ext_mode and not eff_scheme:
            raise InvalidVerificationRequestError(
                "custom_scheme_name is required when retrieval_mode='EXTERNAL_OFFICIAL'."
            )

        ext_ctx: ValidatedSchemeContext | None = None
        if is_ext_mode:
            ext_ctx = ValidatedSchemeContext(
                retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
                scheme=scheme or "OTHER",
                effective_scheme_name=eff_scheme or "",
                government_level=(government_level or "CENTRAL").strip().upper(),
                state=state,
                is_external_mode=True,
            )

        # Check local vector store availability only in LOCAL_C4 mode
        if not is_ext_mode:
            vstore = self.vector_store
            if vstore.size == 0:
                limitations.append(
                    "Local vector store contains 0 indexed chunks; no local document passages could be retrieved."
                )

        def _emit(stage: str, completed: int | None = None, total: int | None = None) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage, completed, total)
                except Exception:
                    pass

        # ── Step 1: C1 Claim Extraction ─────────────────────────────────────────
        _emit("Claim extraction", None, None)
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
            _emit("Database persistence", 0, 0)
            return self._handle_persistence(
                response=resp,
                clean_answer=clean_answer,
                scheme=scheme,
                persist=persist,
                db_session=db_session,
            )

        # ── Step 2: C2 Claim Classification ─────────────────────────────────────
        _emit("Claim classification", 0, len(extracted_claims))
        classifications_by_id: dict[str, ClaimClassification] = {}
        try:
            classified_list = self.claim_classifier.classify_claims(extracted_claims)
            for cl in classified_list:
                classifications_by_id[cl.claim_id] = cl
        except Exception as exc:
            logger.warning("Claim classification stage encountered an issue: %s", exc)
            limitations.append("Claim classification was partially or fully unavailable.")

        # ── Step 2.5: Request-Scoped External Discovery (Exclusive in EXTERNAL_OFFICIAL) ──
        ext_pool: list[EvidenceResult] = []
        ext_tel: Any = None
        ext_meta: dict[str, Any] | None = None
        ext_error_msg: str | None = None
        if is_ext_mode and ext_ctx is not None:
            _emit("External official evidence discovery", 0, len(extracted_claims))
            from verity.search.external_policy_service import ExternalPolicyEvidenceService
            ext_svc = external_policy_service or ExternalPolicyEvidenceService()
            try:
                ext_pool, ext_tel = ext_svc.discover_pool(
                    query_text=clean_answer,
                    ctx=ext_ctx,
                    reference_date=reference_date,
                    top_k=5,
                )
                ext_meta = {
                    "retrieval_mode": RETRIEVAL_MODE_EXTERNAL,
                    "retrieval_provider": "tavily",
                    "discovery_attempted": True,
                    "logical_search_calls": ext_tel.logical_search_calls,
                    "http_attempts": ext_tel.http_attempts,
                    "candidates_discovered": ext_tel.candidates_discovered,
                    "candidates_validated": ext_tel.candidates_validated,
                    "candidates_rejected": getattr(ext_tel, "candidates_rejected", 0),
                    "documents_acquired": ext_tel.documents_acquired,
                    "documents_failed": getattr(ext_tel, "documents_failed", 0),
                    "passages_returned": ext_tel.passages_returned,
                    "summary_status": getattr(ext_tel, "summary_status", "UNKNOWN"),
                    "failure_category": getattr(ext_tel, "failure_category", None),
                    "retrieval_timestamp": ext_tel.retrieval_timestamp,
                }
                for w in getattr(ext_tel, "warnings", []) or []:
                    if w not in limitations:
                        limitations.append(w)
            except Exception as ext_exc:
                ext_error_msg = f"[{type(ext_exc).__name__}] {ext_exc}"
                logger.warning("External discovery failed for %s: %s", eff_scheme, ext_error_msg)
                ext_meta = {
                    "retrieval_mode": RETRIEVAL_MODE_EXTERNAL,
                    "retrieval_provider": "tavily",
                    "discovery_attempted": True,
                    "logical_search_calls": 1,
                    "failure_category": "SEARCH_UNAVAILABLE",
                    "error": ext_error_msg,
                }
                limitations.append(f"External official discovery failed: {ext_error_msg}")

        # ── Steps 3–12: Per-Claim Verification Loop (Isolated) ─────────────────
        claim_results: list[ClaimVerificationResult] = []

        for c_idx, claim_obj in enumerate(extracted_claims):
            try:
                _emit("Official evidence retrieval", c_idx, len(extracted_claims))
                res = self._process_single_claim(
                    claim_obj=claim_obj,
                    scheme=eff_scheme or scheme,
                    reference_date=reference_date,
                    classification=classifications_by_id.get(claim_obj.claim_id),
                    enable_external_search=enable_external_search,
                    retrieval_scheme=retrieval_scheme,
                    progress_emit=lambda st: _emit(st, c_idx, len(extracted_claims)),
                    retrieval_mode=eff_mode,
                    external_context=ext_ctx,
                    external_pool=ext_pool,
                    external_telemetry=ext_tel,
                    external_error=ext_error_msg,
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
        corpus_desc = (
            "external official government documents (EXT-OFFICIAL-V1)"
            if is_ext_mode
            else "local official document corpus"
        )
        summary_text = (
            f"Extracted {len(extracted_claims)} factual claims. "
            f"Evaluated against {corpus_desc} with multi-stage verification."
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
            _emit("Final decision generation", len(claim_results), len(extracted_claims))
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

        external_attempted = is_ext_mode or any(
            getattr(c, "external_search", None) is not None and c.external_search.attempted
            for c in claim_results
        )

        overall_status = "COMPLETED"
        failed_decision_claims = [
            cr for cr in claim_results
            if cr.status in ("STAGE_FAILED", "MATCHER_FAILED", "MATCHER_INCOMPLETE")
            or (cr.status == "COMPLETED" and cr.final_decision is None)
        ]
        if extracted_claims and failed_decision_claims:
            overall_status = "DECISION_FAILED" if len(failed_decision_claims) == len(claim_results) else "PARTIAL_FAILURE"
            limitations.append(
                f"{len(failed_decision_claims)} of {len(claim_results)} claim(s) failed final decision generation; check claim error_message details."
            )

        completed_resp = VerifyResponse(
            request_id=request_id,
            answer_id=ans_id,
            query_scheme=eff_scheme or scheme,
            reference_date=reference_date,
            claim_count=len(extracted_claims),
            claims=claim_results,
            summary=summary_text,
            status=overall_status,
            processing_time_ms=round(elapsed_ms, 2),
            external_search_attempted=external_attempted,
            retrieval_mode=eff_mode,
            runtime_profile=EXT_RUNTIME_PROFILE if is_ext_mode else "O0",
            custom_scheme_name=eff_scheme if is_ext_mode else None,
            government_level=ext_ctx.government_level if ext_ctx else None,
            state=ext_ctx.state if ext_ctx else None,
            external_search_metadata=ext_meta,
            limitations=limitations,
            created_at=datetime.now(timezone.utc).isoformat(),
            overall_decision=overall_decision_model,
        )
        _emit("Database persistence", len(claim_results), len(extracted_claims))
        return self._handle_persistence(
            response=completed_resp,
            clean_answer=clean_answer,
            scheme=eff_scheme or scheme,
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

    def _try_deterministic_numeric_fast_path(
        self,
        claim_obj: Any,
        evidence_results: Sequence[Any],
        scheme: str | None,
        reference_date: str | None,
    ) -> list[Any] | None:
        """
        10-gate deterministic numerical fast path (opt-in experimental feature).
        Synthesizes ClaimEvidenceMatch objects deterministically ONLY when all 10
        safety gates pass; otherwise abstains (returns None) to run full C4 LLM matching.
        """
        from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
        from verity.verification.consistency import ComparisonStatus, ConsistencyChecker
        from verity.verification.fact_extractor import FactExtractor, FactType

        ctext = getattr(claim_obj, "claim_text", str(claim_obj))
        cid = getattr(claim_obj, "claim_id", "claim-fp")
        low = ctext.lower()

        gates: dict[str, bool] = {}
        abstain_reason: str | None = None

        # Gate 1: Unambiguous scheme
        gates["scheme_unambiguous"] = bool(scheme and scheme.strip())
        # Gate 2: No conditional / exception / dependent clauses
        conditional_cues = ("if ", "unless ", "except ", "provided that", "subject to", "however", "only if", "depending on", "in case", "whereas", "although")
        gates["no_conditional_clauses"] = not any(cue in low for cue in conditional_cues)
        # Gate 3 & 10: Explicit single currency fact in claim
        facts = FactExtractor(context_window=60).extract(ctext)
        curr_facts = [f for f in facts if f.fact_type == FactType.CURRENCY]
        gates["explicit_currency_in_claim"] = len(curr_facts) >= 1
        gates["single_unambiguous_numeric_intent"] = len(curr_facts) == 1

        if not (gates["scheme_unambiguous"] and gates["no_conditional_clauses"] and gates["explicit_currency_in_claim"] and gates["single_unambiguous_numeric_intent"]):
            abstain_reason = "precheck_gate_failed"
            self._fast_path_audit_log.append({"claim_id": cid, "eligible": False, "gates": gates, "abstain_reason": abstain_reason})
            return None

        # Run D2 period-aware consistency + D3 + D5 + D6 checks
        checker = ConsistencyChecker(enable_period_aware_numerical_consistency=True)
        temp_results = [
            self.temporal_validator.validate(
                evidence=ev,
                reference_date=reference_date,
                claim=claim_obj,
            )
            for ev in evidence_results
        ]
        assessor = self.source_reliability_assessor
        assess_fn = getattr(assessor, "assess_source", getattr(assessor, "assess", None))
        rel_results = [assess_fn(ev) for ev in evidence_results]
        prov_results = [self.provenance_validator.validate(ev) for ev in evidence_results]

        ev_comparisons: list[tuple[Any, str | None, str | None]] = []
        has_ambiguous_curr = False
        match_sources: set[str] = set()
        mismatch_sources: set[str] = set()
        applicable_comparable = 0

        for idx, ev in enumerate(evidence_results):
            c_res = checker.check(claim=claim_obj, evidence=ev)
            curr_comps = [cp for cp in c_res.comparisons if cp.comparison_type == FactType.CURRENCY.value]
            if any(cp.status == ComparisonStatus.AMBIGUOUS for cp in curr_comps):
                has_ambiguous_curr = True
            has_m = any(cp.status == ComparisonStatus.MATCH for cp in curr_comps)
            has_mm = any(cp.status == ComparisonStatus.MISMATCH for cp in curr_comps)

            t_stat = getattr(getattr(temp_results[idx], "temporal_status", None), "value", str(getattr(temp_results[idx], "temporal_status", "")))
            tier = getattr(getattr(rel_results[idx], "authority_tier", None), "value", getattr(rel_results[idx], "authority_tier", 3))
            id_stat = getattr(getattr(prov_results[idx], "source_identity_status", None), "value", str(getattr(prov_results[idx], "source_identity_status", "")))

            if has_m or has_mm:
                if t_stat == "VALID_AT_REFERENCE_DATE" and (isinstance(tier, int) and tier <= 2) and str(id_stat).upper() == "VERIFIED":
                    applicable_comparable += 1
                    src_key = getattr(ev, "source_id", None) or getattr(ev, "chunk_id", str(idx))
                    if has_m:
                        match_sources.add(src_key)
                    if has_mm:
                        mismatch_sources.add(src_key)
                    ev_comparisons.append((ev, "MATCH" if has_m and not has_mm else "MISMATCH", c_res.comparisons[0].explanation if c_res.comparisons else ""))
                else:
                    ev_comparisons.append((ev, None, None))
            else:
                ev_comparisons.append((ev, None, None))

        gates["period_aligned"] = not has_ambiguous_curr
        gates["subject_aligned"] = applicable_comparable >= 1
        gates["comparable_fact_established"] = applicable_comparable >= 1
        gates["temporal_applicable"] = applicable_comparable >= 1
        gates["authority_and_provenance_verified"] = applicable_comparable >= 1
        gates["no_unresolved_conflict"] = not (len(match_sources) > 0 and len(mismatch_sources) > 0)
        # Gate: scheme isolation check on comparable passages
        if scheme:
            gates["scheme_isolation_ok"] = all(
                (not getattr(ev, "scheme", None)) or scheme.lower() in str(getattr(ev, "scheme", "")).lower() or str(getattr(ev, "scheme", "")).lower() in scheme.lower()
                for ev, tag, _ in ev_comparisons if tag is not None
            )
        else:
            gates["scheme_isolation_ok"] = False

        if not all(gates.values()):
            abstain_reason = "safety_gate_failed:" + ",".join(k for k, v in gates.items() if not v)
            self._fast_path_audit_log.append({"claim_id": cid, "eligible": False, "gates": gates, "abstain_reason": abstain_reason})
            return None

        synthesized: list[ClaimEvidenceMatch] = []
        for ev, tag, expl in ev_comparisons:
            if tag == "MATCH":
                rel_enum = MatchRelationship.SUPPORTS
                conf = 0.95
                rat = f"Deterministic numeric fast path: {expl}"
            elif tag == "MISMATCH":
                rel_enum = MatchRelationship.CONTRADICTS
                conf = 0.95
                rat = f"Deterministic numeric fast path: {expl}"
            else:
                rel_enum = MatchRelationship.NOT_RELEVANT
                conf = 0.85
                rat = "Deterministic numeric fast path: passage does not establish comparable monetary fact."
            synthesized.append(
                ClaimEvidenceMatch.from_match_assessment(
                    claim_id=cid,
                    claim_text=ctext,
                    evidence=ev,
                    relationship=rel_enum,
                    confidence=conf,
                    rationale=rat,
                    metadata={"derivation_mode": "deterministic_numeric_fast_path"},
                )
            )

        self._fast_path_audit_log.append({"claim_id": cid, "eligible": True, "gates": gates, "abstain_reason": None})
        return synthesized

    def _process_single_claim(
        self,
        claim_obj: ExtractedClaim,
        scheme: str | None,
        reference_date: str | None,
        classification: ClaimClassification | None,
        enable_external_search: bool | None = None,
        retrieval_scheme: str | None = None,
        progress_emit: Any | None = None,
        retrieval_mode: str = "LOCAL_C4",
        external_context: Any | None = None,
        external_pool: list[EvidenceResult] | None = None,
        external_telemetry: Any | None = None,
        external_error: str | None = None,
    ) -> ClaimVerificationResult:
        from verity.config import get_settings
        from verity.retrieval.ranker import RankedEvidenceSet
        from verity.search.scheme_validation import RETRIEVAL_MODE_EXTERNAL, matches_scheme_relevance
        from verity.verification.signal_aggregator import VerificationSignalBundle

        cid = claim_obj.claim_id
        ctext = claim_obj.claim_text
        is_ext_mode = (retrieval_mode or "LOCAL_C4").strip().upper() == RETRIEVAL_MODE_EXTERNAL

        # Classification summary model
        classification_summary = None
        if classification:
            classification_summary = ClassificationSummary(
                primary_category=classification.primary_category.value,
                secondary_categories=[c.value for c in classification.secondary_categories],
                confidence=float(classification.confidence),
                rationale=classification.rationale,
            )

        external_summary_model: Optional[ExternalSearchSummaryModel] = None
        if is_ext_mode:
            # EXCLUSIVE EXTERNAL_OFFICIAL ROUTING: zero Local C4 FAISS calls!
            eligible_ext: list[EvidenceResult] = []
            rejected_notes: list[str] = []
            eff_scheme = getattr(external_context, "effective_scheme_name", None) or (scheme or "")
            gov_level = getattr(external_context, "government_level", None)
            target_state = getattr(external_context, "state", None)

            for ev in (external_pool or []):
                meta = getattr(ev, "metadata", None) or {}
                is_ext_ev = bool(getattr(ev, "is_external", False) or meta.get("is_external", False))
                ev_mode = getattr(ev, "retrieval_mode", None) or meta.get("retrieval_mode")
                src_url = getattr(ev, "source_url", None) or meta.get("final_validated_url")
                tier = getattr(ev, "authority_tier", None)
                if not is_ext_ev or (ev_mode and ev_mode != RETRIEVAL_MODE_EXTERNAL) or not src_url:
                    rejected_notes.append(f"Rejected non-external or untraceable passage {ev.evidence_id}")
                    continue
                if isinstance(tier, int) and tier > 2:
                    rejected_notes.append(f"Rejected low-authority passage {ev.evidence_id} (tier={tier})")
                    continue
                combined = f"{ev.doc_title or ''} {src_url or ''} {ev.evidence_text or ''}"
                if eff_scheme and not matches_scheme_relevance(eff_scheme, combined):
                    rejected_notes.append(f"Rejected cross-scheme passage {ev.evidence_id} ({ev.doc_title or ev.scheme})")
                    continue
                if gov_level == "STATE" and target_state and target_state.lower() not in combined.lower():
                    rejected_notes.append(f"Rejected cross-state passage {ev.evidence_id} (missing {target_state})")
                    continue
                if ev.claim_id != cid:
                    from dataclasses import is_dataclass, replace
                    if is_dataclass(ev) and not isinstance(ev, type):
                        ev = replace(ev, claim_id=cid, evidence_id=f"ev-{cid}-{ev.chunk_id}")
                eligible_ext.append(ev)

            evidence_results = eligible_ext[:5]
            if external_error:
                external_summary_model = ExternalSearchSummaryModel(
                    attempted=True,
                    status="SEARCH_UNAVAILABLE",
                    failure_category="SEARCH_UNAVAILABLE",
                    warnings=[external_error] + rejected_notes,
                )
            elif external_telemetry is not None:
                fcat = getattr(external_telemetry, "failure_category", None)
                raw_q_used = getattr(external_telemetry, "query_used", None)
                external_summary_model = ExternalSearchSummaryModel(
                    attempted=True,
                    status=fcat or getattr(external_telemetry, "summary_status", "SUCCESS"),
                    query_used=raw_q_used if isinstance(raw_q_used, str) else None,
                    candidate_count=getattr(external_telemetry, "candidates_discovered", 0),
                    validated_count=getattr(external_telemetry, "candidates_validated", 0),
                    acquired_count=getattr(external_telemetry, "documents_acquired", 0),
                    rejected_count=getattr(external_telemetry, "candidates_rejected", 0),
                    failure_category=fcat,
                    warnings=list(getattr(external_telemetry, "warnings", []) or []) + rejected_notes,
                )
            else:
                external_summary_model = ExternalSearchSummaryModel(
                    attempted=True,
                    status="NO_ELIGIBLE_EXTERNAL_EVIDENCE" if not evidence_results else "SUCCESS",
                    warnings=rejected_notes,
                )
        else:
            # ── C3 Evidence Retrieval (Local Vector Store — Canonical O0) ───────
            try:
                try:
                    evidence_results = self.evidence_retriever.retrieve_evidence(
                        claim=claim_obj,
                        scheme=scheme,
                        reference_date=reference_date,
                        retrieval_scheme=retrieval_scheme,
                    )
                except TypeError:
                    try:
                        evidence_results = self.evidence_retriever.retrieve_evidence(
                            claim=claim_obj,
                            scheme=scheme,
                            reference_date=reference_date,
                        )
                    except TypeError:
                        evidence_results = self.evidence_retriever.retrieve_evidence(
                            claim=claim_obj,
                            scheme=scheme,
                        )
            except Exception as exc:
                logger.error("Evidence retrieval failed for claim '%s': %s", cid, exc)
                raise EvidenceRetrievalFailureError(f"C3 Evidence retrieval failed: {exc}") from exc

            # ── Optional Tavily Search Fallback (LOCAL_C4 only) ──────────────────
            search_cfg = get_settings().search
            global_search_enabled = getattr(search_cfg, "enabled", True)

            search_permitted = (
                enable_external_search
                if enable_external_search is not None
                else (self._enable_external_search if self._enable_external_search is not None else global_search_enabled)
            )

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

        # ── C4 Claim-Evidence Matching (or 10-gate Deterministic Numeric Fast Path) ──
        if progress_emit is not None:
            progress_emit("Evidence matching")
        fast_path_enabled = (
            self._enable_deterministic_numeric_fast_path
            if self._enable_deterministic_numeric_fast_path is not None
            else getattr(get_settings().decision, "enable_deterministic_numeric_fast_path", False)
        )
        matches = None
        if fast_path_enabled:
            matches = self._try_deterministic_numeric_fast_path(
                claim_obj=claim_obj,
                evidence_results=evidence_results,
                scheme=retrieval_scheme or scheme,
                reference_date=reference_date,
            )
        if matches is None:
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
        if progress_emit is not None:
            progress_emit("Numerical and temporal validation")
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
                content_sha256=ev.metadata.get("document_content_hash") or ev.metadata.get("content_sha256"),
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
        d8_error_msg: str | None = None
        try:
            active_engine = self.decision_engine
            if is_ext_mode:
                from dataclasses import replace
                from verity.verification.final_decision import EvidenceAwareDecisionEngine
                ext_d_cfg = replace(
                    active_engine.config,
                    exclude_not_relevant_from_decisive_sets=True,
                    require_relevant_match_for_numeric_support=True,
                    use_authority_aware_corroboration=True,
                    require_confirmed_temporal_for_current_reason=True,
                )
                active_engine = EvidenceAwareDecisionEngine(config=ext_d_cfg)
            claim_decision = active_engine.evaluate_bundle(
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
            d8_error_msg = f"D8 final decision engine failed: [{type(d8_exc).__name__}] {d8_exc}"
            logger.exception("D8 Final decision engine failed for claim '%s': %s", cid, d8_exc)

        return ClaimVerificationResult(
            claim_id=cid,
            claim_text=ctext,
            claim_index=claim_obj.claim_index,
            status="STAGE_FAILED" if d8_error_msg else "COMPLETED",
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
            error_message=d8_error_msg,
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
