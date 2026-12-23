"""
verity/evaluation/eval_runner.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Automated evaluation runner for Verity AI.

Executes the verification pipeline (C1–C5, D1–D8) across benchmark dataset claims,
capturing predictions, diagnostic module signals, retrieval metrics, and run manifests.

Ground-Truth Isolation:
-----------------------
Ground-truth labels (expected_category, gold_evidence, gold_source_ids, annotation_rationale)
are strictly isolated and never passed into the verification pipeline or prompts.
They are only joined after prediction capture for evaluation record generation.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from uuid import uuid4

from verity.config import get_settings
from verity.evaluation.benchmark_loader import filter_records, load_benchmark_jsonl
from verity.evaluation.benchmark_schema import BenchmarkRecord, SplitType
from verity.evaluation.eval_runner_schema import (
    ClaimMappingResult,
    ClaimMappingStatus,
    EvaluationResultRecord,
    EvaluationRunConfig,
    EvaluationRunManifest,
    ExecutionStatus,
    ExtractedClaimDetail,
    ModuleSignalsSummary,
)
from verity.llm import (
    GeminiClientError,
    GeminiQuotaExhaustedError,
    GeminiRateLimitError,
    LLMAuthenticationError,
    LLMError,
    LLMInvalidModelError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from verity.services.schemas import ClaimVerificationResult, VerifyResponse
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    EvidenceRetrievalFailureError,
    InvalidVerificationRequestError,
    VerificationService,
    get_verification_service,
)
from verity.verification.final_decision import DecisionCategory

logger = logging.getLogger(__name__)


# ── Evaluation Runner Implementation ──────────────────────────────────────────

class EvaluationRunner:
    """
    Automated evaluation runner orchestrating benchmark claim execution through Verity AI.
    """

    def __init__(
        self,
        service: Optional[VerificationService] = None,
        config: Optional[EvaluationRunConfig] = None,
    ) -> None:
        self.config = config or EvaluationRunConfig()
        self._service = service
        self._git_commit: Optional[str] = None
        self._config_fingerprint: Optional[dict[str, Any]] = None

    @property
    def service(self) -> VerificationService:
        if self._service is None:
            if (
                self.config.top_n_evidence != 5
                or self.config.compact_schema
                or not self.config.enable_exclusion_precedence
                or not self.config.enable_temporal_retrieval_filtering
                or not self.config.enable_scheme_isolation
                or not self.config.enable_phase_aware_contradiction_handling
                or not self.config.enable_runtime_scheme_alias_normalization
                or not self.config.enable_runtime_canonical_metadata_fallback
                or self.config.simulate_temporal_metadata_loss
                or self.config.enable_bm25_hybrid_retrieval
                or self.config.enable_evidence_grounded_contradiction_gating
                or self.config.enable_calibrated_multiclause_aggregation
                or self.config.enable_period_aware_numerical_consistency
                or self.config.enable_evidence_grounded_numeric_precedence
                or self.config.enable_critical_claim_aggregation
                or self.config.enable_ultra_compact_evidence_matching
                or self.config.enable_deterministic_numeric_fast_path
                or self.config.enable_ultra_compact_reliability_recovery
            ):
                from verity.claims.matcher import ClaimEvidenceMatcher
                from verity.llm.factory import get_llm_client
                from verity.retrieval.retriever import EvidenceRetriever
                from verity.verification.consistency import ConsistencyChecker
                from verity.verification.contradiction import ContradictionAnalyzer
                from verity.verification.final_decision import DecisionConfig, EvidenceAwareDecisionEngine
                from verity.verification.temporal import TemporalValidator

                base_service = get_verification_service()
                client = get_llm_client()
                matcher = ClaimEvidenceMatcher(
                    llm_client=client,
                    compact_schema=self.config.compact_schema,
                    ultra_compact=self.config.enable_ultra_compact_evidence_matching,
                    reliability_recovery=self.config.enable_ultra_compact_reliability_recovery,
                )
                retriever = EvidenceRetriever(
                    vector_store=base_service.vector_store,
                    embedder=base_service.embedder,
                    default_top_k=self.config.top_n_evidence,
                    enable_temporal_retrieval_filtering=self.config.enable_temporal_retrieval_filtering,
                    enable_scheme_isolation=self.config.enable_scheme_isolation,
                    enable_runtime_scheme_alias_normalization=self.config.enable_runtime_scheme_alias_normalization,
                    enable_bm25_hybrid_retrieval=self.config.enable_bm25_hybrid_retrieval,
                )
                consistency_checker = ConsistencyChecker(
                    enable_period_aware_numerical_consistency=self.config.enable_period_aware_numerical_consistency,
                )
                d8_config = DecisionConfig(
                    enable_exclusion_precedence=self.config.enable_exclusion_precedence,
                    enable_evidence_grounded_contradiction_gating=self.config.enable_evidence_grounded_contradiction_gating,
                    enable_calibrated_multiclause_aggregation=self.config.enable_calibrated_multiclause_aggregation,
                    enable_evidence_grounded_numeric_precedence=self.config.enable_evidence_grounded_numeric_precedence,
                    enable_critical_claim_aggregation=self.config.enable_critical_claim_aggregation,
                )
                decision_engine = EvidenceAwareDecisionEngine(config=d8_config)
                contradiction_analyzer = ContradictionAnalyzer(
                    enable_phase_aware_contradiction_handling=self.config.enable_phase_aware_contradiction_handling,
                )
                temporal_validator = TemporalValidator(
                    enable_runtime_canonical_metadata_fallback=self.config.enable_runtime_canonical_metadata_fallback,
                    simulate_temporal_metadata_loss=self.config.simulate_temporal_metadata_loss,
                )
                self._service = VerificationService(
                    llm_client=client,
                    embedder=base_service.embedder,
                    vector_store=base_service.vector_store,
                    evidence_retriever=retriever,
                    claim_matcher=matcher,
                    consistency_checker=consistency_checker,
                    decision_engine=decision_engine,
                    contradiction_analyzer=contradiction_analyzer,
                    temporal_validator=temporal_validator,
                    enable_ultra_compact_evidence_matching=self.config.enable_ultra_compact_evidence_matching,
                    enable_deterministic_numeric_fast_path=self.config.enable_deterministic_numeric_fast_path,
                    enable_ultra_compact_reliability_recovery=self.config.enable_ultra_compact_reliability_recovery,
                )
            else:
                self._service = get_verification_service()
        return self._service

    # ── Environment & Provenance Helpers ──────────────────────────────────────

    def get_git_commit(self) -> str:
        """Resolve current git commit hash, caching the result."""
        if self._git_commit is not None:
            return self._git_commit

        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            self._git_commit = res.stdout.strip()
        except Exception:
            self._git_commit = "unknown"

        return self._git_commit

    def get_prompt_fingerprint(self) -> str:
        """Compute deterministic SHA-256 fingerprint across core pipeline prompts (C1, C2, C4)."""
        import verity.claims.classifier as cc
        import verity.claims.extractor as ce
        import verity.claims.matcher as cm

        p1 = getattr(ce, "_EXTRACTION_SYSTEM_INSTRUCTION", "")
        p2 = getattr(cc, "_CLASSIFICATION_SYSTEM_INSTRUCTION", "")
        p4 = getattr(cm, "_MATCHER_SYSTEM_INSTRUCTION", "")
        combined = f"{p1}\n---\n{p2}\n---\n{p4}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]

    def get_benchmark_checksum(self) -> str:
        """Compute deterministic SHA-256 checksum of the canonical benchmark dataset."""
        ds_path = Path(self.config.dataset_path)
        if not ds_path.is_file():
            return "unknown"
        try:
            return hashlib.sha256(ds_path.read_bytes()).hexdigest()[:16]
        except Exception:
            return "unknown"

    def get_configuration_fingerprint(self) -> dict[str, Any]:
        """
        Produce a sanitized, non-sensitive dictionary of active configuration parameters.
        Zero credentials, passwords, or connection strings are ever included.
        """
        if self._config_fingerprint is not None:
            return self._config_fingerprint

        settings = get_settings()

        provider = getattr(settings.llm, "provider", "gemini").lower()
        if provider == "groq":
            groq_cfg = getattr(settings.llm, "groq", None)
            active_model = getattr(groq_cfg, "model", "openai/gpt-oss-20b")
            temp = getattr(groq_cfg, "temperature", 0.0)
            timeout = getattr(groq_cfg, "timeout", 30.0)
            max_retries = 3
            structured_mode = "json_schema"
        elif provider == "ollama":
            ollama_cfg = getattr(settings.llm, "ollama", None)
            active_model = getattr(ollama_cfg, "model", "qwen3:4b-instruct-2507-q4_K_M")
            temp = getattr(ollama_cfg, "temperature", 0.0)
            timeout = getattr(ollama_cfg, "timeout", 240.0)
            max_retries = getattr(ollama_cfg, "max_retries", 0)
            structured_mode = "json_schema"
        else:
            active_model = settings.llm.model
            temp = settings.llm.temperature
            timeout = 60.0
            max_retries = 5
            structured_mode = "application/json"

        fp = {
            "provider": provider,
            "llm_provider": provider,
            "model": active_model,
            "llm_model": active_model,
            "temperature": temp,
            "llm_temperature": temp,
            "timeout": timeout,
            "max_retries": max_retries,
            "structured_output_mode": structured_mode,
            "prompt_fingerprint": self.get_prompt_fingerprint(),
            "benchmark_dataset_checksum": self.get_benchmark_checksum(),
            "embedding_model": settings.embedding.model_name,
            "embedding_dimension": getattr(settings.embedding, "embedding_dim", getattr(settings.vector_store, "embedding_dimension", 384)),
            "vector_store_storage_path": settings.vector_store.storage_path,
            "search_max_results": self.config.top_n_evidence,
            "search_min_local_threshold": getattr(settings.search, "min_local_similarity_threshold", 0.65),
            "persistence_enabled_default": settings.database.persist_runs,
            "runner_external_search": self.config.enable_external_search,
            "top_n_evidence": self.config.top_n_evidence,
            "compact_schema": self.config.compact_schema,
            "schema_version": "compact" if self.config.compact_schema else "original",
            "enable_exclusion_precedence": self.config.enable_exclusion_precedence,
            "enable_temporal_retrieval_filtering": self.config.enable_temporal_retrieval_filtering,
            "enable_scheme_isolation": self.config.enable_scheme_isolation,
            "enable_phase_aware_contradiction_handling": self.config.enable_phase_aware_contradiction_handling,
            "enable_runtime_scheme_alias_normalization": self.config.enable_runtime_scheme_alias_normalization,
            "enable_runtime_canonical_metadata_fallback": self.config.enable_runtime_canonical_metadata_fallback,
            "simulate_temporal_metadata_loss": self.config.simulate_temporal_metadata_loss,
            "enable_period_aware_numerical_consistency": self.config.enable_period_aware_numerical_consistency,
            "enable_evidence_grounded_numeric_precedence": self.config.enable_evidence_grounded_numeric_precedence,
            "enable_critical_claim_aggregation": self.config.enable_critical_claim_aggregation,
            "enable_ultra_compact_evidence_matching": self.config.enable_ultra_compact_evidence_matching,
            "enable_deterministic_numeric_fast_path": self.config.enable_deterministic_numeric_fast_path,
            "enable_ultra_compact_reliability_recovery": self.config.enable_ultra_compact_reliability_recovery,
        }

        # Deterministic hash of prediction-affecting configuration state
        semantic_fp = {
            "provider": provider,
            "model": active_model,
            "temperature": temp,
            "structured_output_mode": structured_mode,
            "prompt_fingerprint": fp["prompt_fingerprint"],
            "benchmark_dataset_checksum": fp["benchmark_dataset_checksum"],
            "embedding_model": fp["embedding_model"],
            "embedding_dimension": fp["embedding_dimension"],
            "search_min_local_threshold": fp["search_min_local_threshold"],
        }
        if self.config.top_n_evidence != 5 or self.config.compact_schema:
            semantic_fp["top_n_evidence"] = self.config.top_n_evidence
            semantic_fp["compact_schema"] = self.config.compact_schema
        if not self.config.enable_exclusion_precedence:
            semantic_fp["enable_exclusion_precedence"] = False
        if not self.config.enable_temporal_retrieval_filtering:
            semantic_fp["enable_temporal_retrieval_filtering"] = False
        if not self.config.enable_scheme_isolation:
            semantic_fp["enable_scheme_isolation"] = False
        if not self.config.enable_phase_aware_contradiction_handling:
            semantic_fp["enable_phase_aware_contradiction_handling"] = False
        if not self.config.enable_runtime_scheme_alias_normalization:
            semantic_fp["enable_runtime_scheme_alias_normalization"] = False
        if not self.config.enable_runtime_canonical_metadata_fallback:
            semantic_fp["enable_runtime_canonical_metadata_fallback"] = False
        if self.config.simulate_temporal_metadata_loss:
            semantic_fp["simulate_temporal_metadata_loss"] = True
        if self.config.enable_period_aware_numerical_consistency:
            semantic_fp["enable_period_aware_numerical_consistency"] = True
        if self.config.enable_evidence_grounded_numeric_precedence:
            semantic_fp["enable_evidence_grounded_numeric_precedence"] = True
        if self.config.enable_critical_claim_aggregation:
            semantic_fp["enable_critical_claim_aggregation"] = True
        if self.config.enable_ultra_compact_evidence_matching:
            semantic_fp["enable_ultra_compact_evidence_matching"] = True
        if self.config.enable_deterministic_numeric_fast_path:
            semantic_fp["enable_deterministic_numeric_fast_path"] = True
        if self.config.enable_ultra_compact_reliability_recovery:
            semantic_fp["enable_ultra_compact_reliability_recovery"] = True
        fp_str = json.dumps(semantic_fp, sort_keys=True)
        fp["fingerprint_hash"] = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()[:16]

        self._config_fingerprint = fp
        return self._config_fingerprint

    # ── Claim-to-Prediction Mapping ───────────────────────────────────────────

    @staticmethod
    def _compute_token_overlap(str1: str, str2: str) -> tuple[float, float]:
        """
        Compute token Jaccard similarity and token F1 overlap between two strings.
        Returns (jaccard, f1).
        """
        tokens1 = set(re.findall(r"\w+", str1.lower()))
        tokens2 = set(re.findall(r"\w+", str2.lower()))
        if not tokens1 or not tokens2:
            return 0.0, 0.0
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        jaccard = len(intersection) / len(union)
        f1 = 2 * len(intersection) / (len(tokens1) + len(tokens2))
        return jaccard, f1

    def _map_claims_to_prediction(
        self,
        input_claim: str,
        claims: list[ClaimVerificationResult],
        overall_decision_category: Optional[DecisionCategory],
    ) -> tuple[Optional[DecisionCategory], ClaimMappingStatus, list[ExtractedClaimDetail], ClaimMappingResult]:
        """
        Align the input benchmark claim with extracted pipeline claims and assign
        the predicted D8 category with an explicit mapping status and typed ClaimMappingResult.
        """
        if not claims:
            mapping_res = ClaimMappingResult(
                mapped_category=None,
                mapping_status=ClaimMappingStatus.EXTRACTION_FAILURE,
                mapping_confidence=0.0,
                extracted_claims=[],
                is_ambiguous=False,
                mapping_notes="Zero claims extracted from input.",
            )
            return None, ClaimMappingStatus.EXTRACTION_FAILURE, [], mapping_res

        extracted_details: list[ExtractedClaimDetail] = []
        for c in claims:
            cat = None
            strength = None
            reasons: list[str] = []
            if c.final_decision and c.final_decision.category:
                cat = (
                    c.final_decision.category
                    if isinstance(c.final_decision.category, DecisionCategory)
                    else DecisionCategory(c.final_decision.category)
                )
                strength = c.final_decision.decision_strength
                if c.final_decision.reasons:
                    reasons = list(c.final_decision.reasons)

            extracted_details.append(
                ExtractedClaimDetail(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_index=c.claim_index,
                    predicted_category=cat,
                    decision_strength=strength,
                    evidence_count=c.evidence_count,
                    decision_reasons=reasons,
                )
            )

        # Case 1: Exactly 1 claim extracted (1:1 direct mapping)
        if len(claims) == 1:
            predicted = extracted_details[0].predicted_category or overall_decision_category
            mapping_res = ClaimMappingResult(
                mapped_category=predicted,
                mapping_status=ClaimMappingStatus.EXACT_SINGLE_CLAIM,
                mapping_confidence=1.0,
                extracted_claims=extracted_details,
                primary_claim_id=claims[0].claim_id,
                primary_claim_text=claims[0].claim_text,
                is_ambiguous=False,
                mapping_notes="Direct 1:1 single claim mapping.",
            )
            return predicted, ClaimMappingStatus.EXACT_SINGLE_CLAIM, extracted_details, mapping_res

        # Case 2: Multiple claims extracted - evaluate token overlap + SequenceMatcher
        norm_input = input_claim.strip().lower()
        similarities: list[float] = []
        for c in claims:
            jaccard, f1 = self._compute_token_overlap(norm_input, c.claim_text.strip().lower())
            seq_ratio = difflib.SequenceMatcher(None, norm_input, c.claim_text.strip().lower()).ratio()
            # Combined score prioritizing token overlap over surface word ordering
            combined_score = (0.5 * jaccard) + (0.3 * f1) + (0.2 * seq_ratio)
            similarities.append(combined_score)

        best_idx = int(max(range(len(similarities)), key=lambda i: similarities[i]))
        best_sim = similarities[best_idx]
        other_sims = [s for i, s in enumerate(similarities) if i != best_idx]
        is_distinct_best = not other_sims or (best_sim >= 0.65 and (best_sim - max(other_sims)) > 0.15)

        if is_distinct_best and extracted_details[best_idx].predicted_category:
            mapping_res = ClaimMappingResult(
                mapped_category=extracted_details[best_idx].predicted_category,
                mapping_status=ClaimMappingStatus.BEST_TEXT_MATCH,
                mapping_confidence=round(best_sim, 4),
                extracted_claims=extracted_details,
                primary_claim_id=claims[best_idx].claim_id,
                primary_claim_text=claims[best_idx].claim_text,
                is_ambiguous=False,
                mapping_notes=f"Mapped to dominant proposition '{claims[best_idx].claim_id}' (similarity={best_sim:.3f}).",
            )
            return (
                extracted_details[best_idx].predicted_category,
                ClaimMappingStatus.BEST_TEXT_MATCH,
                extracted_details,
                mapping_res,
            )

        # Case 3: Check if all sub-claims have unanimous decision (all subclaims must be non-null and identical)
        all_cats = [d.predicted_category for d in extracted_details]
        if all(c is not None for c in all_cats) and len(set(all_cats)) == 1:
            unanimous_cat = all_cats[0]
            mapping_res = ClaimMappingResult(
                mapped_category=unanimous_cat,
                mapping_status=ClaimMappingStatus.MULTI_CLAIM_UNANIMOUS,
                mapping_confidence=0.9,
                extracted_claims=extracted_details,
                primary_claim_id=None,
                primary_claim_text=None,
                is_ambiguous=False,
                mapping_notes="All extracted sub-claims unanimous.",
            )
            return (
                unanimous_cat,
                ClaimMappingStatus.MULTI_CLAIM_UNANIMOUS,
                extracted_details,
                mapping_res,
            )

        # Case 4: Multiple claims with diverging decisions - synthesized fallback with explicit ambiguity flag
        if overall_decision_category is not None:
            notes = (
                f"Extracted {len(claims)} sub-claims with diverging decisions "
                f"({', '.join(str(d.predicted_category) for d in extracted_details)}). "
                f"Mapped to synthesized overall verdict with ambiguity flag set."
            )
            mapping_res = ClaimMappingResult(
                mapped_category=overall_decision_category,
                mapping_status=ClaimMappingStatus.MULTI_CLAIM_SYNTHESIZED,
                mapping_confidence=0.5,
                extracted_claims=extracted_details,
                primary_claim_id=None,
                primary_claim_text=None,
                is_ambiguous=True,
                mapping_notes=notes,
            )
            return (
                overall_decision_category,
                ClaimMappingStatus.MULTI_CLAIM_SYNTHESIZED,
                extracted_details,
                mapping_res,
            )

        # Case 5: Ambiguous multi-claim outcome
        mapping_res = ClaimMappingResult(
            mapped_category=None,
            mapping_status=ClaimMappingStatus.AMBIGUOUS_MULTI_CLAIM,
            mapping_confidence=0.0,
            extracted_claims=extracted_details,
            primary_claim_id=None,
            primary_claim_text=None,
            is_ambiguous=True,
            mapping_notes="Ambiguous multi-claim outcome without overall verdict.",
        )
        return None, ClaimMappingStatus.AMBIGUOUS_MULTI_CLAIM, extracted_details, mapping_res

    # ── Signal Extraction Helpers ─────────────────────────────────────────────

    def _extract_module_signals(self, claims: list[ClaimVerificationResult]) -> Optional[ModuleSignalsSummary]:
        """Aggregate intermediate module signals across extracted claims."""
        if not claims:
            return None

        nli_verdicts: list[str] = []
        consistency_verdicts: list[str] = []
        temporal_verdicts: list[str] = []
        contradiction_flags: list[bool] = []
        reliability_scores: list[float] = []
        provenance_valid_flags: list[bool] = []
        supp_count = 0
        contra_count = 0
        disagreements_count = 0

        for c in claims:
            if c.nli_results:
                for nli in c.nli_results:
                    if hasattr(nli, "verdict"):
                        nli_verdicts.append(str(nli.verdict))
            if c.consistency_results:
                for cr in c.consistency_results:
                    if hasattr(cr, "status"):
                        consistency_verdicts.append(str(cr.status))
            if c.temporal_results:
                for tr in c.temporal_results:
                    if hasattr(tr, "verdict"):
                        temporal_verdicts.append(str(tr.verdict))
            if c.contradiction_analysis:
                if getattr(c.contradiction_analysis, "has_conflict", False):
                    contradiction_flags.append(True)
            if c.source_reliability:
                for sr in c.source_reliability:
                    if hasattr(sr, "reliability_score") and sr.reliability_score is not None:
                        reliability_scores.append(float(sr.reliability_score))
            if c.provenance_validation:
                for pv in c.provenance_validation:
                    if hasattr(pv, "valid") and not pv.valid:
                        provenance_valid_flags.append(False)
            if c.synthesis:
                supp_count += getattr(c.synthesis, "supporting_count", 0)
                contra_count += getattr(c.synthesis, "contradicting_count", 0)
                disagreements_count += getattr(c.synthesis, "disagreements_count", 0)

        avg_reliability = (sum(reliability_scores) / len(reliability_scores)) if reliability_scores else None

        return ModuleSignalsSummary(
            nli_verdicts=nli_verdicts,
            consistency_verdicts=consistency_verdicts,
            temporal_verdict=temporal_verdicts[0] if temporal_verdicts else None,
            contradiction_detected=any(contradiction_flags),
            source_reliability_average=round(avg_reliability, 3) if avg_reliability is not None else None,
            provenance_valid=all(provenance_valid_flags) if provenance_valid_flags else True,
            synthesis_supporting_count=supp_count,
            synthesis_contradicting_count=contra_count,
            synthesis_disagreements_count=disagreements_count,
        )

    # ── Single Case Execution ─────────────────────────────────────────────────

    def evaluate_case(self, record: BenchmarkRecord) -> EvaluationResultRecord:
        """
        Execute a single benchmark case through the verification pipeline with
        strict ground-truth isolation.
        """
        start_time = time.perf_counter()
        timestamp = datetime.now(timezone.utc).isoformat()
        git_commit = self.get_git_commit()
        config_fp = self.get_configuration_fingerprint()

        # Strict Ground-Truth Isolation:
        # Extract ONLY legitimate pipeline parameters; never pass expected_category,
        # gold_evidence, gold_source_ids, or annotation_rationale into verification.
        claim_text = record.claim_text
        scheme = record.scheme
        reference_date = record.reference_date
        retrieval_scheme = getattr(record, "retrieval_scheme", None)

        llm_client = getattr(self.service, "llm_client", None)
        if llm_client and hasattr(llm_client, "reset_token_usage"):
            try:
                llm_client.reset_token_usage()
            except Exception:
                pass

        try:
            # Submit to verification pipeline (strictly with persist=False for isolation)
            response: VerifyResponse = self.service.verify_answer(
                answer=claim_text,
                scheme=scheme,
                reference_date=reference_date,
                enable_external_search=self.config.enable_external_search,
                persist=False,
                retrieval_scheme=retrieval_scheme,
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            # Extract overall D8 decision category if present
            overall_cat = None
            if response.overall_decision and response.overall_decision.category:
                cat_val = response.overall_decision.category
                overall_cat = (
                    cat_val if isinstance(cat_val, DecisionCategory) else DecisionCategory(cat_val)
                )

            # Map extracted claims to benchmark prediction
            predicted_cat, mapping_status, extracted_claims, mapping_res = self._map_claims_to_prediction(
                input_claim=claim_text,
                claims=response.claims,
                overall_decision_category=overall_cat,
            )

            # Extract retrieved evidence metadata
            retrieved_ev_ids: list[str] = []
            retrieved_src_ids: list[str] = []
            retrieved_pages: list[int] = []
            retrieval_scores: list[float] = []

            for c in response.claims:
                for rev in getattr(c, "ranked_evidence", []):
                    if rev.evidence_id and rev.evidence_id not in retrieved_ev_ids:
                        retrieved_ev_ids.append(rev.evidence_id)
                    if hasattr(rev, "chunk_id") and rev.chunk_id:
                        retrieval_scores.append(round(getattr(rev, "ranking_score", 0.0), 4))
                    if getattr(rev, "start_page", None) is not None:
                        retrieved_pages.append(int(rev.start_page))

            # Deduce source IDs from retrieved evidence doc titles or IDs
            for c in response.claims:
                for rev in getattr(c, "ranked_evidence", []):
                    src_id = getattr(rev, "doc_title", None) or getattr(rev, "source_url", None)
                    if src_id and src_id not in retrieved_src_ids:
                        retrieved_src_ids.append(str(src_id))

            # Module signals
            module_signals = self._extract_module_signals(response.claims)

            # Decision details
            decision_strength = None
            decision_reasons: list[str] = []
            if response.overall_decision:
                decision_strength = response.overall_decision.decision_strength
                if response.overall_decision.summary:
                    decision_reasons.append(response.overall_decision.summary)
            elif response.claims and response.claims[0].final_decision:
                decision_strength = response.claims[0].final_decision.decision_strength
                decision_reasons.extend(response.claims[0].final_decision.reasons)

            # Execution status determination
            has_failed_claim = any(
                getattr(c, "status", "") in ("STAGE_FAILED", "MATCHER_FAILED", "MATCHER_INCOMPLETE", "ERROR")
                or getattr(c, "error_message", None) is not None
                or getattr(c, "final_decision", None) is None
                or getattr(getattr(c, "final_decision", None), "category", None) is None
                for c in response.claims
            )

            if response.status == "NO_CLAIMS_EXTRACTED":
                exec_status = ExecutionStatus.EXTRACTION_FAILED
                predicted_cat = None
            elif has_failed_claim:
                # Execution integrity: partial sub-claim failure MUST NOT be marked SUCCESS
                predicted_cat = None
                if mapping_res:
                    mapping_res.mapped_category = None
                    mapping_res.is_ambiguous = True

                quota_err = any(
                    any(phrase in (getattr(c, "error_message", "") or "").lower()
                        for phrase in ("quota exhausted", "quota exceeded", "tokens per day", "tpd", "resource_exhausted"))
                    for c in response.claims
                )
                rate_err = any(
                    any(phrase in (getattr(c, "error_message", "") or "").lower()
                        for phrase in ("rate limit", "per minute", "rpm", "tpm"))
                    for c in response.claims
                )
                timeout_err = any(
                    any(phrase in (getattr(c, "error_message", "") or "").lower()
                        for phrase in ("timeout", "timed out", "readtimeout"))
                    for c in response.claims
                )
                matcher_incomplete = any(
                    getattr(c, "status", "") == "MATCHER_INCOMPLETE"
                    or "MatcherIncompleteError" in (getattr(c, "error_message", "") or "")
                    for c in response.claims
                )
                matcher_failed = any(
                    getattr(c, "status", "") in ("MATCHER_FAILED", "MATCHER_ERROR")
                    or "Matcher" in (getattr(c, "error_message", "") or "")
                    for c in response.claims
                )
                classification_failed = any(
                    "classification" in (getattr(c, "error_message", "") or "").lower()
                    for c in response.claims
                )
                retrieval_failed = any(
                    "retrieval" in (getattr(c, "error_message", "") or "").lower()
                    for c in response.claims
                )

                if quota_err:
                    exec_status = ExecutionStatus.QUOTA_EXHAUSTED
                elif rate_err:
                    exec_status = ExecutionStatus.RATE_LIMITED
                elif timeout_err:
                    exec_status = ExecutionStatus.TIMEOUT
                elif matcher_incomplete:
                    exec_status = ExecutionStatus.MATCHER_INCOMPLETE
                elif matcher_failed:
                    exec_status = ExecutionStatus.MATCHER_FAILED
                elif classification_failed:
                    exec_status = ExecutionStatus.CLASSIFICATION_FAILED
                elif retrieval_failed:
                    exec_status = ExecutionStatus.RETRIEVAL_FAILED
                else:
                    exec_status = ExecutionStatus.STAGE_FAILED
            elif predicted_cat is not None:
                exec_status = ExecutionStatus.SUCCESS
            else:
                if mapping_res and mapping_res.mapping_status == ClaimMappingStatus.EXTRACTION_FAILURE:
                    exec_status = ExecutionStatus.EXTRACTION_FAILED
                else:
                    exec_status = ExecutionStatus.CLAIM_MAPPING_FAILED

            return EvaluationResultRecord(
                case_id=record.case_id,
                split=record.split,
                scheme=record.scheme,
                retrieval_scheme=getattr(record, "retrieval_scheme", None),
                input_claim=record.claim_text,
                predicted_category=predicted_cat,
                expected_category=record.expected_category,  # Ground truth attached only after prediction capture
                extracted_claims=extracted_claims,
                claim_mapping_status=mapping_status,
                claim_mapping=mapping_res,
                is_ambiguous_mapping=mapping_res.is_ambiguous,
                retrieved_evidence_ids=retrieved_ev_ids,
                retrieved_source_ids=retrieved_src_ids,
                retrieved_page_numbers=retrieved_pages,
                retrieval_scores=retrieval_scores,
                module_signals=module_signals,
                execution_status=exec_status,
                error_type=None,
                error_message=None,
                processing_time_ms=round(elapsed_ms, 2),
                evaluation_timestamp=timestamp,
                git_commit=git_commit,
                configuration_fingerprint=config_fp,
                overall_decision_category=overall_cat,
                decision_strength=decision_strength,
                decision_reasons=decision_reasons,
                input_tokens=(llm_client.get_token_usage().get("input_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
                output_tokens=(llm_client.get_token_usage().get("output_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
                total_tokens=(llm_client.get_token_usage().get("total_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
            )

        except (ClaimExtractionFailureError, Exception) as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            error_type = type(exc).__name__
            error_msg = str(exc)
            logger.error("Error evaluating case %s: [%s] %s", record.case_id, error_type, error_msg)

            # Inspect exception cause chain for quota exhaustion, rate limits, or timeouts
            curr: BaseException | None = exc
            is_quota = False
            is_rate = False
            is_timeout = False
            while curr is not None:
                if isinstance(curr, (GeminiQuotaExhaustedError, LLMQuotaExhaustedError)):
                    is_quota = True
                    error_type = type(curr).__name__
                    break
                if isinstance(curr, (GeminiRateLimitError, LLMRateLimitError)):
                    is_rate = True
                    error_type = type(curr).__name__
                    break
                if isinstance(curr, LLMTimeoutError):
                    is_timeout = True
                    error_type = type(curr).__name__
                    break
                msg = str(curr).lower()
                if (
                    "tokens per day" in msg
                    or "tpd" in msg
                    or (
                        ("quota exceeded" in msg or "quota exhausted" in msg or "resource_exhausted" in msg or "insufficient_quota" in msg)
                        and ("per day" in msg or "daily" in msg or "day" in msg or "rpd" in msg)
                    )
                ):
                    is_quota = True
                    error_type = "LLMQuotaExhaustedError"
                    break
                if "rate limit" in msg or "per minute" in msg or "rpm" in msg:
                    is_rate = True
                    error_type = "LLMRateLimitError"
                    break
                if isinstance(curr, (LLMTimeoutError, TimeoutError)) or type(curr).__name__ in ("TimeoutError", "LLMTimeoutError"):
                    is_timeout = True
                    error_type = type(curr).__name__
                    break
                curr = getattr(curr, "__cause__", None) or getattr(curr, "__context__", None)

            from verity.claims.matcher import (
                MatcherAPIError,
                MatcherError,
                MatcherIncompleteError,
                MatcherParsingError,
            )

            if is_quota:
                exec_status = ExecutionStatus.QUOTA_EXHAUSTED
            elif is_rate:
                exec_status = ExecutionStatus.RATE_LIMITED
            elif is_timeout or "timeout" in error_type.lower():
                exec_status = ExecutionStatus.TIMEOUT
            elif isinstance(exc, MatcherIncompleteError):
                exec_status = ExecutionStatus.MATCHER_INCOMPLETE
            elif isinstance(exc, MatcherParsingError):
                exec_status = ExecutionStatus.INVALID_RESPONSE
            elif isinstance(exc, MatcherAPIError):
                exec_status = ExecutionStatus.MODEL_API_FAILED
            elif isinstance(exc, MatcherError):
                exec_status = ExecutionStatus.MATCHER_FAILED
            elif isinstance(exc, ClaimExtractionFailureError):
                exec_status = ExecutionStatus.EXTRACTION_FAILED
            elif isinstance(exc, EvidenceRetrievalFailureError):
                exec_status = ExecutionStatus.RETRIEVAL_FAILED
            elif "API" in error_type or "Connection" in error_type:
                exec_status = ExecutionStatus.MODEL_API_FAILED
            else:
                exec_status = ExecutionStatus.PIPELINE_ERROR

            return EvaluationResultRecord(
                case_id=record.case_id,
                split=record.split,
                scheme=record.scheme,
                retrieval_scheme=getattr(record, "retrieval_scheme", None),
                input_claim=record.claim_text,
                predicted_category=None,
                expected_category=record.expected_category,
                extracted_claims=[],
                claim_mapping_status=ClaimMappingStatus.NO_MAPPING,
                claim_mapping=None,
                is_ambiguous_mapping=False,
                execution_status=exec_status,
                error_type=error_type,
                error_message=error_msg,
                processing_time_ms=round(elapsed_ms, 2),
                evaluation_timestamp=timestamp,
                git_commit=git_commit,
                configuration_fingerprint=config_fp,
                input_tokens=(llm_client.get_token_usage().get("input_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
                output_tokens=(llm_client.get_token_usage().get("output_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
                total_tokens=(llm_client.get_token_usage().get("total_tokens") if (llm_client and hasattr(llm_client, "get_token_usage")) else None),
            )

    # ── Batch Evaluation Workflow ─────────────────────────────────────────────

    def run_evaluation(
        self,
        records: Optional[Sequence[BenchmarkRecord]] = None,
    ) -> EvaluationRunManifest:
        """
        Execute automated evaluation across the selected benchmark dataset partition.

        Supports:
        - Partition filtering (DEV or TEST).
        - Explicit confirmation guard for TEST partition.
        - Scheme filtering.
        - Case limit and batch processing.
        - Incremental result writing to output JSONL file.
        - Resume capability without duplicate case execution.
        """
        run_id = f"eval-{uuid4().hex[:12]}"
        start_time = datetime.now(timezone.utc).isoformat()
        git_commit = self.get_git_commit()

        # 1. TEST Partition Guard Check
        if self.config.split == SplitType.TEST and not self.config.allow_test:
            raise ValueError(
                "TEST partition evaluation is protected to prevent premature evaluation leakage. "
                "Explicit confirmation (--allow-test) is required to run the held-out TEST partition."
            )

        # 2. Load and filter benchmark records
        all_records = list(records or load_benchmark_jsonl(self.config.dataset_path))

        # Deterministic ordering by case_id
        all_records.sort(key=lambda r: r.case_id)

        target_records = filter_records(
            all_records,
            split=self.config.split,
            scheme=self.config.scheme,
        )

        if self.config.case_ids:
            target_ids = set(self.config.case_ids)
            target_records = [r for r in target_records if r.case_id in target_ids]

        if self.config.limit is not None and self.config.limit > 0:
            target_records = target_records[: self.config.limit]

        # 3. Setup output file path
        if self.config.output_path:
            out_file = Path(self.config.output_path)
        else:
            split_tag = self.config.split.value.lower() if self.config.split else "all"
            date_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_dir = Path("data/evaluation/results")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"eval_{split_tag}_{date_tag}.jsonl"

        out_file.parent.mkdir(parents=True, exist_ok=True)

        # 4. Check for completed cases if resume is active
        completed_case_ids: set[str] = set()
        successful_records_by_id: dict[str, str] = {}
        if self.config.resume and out_file.is_file():
            with open(out_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        item = json.loads(line_str)
                    except Exception as exc:
                        logger.warning("Resume: skipping corrupted JSONL line %d in %s: %s", line_num, out_file, exc)
                        continue

                    if not isinstance(item, dict) or "case_id" not in item:
                        continue

                    cid = item["case_id"]

                    # Split boundary protection: ensure loaded record matches the target split
                    if self.config.split is not None:
                        rec_split = item.get("split")
                        if rec_split and rec_split != self.config.split.value:
                            raise ValueError(
                                f"Split mismatch on resume: output file {out_file} contains record '{cid}' "
                                f"with split='{rec_split}', but active evaluation run is configured for "
                                f"split='{self.config.split.value}'. Resume aborted to prevent cross-split contamination."
                            )

                    # Semantic Configuration Compatibility Checks (Hard Failures to Prevent Incompatible Mixing)
                    item_fp = item.get("configuration_fingerprint") or {}
                    active_fp = self.get_configuration_fingerprint()

                    # 1. Provider mismatch check (Hard Failure)
                    rec_prov = (item_fp.get("provider") or item_fp.get("llm_provider") or "").lower()
                    act_prov = (active_fp.get("provider") or active_fp.get("llm_provider") or "").lower()
                    if rec_prov and act_prov and rec_prov != act_prov:
                        raise ValueError(
                            f"Provider mismatch on resume: output file {out_file} contains record '{cid}' "
                            f"evaluated with provider='{rec_prov}', but active evaluation is configured for "
                            f"provider='{act_prov}'. Combining different providers in a single benchmark run is strictly prohibited."
                        )

                    # 2. Model mismatch check (Hard Failure)
                    rec_model = item_fp.get("model") or item_fp.get("llm_model") or ""
                    act_model = active_fp.get("model") or active_fp.get("llm_model") or ""
                    if rec_model and act_model and rec_model != act_model:
                        raise ValueError(
                            f"Model mismatch on resume: output file {out_file} contains record '{cid}' "
                            f"evaluated with model='{rec_model}', but active evaluation is configured for "
                            f"model='{act_model}'. Combining different models in a single benchmark run is strictly prohibited."
                        )

                    # 3. Benchmark dataset checksum check (Hard Failure)
                    rec_ds = item_fp.get("benchmark_dataset_checksum")
                    act_ds = active_fp.get("benchmark_dataset_checksum")
                    if rec_ds and act_ds and rec_ds != "unknown" and act_ds != "unknown" and rec_ds != act_ds:
                        raise ValueError(
                            f"Benchmark dataset checksum mismatch on resume: output file {out_file} contains record '{cid}' "
                            f"evaluated against benchmark checksum '{rec_ds}', but active benchmark checksum is '{act_ds}'. "
                            f"Resuming against a modified benchmark dataset is strictly prohibited."
                        )

                    # 4. Prompt fingerprint check (Hard Failure)
                    rec_pfp = item_fp.get("prompt_fingerprint")
                    act_pfp = active_fp.get("prompt_fingerprint")
                    if rec_pfp and act_pfp and rec_pfp != act_pfp:
                        raise ValueError(
                            f"Prompt fingerprint mismatch on resume: output file {out_file} contains record '{cid}' "
                            f"evaluated with prompt fingerprint '{rec_pfp}', but active prompt fingerprint is '{act_pfp}'. "
                            f"Resuming with modified prompts is strictly prohibited."
                        )

                    # 5. Generation temperature mismatch check (Hard Failure)
                    rec_temp = item_fp.get("temperature") if "temperature" in item_fp else item_fp.get("llm_temperature")
                    act_temp = active_fp.get("temperature") if "temperature" in active_fp else active_fp.get("llm_temperature")
                    if rec_temp is not None and act_temp is not None and abs(float(rec_temp) - float(act_temp)) > 1e-4:
                        raise ValueError(
                            f"Generation parameter mismatch on resume (temperature): output file {out_file} contains record '{cid}' "
                            f"evaluated with temperature={rec_temp}, but active temperature is {act_temp}."
                        )

                    # 6. Configuration fingerprint hash mismatch check (Hard Failure)
                    rec_fp_hash = item_fp.get("fingerprint_hash")
                    act_fp_hash = active_fp.get("fingerprint_hash")
                    if rec_fp_hash and act_fp_hash and rec_fp_hash != act_fp_hash:
                        raise ValueError(
                            f"Configuration fingerprint mismatch on resume: output file {out_file} contains record '{cid}' "
                            f"evaluated with fingerprint_hash='{rec_fp_hash}', but active evaluation has fingerprint_hash='{act_fp_hash}'. "
                            f"Resuming across incompatible evaluation profiles (e.g. Top-5 baseline vs Top-3 compact-schema) is strictly prohibited."
                        )

                    # Operational Differences (Advisory Warnings)
                    if item_fp.get("timeout") and active_fp.get("timeout") and item_fp.get("timeout") != active_fp.get("timeout"):
                        logger.warning(
                            "Resume advisory: record %s timeout (%ss) differs from active setting (%ss).",
                            cid, item_fp.get("timeout"), active_fp.get("timeout")
                        )

                    # Strict Case-Level Execution Completion Check:
                    # A case is only completed if execution_status is SUCCESS, predicted_category is non-null,
                    # and ALL extracted subclaims completed with non-null predicted_category.
                    claims = item.get("extracted_claims", [])
                    has_incomplete_claims = any(c.get("predicted_category") is None for c in claims)
                    is_valid_success = (
                        item.get("execution_status") == ExecutionStatus.SUCCESS.value
                        and item.get("predicted_category") is not None
                        and not has_incomplete_claims
                    )

                    if is_valid_success:
                        completed_case_ids.add(cid)
                        successful_records_by_id[cid] = line_str
                    else:
                        # If an earlier record for this case was successful, but a later one failed,
                        # remove it from completed cases so it will be retried
                        if cid in completed_case_ids:
                            completed_case_ids.remove(cid)
                            successful_records_by_id.pop(cid, None)

            logger.info("Resume active: identified %d successfully completed cases in %s", len(completed_case_ids), out_file)
            # Atomic rewrite with backup protection:
            # 1. Create a backup copy (.bak) before touching the existing result file
            import shutil
            bak_file = out_file.with_suffix(out_file.suffix + ".bak")
            try:
                shutil.copy2(out_file, bak_file)
            except Exception as bak_exc:
                logger.warning("Could not create backup of resume file %s: %s", out_file, bak_exc)

            # 2. Write to a temporary file in the same directory (guaranteeing same filesystem for atomic rename)
            tmp_file = out_file.with_suffix(out_file.suffix + f".tmp.{os.getpid()}")
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    for s_line in successful_records_by_id.values():
                        f.write(s_line + "\n")
                    f.flush()
                    os.fsync(f.fileno())

                # 3. Atomic replacement
                os.replace(tmp_file, out_file)
            except Exception as write_exc:
                logger.error("Atomic rewrite of %s failed: %s. Restoring from backup.", out_file, write_exc)
                if tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)
                if bak_file.exists():
                    shutil.copy2(bak_file, out_file)
                raise

        # 5. Incremental Execution
        total_selected = len(target_records)
        executed_count = 0
        success_count = 0
        failed_count = 0
        skipped_count = 0
        quota_exhausted = False

        logger.info(
            "Starting evaluation run %s: total_selected=%d, split=%s, scheme=%s, output=%s",
            run_id,
            total_selected,
            self.config.split,
            self.config.scheme or "ALL",
            out_file,
        )

        with open(out_file, "a", encoding="utf-8") as out_fp:
            for idx, rec in enumerate(target_records):
                # Skip if resuming and already completed
                if self.config.resume and rec.case_id in completed_case_ids:
                    skipped_count += 1
                    logger.debug("Skipping already completed case: %s", rec.case_id)
                    continue

                logger.info(
                    "[%d/%d] Evaluating %s (%s, %s)...",
                    idx + 1,
                    total_selected,
                    rec.case_id,
                    rec.scheme,
                    rec.split.value,
                )

                # Execute case
                result_record = self.evaluate_case(rec)
                executed_count += 1

                if result_record.execution_status == ExecutionStatus.SUCCESS:
                    success_count += 1
                else:
                    failed_count += 1

                # Incremental write and flush
                out_fp.write(result_record.model_dump_json() + "\n")
                out_fp.flush()

                # Clean halt on daily quota exhaustion
                if result_record.execution_status == ExecutionStatus.QUOTA_EXHAUSTED:
                    quota_exhausted = True
                    logger.warning(
                        "LLM daily quota exhausted at case %s. Cleanly pausing evaluation batch. "
                        "%d case(s) evaluated and preserved in %s. "
                        "Re-run with --resume once quota resets.",
                        rec.case_id,
                        executed_count,
                        out_file,
                    )
                    break

                # Optional rate-limiting delay between cases
                if self.config.rate_limit_delay_seconds > 0.0:
                    time.sleep(self.config.rate_limit_delay_seconds)

        end_time = datetime.now(timezone.utc).isoformat()

        manifest = EvaluationRunManifest(
            run_id=run_id,
            start_time=start_time,
            end_time=end_time,
            git_commit=git_commit,
            split=self.config.split.value if self.config.split else None,
            scheme_filter=self.config.scheme,
            total_cases_selected=total_selected,
            total_cases_executed=executed_count,
            successful_cases=success_count,
            failed_cases=failed_count,
            skipped_cases=skipped_count,
            output_file=str(out_file),
            configuration=self.get_configuration_fingerprint(),
            quota_exhausted=quota_exhausted,
        )

        logger.info(
            "Evaluation run %s completed: executed=%d, success=%d, failed=%d, skipped=%d in %s",
            run_id,
            executed_count,
            success_count,
            failed_count,
            skipped_count,
            out_file,
        )

        return manifest

    @classmethod
    def load_results(cls, output_file: Path | str) -> list[EvaluationResultRecord]:
        """
        Load evaluation results from output JSONL file, deduplicating and keeping
        the latest evaluation record for each case_id.
        """
        p = Path(output_file)
        if not p.is_file():
            return []

        records_by_id: dict[str, EvaluationResultRecord] = {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    record = EvaluationResultRecord.model_validate_json(line_str)
                    records_by_id[record.case_id] = record
                except Exception:
                    continue
        return list(records_by_id.values())

        return manifest
