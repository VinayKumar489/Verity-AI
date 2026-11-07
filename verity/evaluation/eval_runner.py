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
    ClaimMappingStatus,
    EvaluationResultRecord,
    EvaluationRunConfig,
    EvaluationRunManifest,
    ExecutionStatus,
    ExtractedClaimDetail,
    ModuleSignalsSummary,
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

    def get_configuration_fingerprint(self) -> dict[str, Any]:
        """
        Produce a sanitized, non-sensitive dictionary of active configuration parameters.
        Zero credentials, passwords, or connection strings are ever included.
        """
        if self._config_fingerprint is not None:
            return self._config_fingerprint

        settings = get_settings()

        fp = {
            "llm_model": settings.llm.model,
            "llm_temperature": settings.llm.temperature,
            "embedding_model": settings.embedding.model_name,
            "embedding_dimension": getattr(settings.embedding, "embedding_dim", getattr(settings.vector_store, "embedding_dimension", 384)),
            "vector_store_storage_path": settings.vector_store.storage_path,
            "search_max_results": settings.search.max_results,
            "search_min_local_threshold": getattr(settings.search, "min_local_similarity_threshold", 0.65),
            "persistence_enabled_default": settings.database.persist_runs,
            "runner_external_search": self.config.enable_external_search,
        }

        # Deterministic hash of configuration state
        fp_str = json.dumps(fp, sort_keys=True)
        fp["fingerprint_hash"] = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()[:16]

        self._config_fingerprint = fp
        return self._config_fingerprint

    # ── Claim-to-Prediction Mapping ───────────────────────────────────────────

    def _map_claims_to_prediction(
        self,
        input_claim: str,
        claims: list[ClaimVerificationResult],
        overall_decision_category: Optional[DecisionCategory],
    ) -> tuple[Optional[DecisionCategory], ClaimMappingStatus, list[ExtractedClaimDetail]]:
        """
        Align the input benchmark claim with extracted pipeline claims and assign
        the predicted D8 category with an explicit mapping status.
        """
        if not claims:
            return None, ClaimMappingStatus.EXTRACTION_FAILURE, []

        extracted_details: list[ExtractedClaimDetail] = []
        for c in claims:
            cat = None
            strength = None
            if c.final_decision and c.final_decision.category:
                cat = (
                    c.final_decision.category
                    if isinstance(c.final_decision.category, DecisionCategory)
                    else DecisionCategory(c.final_decision.category)
                )
                strength = c.final_decision.decision_strength

            extracted_details.append(
                ExtractedClaimDetail(
                    claim_id=c.claim_id,
                    claim_text=c.claim_text,
                    claim_index=c.claim_index,
                    predicted_category=cat,
                    decision_strength=strength,
                    evidence_count=c.evidence_count,
                )
            )

        # Case 1: Exactly 1 claim extracted (1:1 direct mapping)
        if len(claims) == 1:
            predicted = extracted_details[0].predicted_category or overall_decision_category
            return predicted, ClaimMappingStatus.EXACT_SINGLE_CLAIM, extracted_details

        # Case 2: Multiple claims extracted - evaluate text similarity
        norm_input = input_claim.strip().lower()
        similarities = [
            difflib.SequenceMatcher(None, norm_input, c.claim_text.strip().lower()).ratio()
            for c in claims
        ]
        best_idx = int(max(range(len(similarities)), key=lambda i: similarities[i]))
        best_sim = similarities[best_idx]

        # Check if one claim is clearly dominant by similarity
        other_sims = [s for i, s in enumerate(similarities) if i != best_idx]
        is_distinct_best = not other_sims or (best_sim >= 0.85 and (best_sim - max(other_sims)) > 0.15)

        if is_distinct_best and extracted_details[best_idx].predicted_category:
            return (
                extracted_details[best_idx].predicted_category,
                ClaimMappingStatus.BEST_TEXT_MATCH,
                extracted_details,
            )

        # Check if all sub-claims have unanimous decision
        non_null_cats = {d.predicted_category for d in extracted_details if d.predicted_category}
        if len(non_null_cats) == 1:
            return (
                list(non_null_cats)[0],
                ClaimMappingStatus.MULTI_CLAIM_UNANIMOUS,
                extracted_details,
            )

        # Fallback to D8 overall synthesis if available
        if overall_decision_category is not None:
            return (
                overall_decision_category,
                ClaimMappingStatus.MULTI_CLAIM_SYNTHESIZED,
                extracted_details,
            )

        # Ambiguous multi-claim outcome
        return None, ClaimMappingStatus.AMBIGUOUS_MULTI_CLAIM, extracted_details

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

        try:
            # Submit to verification pipeline (strictly with persist=False for isolation)
            response: VerifyResponse = self.service.verify_answer(
                answer=claim_text,
                scheme=scheme,
                reference_date=reference_date,
                enable_external_search=self.config.enable_external_search,
                persist=False,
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
            predicted_cat, mapping_status, extracted_claims = self._map_claims_to_prediction(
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
            if response.status == "NO_CLAIMS_EXTRACTED":
                exec_status = ExecutionStatus.EXTRACTION_FAILED
            elif predicted_cat is not None:
                exec_status = ExecutionStatus.SUCCESS
            else:
                exec_status = ExecutionStatus.CLAIM_MAPPING_FAILED

            return EvaluationResultRecord(
                case_id=record.case_id,
                split=record.split,
                scheme=record.scheme,
                input_claim=record.claim_text,
                predicted_category=predicted_cat,
                expected_category=record.expected_category,  # Ground truth attached only after prediction capture
                extracted_claims=extracted_claims,
                claim_mapping_status=mapping_status,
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
            )

        except (ClaimExtractionFailureError, Exception) as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            error_type = type(exc).__name__
            error_msg = str(exc)
            logger.error("Error evaluating case %s: [%s] %s", record.case_id, error_type, error_msg)

            # Differentiate error type for execution status
            if isinstance(exc, ClaimExtractionFailureError):
                exec_status = ExecutionStatus.EXTRACTION_FAILED
            elif isinstance(exc, EvidenceRetrievalFailureError):
                exec_status = ExecutionStatus.RETRIEVAL_FAILED
            elif "API" in error_type or "Connection" in error_type or "Timeout" in error_type:
                exec_status = ExecutionStatus.API_FAILURE
            else:
                exec_status = ExecutionStatus.PIPELINE_ERROR

            return EvaluationResultRecord(
                case_id=record.case_id,
                split=record.split,
                scheme=record.scheme,
                input_claim=record.claim_text,
                predicted_category=None,
                expected_category=record.expected_category,
                extracted_claims=[],
                claim_mapping_status=ClaimMappingStatus.NO_MAPPING,
                execution_status=exec_status,
                error_type=error_type,
                error_message=error_msg,
                processing_time_ms=round(elapsed_ms, 2),
                evaluation_timestamp=timestamp,
                git_commit=git_commit,
                configuration_fingerprint=config_fp,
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
        if self.config.resume and out_file.is_file():
            with open(out_file, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if line_str:
                        try:
                            item = json.loads(line_str)
                            if "case_id" in item:
                                completed_case_ids.add(item["case_id"])
                        except Exception:
                            continue
            logger.info("Resume active: identified %d previously evaluated cases in %s", len(completed_case_ids), out_file)

        # 5. Incremental Execution
        total_selected = len(target_records)
        executed_count = 0
        success_count = 0
        failed_count = 0
        skipped_count = 0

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
