"""
verity/evaluation/eval_runner_schema.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Typed Pydantic v2 schemas for the Verity AI Automated Evaluation Runner.

Enforces:
- Structured capture of verification pipeline predictions against benchmark cases.
- Ground-truth isolation contracts.
- Granular execution status tracking (differentiating execution errors from insufficient evidence).
- Provenance, retrieval scores, and diagnostic module signals.
- Configurable evaluation run manifests with Git commit and configuration fingerprints.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from verity.evaluation.benchmark_schema import SplitType
from verity.verification.final_decision import DecisionCategory


# ── Execution & Mapping Status Enumerations ───────────────────────────────────

class ExecutionStatus(str, Enum):
    """Execution status of an individual benchmark evaluation case."""

    SUCCESS = "SUCCESS"                            # Completed successfully through D8
    PIPELINE_ERROR = "PIPELINE_ERROR"              # Unhandled pipeline exception
    EXTRACTION_FAILED = "EXTRACTION_FAILED"        # C1 claim extractor failed or extracted 0 claims
    CLASSIFICATION_FAILED = "CLASSIFICATION_FAILED"# C2 claim classifier failed
    RETRIEVAL_FAILED = "RETRIEVAL_FAILED"          # C3 evidence retrieval crashed
    MATCHER_FAILED = "MATCHER_FAILED"              # C4 claim-evidence matcher failed (parsing, schema, etc.)
    MATCHER_INCOMPLETE = "MATCHER_INCOMPLETE"      # C4 matcher returned incomplete index coverage after retry
    CLAIM_MAPPING_FAILED = "CLAIM_MAPPING_FAILED"  # Unable to map extracted claims to benchmark
    MODEL_API_FAILED = "MODEL_API_FAILED"          # External LLM / network communication error
    INVALID_RESPONSE = "INVALID_RESPONSE"          # Malformed or unparseable structured response
    API_FAILURE = "API_FAILURE"                    # Alias for backwards compatibility
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"            # Daily LLM provider quota exhausted (pause batch)
    RATE_LIMITED = "RATE_LIMITED"                  # Transient per-minute rate limit encountered
    TIMEOUT = "TIMEOUT"                            # LLM or HTTP request timed out
    STAGE_FAILED = "STAGE_FAILED"                  # Intermediate verification stage failed
    PERSISTENCE_FAILED = "PERSISTENCE_FAILED"      # Database persistence failed
    SKIPPED = "SKIPPED"                            # Skipped due to resume or filter criteria


class ClaimMappingStatus(str, Enum):
    """Strategy used to map extracted claims back to the input benchmark claim."""

    EXACT_SINGLE_CLAIM = "EXACT_SINGLE_CLAIM"          # Exactly 1 claim extracted; 1:1 direct mapping
    BEST_TEXT_MATCH = "BEST_TEXT_MATCH"                # Multiple claims extracted; mapped to closest by string similarity
    MULTI_CLAIM_UNANIMOUS = "MULTI_CLAIM_UNANIMOUS"    # Multiple claims extracted; all shared identical D8 decision
    MULTI_CLAIM_SYNTHESIZED = "MULTI_CLAIM_SYNTHESIZED"# Multiple claims extracted; resolved using overall D8 synthesis
    AMBIGUOUS_MULTI_CLAIM = "AMBIGUOUS_MULTI_CLAIM"    # Multiple claims with conflicting decisions and no dominant match
    EXTRACTION_FAILURE = "EXTRACTION_FAILURE"          # Zero claims extracted from input
    NO_MAPPING = "NO_MAPPING"                          # Claim was skipped or pipeline errored before extraction


# ── Detailed Signal & Extracted Claim Models ──────────────────────────────────

class ExtractedClaimDetail(BaseModel):
    """Summary of an individual claim extracted by C1 during verification."""

    claim_id: str
    claim_text: str
    claim_index: int
    predicted_category: Optional[DecisionCategory] = None
    decision_strength: Optional[float] = None
    evidence_count: int = 0
    decision_reasons: list[str] = Field(default_factory=list)


class ClaimMappingResult(BaseModel):
    """Typed alignment result between benchmark input claim and pipeline output(s)."""

    mapped_category: Optional[DecisionCategory] = None
    mapping_status: ClaimMappingStatus
    mapping_confidence: float = 1.0
    extracted_claims: list[ExtractedClaimDetail] = Field(default_factory=list)
    primary_claim_id: Optional[str] = None
    primary_claim_text: Optional[str] = None
    is_ambiguous: bool = False
    mapping_notes: Optional[str] = None


class ModuleSignalsSummary(BaseModel):
    """Diagnostic signal summary captured across verification modules D1–D7."""

    nli_verdicts: list[str] = Field(default_factory=list)
    consistency_verdicts: list[str] = Field(default_factory=list)
    temporal_verdict: Optional[str] = None
    contradiction_detected: bool = False
    source_reliability_average: Optional[float] = None
    provenance_valid: bool = True
    synthesis_supporting_count: int = 0
    synthesis_contradicting_count: int = 0
    synthesis_disagreements_count: int = 0


# ── Evaluation Result Record ──────────────────────────────────────────────────

class EvaluationResultRecord(BaseModel):
    """
    Structured outcome of running a single benchmark case through the verification pipeline.
    """

    case_id: str = Field(
        ...,
        description="Unique benchmark case identifier (e.g. 'BENCH-PMK-001').",
    )
    split: SplitType = Field(
        ...,
        description="Evaluation partition of the benchmark case (DEV or TEST).",
    )
    scheme: str = Field(
        ...,
        description="Canonical government scheme under evaluation.",
    )
    retrieval_scheme: Optional[str] = Field(
        default=None,
        description="Runtime retrieval target scheme override used for candidate partitioning, if specified.",
    )
    input_claim: str = Field(
        ...,
        description="The atomic claim text submitted to the verification pipeline.",
    )
    predicted_category: Optional[DecisionCategory] = Field(
        default=None,
        description="Predicted D8 final decision category produced by the pipeline.",
    )
    expected_category: Optional[DecisionCategory] = Field(
        default=None,
        description="Ground-truth expected category (attached after prediction capture).",
    )
    extracted_claims: list[ExtractedClaimDetail] = Field(
        default_factory=list,
        description="All atomic claims extracted by C1 from the input claim text.",
    )
    claim_mapping_status: ClaimMappingStatus = Field(
        ...,
        description="Strategy used to align extracted claims to the benchmark prediction.",
    )
    claim_mapping: Optional[ClaimMappingResult] = Field(
        default=None,
        description="Structured claim mapping alignment result between input and extracted claims.",
    )
    is_ambiguous_mapping: bool = Field(
        default=False,
        description="Flag indicating if multiple extracted claims had conflicting decisions without a dominant match.",
    )
    retrieved_evidence_ids: list[str] = Field(
        default_factory=list,
        description="Chunk/evidence identifiers retrieved for this claim.",
    )
    retrieved_source_ids: list[str] = Field(
        default_factory=list,
        description="Source document IDs referenced by retrieved evidence.",
    )
    retrieved_page_numbers: list[int] = Field(
        default_factory=list,
        description="Page numbers of retrieved evidence passages.",
    )
    retrieval_scores: list[float] = Field(
        default_factory=list,
        description="Ranking scores of retrieved evidence passages.",
    )
    module_signals: Optional[ModuleSignalsSummary] = Field(
        default=None,
        description="Intermediate diagnostic signals generated by D1–D7.",
    )
    execution_status: ExecutionStatus = Field(
        ...,
        description="Operational execution status of this evaluation case.",
    )
    error_type: Optional[str] = Field(
        default=None,
        description="Exception class name if an error occurred during execution.",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Detailed error message if execution failed.",
    )
    processing_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Total pipeline execution duration in milliseconds.",
    )
    evaluation_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO timestamp when this case was evaluated.",
    )
    git_commit: str = Field(
        default="unknown",
        description="Git commit hash of the codebase at run time.",
    )
    configuration_fingerprint: dict[str, Any] = Field(
        default_factory=dict,
        description="Sanitized non-sensitive configuration parameters active during run.",
    )
    overall_decision_category: Optional[DecisionCategory] = Field(
        default=None,
        description="Answer-level overall D8 decision category synthesized across all claims.",
    )
    decision_strength: Optional[float] = Field(
        default=None,
        description="D8 confidence / decision strength score (0.0 to 1.0).",
    )
    decision_reasons: list[str] = Field(
        default_factory=list,
        description="D8 evidence-backed reasoning rationales.",
    )
    input_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Actual prompt/input token count from LLM provider telemetry.",
    )
    output_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Actual completion/output token count from LLM provider telemetry.",
    )
    total_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total token count (input + output) from LLM provider telemetry.",
    )


# ── Run Configuration & Manifest Models ───────────────────────────────────────

class EvaluationRunConfig(BaseModel):
    """
    Configuration parameters governing an automated evaluation run.
    """

    dataset_path: Path = Field(
        default=Path("data/evaluation/benchmark_dataset.jsonl"),
        description="Path to canonical benchmark JSONL dataset.",
    )
    output_path: Optional[Path] = Field(
        default=None,
        description="Path to write evaluation results JSONL. Auto-generated if omitted.",
    )
    split: Optional[SplitType] = Field(
        default=SplitType.DEV,
        description="Partition to evaluate (DEV or TEST). Defaults safely to DEV.",
    )
    scheme: Optional[str] = Field(
        default=None,
        description="Optional filter for a specific canonical scheme (e.g. 'PM-KISAN').",
    )
    case_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional explicit list of case IDs to evaluate (e.g. ['BENCH-PMK-001']).",
    )
    limit: Optional[int] = Field(
        default=5,
        ge=1,
        description="Maximum number of cases to evaluate. Defaults to 5 for safe sampling.",
    )
    batch_size: int = Field(
        default=5,
        ge=1,
        description="Number of cases per batch processing interval.",
    )
    resume: bool = Field(
        default=False,
        description="Skip previously completed case IDs present in output file.",
    )
    allow_test: bool = Field(
        default=False,
        description="Explicit confirmation required to execute the held-out TEST partition.",
    )
    enable_external_search: bool = Field(
        default=False,
        description="Whether to permit live external web retrieval (Tavily) during verification.",
    )
    rate_limit_delay_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional delay in seconds between case evaluations to prevent API throttling.",
    )
    persist: bool = Field(
        default=False,
        description="Whether to persist verification records to PostgreSQL (strictly False for evaluation).",
    )
    top_n_evidence: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of evidence passages retrieved and passed to C4 matching. Defaults to 5.",
    )
    compact_schema: bool = Field(
        default=False,
        description="Whether to use the compact C4 response schema for local LLM inference.",
    )
    enable_exclusion_precedence: bool = Field(
        default=True,
        description="Whether to enable condition-specific statutory exclusion precedence in D8 (Step D.0). Defaults to True for reference A0.",
    )
    enable_temporal_retrieval_filtering: bool = Field(
        default=True,
        description="Whether to enable reference-date-aware temporal candidate partitioning during retrieval. Defaults to True for reference A0.",
    )
    enable_scheme_isolation: bool = Field(
        default=True,
        description="Whether to prioritize same-scheme candidate passages over cross-scheme candidates during retrieval. Defaults to True for reference A0.",
    )
    enable_phase_aware_contradiction_handling: bool = Field(
        default=True,
        description="Whether to classify cross-phase policy discrepancies as low-severity policy version conflicts in D4. Defaults to True for reference A0.",
    )
    enable_runtime_scheme_alias_normalization: bool = Field(
        default=True,
        description="Whether to enable runtime scheme alias normalization during retrieval candidate filtering. Defaults to True for reference A0.",
    )
    enable_runtime_canonical_metadata_fallback: bool = Field(
        default=True,
        description="Whether to fall back to canonical registry dates (published_date, effective_date) when chunk dates are missing. Defaults to True for reference A0.",
    )
    simulate_temporal_metadata_loss: bool = Field(
        default=False,
        description="Whether to simulate temporal metadata loss by clearing in-chunk dates at the temporal validator input boundary for stress evaluation. Defaults to False.",
    )
    enable_bm25_hybrid_retrieval: bool = Field(
        default=False,
        description="Whether to enable hybrid BM25 lexical + FAISS dense retrieval with Reciprocal Rank Fusion (OPT-3). Defaults to False.",
    )
    enable_evidence_grounded_contradiction_gating: bool = Field(
        default=False,
        description="Whether to require grounded contradiction evidence before asserting refutation in D8 (OPT-2). Defaults to False.",
    )
    enable_calibrated_multiclause_aggregation: bool = Field(
        default=False,
        description="Whether to calibrate multi-clause sub-claim aggregation in D8 so >=60% supported without contradictions synthesizes to SUPPORTED (OPT-2). Defaults to False.",
    )
    enable_period_aware_numerical_consistency: bool = Field(
        default=False,
        description="Whether to enforce period-aware monetary alignment in D2 (C4-Revised). Defaults to False.",
    )
    enable_evidence_grounded_numeric_precedence: bool = Field(
        default=False,
        description="Whether to enforce evidence-grounded numerical contradiction precedence over irrelevant/inconsistent NLI entailment in D8 (C4-Revised). Defaults to False.",
    )
    enable_critical_claim_aggregation: bool = Field(
        default=False,
        description="Whether to prevent secondary supported clauses from masking contradicted core quantitative/exclusion claims in D8 overall aggregation (C4-Revised). Defaults to False.",
    )
    enable_ultra_compact_evidence_matching: bool = Field(
        default=False,
        description="Whether to use the ultra-compact C4 matcher schema omitting prose rationales during inference (L4/L5). Defaults to False.",
    )
    enable_deterministic_numeric_fast_path: bool = Field(
        default=False,
        description="Whether to use the 10-gate deterministic numerical fast path for eligible simple monetary claims (L5). Defaults to False.",
    )
    enable_ultra_compact_reliability_recovery: bool = Field(
        default=False,
        description="Whether to enable bounded schema repair and canonical compact fallback for ultra-compact C4 validation failures (L6/L7). Defaults to False.",
    )


class EvaluationRunManifest(BaseModel):
    """
    High-level metadata summary produced at the conclusion of an evaluation run.
    """

    run_id: str
    start_time: str
    end_time: str
    git_commit: str
    split: Optional[str] = None
    scheme_filter: Optional[str] = None
    total_cases_selected: int
    total_cases_executed: int
    successful_cases: int
    failed_cases: int
    skipped_cases: int
    output_file: str
    configuration: dict[str, Any]
    quota_exhausted: bool = False

