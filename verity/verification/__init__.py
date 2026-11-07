"""
verity.verification
~~~~~~~~~~~~~~~~~~~
Verification modules for Verity AI:
- D1: Natural Language Inference (NLI) Verification.
- D2: Numerical and Rule-Based Consistency Verification.
- D3: Temporal and Policy-Version Validation.
- D4: Cross-Evidence Contradiction Analysis.
"""
# ── D1 NLI Verification ───────────────────────────────────────────────────────
from verity.verification.nli import (
    NLIConfigError,
    NLIError,
    NLIInferenceError,
    NLIInputError,
    NLILabel,
    NLIModelError,
    NLIResult,
    NLIVerifier,
    get_nli_verifier,
    resolve_label_indices,
    verify_evidence,
    verify_nli,
    verify_nli_batch,
)

# ── D2 Numerical and Rule-Based Consistency Verification ──────────────────────
from verity.verification.fact_extractor import (
    ConsistencyError,
    Fact,
    FactExtractionError,
    FactExtractor,
    FactType,
    InvalidFactInputError,
    extract_facts,
)
from verity.verification.fact_normalizer import (
    FactNormalizationError,
    FactNormalizer,
    normalize_fact,
    normalize_facts,
    parse_indian_number,
)
from verity.verification.consistency import (
    ComparisonStatus,
    ConsistencyChecker,
    ConsistencyResult,
    FactComparison,
    FactComparisonError,
    check_consistency,
    check_consistency_batch,
    get_consistency_checker,
)

# ── D3 Temporal and Policy-Version Validation ─────────────────────────────────
from verity.verification.temporal import (
    CircularSupersessionError,
    InvalidTemporalInputError,
    PolicyVersionGraph,
    SourceVersionInfo,
    TemporalDateError,
    TemporalError,
    TemporalStatus,
    TemporalValidationResult,
    TemporalValidator,
    get_temporal_validator,
    parse_date_safe,
    resolve_source_version,
    validate_temporal,
    validate_temporal_batch,
)

# ── D4 Cross-Evidence Contradiction Analysis ──────────────────────────────────
from verity.verification.contradiction import (
    ConflictSeverity,
    ConflictType,
    ContradictionAnalysisResult,
    ContradictionAnalyzer,
    ContradictionError,
    EvidenceConflict,
    InvalidContradictionInputError,
    MismatchedClaimError,
    analyze_contradictions,
    analyze_contradictions_batch,
    get_contradiction_analyzer,
)

# ── D5 Source Reliability and Authority Assessment ───────────────────────────
from verity.verification.source_reliability import (
    AuthorityTier,
    DocumentType,
    InvalidReliabilityConfigError,
    InvalidSourceInputError,
    MetadataIntegrityStatus,
    ReliabilityLabel,
    SourceReliabilityAssessor,
    SourceReliabilityConfig,
    SourceReliabilityError,
    SourceReliabilityResult,
    assess_source_reliability,
    assess_source_reliability_batch,
    get_source_reliability_assessor,
)

# ── D6 Source Freshness and Provenance Validation ─────────────────────────────
from verity.verification.provenance import (
    DocumentFingerprintRegistry,
    DocumentIntegrityStatus,
    FreshnessStatus,
    InvalidProvenanceConfigError,
    InvalidProvenanceInputError,
    ProvenanceError,
    ProvenanceValidationConfig,
    ProvenanceValidationResult,
    ProvenanceValidator,
    SourceIdentityStatus,
    TraceabilityStatus,
    compute_file_sha256,
    get_provenance_validator,
    validate_provenance,
    validate_provenance_batch,
)

# ── D7 Verification Signal Aggregation and Evidence Synthesis ─────────────────
from verity.verification.signal_aggregator import (
    AggregatorError,
    ClaimEvidenceSynthesis,
    DisagreementSeverity,
    DisagreementType,
    InvalidBundleInputError,
    MissingSignalReason,
    SignalAggregator,
    SignalAggregatorConfig,
    SignalAssociation,
    SignalAssociationError,
    SignalDisagreement,
    VerificationSignalBundle,
    aggregate_claim_signals,
    aggregate_claim_signals_batch,
    get_signal_aggregator,
)

# ── D8 Evidence-Aware Final Decision Engine ───────────────────────────────────
from verity.verification.final_decision import (
    ClaimDecision,
    DecisionCategory,
    DecisionConfig,
    DecisionEngineError,
    DecisionReason,
    EligibleEvidence,
    EvidenceAwareDecisionEngine,
    FinalDecisionResult,
    InvalidDecisionInputError,
    OverallAnswerDecision,
    get_decision_engine,
    make_final_decision,
)

__all__ = [
    # D1
    "NLILabel",
    "NLIResult",
    "NLIVerifier",
    "NLIError",
    "NLIModelError",
    "NLIInferenceError",
    "NLIInputError",
    "NLIConfigError",
    "resolve_label_indices",
    "verify_nli",
    "verify_nli_batch",
    "verify_evidence",
    "get_nli_verifier",
    # D2 Extraction
    "FactType",
    "Fact",
    "FactExtractor",
    "extract_facts",
    "ConsistencyError",
    "FactExtractionError",
    "InvalidFactInputError",
    # D2 Normalization
    "FactNormalizer",
    "normalize_fact",
    "normalize_facts",
    "parse_indian_number",
    "FactNormalizationError",
    # D2 Comparison
    "ComparisonStatus",
    "FactComparison",
    "ConsistencyResult",
    "ConsistencyChecker",
    "check_consistency",
    "check_consistency_batch",
    "get_consistency_checker",
    "FactComparisonError",
    # D3 Temporal Validation
    "TemporalStatus",
    "TemporalValidationResult",
    "SourceVersionInfo",
    "PolicyVersionGraph",
    "TemporalValidator",
    "validate_temporal",
    "validate_temporal_batch",
    "resolve_source_version",
    "get_temporal_validator",
    "parse_date_safe",
    "TemporalError",
    "TemporalDateError",
    "CircularSupersessionError",
    "InvalidTemporalInputError",
    # D4 Contradiction Analysis
    "ConflictType",
    "ConflictSeverity",
    "EvidenceConflict",
    "ContradictionAnalysisResult",
    "ContradictionAnalyzer",
    "analyze_contradictions",
    "analyze_contradictions_batch",
    "get_contradiction_analyzer",
    "ContradictionError",
    "InvalidContradictionInputError",
    "MismatchedClaimError",
    # D5 Source Reliability
    "AuthorityTier",
    "DocumentType",
    "MetadataIntegrityStatus",
    "ReliabilityLabel",
    "SourceReliabilityConfig",
    "SourceReliabilityResult",
    "SourceReliabilityAssessor",
    "assess_source_reliability",
    "assess_source_reliability_batch",
    "get_source_reliability_assessor",
    "SourceReliabilityError",
    "InvalidSourceInputError",
    "InvalidReliabilityConfigError",
    # D6 Provenance and Freshness
    "SourceIdentityStatus",
    "TraceabilityStatus",
    "DocumentIntegrityStatus",
    "FreshnessStatus",
    "DocumentFingerprintRegistry",
    "ProvenanceValidationConfig",
    "ProvenanceValidationResult",
    "ProvenanceValidator",
    "compute_file_sha256",
    "validate_provenance",
    "validate_provenance_batch",
    "get_provenance_validator",
    "ProvenanceError",
    "InvalidProvenanceInputError",
    "InvalidProvenanceConfigError",
    # D7 Signal Aggregation and Evidence Synthesis
    "DisagreementType",
    "DisagreementSeverity",
    "MissingSignalReason",
    "SignalAssociation",
    "SignalDisagreement",
    "VerificationSignalBundle",
    "ClaimEvidenceSynthesis",
    "SignalAggregatorConfig",
    "SignalAggregator",
    "aggregate_claim_signals",
    "aggregate_claim_signals_batch",
    "get_signal_aggregator",
    "AggregatorError",
    "InvalidBundleInputError",
    "SignalAssociationError",
    # D8 Evidence-Aware Final Decision Engine
    "DecisionCategory",
    "DecisionReason",
    "EligibleEvidence",
    "ClaimDecision",
    "OverallAnswerDecision",
    "FinalDecisionResult",
    "DecisionConfig",
    "EvidenceAwareDecisionEngine",
    "get_decision_engine",
    "make_final_decision",
    "DecisionEngineError",
    "InvalidDecisionInputError",
]
