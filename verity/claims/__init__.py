"""
verity.claims – claim extraction, classification, and claim-evidence matching.

Currently implemented
---------------------
  C1 extractor  : ClaimExtractor, ExtractedClaim, extract_claims
  Exceptions    : ClaimExtractionError, ExtractionAPIError, ExtractionParsingError
  C2 classifier : ClaimCategory, ClaimClassification, ClaimClassifier,
                  classify_claim, classify_claims
  Exceptions    : ClassificationError, ClassificationAPIError, ClassificationParsingError,
                  InvalidCategoryError, InvalidConfidenceError
  C4 matcher    : MatchRelationship, ClaimEvidenceMatch, ClaimEvidenceMatcher,
                  match_claim_evidence, match_claims_with_evidence_batch,
                  get_claim_evidence_matcher
  Exceptions    : MatcherError, MatcherAPIError, MatcherParsingError,
                  InvalidRelationshipError, InvalidConfidenceError
"""
from verity.claims.extractor import (
    ClaimExtractor,
    ExtractedClaim,
    extract_claims,
    ClaimExtractionError,
    ExtractionAPIError,
    ExtractionParsingError,
)
from verity.claims.classifier import (
    ClaimCategory,
    ClaimClassification,
    ClaimClassifier,
    classify_claim,
    classify_claims,
    ClassificationError,
    ClassificationAPIError,
    ClassificationParsingError,
    InvalidCategoryError,
    InvalidConfidenceError,
)
from verity.claims.matcher import (
    MatchRelationship,
    ClaimEvidenceMatch,
    ClaimEvidenceMatcher,
    match_claim_evidence,
    match_claims_with_evidence_batch,
    get_claim_evidence_matcher,
    MatcherError,
    MatcherAPIError,
    MatcherParsingError,
    MatcherIncompleteError,
    InvalidRelationshipError,
    InvalidConfidenceError as MatcherConfidenceError,
)

__all__ = [
    # C1 – Claim Extraction
    "ClaimExtractor",
    "ExtractedClaim",
    "extract_claims",
    "ClaimExtractionError",
    "ExtractionAPIError",
    "ExtractionParsingError",
    # C2 – Claim Classification
    "ClaimCategory",
    "ClaimClassification",
    "ClaimClassifier",
    "classify_claim",
    "classify_claims",
    "ClassificationError",
    "ClassificationAPIError",
    "ClassificationParsingError",
    "InvalidCategoryError",
    "InvalidConfidenceError",
    # C4 – Claim-Evidence Matching
    "MatchRelationship",
    "ClaimEvidenceMatch",
    "ClaimEvidenceMatcher",
    "match_claim_evidence",
    "match_claims_with_evidence_batch",
    "get_claim_evidence_matcher",
    "MatcherError",
    "MatcherAPIError",
    "MatcherParsingError",
    "MatcherIncompleteError",
    "InvalidRelationshipError",
    "MatcherConfidenceError",
]
