"""
verity.claims – claim extraction and classification from LLM answers.

Currently implemented
---------------------
  C1 extractor  : ClaimExtractor, ExtractedClaim, extract_claims
  Exceptions    : ClaimExtractionError, ExtractionAPIError, ExtractionParsingError
  C2 classifier : ClaimCategory, ClaimClassification, ClaimClassifier,
                  classify_claim, classify_claims
  Exceptions    : ClassificationError, ClassificationAPIError, ClassificationParsingError,
                  InvalidCategoryError, InvalidConfidenceError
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

__all__ = [
    # C1
    "ClaimExtractor",
    "ExtractedClaim",
    "extract_claims",
    "ClaimExtractionError",
    "ExtractionAPIError",
    "ExtractionParsingError",
    # C2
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
]
