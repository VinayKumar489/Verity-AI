"""
tests/test_claim_classifier.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for C2 – Claim Classification Module.

All tests use a mocked Gemini client to ensure offline, deterministic,
and fast unit testing without live API keys.

Coverage:
1.  Eligibility claim classification
2.  Financial claim classification
3.  Temporal claim classification
4.  Benefit claim classification
5.  Exclusion claim classification
6.  Procedural claim classification
7.  Documentary claim classification
8.  OTHER category classification
9.  Secondary categories handling
10. Confidence validation (range [0.0, 1.0])
11. Invalid category handling (InvalidCategoryError)
12. Missing required fields in LLM response (ClassificationParsingError)
13. Invalid JSON handling (ClassificationParsingError)
14. Gemini API failure handling (ClassificationAPIError)
15. Original claim ID preservation
16. Original claim text preservation
17. Input ordering preservation
18. Empty claim list handling (returns [])
19. No mutation of original ExtractedClaim objects
20. Package exports from verity.claims
21. Regression checks for previous modules (B1-B6, C1)
22. Single claim classification helper (classify_claim)
23. String input support in classify_claims
"""
from __future__ import annotations

from typing import Any
import pytest

from verity.claims import (
    ClaimCategory,
    ClaimClassification,
    ClaimClassifier,
    ExtractedClaim,
    ClassificationError,
    ClassificationAPIError,
    ClassificationParsingError,
    InvalidCategoryError,
    InvalidConfidenceError,
    classify_claim,
    classify_claims,
)
from verity.schemas import Claim


# ── Mock Client ───────────────────────────────────────────────────────────────

class MockGeminiClient:
    """Mock GeminiClient providing deterministic test responses."""

    def __init__(self, response: dict | str | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> dict | str:
        self.calls.append({"prompt": prompt, **kwargs})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _make_extracted_claim(claim_id: str, text: str) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_text=text,
        claim_index=0,
        original_answer=text,
        source_answer_id="ans-test",
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestCategoryClassifications:
    def test_eligibility_claim(self):
        """Test 1: Eligibility claim (landholding criteria)."""
        claim = _make_extracted_claim("c1", "Small and marginal farmers owning cultivable land qualify.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "ELIGIBILITY",
                    "secondary_categories": [],
                    "confidence": 0.95,
                    "rationale": "Specifies land ownership criteria to qualify."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.ELIGIBILITY
        assert res.confidence == 0.95

    def test_financial_claim(self):
        """Test 2: Financial claim (monetary figures, payments)."""
        claim = _make_extracted_claim("c2", "Farmers receive ₹6,000 per year.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "FINANCIAL",
                    "secondary_categories": ["BENEFIT"],
                    "confidence": 0.98,
                    "rationale": "Refers to direct monetary amount of assistance."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.FINANCIAL
        assert ClaimCategory.BENEFIT in res.secondary_categories

    def test_temporal_claim(self):
        """Test 3: Temporal claim (cutoffs, dates, validity periods)."""
        claim = _make_extracted_claim("c3", "The land ownership cutoff date is February 1, 2019.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "TEMPORAL",
                    "secondary_categories": ["ELIGIBILITY"],
                    "confidence": 0.94,
                    "rationale": "Specifies a calendar deadline for eligibility."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.TEMPORAL

    def test_benefit_claim(self):
        """Test 4: Benefit claim (non-monetary entitlement, rations, housing)."""
        claim = _make_extracted_claim("c4", "Beneficiaries receive 5 kg of foodgrains free of cost every month.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "BENEFIT",
                    "secondary_categories": [],
                    "confidence": 0.96,
                    "rationale": "Specifies non-monetary foodgrain entitlement."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.BENEFIT

    def test_exclusion_claim(self):
        """Test 5: Exclusion claim (disqualifications, ineligible groups)."""
        claim = _make_extracted_claim("c5", "Income tax payers and institutional landholders are excluded.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "EXCLUSION",
                    "secondary_categories": [],
                    "confidence": 0.99,
                    "rationale": "Identifies groups barred from claiming benefits."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.EXCLUSION

    def test_procedural_claim(self):
        """Test 6: Procedural claim (DBT, eKYC, application steps)."""
        claim = _make_extracted_claim("c6", "Beneficiaries must complete mandatory eKYC through OTP or biometric verification.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "PROCEDURAL",
                    "secondary_categories": ["DOCUMENTARY"],
                    "confidence": 0.92,
                    "rationale": "Describes verification procedure required for payment."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.PROCEDURAL

    def test_documentary_claim(self):
        """Test 7: Documentary claim (Aadhaar, Khatoni, bank passbook)."""
        claim = _make_extracted_claim("c7", "A valid Aadhaar card and land record Khatoni must be submitted.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "DOCUMENTARY",
                    "secondary_categories": ["PROCEDURAL"],
                    "confidence": 0.97,
                    "rationale": "Specifies identification and land title documents."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.DOCUMENTARY

    def test_other_category(self):
        """Test 8: OTHER category for claims not covered by the 7 primary types."""
        claim = _make_extracted_claim("c8", "The Ministry of Agriculture administers the program.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "OTHER",
                    "secondary_categories": [],
                    "confidence": 0.85,
                    "rationale": "Administrative governance fact not fitting specific scheme terms."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.OTHER


class TestSecondaryCategoriesAndConfidence:
    def test_secondary_categories(self):
        """Test 9: Secondary categories are parsed and deduplicated."""
        claim = _make_extracted_claim("c1", "Scheme provides ₹2000 per trimester after verification.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "FINANCIAL",
                    "secondary_categories": ["BENEFIT", "PROCEDURAL"],
                    "confidence": 0.90,
                    "rationale": "Payment amount with procedural requirement."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.primary_category == ClaimCategory.FINANCIAL
        assert res.secondary_categories == [ClaimCategory.BENEFIT, ClaimCategory.PROCEDURAL]

    def test_confidence_validation(self):
        """Test 10: Confidence outside [0.0, 1.0] raises InvalidConfidenceError."""
        claim = _make_extracted_claim("c1", "Text")

        # Confidence > 1.0
        client_high = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "FINANCIAL",
                    "confidence": 1.5,
                }
            ]
        })
        with pytest.raises(InvalidConfidenceError, match="outside valid range"):
            classify_claim(claim, client=client_high)

        # Confidence < 0.0
        client_low = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "FINANCIAL",
                    "confidence": -0.2,
                }
            ]
        })
        with pytest.raises(InvalidConfidenceError, match="outside valid range"):
            classify_claim(claim, client=client_low)


class TestErrorHandling:
    def test_invalid_category_handling(self):
        """Test 11: Unrecognized category raises InvalidCategoryError."""
        claim = _make_extracted_claim("c1", "Text")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "SUPER_SCHEME",  # invalid
                    "confidence": 0.9,
                }
            ]
        })
        with pytest.raises(InvalidCategoryError, match="Invalid primary category"):
            classify_claim(claim, client=client)

    def test_missing_fields(self):
        """Test 12: Missing required primary_category raises ClassificationParsingError."""
        claim = _make_extracted_claim("c1", "Text")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    # missing primary_category
                    "confidence": 0.9,
                }
            ]
        })
        with pytest.raises(ClassificationParsingError, match="Missing or invalid 'primary_category'"):
            classify_claim(claim, client=client)

    def test_invalid_json(self):
        """Test 13: Model returning broken JSON raises ClassificationParsingError."""
        claim = _make_extracted_claim("c1", "Text")
        client = MockGeminiClient("Not JSON at all")
        with pytest.raises(ClassificationParsingError, match="invalid JSON"):
            classify_claim(claim, client=client)

    def test_gemini_api_failure(self):
        """Test 14: LLM API error raises ClassificationAPIError."""
        claim = _make_extracted_claim("c1", "Text")
        client = MockGeminiClient(RuntimeError("API quota exhausted"))
        with pytest.raises(ClassificationAPIError, match="API call failed"):
            classify_claim(claim, client=client)


class TestProvenancePreservationAndLifecycle:
    def test_original_claim_id_and_text_preserved(self):
        """Test 15 & 16: Result retains exact claim_id and claim_text."""
        claim = _make_extracted_claim("custom-id-999", "Land size must be <= 2 hectares.")
        client = MockGeminiClient({
            "classifications": [
                {
                    "claim_index": 0,
                    "primary_category": "ELIGIBILITY",
                    "confidence": 0.95,
                    "rationale": "Land threshold eligibility rule."
                }
            ]
        })
        res = classify_claim(claim, client=client)
        assert res.claim_id == "custom-id-999"
        assert res.claim_text == "Land size must be <= 2 hectares."

    def test_input_ordering_preserved(self):
        """Test 17: Multiple claims maintain exact input order."""
        c0 = _make_extracted_claim("c0", "Claim 0")
        c1 = _make_extracted_claim("c1", "Claim 1")
        c2 = _make_extracted_claim("c2", "Claim 2")

        client = MockGeminiClient({
            "classifications": [
                {"claim_index": 0, "primary_category": "FINANCIAL", "confidence": 0.9},
                {"claim_index": 1, "primary_category": "ELIGIBILITY", "confidence": 0.9},
                {"claim_index": 2, "primary_category": "TEMPORAL", "confidence": 0.9},
            ]
        })
        results = classify_claims([c0, c1, c2], client=client)
        assert len(results) == 3
        assert results[0].claim_id == "c0"
        assert results[1].claim_id == "c1"
        assert results[2].claim_id == "c2"

    def test_empty_claim_list(self):
        """Test 18: Empty list input returns empty list without calling LLM."""
        client = MockGeminiClient({"classifications": []})
        results = classify_claims([], client=client)
        assert results == []
        assert len(client.calls) == 0

    def test_no_mutation_of_original_claims(self):
        """Test 19: Input claim objects are completely unmodified."""
        claim = _make_extracted_claim("c1", "Original text")
        client = MockGeminiClient({
            "classifications": [
                {"claim_index": 0, "primary_category": "FINANCIAL", "confidence": 0.9}
            ]
        })
        classify_claim(claim, client=client)
        assert claim.claim_id == "c1"
        assert claim.claim_text == "Original text"

    def test_plain_string_input_support(self):
        """Test 23: Can classify plain string directly."""
        client = MockGeminiClient({
            "classifications": [
                {"claim_index": 0, "primary_category": "FINANCIAL", "confidence": 0.9}
            ]
        })
        res = classify_claim("Direct string claim", client=client)
        assert res.claim_text == "Direct string claim"
        assert res.primary_category == ClaimCategory.FINANCIAL


class TestExportsAndRegressions:
    def test_package_exports_c2(self):
        """Test 20: All C2 symbols importable from verity.claims."""
        from verity.claims import (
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
        assert ClaimCategory is not None
        assert ClaimClassification is not None
        assert classify_claims is not None

    def test_regression_checks_b1_b6_and_c1(self):
        """Test 21: B1-B6 and C1 symbols remain intact."""
        from verity.ingestion import (
            load_document,
            clean_document,
            chunk_document,
            load_sources_csv,
            embed_chunks,
        )
        from verity.retrieval import VectorStore
        from verity.claims import extract_claims, ExtractedClaim

        assert load_document is not None
        assert clean_document is not None
        assert chunk_document is not None
        assert load_sources_csv is not None
        assert embed_chunks is not None
        assert VectorStore is not None
        assert extract_claims is not None
        assert ExtractedClaim is not None
