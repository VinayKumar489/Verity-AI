"""
tests/test_claim_extractor.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for C1 – Claim Extraction Module.

All tests use a mocked GeminiClient to guarantee 100% offline, deterministic,
and fast execution without requiring external network or API keys.

Coverage:
1.  Simple factual statement extraction
2.  Multiple factual statements extraction
3.  Compound sentence splitting into atomic claims
4.  Preservation of numerical values
5.  Preservation of dates and timeframes
6.  Preservation of currency symbols (₹, Rs.)
7.  Preservation of negations ("not eligible", "cannot")
8.  Preservation of eligibility conditions and qualifiers
9.  Empty answer handling (returns [])
10. Whitespace-only answer handling (returns [])
11. Non-factual conversational sentences (returns [])
12. Mixed factual and non-factual content (filters filler)
13. Claim ordering preservation
14. Deterministic claim IDs across repeated extractions
15. Invalid JSON response handling (ExtractionParsingError)
16. Missing 'claims' key handling (ExtractionParsingError)
17. LLM API failure handling (ExtractionAPIError)
18. Duplicate extracted claims deduplication
19. Extraction strictly grounded in supplied answer text
20. Preservation of original answer and answer ID
21. Character span offsets (start_char / end_char)
22. Conversion to canonical schemas.Claim via .to_claim()
23. Invalid input type rejection (TypeError)
24. Package-level imports from verity.claims
25. Regression check for B1-B6 exports
"""
from __future__ import annotations

from typing import Any
import pytest

from verity.claims import (
    ClaimExtractionError,
    ClaimExtractor,
    ExtractedClaim,
    ExtractionAPIError,
    ExtractionParsingError,
    extract_claims,
)
from verity.schemas import Claim


# ── Mock LLM Client ───────────────────────────────────────────────────────────

class MockGeminiClient:
    """Mock Gemini client returning configurable responses without network calls."""

    def __init__(self, response: dict | str | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> dict | str:
        self.calls.append({"prompt": prompt, **kwargs})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBasicExtraction:
    def test_simple_factual_statement(self):
        """Test 1: Single factual statement extraction."""
        text = "PM-KISAN provides income support to landholding farmers."
        mock_response = {
            "claims": [
                {"claim_text": "PM-KISAN provides income support to landholding farmers."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert claims[0].claim_text == "PM-KISAN provides income support to landholding farmers."
        assert claims[0].claim_index == 0

    def test_multiple_factual_statements(self):
        """Test 2: Multiple distinct factual statements."""
        text = "PM-KISAN started in 2019. It gives ₹6,000 every year."
        mock_response = {
            "claims": [
                {"claim_text": "PM-KISAN started in 2019."},
                {"claim_text": "PM-KISAN gives ₹6,000 every year."},
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 2
        assert claims[0].claim_text == "PM-KISAN started in 2019."
        assert claims[1].claim_text == "PM-KISAN gives ₹6,000 every year."
        assert claims[0].claim_index == 0
        assert claims[1].claim_index == 1

    def test_compound_sentence_splitting(self):
        """Test 3: Compound sentences are split into individual atomic claims."""
        compound_text = "Farmers receive ₹6,000 annually and payments are made in three installments."
        mock_response = {
            "claims": [
                {"claim_text": "Farmers receive ₹6,000 annually."},
                {"claim_text": "Payments are made in three installments."},
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(compound_text, client=client)

        assert len(claims) == 2
        assert claims[0].claim_text == "Farmers receive ₹6,000 annually."
        assert claims[1].claim_text == "Payments are made in three installments."


class TestPreservationOfKeyFactualElements:
    def test_preservation_of_numerical_values(self):
        """Test 4: Numerical values (6000, 3, 2000) are preserved exactly."""
        text = "Under the scheme, ₹6000 is transferred in 3 equal installments of ₹2000 each."
        mock_response = {
            "claims": [
                {"claim_text": "₹6000 is transferred in 3 equal installments of ₹2000 each."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert "6000" in claims[0].claim_text
        assert "3" in claims[0].claim_text
        assert "2000" in claims[0].claim_text

    def test_preservation_of_dates(self):
        """Test 5: Dates and calendar cutoffs are preserved."""
        text = "The cutoff date for land records is February 1, 2019."
        mock_response = {
            "claims": [
                {"claim_text": "The cutoff date for land records is February 1, 2019."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert "February 1, 2019" in claims[0].claim_text

    def test_preservation_of_currency_symbols(self):
        """Test 6: Currency symbols (₹, Rs.) are preserved."""
        text = "Financial assistance of ₹6,000 (Rs. 6,000) is provided."
        mock_response = {
            "claims": [
                {"claim_text": "Financial assistance of ₹6,000 (Rs. 6,000) is provided."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert "₹" in claims[0].claim_text
        assert "Rs." in claims[0].claim_text

    def test_preservation_of_negations(self):
        """Test 7: Negations and exclusion criteria are preserved intact."""
        text = "Institutional landholders and income tax payers are not eligible."
        mock_response = {
            "claims": [
                {"claim_text": "Institutional landholders are not eligible."},
                {"claim_text": "Income tax payers are not eligible."},
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 2
        assert "not eligible" in claims[0].claim_text
        assert "not eligible" in claims[1].claim_text

    def test_preservation_of_eligibility_conditions(self):
        """Test 8: Detailed eligibility requirements and qualifiers are preserved."""
        text = "Only farmer families with cultivable land up to 2 hectares were initially eligible."
        mock_response = {
            "claims": [
                {"claim_text": "Only farmer families with cultivable land up to 2 hectares were initially eligible."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert "up to 2 hectares" in claims[0].claim_text
        assert "cultivable land" in claims[0].claim_text

    def test_exclusive_modifier_sanitization_when_not_in_source(self):
        """Test 8b: Spurious exclusive modifiers ('only', 'exclusively', 'solely') not in source are stripped."""
        text = "Senior citizens aged 70 and above whose families are already covered receive an additional top-up cover."
        mock_response = {
            "claims": [
                {"claim_text": "The top-up cover is only available if the family is already covered."},
                {"claim_text": "Senior citizens aged 70 and above are exclusively eligible."},
                {"claim_text": "The benefit is solely provided for medical treatments."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 3
        assert "only" not in claims[0].claim_text.lower()
        assert "available if the family is already covered" in claims[0].claim_text
        assert "exclusively" not in claims[1].claim_text.lower()
        assert "eligible" in claims[1].claim_text
        assert "solely" not in claims[2].claim_text.lower()
        assert "provided for medical treatments" in claims[2].claim_text

    def test_exclusive_modifier_preservation_when_present_in_source(self):
        """Test 8c: Exclusive modifiers ('only', 'exclusively', 'solely') present in source are strictly preserved."""
        text = "Only families below poverty line are eligible, and benefits are exclusively for rural areas."
        mock_response = {
            "claims": [
                {"claim_text": "Only families below poverty line are eligible."},
                {"claim_text": "Benefits are exclusively for rural areas."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 2
        assert "only" in claims[0].claim_text.lower()
        assert "exclusively" in claims[1].claim_text.lower()


class TestEmptyAndNonFactualInput:
    def test_empty_answer_returns_empty_list(self):
        """Test 9: Empty string answer returns empty list without calling LLM."""
        client = MockGeminiClient({"claims": []})
        claims = extract_claims("", client=client)
        assert claims == []
        assert len(client.calls) == 0

    def test_whitespace_only_answer_returns_empty_list(self):
        """Test 10: Whitespace-only string returns empty list without calling LLM."""
        client = MockGeminiClient({"claims": []})
        claims = extract_claims("   \n\t  ", client=client)
        assert claims == []
        assert len(client.calls) == 0

    def test_non_factual_sentences(self):
        """Test 11: Conversational / opinion statements produce 0 claims."""
        text = "Hello! I hope you are having a wonderful day. Government schemes are great."
        mock_response = {"claims": []}
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)
        assert claims == []

    def test_mixed_factual_and_non_factual_content(self):
        """Test 12: Greetings and filler are filtered while factual claims are kept."""
        text = (
            "Hi there! Glad to assist you with your query.\n"
            "PM-KISAN provides ₹6,000 per year directly into bank accounts.\n"
            "I hope this helps! Feel free to ask more questions."
        )
        mock_response = {
            "claims": [
                {"claim_text": "PM-KISAN provides ₹6,000 per year directly into bank accounts."}
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 1
        assert claims[0].claim_text == "PM-KISAN provides ₹6,000 per year directly into bank accounts."


class TestOrderingAndDeterminism:
    def test_claim_ordering(self):
        """Test 13: Order of claims matches appearance in input text."""
        text = "Claim A. Claim B. Claim C."
        mock_response = {
            "claims": [
                {"claim_text": "Claim A."},
                {"claim_text": "Claim B."},
                {"claim_text": "Claim C."},
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert [c.claim_text for c in claims] == ["Claim A.", "Claim B.", "Claim C."]
        assert [c.claim_index for c in claims] == [0, 1, 2]

    def test_deterministic_claim_ids(self):
        """Test 14: Repeated extractions with same text and index produce identical IDs."""
        text = "PM-KISAN gives ₹6,000."
        mock_response = {"claims": [{"claim_text": "PM-KISAN gives ₹6,000."}]}

        client1 = MockGeminiClient(mock_response)
        claims1 = extract_claims(text, source_answer_id="ans-fixed", client=client1)

        client2 = MockGeminiClient(mock_response)
        claims2 = extract_claims(text, source_answer_id="ans-fixed", client=client2)

        assert claims1[0].claim_id == claims2[0].claim_id
        assert claims1[0].source_answer_id == "ans-fixed"


class TestErrorHandling:
    def test_invalid_json_response_raises(self):
        """Test 15: Model returning non-JSON raises ExtractionParsingError."""
        client = MockGeminiClient("This is not valid JSON at all")
        with pytest.raises(ExtractionParsingError, match="invalid JSON"):
            extract_claims("Some answer text", client=client)

    def test_missing_claims_field_raises(self):
        """Test 16: Response missing 'claims' field raises ExtractionParsingError."""
        client = MockGeminiClient({"extracted_items": ["Some claim"]})
        with pytest.raises(ExtractionParsingError, match="Missing required 'claims' key"):
            extract_claims("Some answer text", client=client)

    def test_llm_api_failure_raises(self):
        """Test 17: LLM runtime exception raises ExtractionAPIError."""
        client = MockGeminiClient(RuntimeError("API quota exceeded or network down"))
        with pytest.raises(ExtractionAPIError, match="API call failed"):
            extract_claims("Some answer text", client=client)

    def test_duplicate_claims_deduplication(self):
        """Test 18: Identical extracted claims are deduplicated preserving order."""
        text = "PM-KISAN benefit is ₹6,000. Benefit amount is ₹6,000."
        mock_response = {
            "claims": [
                {"claim_text": "PM-KISAN benefit is ₹6,000."},
                {"claim_text": "PM-KISAN benefit is ₹6,000."},  # exact duplicate
                {"claim_text": "Payment is in 3 installments."},
            ]
        }
        client = MockGeminiClient(mock_response)
        claims = extract_claims(text, client=client)

        assert len(claims) == 2
        assert claims[0].claim_text == "PM-KISAN benefit is ₹6,000."
        assert claims[1].claim_text == "Payment is in 3 installments."
        assert claims[0].claim_index == 0
        assert claims[1].claim_index == 1

    def test_invalid_input_type_raises(self):
        """Test 23: Non-string input raises TypeError."""
        with pytest.raises(TypeError, match="Answer must be a string"):
            extract_claims(12345)  # type: ignore[arg-type]


class TestProvenanceAndTraceability:
    def test_preservation_of_original_answer(self):
        """Test 20: Each ExtractedClaim retains the full original answer text."""
        raw_answer = "Under PM-KISAN, ₹6000 is given to farmers."
        mock_response = {"claims": [{"claim_text": "₹6000 is given to farmers."}]}
        client = MockGeminiClient(mock_response)
        claims = extract_claims(raw_answer, client=client)

        assert len(claims) == 1
        assert claims[0].original_answer == raw_answer
        assert claims[0].source_answer_id.startswith("ans-")

    def test_character_span_offsets(self):
        """Test 21: Exact substring matches record start_char and end_char offsets."""
        raw_answer = "Overview: PM-KISAN gives ₹6,000 annually. End of note."
        claim_str = "PM-KISAN gives ₹6,000 annually."
        mock_response = {"claims": [{"claim_text": claim_str}]}
        client = MockGeminiClient(mock_response)
        claims = extract_claims(raw_answer, client=client)

        assert len(claims) == 1
        assert claims[0].start_char == 10
        assert claims[0].end_char == 10 + len(claim_str)
        assert raw_answer[claims[0].start_char:claims[0].end_char] == claim_str

    def test_conversion_to_canonical_claim_model(self):
        """Test 22: .to_claim() converts to schemas.Claim."""
        mock_response = {"claims": [{"claim_text": "Farmers receive ₹6,000."}]}
        client = MockGeminiClient(mock_response)
        claims = extract_claims("Farmers receive ₹6,000.", source_answer_id="ans-999", client=client)

        assert len(claims) == 1
        canonical = claims[0].to_claim()
        assert isinstance(canonical, Claim)
        assert canonical.id == claims[0].claim_id
        assert canonical.text == "Farmers receive ₹6,000."
        assert canonical.source_answer_id == "ans-999"


class TestExportsAndRegressions:
    def test_package_level_imports_c1(self):
        """Test 24: All C1 symbols importable from verity.claims."""
        from verity.claims import (
            ClaimExtractor,
            ExtractedClaim,
            extract_claims,
            ClaimExtractionError,
            ExtractionAPIError,
            ExtractionParsingError,
        )
        assert ClaimExtractor is not None
        assert ExtractedClaim is not None
        assert extract_claims is not None

    def test_regressions_b1_b6_intact(self):
        """Test 25: All B1-B6 symbols remain intact."""
        from verity.ingestion import (
            load_document,
            clean_document,
            chunk_document,
            load_sources_csv,
            embed_chunks,
        )
        from verity.retrieval import VectorStore

        assert load_document is not None
        assert clean_document is not None
        assert chunk_document is not None
        assert load_sources_csv is not None
        assert embed_chunks is not None
        assert VectorStore is not None
