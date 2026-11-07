"""
tests/test_claim_matcher.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for C4 – Claim-Evidence Matching Module.

Uses a mocked GeminiClient to guarantee 100% offline, deterministic,
and fast unit testing without live API keys.

Coverage:
1.  Direct supporting evidence (SUPPORTS)
2.  Directly contradicting evidence (CONTRADICTS)
3.  Partially supporting evidence (PARTIALLY_SUPPORTS)
4.  Irrelevant evidence (NOT_RELEVANT)
5.  Insufficient evidence (INSUFFICIENT_EVIDENCE)
6.  Numeric mismatch handling (e.g. ₹10,000 vs ₹6,000)
7.  Date mismatch handling (e.g. 2024 vs 2019)
8.  Negation mismatch handling ("eligible" vs "not eligible")
9.  Eligibility qualifier mismatch handling
10. Exclusion criteria evaluation
11. Missing metadata handling in EvidenceResult
12. Provenance preservation in ClaimEvidenceMatch
13. Confidence score validation (range [0.0, 1.0])
14. Malformed JSON error handling (MatcherParsingError)
15. Invalid relationship label error handling (InvalidRelationshipError)
16. LLM API failure error handling (MatcherAPIError)
17. Empty evidence handling (returns [])
18. Multiple evidence passages matching for one claim
19. Batch claim isolation (strictly no cross-claim contamination)
20. Batch input-order preservation
21. Regression checks for B1-B6 and C1-C3 APIs
"""
from __future__ import annotations

from typing import Any
import pytest

from verity.claims import (
    ClaimEvidenceMatch,
    ClaimEvidenceMatcher,
    ExtractedClaim,
    InvalidConfidenceError,
    InvalidRelationshipError,
    MatchRelationship,
    MatcherAPIError,
    MatcherError,
    MatcherParsingError,
    match_claim_evidence,
    match_claims_with_evidence_batch,
)
from verity.retrieval import EvidenceResult


# ── Mock Client & Helpers ─────────────────────────────────────────────────────

class MockGeminiClient:
    """Mock Gemini client providing deterministic test responses."""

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


def _make_evidence_result(
    evidence_id: str = "ev-1",
    text: str = "Sample evidence passage.",
    claim_id: str = "claim-1",
    scheme: str = "PM-KISAN",
    source_id: str | None = "PMK_2020",
    published_date: str | None = "2020-02-01",
    effective_date: str | None = "2020-02-01",
    version_label: str | None = "v1.0",
    authority_tier: int | None = 1,
    start_page: int = 1,
    end_page: int = 2,
    metadata: dict[str, Any] | None = None,
) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=evidence_id,
        claim_id=claim_id,
        chunk_id=f"chunk-{evidence_id}",
        evidence_text=text,
        similarity_score=0.92,
        source_id=source_id,
        scheme=scheme,
        doc_title=f"Guidelines {scheme}",
        source_url="https://pmkisan.gov.in/doc.pdf",
        published_date=published_date,
        effective_date=effective_date,
        version_label=version_label,
        authority_tier=authority_tier,
        start_page=start_page,
        end_page=end_page,
        source_file="data/raw/pm_kisan/doc.pdf",
        metadata=metadata or {"doc_type": "pdf"},
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRelationshipSemantics:
    def test_direct_supporting_evidence(self):
        """Test 1: Direct support relationship."""
        claim = _make_extracted_claim("c1", "Under PM-KISAN, farmers receive ₹6,000 per year.")
        ev = _make_evidence_result("ev-1", "The scheme provides ₹6,000 per year to eligible farmer families.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "SUPPORTS",
                    "confidence": 0.98,
                    "rationale": "Evidence directly confirms ₹6,000 per year payment to farmers.",
                    "matched_details": ["₹6,000 per year", "farmers as beneficiaries"],
                    "conflicting_details": [],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.SUPPORTS
        assert match.confidence == 0.98
        assert "₹6,000 per year" in match.matched_details

    def test_directly_contradicting_evidence(self):
        """Test 2: Direct contradiction relationship."""
        claim = _make_extracted_claim("c2", "Institutional landholders are eligible for PM-KISAN.")
        ev = _make_evidence_result("ev-2", "Institutional landholders are explicitly excluded from PM-KISAN.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "CONTRADICTS",
                    "confidence": 0.99,
                    "rationale": "Evidence explicitly excludes institutional landholders.",
                    "matched_details": [],
                    "conflicting_details": ["Institutional landholders are excluded, not eligible"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.CONTRADICTS
        assert match.confidence == 0.99
        assert len(match.conflicting_details) > 0

    def test_partially_supporting_evidence(self):
        """Test 3: Partial support relationship."""
        claim = _make_extracted_claim("c3", "Farmers receive ₹6,000 per year in four equal installments.")
        ev = _make_evidence_result("ev-3", "Under PM-KISAN, ₹6,000 is given per year in three 4-monthly installments of ₹2,000.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "PARTIALLY_SUPPORTS",
                    "confidence": 0.90,
                    "rationale": "Supports annual amount ₹6,000, but contradicts installment count (3 installments, not 4).",
                    "matched_details": ["₹6,000 annual amount"],
                    "conflicting_details": ["Installment frequency (3 vs 4)"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.PARTIALLY_SUPPORTS
        assert match.confidence == 0.90

    def test_not_relevant_evidence(self):
        """Test 4: Not relevant evidence relationship."""
        claim = _make_extracted_claim("c4", "Farmers receive ₹6,000 annually under PM-KISAN.")
        ev = _make_evidence_result("ev-4", "PMAY-G provides financial assistance of ₹1.20 lakh for house construction in plain areas.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "NOT_RELEVANT",
                    "confidence": 0.95,
                    "rationale": "Passage discusses PMAY-G housing assistance, not PM-KISAN income support.",
                    "matched_details": [],
                    "conflicting_details": [],
                    "missing_details": ["Entire PM-KISAN claim"],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.NOT_RELEVANT

    def test_insufficient_evidence(self):
        """Test 5: Insufficient evidence relationship."""
        claim = _make_extracted_claim("c5", "PM-KISAN cutoff date was extended to 2024.")
        ev = _make_evidence_result("ev-5", "The Ministry published an update regarding scheme operation in 2024.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "INSUFFICIENT_EVIDENCE",
                    "confidence": 0.85,
                    "rationale": "Passage mentions scheme operation in 2024 but does not specify if the landownership cutoff date was extended.",
                    "matched_details": [],
                    "conflicting_details": [],
                    "missing_details": ["Cutoff date extension verification"],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.INSUFFICIENT_EVIDENCE


class TestFactualMismatchNuances:
    def test_numeric_mismatch(self):
        """Test 6: Numerical figure mismatch flagged as contradiction."""
        claim = _make_extracted_claim("c6", "PM-KISAN provides ₹10,000 annually.")
        ev = _make_evidence_result("ev-6", "The financial assistance is ₹6,000 per year.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "CONTRADICTS",
                    "confidence": 0.99,
                    "rationale": "Direct contradiction on monetary amount (₹10,000 claimed vs ₹6,000 official).",
                    "matched_details": ["Annual financial assistance"],
                    "conflicting_details": ["₹10,000 vs ₹6,000"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.CONTRADICTS

    def test_date_mismatch(self):
        """Test 7: Date mismatch flagged as contradiction."""
        claim = _make_extracted_claim("c7", "PM-KISAN was launched in 2024.")
        ev = _make_evidence_result("ev-7", "The PM-KISAN scheme became effective on 1st December 2018 and was launched in February 2019.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "CONTRADICTS",
                    "confidence": 0.98,
                    "rationale": "Launch date contradicts (2024 claimed vs 2018/2019 official).",
                    "matched_details": [],
                    "conflicting_details": ["2024 vs 2019 launch"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.CONTRADICTS

    def test_negation_mismatch(self):
        """Test 8: Negation mismatch flagged as contradiction."""
        claim = _make_extracted_claim("c8", "Income tax payers are eligible for the PM-KISAN scheme.")
        ev = _make_evidence_result("ev-8", "All persons who paid Income Tax in the last assessment year are not eligible.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "CONTRADICTS",
                    "confidence": 0.99,
                    "rationale": "Claim asserts eligibility for income tax payers while official guidelines explicitly exclude them.",
                    "matched_details": [],
                    "conflicting_details": ["Eligible vs Not Eligible"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.CONTRADICTS

    def test_eligibility_qualifier_mismatch(self):
        """Test 9: Eligibility criteria qualifier mismatch."""
        claim = _make_extracted_claim("c9", "All rural residents are eligible for PM-KISAN.")
        ev = _make_evidence_result("ev-9", "Only landholding farmer families with cultivable land in their names are eligible.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "CONTRADICTS",
                    "confidence": 0.95,
                    "rationale": "Scheme requires landownership; not all rural residents qualify.",
                    "matched_details": [],
                    "conflicting_details": ["Rural residents in general vs landholding farmers"],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.CONTRADICTS

    def test_exclusion_criteria(self):
        """Test 10: Exclusion criteria confirmed as SUPPORTS."""
        claim = _make_extracted_claim("c10", "Doctors, engineers, and chartered accountants are excluded from PM-KISAN.")
        ev = _make_evidence_result("ev-10", "Professionals like Doctors, Engineers, Lawyers, Chartered Accountants are not eligible for benefits.")
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "SUPPORTS",
                    "confidence": 0.98,
                    "rationale": "Evidence explicitly lists doctors, engineers, and CAs as excluded professional categories.",
                    "matched_details": ["Exclusion of doctors, engineers, and CAs"],
                    "conflicting_details": [],
                    "missing_details": [],
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.relationship == MatchRelationship.SUPPORTS


class TestProvenanceAndMetadataHandling:
    def test_missing_metadata_handling(self):
        """Test 11: Evidence with None metadata fields handled cleanly."""
        claim = _make_extracted_claim("c11", "Some claim text.")
        ev = _make_evidence_result(
            "ev-11",
            "Passage text.",
            source_id=None,
            published_date=None,
            effective_date=None,
            version_label=None,
            authority_tier=None,
        )
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "SUPPORTS",
                    "confidence": 0.90,
                    "rationale": "Supports.",
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.source_id is None
        assert match.published_date is None
        assert match.effective_date is None
        assert match.version_label is None
        assert match.authority_tier is None

    def test_provenance_preservation(self):
        """Test 12: Complete provenance (source_id, url, pages, dates) preserved in match."""
        claim = _make_extracted_claim("c12", "Some claim text.")
        ev = _make_evidence_result(
            "ev-12",
            "Passage text.",
            scheme="PM-KISAN",
            source_id="PMK_2020_GUIDELINES",
            published_date="2020-02-01",
            effective_date="2018-12-01",
            version_label="2020 Revised",
            authority_tier=1,
            start_page=3,
            end_page=4,
        )
        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "SUPPORTS",
                    "confidence": 0.95,
                    "rationale": "Confirmed.",
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        (match,) = matcher.match(claim, ev)

        assert match.claim_id == "c12"
        assert match.evidence_id == "ev-12"
        assert match.scheme == "PM-KISAN"
        assert match.source_id == "PMK_2020_GUIDELINES"
        assert match.published_date == "2020-02-01"
        assert match.effective_date == "2018-12-01"
        assert match.version_label == "2020 Revised"
        assert match.authority_tier == 1
        assert match.start_page == 3
        assert match.end_page == 4


class TestValidationAndErrorHandling:
    def test_confidence_validation(self):
        """Test 13: Confidence outside [0.0, 1.0] raises InvalidConfidenceError."""
        claim = _make_extracted_claim("c", "Text")
        ev = _make_evidence_result()

        client_high = MockGeminiClient({
            "matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": 1.2, "rationale": "R"}]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client_high)
        with pytest.raises(InvalidConfidenceError, match="outside valid range"):
            matcher.match(claim, ev)

        client_low = MockGeminiClient({
            "matches": [{"evidence_index": 0, "relationship": "SUPPORTS", "confidence": -0.1, "rationale": "R"}]
        })
        matcher_low = ClaimEvidenceMatcher(llm_client=client_low)
        with pytest.raises(InvalidConfidenceError, match="outside valid range"):
            matcher_low.match(claim, ev)

    def test_malformed_json_error(self):
        """Test 14: Non-JSON response raises MatcherParsingError."""
        claim = _make_extracted_claim("c", "Text")
        ev = _make_evidence_result()
        client = MockGeminiClient("Broken non-JSON text")
        matcher = ClaimEvidenceMatcher(llm_client=client)

        with pytest.raises(MatcherParsingError, match="invalid JSON"):
            matcher.match(claim, ev)

    def test_invalid_relationship_label_error(self):
        """Test 15: Invalid relationship label raises InvalidRelationshipError."""
        claim = _make_extracted_claim("c", "Text")
        ev = _make_evidence_result()
        client = MockGeminiClient({
            "matches": [{"evidence_index": 0, "relationship": "CONFIRMED_TRUE", "confidence": 0.9, "rationale": "R"}]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)

        with pytest.raises(InvalidRelationshipError, match="Invalid relationship"):
            matcher.match(claim, ev)

    def test_api_error_propagation(self):
        """Test 16: API errors raise MatcherAPIError without silent fallback."""
        claim = _make_extracted_claim("c", "Text")
        ev = _make_evidence_result()
        client = MockGeminiClient(RuntimeError("Gemini 503 Service Unavailable"))
        matcher = ClaimEvidenceMatcher(llm_client=client)

        with pytest.raises(MatcherAPIError, match="matching API call failed"):
            matcher.match(claim, ev)

    def test_empty_evidence_handling(self):
        """Test 17: Empty evidence list returns [] without calling LLM."""
        claim = _make_extracted_claim("c", "Text")
        client = MockGeminiClient({"matches": []})
        matcher = ClaimEvidenceMatcher(llm_client=client)

        matches = matcher.match(claim, [])
        assert matches == []
        assert len(client.calls) == 0


class TestMultipleEvidenceAndBatchIsolation:
    def test_multiple_evidence_passages_for_one_claim(self):
        """Test 18: Multiple passages evaluated in a single call."""
        claim = _make_extracted_claim("c-multi", "PM-KISAN payment is ₹6,000 in 3 installments.")
        ev1 = _make_evidence_result("ev-1", "Passage 1 describes ₹6,000 per year.")
        ev2 = _make_evidence_result("ev-2", "Passage 2 mentions payments in 3 equal installments.")

        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "PARTIALLY_SUPPORTS",
                    "confidence": 0.90,
                    "rationale": "Passage 1 confirms amount but not installment count.",
                },
                {
                    "evidence_index": 1,
                    "relationship": "PARTIALLY_SUPPORTS",
                    "confidence": 0.90,
                    "rationale": "Passage 2 confirms 3 installments.",
                },
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)
        results = matcher.match(claim, [ev1, ev2])

        assert len(results) == 2
        assert results[0].evidence_id == "ev-1"
        assert results[1].evidence_id == "ev-2"

    def test_batch_claim_isolation_and_order(self):
        """Test 19 & 20: Batch matching isolates results by claim_id and maintains order."""
        c1 = _make_extracted_claim("c1", "Claim text 1")
        c2 = _make_extracted_claim("c2", "Claim text 2")

        ev1 = _make_evidence_result("ev-1", "Evidence for C1", claim_id="c1")
        ev2 = _make_evidence_result("ev-2", "Evidence for C2", claim_id="c2")

        client = MockGeminiClient({
            "matches": [
                {
                    "evidence_index": 0,
                    "relationship": "SUPPORTS",
                    "confidence": 0.95,
                    "rationale": "Matched.",
                }
            ]
        })
        matcher = ClaimEvidenceMatcher(llm_client=client)

        batch_input = [(c1, [ev1]), (c2, [ev2])]
        batch_results = match_claims_with_evidence_batch(batch_input, matcher=matcher)

        assert list(batch_results.keys()) == ["c1", "c2"]
        assert len(batch_results["c1"]) == 1
        assert len(batch_results["c2"]) == 1

        # Strict isolation: c1 matches only ev1, c2 matches only ev2
        assert batch_results["c1"][0].claim_id == "c1"
        assert batch_results["c1"][0].evidence_id == "ev-1"
        assert batch_results["c2"][0].claim_id == "c2"
        assert batch_results["c2"][0].evidence_id == "ev-2"


class TestExportsAndRegressions:
    def test_package_exports_c4(self):
        """Test 21a: C4 symbols exported from verity.claims."""
        from verity.claims import (
            MatchRelationship,
            ClaimEvidenceMatch,
            ClaimEvidenceMatcher,
            match_claim_evidence,
            match_claims_with_evidence_batch,
            get_claim_evidence_matcher,
            MatcherError,
            MatcherAPIError,
            MatcherParsingError,
            InvalidRelationshipError,
            InvalidConfidenceError,
        )
        assert MatchRelationship is not None
        assert ClaimEvidenceMatch is not None
        assert ClaimEvidenceMatcher is not None
        assert match_claim_evidence is not None

    def test_regressions_b1_b6_and_c1_c3(self):
        """Test 21b: Regression checks that all previous APIs remain intact."""
        from verity.ingestion import load_document, embed_chunks
        from verity.retrieval import VectorStore, retrieve_evidence
        from verity.claims import extract_claims, classify_claim

        assert load_document is not None
        assert embed_chunks is not None
        assert VectorStore is not None
        assert retrieve_evidence is not None
        assert extract_claims is not None
        assert classify_claim is not None
