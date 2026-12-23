"""
tests/test_consistency.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for verity/verification/consistency.py (D2 Consistency Engine).

Tests context-aware comparison between claims and official evidence passages,
covering monetary values, percentages, dates, durations, quantities, polarities,
missing values, context ambiguity, batch processing, and C5 provenance preservation.
"""
from __future__ import annotations

import pytest

from verity.claims.extractor import ExtractedClaim
from verity.claims.matcher import ClaimEvidenceMatch, MatchRelationship
from verity.retrieval.ranker import RankedEvidence
from verity.schemas import Claim
from verity.verification.consistency import (
    ComparisonStatus,
    ConsistencyChecker,
    ConsistencyResult,
    FactComparison,
    InvalidFactInputError,
    check_consistency,
    check_consistency_batch,
    get_consistency_checker,
)


class TestNumericalAndMonetaryComparison:
    def test_exact_monetary_match(self):
        claim = "Farmers receive ₹6,000 annually under the scheme."
        evidence = "The scheme provides a benefit of ₹6,000 per year to eligible families."
        res = check_consistency(claim, evidence)

        assert res.matched_count >= 1
        assert res.mismatched_count == 0
        assert res.overall_status == "CONSISTENT"

        comp = [c for c in res.comparisons if c.comparison_type == "CURRENCY"][0]
        assert comp.status == ComparisonStatus.MATCH
        assert comp.claim_fact is not None and comp.claim_fact.normalized_value == 6000.0
        assert comp.evidence_fact is not None and comp.evidence_fact.normalized_value == 6000.0

    def test_monetary_mismatch(self):
        claim = "Farmers receive ₹10,000 per year."
        evidence = "Under the guidelines, farmers receive ₹6,000 per year."
        res = check_consistency(claim, evidence)

        assert res.mismatched_count >= 1
        assert res.overall_status == "INCONSISTENT"

        comp = [c for c in res.comparisons if c.comparison_type == "CURRENCY"][0]
        assert comp.status == ComparisonStatus.MISMATCH
        assert comp.claim_fact is not None and comp.claim_fact.normalized_value == 10000.0
        assert comp.evidence_fact is not None and comp.evidence_fact.normalized_value == 6000.0

    def test_irrelevant_monetary_values_not_cross_matched(self):
        """
        The annual benefit of ₹6,000 must pair with the evidence annual benefit of ₹6,000,
        not with the ₹2 lakh income ceiling.
        """
        claim = "Farmers receive ₹6,000 annually."
        evidence = "Farmers receive ₹6,000 annually and ₹2 lakh is the income threshold."
        res = check_consistency(claim, evidence)

        # ₹6,000 should match
        matched_curr = [
            c for c in res.comparisons
            if c.comparison_type == "CURRENCY" and c.status == ComparisonStatus.MATCH
        ]
        assert len(matched_curr) == 1
        assert matched_curr[0].claim_fact.normalized_value == 6000.0
        assert matched_curr[0].evidence_fact.normalized_value == 6000.0

        # ₹2 lakh should be an unpaired evidence fact
        unpaired_curr = [
            c for c in res.comparisons
            if c.status == ComparisonStatus.EVIDENCE_VALUE_NOT_FOUND
        ]
        assert len(unpaired_curr) == 1
        assert unpaired_curr[0].evidence_fact.normalized_value == 200000.0

    def test_central_scheme_currency_not_paired_with_state_top_up(self):
        """Central PM-KISAN installment (₹2,000) does not pair with state top-up amount (₹4,000)."""
        claim = "Each installment of the PM-KISAN scheme is Rs. 2,000."
        evidence = "Under Rythu Bharosa, the state government provides a top-up installment of Rs. 4,000 to eligible farmers."
        res = check_consistency(claim, evidence)

        # State top-up Rs 4000 must NOT mismatch central claim Rs 2000
        mismatched = [c for c in res.comparisons if c.status == ComparisonStatus.MISMATCH]
        assert len(mismatched) == 0

    def test_macro_budget_does_not_mismatch_per_beneficiary_assistance(self):
        """Macro scheme budget (₹8,000 crore) does not pair as a mismatch against per-connection assistance (₹1,600)."""
        claim = "The Central Government provides financial assistance of Rs. 1,600 per connection for a 14.2 kg cylinder."
        evidence = "Under the scheme, Rs 8000 crore has been earmarked for providing five crore LPG connections to Women from BPL Households."
        res = check_consistency(claim, evidence)

        # Rs 8000 crore is a macro budget; it must NOT create a MISMATCH against Rs 1600 per connection
        mismatched = [c for c in res.comparisons if c.status == ComparisonStatus.MISMATCH]
        assert len(mismatched) == 0

    def test_itemized_subcomponent_does_not_mismatch_aggregate_package(self):
        """Itemized sub-clause breakdown (cylinder security deposit ₹1,250) does not mismatch aggregate assistance (₹1,600)."""
        claim = "Under PMUY, the financial assistance provided is Rs. 1,600 per connection."
        evidence = "The cash assistance covers: Security Deposit of Cylinder – Rs. 1250 for 14.2 kg cylinder and Pressure Regulator – Rs. 150."
        res = check_consistency(claim, evidence)

        # Cylinder deposit Rs 1250 must NOT mismatch the total assistance package Rs 1600
        mismatched = [c for c in res.comparisons if c.status == ComparisonStatus.MISMATCH]
        assert len(mismatched) == 0

    def test_cylinder_variant_scope_separated(self):
        """Package option for 5 kg cylinder (₹1,150) does not mismatch 14.2 kg cylinder claim (₹1,600)."""
        claim = "Financial assistance of Rs. 1,600 is provided for a 14.2 kg cylinder connection."
        evidence = "Assistance of Rs. 1150 for a 5 kg cylinder connection."
        res = check_consistency(claim, evidence)

        mismatched = [c for c in res.comparisons if c.status == ComparisonStatus.MISMATCH]
        assert len(mismatched) == 0


class TestPercentageComparison:
    def test_percentage_match(self):
        claim = "Central government provides 40% of the cost."
        evidence = "The central contribution is 40 percent."
        res = check_consistency(claim, evidence)
        pct_comp = [c for c in res.comparisons if c.comparison_type == "PERCENTAGE"][0]
        assert pct_comp.status == ComparisonStatus.MATCH

    def test_percentage_mismatch(self):
        claim = "The subsidy is 50% for modern equipment."
        evidence = "The subsidy is 40% for modern equipment."
        res = check_consistency(claim, evidence)
        pct_comp = [c for c in res.comparisons if c.comparison_type == "PERCENTAGE"][0]
        assert pct_comp.status == ComparisonStatus.MISMATCH
        assert res.overall_status == "INCONSISTENT"


class TestDateAndYearComparison:
    def test_date_match(self):
        claim = "The scheme takes effect on 01-04-2024."
        evidence = "Effective date of implementation is 1 April 2024."
        res = check_consistency(claim, evidence)
        date_comp = [c for c in res.comparisons if c.comparison_type == "DATE"][0]
        assert date_comp.status == ComparisonStatus.MATCH

    def test_date_mismatch(self):
        claim = "Implementation starts on 01-04-2024."
        evidence = "Implementation starts on 01-04-2023."
        res = check_consistency(claim, evidence)
        date_comp = [c for c in res.comparisons if c.comparison_type == "DATE"][0]
        assert date_comp.status == ComparisonStatus.MISMATCH

    def test_year_match(self):
        claim = "Initiated in 2019."
        evidence = "Scheme was officially rolled out in 2019."
        res = check_consistency(claim, evidence)
        year_comp = [c for c in res.comparisons if c.comparison_type == "YEAR"][0]
        assert year_comp.status == ComparisonStatus.MATCH


class TestDurationComparison:
    def test_duration_same_unit_mismatch(self):
        claim = "The scheme validity is 3 years."
        evidence = "The scheme validity is 5 years."
        res = check_consistency(claim, evidence)
        dur_comp = [c for c in res.comparisons if c.comparison_type == "DURATION"][0]
        assert dur_comp.status == ComparisonStatus.MISMATCH

    def test_duration_cross_unit_match(self):
        """3 years should match 36 months."""
        claim = "The repayment period is 3 years."
        evidence = "The repayment period is 36 months."
        res = check_consistency(claim, evidence)
        dur_comp = [c for c in res.comparisons if c.comparison_type == "DURATION"][0]
        assert dur_comp.status == ComparisonStatus.MATCH


class TestQuantityComparison:
    def test_quantity_match(self):
        claim = "Payment is divided into 3 installments."
        evidence = "Assistance is disbursed in 3 installments."
        res = check_consistency(claim, evidence)
        q_comp = [c for c in res.comparisons if c.comparison_type == "QUANTITY"][0]
        assert q_comp.status == ComparisonStatus.MATCH

    def test_quantity_mismatch(self):
        claim = "Payment is divided into 4 installments."
        evidence = "Assistance is disbursed in 3 installments."
        res = check_consistency(claim, evidence)
        q_comp = [c for c in res.comparisons if c.comparison_type == "QUANTITY"][0]
        assert q_comp.status == ComparisonStatus.MISMATCH

    def test_incompatible_quantities_not_matched(self):
        """3 installments vs 2 hectares should not be compared as matching numbers."""
        claim = "Benefit is paid in 3 installments."
        evidence = "Eligible farmers must hold up to 3 hectares of cultivable land."
        res = check_consistency(claim, evidence)
        # The units ('installment' vs 'hectare') are incompatible, so claim value is not found in evidence
        assert res.mismatched_count == 0
        claim_missing = [c for c in res.comparisons if c.status == ComparisonStatus.CLAIM_VALUE_NOT_FOUND]
        assert len(claim_missing) == 1


class TestPolarityComparison:
    def test_polarity_match(self):
        claim = "Eligible farmers receive benefits."
        evidence = "Eligible farmers receive benefits."
        res = check_consistency(claim, evidence)
        pol_comp = [c for c in res.comparisons if c.comparison_type == "POLARITY"][0]
        assert pol_comp.status == ComparisonStatus.MATCH

    def test_polarity_mismatch(self):
        claim = "Income taxpayers are eligible."
        evidence = "Income taxpayers are not eligible."
        res = check_consistency(claim, evidence)
        pol_comp = [c for c in res.comparisons if c.comparison_type == "POLARITY"][0]
        assert pol_comp.status == ComparisonStatus.MISMATCH
        assert res.overall_status == "INCONSISTENT"


class TestMissingValuesAndAmbiguity:
    def test_claim_value_not_found(self):
        claim = "The grant amount is ₹15,000."
        evidence = "The scheme offers agricultural machinery assistance."
        res = check_consistency(claim, evidence)
        assert res.missing_count >= 1
        comp = res.comparisons[0]
        assert comp.status == ComparisonStatus.CLAIM_VALUE_NOT_FOUND
        assert res.overall_status == "INCOMPLETE"

    def test_evidence_value_not_found(self):
        claim = "The scheme offers agricultural assistance."
        evidence = "The grant amount is ₹15,000."
        res = check_consistency(claim, evidence)
        assert res.missing_count >= 1
        comp = res.comparisons[0]
        assert comp.status == ComparisonStatus.EVIDENCE_VALUE_NOT_FOUND

    def test_no_facts_extracted(self):
        claim = "This is a beneficial government scheme for the country."
        evidence = "The program is implemented nationwide with great dedication."
        res = check_consistency(claim, evidence)
        assert len(res.comparisons) == 0
        assert res.overall_status == "NO_FACTS"


class TestProvenancePreservation:
    def test_preserves_ranked_evidence_provenance(self):
        claim = Claim(id="c-201", text="Farmers receive ₹6,000 annually.", source_answer_id="ans-1")
        evidence = RankedEvidence(
            claim_id="c-201",
            evidence_id="ev-301",
            chunk_id="chk-401",
            rank=1,
            ranking_score=0.95,
            relationship=MatchRelationship.SUPPORTS,
            similarity_score=0.89,
            confidence=0.96,
            source_id="pmkisan-doc",
            scheme="PM-KISAN",
            doc_title="PM-KISAN Guidelines",
            published_date="2020-01-01",
            evidence_text="Farmers receive ₹6,000 per year in 3 installments.",
            metadata={"department": "Agriculture"},
        )

        res = check_consistency(claim, evidence)
        assert res.claim_id == "c-201"
        assert res.evidence_id == "ev-301"
        assert res.metadata["rank"] == 1
        assert res.metadata["scheme"] == "PM-KISAN"
        assert res.metadata["doc_title"] == "PM-KISAN Guidelines"
        assert res.metadata["department"] == "Agriculture"

    def test_preserves_claim_evidence_match_provenance(self):
        match = ClaimEvidenceMatch(
            match_id="m-501",
            claim_id="c-501",
            evidence_id="e-501",
            chunk_id="k-501",
            claim_text="Loan ceiling is ₹1 lakh.",
            evidence_text="Maximum permissible loan is ₹1 lakh.",
            relationship=MatchRelationship.SUPPORTS,
            confidence=0.9,
            rationale="Exact match",
            scheme="KCC",
        )
        res = check_consistency(claim="Loan ceiling is ₹1 lakh.", evidence=match)
        assert res.evidence_id == "e-501"
        assert res.metadata["scheme"] == "KCC"


class TestBatchAndSingletonAPIs:
    def test_batch_processing_and_order(self):
        pairs = [
            ("₹6,000 annual benefit", "₹6,000 per year"),
            ("₹10,000 annual benefit", "₹6,000 per year"),
            ("No numbers here", "Still no numbers"),
        ]
        results = check_consistency_batch(pairs)
        assert len(results) == 3
        assert results[0].overall_status == "CONSISTENT"
        assert results[1].overall_status == "INCONSISTENT"
        assert results[2].overall_status == "NO_FACTS"

    def test_singleton_get_consistency_checker(self):
        c1 = get_consistency_checker(reset=True)
        c2 = get_consistency_checker()
        assert c1 is c2

    def test_invalid_input_raises_error(self):
        with pytest.raises(InvalidFactInputError):
            check_consistency("", "Some evidence")
        with pytest.raises(InvalidFactInputError):
            check_consistency("Some claim", "")
