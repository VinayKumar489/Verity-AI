"""
tests/test_semantic_numerical_equivalence.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Step 9.2.6.3: Deterministic Test Suite for Semantic Numerical & Percentile Equivalence.

Validates that:
1. Complementary percentile formulations ("above 80th percentile" vs "Top 20th percentile")
   are recognized as mathematically and semantically equivalent.
2. Percentage marks (e.g. "80% marks") and percentile rank (e.g. "80th percentile")
   are strictly distinguished and never conflated.
3. Genuine percentile contradictions ("above 80th percentile" vs "Top 50th percentile",
   or "above 80th percentile" vs "bottom 20th percentile") are correctly flagged as MISMATCH.
4. Boundaries and directions (TOP vs BOTTOM, ABOVE vs BELOW) are rigorously checked.
5. Real CSSS-005 benchmark fixtures (CSSS_FAQ_2025_26 Page 1, Page 3, and CSSS_GUIDELINES_2019)
   behave deterministically without false contradictions.
6. Multi-predicate passages containing income exclusions ("not eligible if income > 4.5 lakh")
   do not produce spurious polarity contradictions against purely academic percentile claims.
"""
import pytest

from verity.verification.consistency import (
    ComparisonStatus,
    ConsistencyChecker,
    check_consistency,
)
from verity.verification.fact_extractor import (
    BoundaryOperator,
    Fact,
    FactExtractor,
    FactType,
    extract_facts,
)
from verity.verification.fact_normalizer import (
    FactNormalizer,
    normalize_fact,
)
from verity.claims.matcher import _MATCHER_SYSTEM_INSTRUCTION


# ==============================================================================
# 1. Fact Extraction: Percentile Detection
# ==============================================================================

class TestPercentileFactExtraction:
    """Test deterministic regex extraction of percentile expressions."""

    def test_extract_above_80th_percentile(self):
        text = "Students must be above the 80th percentile in the relevant stream in Class XII."
        facts = extract_facts(text)
        percentile_facts = [f for f in facts if f.fact_type == FactType.PERCENTILE]
        assert len(percentile_facts) == 1
        pf = percentile_facts[0]
        assert "80th percentile" in pf.original_text.lower()
        assert pf.metadata.get("raw_value") == 80.0
        assert pf.metadata.get("direction") in ("ABOVE", "GREATER")

    def test_extract_top_20th_percentile(self):
        text = "Students who are in the Top 20th percentile list of concerned Board are eligible."
        facts = extract_facts(text)
        percentile_facts = [f for f in facts if f.fact_type == FactType.PERCENTILE]
        assert len(percentile_facts) == 1
        pf = percentile_facts[0]
        assert "top 20th percentile" in pf.original_text.lower()
        assert pf.metadata.get("raw_value") == 20.0
        assert pf.metadata.get("direction") == "TOP"

    def test_extract_top_10_percent_of_candidates(self):
        text = "Candidates in the top 10% of successful students will receive the scholarship."
        facts = extract_facts(text)
        percentile_facts = [f for f in facts if f.fact_type == FactType.PERCENTILE]
        assert len(percentile_facts) == 1
        pf = percentile_facts[0]
        assert pf.metadata.get("raw_value") == 10.0
        assert pf.metadata.get("direction") == "TOP"

    def test_distinguish_percentage_marks_from_percentile(self):
        text = "Candidates must secure at least 50% marks in the Class XII examination."
        facts = extract_facts(text)
        percentile_facts = [f for f in facts if f.fact_type == FactType.PERCENTILE]
        percentage_facts = [f for f in facts if f.fact_type == FactType.PERCENTAGE]
        # Should extract as PERCENTAGE, NOT as PERCENTILE
        assert len(percentile_facts) == 0
        assert len(percentage_facts) == 1
        assert percentage_facts[0].normalized_unit == "%"
        assert percentage_facts[0].normalized_value == 50.0

    def test_extract_bottom_percentile(self):
        text = "Students in the bottom 20th percentile are not considered."
        facts = extract_facts(text)
        percentile_facts = [f for f in facts if f.fact_type == FactType.PERCENTILE]
        assert len(percentile_facts) == 1
        assert percentile_facts[0].metadata.get("direction") == "BOTTOM"
        assert percentile_facts[0].metadata.get("raw_value") == 20.0


# ==============================================================================
# 2. Fact Normalization: Percentile Rank Canonicalization
# ==============================================================================

class TestPercentileFactNormalization:
    """Test canonicalization of percentile facts into standardized cutoff thresholds."""

    def test_normalize_above_80th_percentile(self):
        text = "above the 80th percentile"
        facts = extract_facts(text)
        pf = facts[0]
        norm = normalize_fact(pf)
        assert norm.fact_type == FactType.PERCENTILE
        assert norm.normalized_unit == "percentile"
        # Standard cutoff for "above 80th" is 80.0
        assert norm.normalized_value == 80.0
        assert norm.metadata.get("normalized_cutoff") == 80.0
        assert norm.metadata.get("normalized_direction") == "ABOVE"

    def test_normalize_top_20th_percentile_complement(self):
        text = "in the Top 20th percentile list"
        facts = extract_facts(text)
        pf = facts[0]
        norm = normalize_fact(pf)
        assert norm.fact_type == FactType.PERCENTILE
        assert norm.normalized_unit == "percentile"
        # Top 20% maps to cutoff 100 - 20 = 80.0
        assert norm.normalized_value == 80.0
        assert norm.metadata.get("normalized_cutoff") == 80.0
        assert norm.metadata.get("normalized_direction") == "ABOVE"

    def test_normalize_top_10_percent_complement(self):
        text = "in the top 10th percentile"
        facts = extract_facts(text)
        pf = facts[0]
        norm = normalize_fact(pf)
        assert norm.normalized_value == 90.0
        assert norm.metadata.get("normalized_cutoff") == 90.0

    def test_normalize_bottom_20th_percentile(self):
        text = "in the bottom 20th percentile"
        facts = extract_facts(text)
        pf = facts[0]
        norm = normalize_fact(pf)
        assert norm.normalized_value == 20.0
        assert norm.metadata.get("normalized_cutoff") == 20.0
        assert norm.metadata.get("normalized_direction") == "BELOW"


# ==============================================================================
# 3. Consistency Checking: Semantic Percentile Comparisons
# ==============================================================================

class TestSemanticPercentileConsistency:
    """Test deterministic D2 comparisons between claim and evidence percentile facts."""

    def test_equivalent_percentiles_match(self):
        claim = "Students must be above the 80th percentile in Class XII."
        evidence = "Students who are in the Top 20th percentile list of the concerned Board are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        # Should find a MATCH for percentile comparison
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH
        assert "equivalent" in percentile_comps[0].explanation.lower() or "matches" in percentile_comps[0].explanation.lower()

    def test_identical_percentiles_match(self):
        claim = "Students must be above the 80th percentile in Class XII."
        evidence = "Eligibility conditions: Students who are above 80th percentile of successful candidates in Class XII."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH

    def test_genuine_percentile_contradiction_mismatch(self):
        claim = "Students must be above the 80th percentile in Class XII."
        evidence = "Students who are in the Top 50th percentile list of the Board are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH

    def test_opposite_tail_contradiction_mismatch(self):
        claim = "Students must be above the 80th percentile in Class XII."
        evidence = "Scholarships are reserved for candidates in the bottom 20th percentile."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH

    def test_percentage_marks_not_matched_with_percentile(self):
        claim = "Students must be above the 80th percentile in Class XII."
        evidence = "Students must secure 80% marks in Class XII to be eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        # Percentile should NOT match percentage marks
        for comp in percentile_comps:
            assert comp.status != ComparisonStatus.MATCH

    def test_percentage_claim_not_matched_with_percentile_evidence(self):
        claim = "Students must score at least 80% marks in Class XII."
        evidence = "Students who are in the Top 20th percentile list are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentage_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTAGE"]
        for comp in percentage_comps:
            assert comp.status != ComparisonStatus.MATCH


# ==============================================================================
# 4. Real CSSS-005 Benchmark Case Fixtures
# ==============================================================================

class TestCSSS005BenchmarkFixtures:
    """Validate behavior against the real text passages retrieved in BENCH-CSS-005."""

    CSS_005_CLAIM = (
        "To be eligible for CSSS, a student must be above the 80th percentile of "
        "successful candidates in their relevant stream in Class XII examination."
    )

    PAGE_3_TOP_20_EVIDENCE = (
        "(a) FRESH: Students who have completed Class-XII in the last Academic Year and "
        "who are in the Top 20th percentile list of concerned Board (SEB/CBSE/CISCE) and "
        "got admission in 1st year of regular graduation course are eligible to apply for fresh scholarship. "
        "This list is given by the respective state education boards. Those who are not covered in this "
        "list will not be able to avail the benefits of PM-USP CSSS scholarship scheme."
    )

    PAGE_1_ABOVE_80_EVIDENCE = (
        "Eligibility conditions for FRESH application: Students who are above 80th percentile "
        "of successful candidates in the relevant stream from a particular Board of Examination "
        "in Class XII of 10+2 pattern or equivalent and pursuing regular course and not availing benefit "
        "of any other scholarship scheme. Gross parental/family income does not exceed Rs. 4.5 lakh per annum. "
        "Those students whose parental income is above Rs. 4.5 lakh are not eligible."
    )

    GUIDELINES_2019_PAGE_2_EVIDENCE = (
        "4. ELIGIBILITY: Students who are above 80th percentile of successful candidates "
        "in the relevant stream from the respective Board of Examination in Class XII of 10+2 pattern "
        "or equivalent and pursuing regular courses (not correspondence or distance mode) from recognized "
        "educational institutions."
    )

    def test_csss_005_page_3_top_20_yields_percentile_match(self):
        res = check_consistency(claim=self.CSS_005_CLAIM, evidence=self.PAGE_3_TOP_20_EVIDENCE)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH

    def test_csss_005_page_1_verbatim_yields_percentile_match(self):
        res = check_consistency(claim=self.CSS_005_CLAIM, evidence=self.PAGE_1_ABOVE_80_EVIDENCE)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH

    def test_csss_005_guidelines_2019_yields_percentile_match(self):
        res = check_consistency(claim=self.CSS_005_CLAIM, evidence=self.GUIDELINES_2019_PAGE_2_EVIDENCE)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH

    def test_csss_005_page_1_income_exclusion_does_not_falsely_refute_academic_claim(self):
        """
        When evidence says 'income above 4.5 lakh are not eligible',
        it must not create a false POLARITY mismatch with an academic eligibility claim.
        """
        res = check_consistency(claim=self.CSS_005_CLAIM, evidence=self.PAGE_1_ABOVE_80_EVIDENCE)
        # Should not have any polarity mismatch asserting that academic eligibility is contradicted
        polarity_mismatches = [
            c for c in res.comparisons
            if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH
        ]
        assert len(polarity_mismatches) == 0


# ==============================================================================
# 5. C4 System Prompt Instructions Audit
# ==============================================================================

class TestMatcherPromptGuidance:
    """Ensure C4 prompt explicitly instructs models on complementary percentiles."""

    def test_c4_prompt_contains_complementary_percentile_guidance(self):
        instruction = _MATCHER_SYSTEM_INSTRUCTION.lower()
        # Must instruct on complementary percentiles
        assert "percentile" in instruction
        assert "top" in instruction
        # Must caution against confusing percentage marks with percentile ranks
        assert "percentage" in instruction


# ==============================================================================
# 6. Step 9.2.6.4: Boundary Semantics and Numerical Verification Tests
# ==============================================================================

class TestBoundarySemanticsAndNumericalVerification:
    """
    Step 9.2.6.4 Deterministic verification suite covering:
    1. Above 80 versus at least 80 (strict > vs inclusive >=).
    2. Above 80 versus above 80 (identical >).
    3. At least 80 versus 80 or more (identical >=).
    4. Below 20 versus at most 20 (strict < vs inclusive <=).
    5. Top 20% versus above the 80th-percentile cutoff.
    6. Top 20% versus at least the 80th-percentile cutoff.
    7. Top 20% versus bottom 20%.
    8. 80% examination marks versus 80th-percentile rank.
    9. Different reference populations (e.g. Science stream vs Commerce stream).
    10. Equal cutoff with different boundary operators (e.g. exactly 80 vs above 80).
    11. Approximate relation (e.g. approximately 80th percentile vs exact).
    12. Relevant financial exclusion contradiction (polarity mismatch when claim addresses condition).
    """

    def test_case_1_above_80_vs_at_least_80_mismatch(self):
        """1. Above 80 (> 80) versus at least 80 (>= 80) must flag a boundary mismatch."""
        claim = "Students must be above the 80th percentile."
        evidence = "Students must be at least the 80th percentile."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH
        assert "boundary" in percentile_comps[0].explanation.lower()
        assert ">" in percentile_comps[0].explanation and ">=" in percentile_comps[0].explanation

    def test_case_2_above_80_vs_above_80_match(self):
        """2. Above 80 versus above 80 is an exact match (> 80 vs > 80)."""
        claim = "Students must be above the 80th percentile in the exam."
        evidence = "Eligible candidates are those scoring above the 80th percentile."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH
        assert "above" in percentile_comps[0].explanation.lower()

    def test_case_3_at_least_80_vs_80_or_more_match(self):
        """3. At least 80 versus 80 or more is an exact match (>= 80 vs >= 80)."""
        claim = "Students must be at least the 80th percentile."
        evidence = "Candidates scoring at the 80th percentile or above are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH
        assert "at_least" in percentile_comps[0].explanation.lower() or ">=" in percentile_comps[0].explanation

    def test_case_4_below_20_vs_at_most_20_mismatch(self):
        """4. Below 20 (< 20) versus at most 20 (<= 20) must flag a boundary mismatch."""
        claim = "Candidates below the 20th percentile are disqualified."
        evidence = "Candidates at most the 20th percentile are disqualified."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH
        assert "boundary" in percentile_comps[0].explanation.lower()
        assert "<" in percentile_comps[0].explanation and "<=" in percentile_comps[0].explanation

    def test_case_5_top_20_vs_above_80th_percentile_cutoff_match(self):
        """5. Top 20% quantile cohort matches > 80th percentile cutoff under standard/administrative definition."""
        claim = "To qualify, students must be in the top 20% of successful candidates."
        evidence = "Students who are above the 80th percentile are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MATCH
        assert "equivalent" in percentile_comps[0].explanation.lower() or "administratively" in percentile_comps[0].explanation.lower()

    def test_case_6_top_20_vs_at_least_80th_percentile_cutoff_ambiguous(self):
        """6. Top 20% cohort vs at least 80th percentile (>= 80) is ambiguous due to boundary tie dependencies."""
        claim = "To qualify, students must be in the top 20% of successful candidates."
        evidence = "Students who are at least the 80th percentile are eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.AMBIGUOUS
        assert "tie" in percentile_comps[0].explanation.lower() or "ambiguity" in percentile_comps[0].explanation.lower()

    def test_case_7_top_20_vs_bottom_20_mismatch(self):
        """7. Top 20% versus bottom 20% is a genuine tail contradiction."""
        claim = "Scholarships are earmarked for the top 20% of students."
        evidence = "Scholarships are earmarked for the bottom 20% of students."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH
        assert "direction" in percentile_comps[0].explanation.lower() or "tail" in percentile_comps[0].explanation.lower()

    def test_case_8_percentage_marks_vs_percentile_rank_incompatible(self):
        """8. 80% examination marks versus 80th percentile rank are fundamentally incompatible fact types."""
        claim = "Students must secure 80% marks in the final examination."
        evidence = "Students must be above the 80th percentile in the examination."
        res = check_consistency(claim=claim, evidence=evidence)
        # In check_consistency, PERCENTAGE and PERCENTILE are disjoint fact types, so neither pairs as a MATCH
        for comp in res.comparisons:
            if comp.comparison_type in ("PERCENTAGE", "PERCENTILE"):
                assert comp.status != ComparisonStatus.MATCH

    def test_case_9_different_reference_populations_mismatch(self):
        """9. Equal cutoff in conflicting streams/cohorts (Science vs Commerce) produces a population mismatch."""
        claim = "Students must be above the 80th percentile in the Science stream."
        evidence = "Students must be above the 80th percentile in the Commerce stream."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH
        assert "stream" in percentile_comps[0].explanation.lower() or "population" in percentile_comps[0].explanation.lower()

    def test_case_10_equal_cutoff_different_boundary_operators_mismatch(self):
        """10. Equal cutoff with different boundary operators (e.g. exactly 80 vs above 80) is a mismatch."""
        claim = "Eligible students must be at the 80th percentile."
        evidence = "Eligible students must be above the 80th percentile."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.MISMATCH
        assert "boundary" in percentile_comps[0].explanation.lower()

    def test_case_11_approximate_percentile_ambiguous(self):
        """11. Approximate percentile relation ('approximately 80th') cannot be equated to an exact boundary."""
        claim = "Students must be approximately the 80th percentile."
        evidence = "Students must be above the 80th percentile."
        res = check_consistency(claim=claim, evidence=evidence)
        percentile_comps = [c for c in res.comparisons if c.comparison_type == "PERCENTILE"]
        assert len(percentile_comps) >= 1
        assert percentile_comps[0].status == ComparisonStatus.AMBIGUOUS
        assert "approximate" in percentile_comps[0].explanation.lower()

    def test_case_12_relevant_financial_exclusion_produces_polarity_mismatch(self):
        """
        12. Orthogonal exclusion review: When the claim explicitly addresses parental income,
        contradicting income criteria in the evidence MUST produce a genuine POLARITY MISMATCH.
        """
        claim = "Students whose parental income exceeds Rs 4.5 lakh are eligible for the scholarship."
        evidence = "Students whose parental income exceeds Rs 4.5 lakh are not eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_mismatches = [
            c for c in res.comparisons
            if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH
        ]
        assert len(polarity_mismatches) >= 1
        assert "polarity conflict" in polarity_mismatches[0].explanation.lower()


# ==============================================================================
# 7. Step 9.2.9.3.1: Scope-Aware Polarity Conflict & Cohort Exclusion Tests
# ==============================================================================

class TestScopeAwarePolarityConsistency:
    """
    Validates scope-aware polarity conflict detection and candidate fact matching.
    Ensures orthogonal cohort exclusions do not pollute general eligibility claims,
    while genuine contradictions (same cohort, opposite polarity) are strictly detected.
    """

    def test_case_1_general_percentile_eligibility_plus_diploma_exclusion_no_contradiction(self):
        """1. General percentile eligibility plus diploma exclusion: no contradiction."""
        claim = "Students above the 80th percentile are eligible."
        evidence = "Students above the 80th percentile are eligible. Diploma students are not eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        assert res.overall_status != "INCONSISTENT"
        assert res.mismatched_count == 0
        polarity_matches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MATCH]
        assert len(polarity_matches) >= 1

    def test_case_2_diploma_specific_eligibility_vs_diploma_exclusion_contradiction(self):
        """2. Diploma-specific eligibility versus diploma exclusion: contradiction."""
        claim = "Diploma students above the 80th percentile are eligible."
        evidence = "Diploma students are not eligible under the scheme."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_mismatches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH]
        assert len(polarity_mismatches) >= 1
        assert "polarity conflict" in polarity_mismatches[0].explanation.lower()
        assert res.overall_status == "INCONSISTENT"

    def test_case_3_distance_education_specific_eligibility_vs_exclusion_contradiction(self):
        """3. Distance-education-specific eligibility versus exclusion: contradiction."""
        claim = "Distance education students are eligible."
        evidence = "Distance education students are not eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_mismatches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH]
        assert len(polarity_mismatches) >= 1
        assert "polarity conflict" in polarity_mismatches[0].explanation.lower()
        assert res.overall_status == "INCONSISTENT"

    def test_case_4_financial_exclusion_unrelated_to_percentile_orthogonal(self):
        """4. Financial exclusion unrelated to percentile condition: orthogonal."""
        claim = "Students above the 80th percentile are eligible."
        evidence = "Students with family income above 4.5 lakh are not eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_mismatches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH]
        assert len(polarity_mismatches) == 0
        assert res.overall_status != "INCONSISTENT"

    def test_case_5_financial_eligibility_claim_vs_relevant_income_exclusion_contradiction(self):
        """5. Financial eligibility claim versus directly relevant income exclusion: contradiction."""
        claim = "Students with family income above 8 lakh are eligible."
        evidence = "Students with family income above 4.5 lakh are not eligible."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_mismatches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MISMATCH]
        assert len(polarity_mismatches) >= 1
        assert res.overall_status == "INCONSISTENT"

    def test_case_6_affirmative_eligibility_heading_matched_to_affirmative_claim(self):
        """6. Affirmative eligibility heading matched to affirmative eligibility claim."""
        claim = "Students are eligible under CSSS."
        evidence = "Eligibility conditions: Students must pass Class XII."
        res = check_consistency(claim=claim, evidence=evidence)
        polarity_matches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MATCH]
        assert len(polarity_matches) >= 1
        assert "affirmative" in polarity_matches[0].explanation.lower()

    def test_case_7_morphological_variants_preserve_correct_polarity(self):
        """7. Morphological variants preserve correct polarity without equating ineligible to eligible."""
        checker = ConsistencyChecker()
        ext = FactExtractor()

        # 7a: eligible vs eligibility -> MATCH
        c1 = ext.extract("Students are eligible.")[0]
        e1 = ext.extract("Eligibility conditions apply.")[0]
        st1, _ = checker._compare_polarity(c1, e1)
        assert st1 == ComparisonStatus.MATCH

        # 7b: eligible vs not eligible -> MISMATCH
        c2 = ext.extract("Students are eligible.")[0]
        e2 = ext.extract("Students are not eligible.")[0]
        st2, _ = checker._compare_polarity(c2, e2)
        assert st2 == ComparisonStatus.MISMATCH

        # 7c: eligible vs ineligible -> MISMATCH
        c3 = ext.extract("Students are eligible.")[0]
        e3 = ext.extract("Students are ineligible.")[0]
        st3, _ = checker._compare_polarity(c3, e3)
        assert st3 == ComparisonStatus.MISMATCH

        # 7d: ineligible vs ineligible -> MATCH
        c4 = ext.extract("Students are ineligible.")[0]
        e4 = ext.extract("Students are ineligible.")[0]
        st4, _ = checker._compare_polarity(c4, e4)
        assert st4 == ComparisonStatus.MATCH

    def test_case_8_multiple_affirmative_and_negative_facts_same_passage(self):
        """8. Multiple affirmative and negative facts in the same passage: general condition matches."""
        claim = "To be eligible for CSSS, a student must be above the 80th percentile in Class XII."
        evidence = (
            "Eligibility conditions for FRESH application: Students who are above 80th percentile of "
            "successful candidates in Class XII are eligible. Having family income upto Rs. 4.5 lakh. "
            "Diploma students are not eligible under the scheme."
        )
        res = check_consistency(claim=claim, evidence=evidence)
        assert res.mismatched_count == 0
        assert res.overall_status != "INCONSISTENT"
        polarity_matches = [c for c in res.comparisons if c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MATCH]
        assert len(polarity_matches) >= 1

    def test_case_9_unclear_population_scope_produces_ambiguous_never_match(self):
        """9. Unclear population scope produces AMBIGUOUS rather than fabricated MATCH."""
        checker = ConsistencyChecker()
        ext = FactExtractor()
        c = ext.extract("Students are eligible.")[0]
        # Evidence with a specific cohort qualification absent in the claim
        e = ext.extract("Lateral entry students are not eligible.")[0]
        st, expl = checker._compare_polarity(c, e)
        assert st == ComparisonStatus.AMBIGUOUS
        assert st != ComparisonStatus.MATCH
        assert "lateral" in expl.lower()

    def test_case_10_real_csss_005_chunk_produces_zero_mismatches(self):
        """10. Real CSSS-005 chunk (including diploma and income lines) produces 0 mismatches."""
        claim = "To be eligible for CSSS, a student must be above the 80th percentile of successful candidates in their relevant stream in Class XII examination."
        evidence = (
            "Eligibility conditions for FRESH application:\n"
            " Students who are above 80th percentile of successful candidates in the relevant stream from a particular Board of Examination in Class XII\n"
            " Students pursuing regular course (not correspondence or distance mode)\n"
            " Having family income upto Rs. 4.5 lakh per annum\n"
            " Not receiving any other scholarship or fee reimbursement of any kind\n"
            " Diploma students are not eligible under the scheme."
        )
        res = check_consistency(claim=claim, evidence=evidence)
        assert res.mismatched_count == 0
        assert res.overall_status != "INCONSISTENT"
        assert any(c.comparison_type == "PERCENTILE" and c.status == ComparisonStatus.MATCH for c in res.comparisons)
        assert any(c.comparison_type == "POLARITY" and c.status == ComparisonStatus.MATCH for c in res.comparisons)



