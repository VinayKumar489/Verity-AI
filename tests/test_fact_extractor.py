"""
tests/test_fact_extractor.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for verity/verification/fact_extractor.py (D2 Fact Extraction).

Tests extraction of currencies, percentages, dates, years, durations,
quantities, and polarities from claims and policy documents.
"""
from __future__ import annotations

import pytest

from verity.verification.fact_extractor import (
    Fact,
    FactExtractor,
    FactType,
    InvalidFactInputError,
    extract_facts,
)


class TestCurrencyExtraction:
    def test_rupee_symbol_currency(self):
        facts = extract_facts("Farmers receive financial benefit of ₹6,000 per year.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 1
        assert currs[0].original_text == "₹6,000"
        assert currs[0].normalized_value == 6000.0
        assert currs[0].currency == "INR"
        assert currs[0].normalized_unit == "INR"

    def test_rs_prefix_currency(self):
        facts = extract_facts("The grant of Rs. 6000 is transferred directly.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 1
        assert currs[0].original_text.startswith("Rs")
        assert currs[0].normalized_value == 6000.0
        assert currs[0].currency == "INR"

    def test_inr_prefix_currency(self):
        facts = extract_facts("Application fee is INR 500.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 1
        assert currs[0].normalized_value == 500.0
        assert currs[0].currency == "INR"

    def test_indian_comma_grouping_currency(self):
        facts = extract_facts("Maximum loan amount is ₹1,00,000.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 1
        assert currs[0].original_text == "₹1,00,000"
        assert currs[0].normalized_value == 100000.0

    def test_lakh_and_crore_currency(self):
        facts = extract_facts("The ceiling is ₹1 lakh and total fund is Rs. 2 crore.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 2
        assert currs[0].normalized_value == 100000.0
        assert currs[1].normalized_value == 20000000.0

    def test_decimal_lakh_suffix_currency(self):
        facts = extract_facts("An amount of 1.5 lakh rupees was sanctioned.")
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(currs) == 1
        assert currs[0].normalized_value == 150000.0
        assert currs[0].currency == "INR"


class TestPercentageExtraction:
    def test_standard_percentage(self):
        facts = extract_facts("The central government provides 40% subsidy.")
        pcts = [f for f in facts if f.fact_type == FactType.PERCENTAGE]
        assert len(pcts) == 1
        assert pcts[0].original_text == "40%"
        assert pcts[0].normalized_value == 40.0
        assert pcts[0].normalized_unit == "%"

    def test_percentage_spelled_out(self):
        facts = extract_facts("State share will be 12.5 percent of total expenditure.")
        pcts = [f for f in facts if f.fact_type == FactType.PERCENTAGE]
        assert len(pcts) == 1
        assert pcts[0].normalized_value == 12.5
        assert pcts[0].normalized_unit == "%"


class TestDateAndYearExtraction:
    def test_iso_date(self):
        facts = extract_facts("The policy took effect on 2024-04-01.")
        dates = [f for f in facts if f.fact_type == FactType.DATE]
        assert len(dates) == 1
        assert dates[0].original_text == "2024-04-01"
        assert dates[0].normalized_value == "2024-04-01"

    def test_dmy_numerical_date(self):
        facts = extract_facts("The notification date was 01-04-2024.")
        dates = [f for f in facts if f.fact_type == FactType.DATE]
        assert len(dates) == 1
        assert dates[0].normalized_value == "2024-04-01"

    def test_dmy_textual_date(self):
        facts = extract_facts("Applications open from 1 April 2024 across all districts.")
        dates = [f for f in facts if f.fact_type == FactType.DATE]
        assert len(dates) == 1
        assert dates[0].original_text == "1 April 2024"
        assert dates[0].normalized_value == "2024-04-01"

    def test_standalone_year_extraction(self):
        facts = extract_facts("The scheme was initiated in 2019.")
        years = [f for f in facts if f.fact_type == FactType.YEAR]
        assert len(years) == 1
        assert years[0].original_text == "2019"
        assert years[0].normalized_value == 2019

    def test_year_not_duplicated_when_in_date(self):
        facts = extract_facts("Launched on 1 April 2024 by the Prime Minister.")
        dates = [f for f in facts if f.fact_type == FactType.DATE]
        years = [f for f in facts if f.fact_type == FactType.YEAR]
        assert len(dates) == 1
        assert len(years) == 0  # 2024 should not be extracted separately as a duplicate fact


class TestDurationExtraction:
    def test_duration_years(self):
        facts = extract_facts("The lock-in period is 3 years.")
        durs = [f for f in facts if f.fact_type == FactType.DURATION]
        assert len(durs) == 1
        assert durs[0].normalized_value == 3.0
        assert durs[0].normalized_unit == "year"

    def test_duration_months_and_days(self):
        facts = extract_facts("Disbursal occurs within 12 months, or 90 days if expedited.")
        durs = [f for f in facts if f.fact_type == FactType.DURATION]
        assert len(durs) == 2
        assert durs[0].normalized_value == 12.0
        assert durs[0].normalized_unit == "month"
        assert durs[1].normalized_value == 90.0
        assert durs[1].normalized_unit == "day"


class TestQuantityExtraction:
    def test_installments_quantity(self):
        facts = extract_facts("Benefit is paid in 3 installments.")
        quants = [f for f in facts if f.fact_type == FactType.QUANTITY]
        assert len(quants) == 1
        assert quants[0].normalized_value == 3.0
        assert quants[0].normalized_unit == "installment"

    def test_beneficiaries_with_lakh_scale(self):
        facts = extract_facts("Over 1 lakh beneficiaries were covered in phase one.")
        quants = [f for f in facts if f.fact_type == FactType.QUANTITY]
        currs = [f for f in facts if f.fact_type == FactType.CURRENCY]
        assert len(quants) == 1
        assert len(currs) == 0  # Non-monetary lakh context: must not be treated as currency!
        assert quants[0].normalized_value == 100000.0
        assert quants[0].normalized_unit == "beneficiary"

    def test_land_quantities(self):
        facts = extract_facts("Farmers with cultivable land up to 2 hectares can apply.")
        quants = [f for f in facts if f.fact_type == FactType.QUANTITY]
        assert len(quants) == 1
        assert quants[0].normalized_value == 2.0
        assert quants[0].normalized_unit == "hectare"


class TestPolarityExtraction:
    def test_eligible_affirmative(self):
        facts = extract_facts("Small and marginal farmers are eligible.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is True
        assert pols[0].normalized_unit == "eligible"

    def test_not_eligible_negation(self):
        facts = extract_facts("Institutional landholders are not eligible for the scheme.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is False
        assert pols[0].normalized_unit == "eligible"

    def test_ineligible_negation(self):
        facts = extract_facts("Income taxpayers are ineligible.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is False
        assert pols[0].normalized_unit == "eligible"

    def test_allowed_vs_not_allowed(self):
        facts = extract_facts("Multiple claims are not allowed per family.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is False
        assert pols[0].normalized_unit == "allowed"

    def test_included_vs_excluded(self):
        facts = extract_facts("Tenant farmers are excluded from the initial phase.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is False
        assert pols[0].normalized_unit == "included"

    def test_can_vs_cannot(self):
        facts = extract_facts("Non-residents cannot apply for this scheme.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is False
        assert pols[0].normalized_unit == "can"

    def test_must_vs_must_not(self):
        facts = extract_facts("Beneficiary must submit land records.")
        pols = [f for f in facts if f.fact_type == FactType.POLARITY]
        assert len(pols) == 1
        assert pols[0].polarity is True
        assert pols[0].normalized_unit == "must"


class TestOffsetsAndContextWindow:
    def test_character_offsets_and_substring_match(self):
        text = "Under the scheme, ₹6,000 is transferred annually."
        facts = extract_facts(text)
        assert len(facts) >= 1
        f0 = facts[0]
        assert f0.start_char is not None and f0.end_char is not None
        assert text[f0.start_char:f0.end_char] == f0.original_text

    def test_context_window_preservation(self):
        text = "The PM-KISAN annual grant of ₹6,000 is credited in three installments."
        facts = extract_facts(text)
        curr = [f for f in facts if f.fact_type == FactType.CURRENCY][0]
        assert "grant of" in curr.context_text
        assert "credited in" in curr.context_text


class TestErrorAndEdgeCases:
    def test_empty_string_returns_empty_list(self):
        assert extract_facts("") == []
        assert extract_facts("    ") == []

    def test_none_input_raises_invalid_fact_input_error(self):
        with pytest.raises(InvalidFactInputError):
            extract_facts(None)  # type: ignore[arg-type]

    def test_non_string_input_raises_invalid_fact_input_error(self):
        with pytest.raises(InvalidFactInputError):
            extract_facts(12345)  # type: ignore[arg-type]

    def test_multiple_facts_in_one_sentence(self):
        text = "Under PM-KISAN launched in 2019, ₹6,000 is paid in 3 installments of 2000 rupees each."
        facts = extract_facts(text)
        types = {f.fact_type for f in facts}
        assert FactType.CURRENCY in types
        assert FactType.YEAR in types
        assert FactType.QUANTITY in types
