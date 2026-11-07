"""
tests/test_fact_normalizer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for verity/verification/fact_normalizer.py (D2 Fact Normalization).

Tests standardization of Indian currencies, commas, lakhs/crores, percentages,
dates, durations, quantities, and polarities.
"""
from __future__ import annotations

import pytest

from verity.verification.fact_extractor import Fact, FactType
from verity.verification.fact_normalizer import (
    FactNormalizationError,
    FactNormalizer,
    normalize_fact,
    normalize_facts,
    parse_indian_number,
)


class TestIndianNumberParsing:
    def test_standard_commas(self):
        assert parse_indian_number("6,000") == 6000.0
        assert parse_indian_number("1,00,000") == 100000.0
        assert parse_indian_number("10,00,000") == 1000000.0
        assert parse_indian_number("1,00,00,000") == 10000000.0

    def test_lakh_scale(self):
        assert parse_indian_number("1", "lakh") == 100000.0
        assert parse_indian_number("1.5", "lakh") == 150000.0
        assert parse_indian_number("2.75", "lakhs") == 275000.0

    def test_crore_scale(self):
        assert parse_indian_number("1", "crore") == 10000000.0
        assert parse_indian_number("2", "crore") == 20000000.0
        assert parse_indian_number("0.5", "crore") == 5000000.0

    def test_thousand_scale(self):
        assert parse_indian_number("50", "thousand") == 50000.0
        assert parse_indian_number("10", "k") == 10000.0

    def test_invalid_number_raises_normalization_error(self):
        with pytest.raises(FactNormalizationError):
            parse_indian_number("invalid-num")


class TestCurrencyNormalization:
    def test_inr_symbol_normalization(self):
        raw = Fact(
            fact_id="f1",
            fact_type=FactType.CURRENCY,
            original_text="₹6,000",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 6000.0
        assert norm.normalized_unit == "INR"
        assert norm.currency == "INR"

    def test_rs_lakh_normalization(self):
        raw = Fact(
            fact_id="f2",
            fact_type=FactType.CURRENCY,
            original_text="Rs. 1.5 lakh",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 150000.0
        assert norm.currency == "INR"

    def test_inr_crore_normalization(self):
        raw = Fact(
            fact_id="f3",
            fact_type=FactType.CURRENCY,
            original_text="INR 2 crore",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 20000000.0
        assert norm.currency == "INR"


class TestPercentageNormalization:
    def test_percentage_with_symbol(self):
        raw = Fact(
            fact_id="f4",
            fact_type=FactType.PERCENTAGE,
            original_text="40%",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 40.0
        assert norm.normalized_unit == "%"

    def test_percentage_spelled(self):
        raw = Fact(
            fact_id="f5",
            fact_type=FactType.PERCENTAGE,
            original_text="12.5 percent",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 12.5
        assert norm.normalized_unit == "%"


class TestDateNormalization:
    def test_iso_date_normalization(self):
        raw = Fact(
            fact_id="f6",
            fact_type=FactType.DATE,
            original_text="2024-04-01",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == "2024-04-01"
        assert norm.normalized_unit == "date"

    def test_dmy_numerical_normalization(self):
        raw = Fact(
            fact_id="f7",
            fact_type=FactType.DATE,
            original_text="01-04-2024",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == "2024-04-01"

    def test_dmy_textual_normalization(self):
        raw = Fact(
            fact_id="f8",
            fact_type=FactType.DATE,
            original_text="1 April 2024",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == "2024-04-01"

    def test_mdy_textual_normalization(self):
        raw = Fact(
            fact_id="f9",
            fact_type=FactType.DATE,
            original_text="April 1, 2024",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == "2024-04-01"

    def test_ambiguous_date_preserves_without_fabrication(self):
        raw = Fact(
            fact_id="f10",
            fact_type=FactType.DATE,
            original_text="Someday in 2024",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value is None
        assert norm.metadata.get("ambiguous_date") is True


class TestDurationNormalization:
    def test_duration_years(self):
        raw = Fact(
            fact_id="f11",
            fact_type=FactType.DURATION,
            original_text="3 years",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 3.0
        assert norm.normalized_unit == "year"

    def test_duration_months(self):
        raw = Fact(
            fact_id="f12",
            fact_type=FactType.DURATION,
            original_text="12 months",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 12.0
        assert norm.normalized_unit == "month"

    def test_duration_days(self):
        raw = Fact(
            fact_id="f13",
            fact_type=FactType.DURATION,
            original_text="90 days",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 90.0
        assert norm.normalized_unit == "day"


class TestQuantityAndNonMonetaryNormalization:
    def test_non_monetary_lakh_quantity(self):
        raw = Fact(
            fact_id="f14",
            fact_type=FactType.QUANTITY,
            original_text="1 lakh beneficiaries",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 100000.0
        assert norm.normalized_unit == "beneficiary"
        assert norm.currency is None  # Distinct from currency!

    def test_crore_farmers_quantity(self):
        raw = Fact(
            fact_id="f15",
            fact_type=FactType.QUANTITY,
            original_text="2 crore farmers",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 20000000.0
        assert norm.normalized_unit == "farmer"
        assert norm.currency is None

    def test_singularization_of_quantity_nouns(self):
        raw = Fact(
            fact_id="f16",
            fact_type=FactType.QUANTITY,
            original_text="3 installments",
        )
        norm = normalize_fact(raw)
        assert norm.normalized_value == 3.0
        assert norm.normalized_unit == "installment"


class TestNormalizeFactsSequence:
    def test_normalize_sequence_of_facts(self):
        facts = [
            Fact(fact_id="1", fact_type=FactType.CURRENCY, original_text="₹6,000"),
            Fact(fact_id="2", fact_type=FactType.PERCENTAGE, original_text="50%"),
        ]
        norm_list = normalize_facts(facts)
        assert len(norm_list) == 2
        assert norm_list[0].normalized_value == 6000.0
        assert norm_list[1].normalized_value == 50.0
