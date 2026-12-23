"""
verity/verification/fact_normalizer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D2 – Numerical and Rule-Based Consistency Verification: Fact Normalization.

Standardizes extracted facts into canonical representations:
- Indian monetary values (₹, Rs., INR, lakh, crore, comma notation) -> float INR.
- Percentages -> float with '%' unit.
- Dates -> ISO 8601 YYYY-MM-DD or standard 4-digit integer years.
- Durations -> float with distinct standardized units ('year', 'month', 'day').
- Quantities -> float counts with singularized nouns (preserving non-monetary lakh/crore).
- Polarities -> boolean values (True / False) mapped to target policy predicates.

Design Principles
-----------------
- **Deterministic**: Pure Python parsing without heuristics or approximations.
- **Monetary vs. Non-Monetary Lakh/Crore**: Correctly differentiates currency
  (e.g., '₹1 lakh' -> 100000 INR) from quantity counts (e.g., '1 lakh farmers' -> 100000 farmers).
- **Ambiguity Guard**: Unambiguous dates are formatted to ISO; ambiguous formats are
  left raw without silent guessing.
- **Preserves Original Text**: Normalization enriches without mutating the original fact.

Public API
----------
  FactNormalizer           – Normalization engine for atomic facts.
  normalize_fact           – Normalize a single Fact.
  normalize_facts          – Normalize a sequence of Facts.
  parse_indian_number      – Parse strings like '1,00,000' or '1.5 lakh' into float.
  FactNormalizationError   – Raised on normalization failures.
"""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Sequence

from verity.verification.fact_extractor import (
    ConsistencyError,
    Fact,
    FactType,
)

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class FactNormalizationError(ConsistencyError):
    """Raised when an extracted fact value cannot be normalized."""


# ── Lookups and Constants ─────────────────────────────────────────────────────

_SCALE_MULTIPLIERS: dict[str, float] = {
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "billions": 1_000_000_000.0,
    "thousand": 1_000.0,
    "k": 1_000.0,
}

_MONTH_NAMES: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_DURATION_UNIT_MAP: dict[str, str] = {
    "year": "year", "years": "year",
    "month": "month", "months": "month",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "hour": "hour", "hours": "hour",
}

_NOUN_SINGULAR_MAP: dict[str, str] = {
    "installments": "installment", "installment": "installment",
    "beneficiaries": "beneficiary", "beneficiary": "beneficiary",
    "applications": "application", "application": "application",
    "farmers": "farmer", "farmer": "farmer",
    "families": "family", "family": "family",
    "hectares": "hectare", "hectare": "hectare",
    "acres": "acre", "acre": "acre",
    "members": "member", "member": "member",
    "units": "unit", "unit": "unit",
    "attempts": "attempt", "attempt": "attempt",
    "districts": "district", "district": "district",
    "villages": "village", "village": "village",
    "cards": "card", "card": "card",
    "accounts": "account", "account": "account",
    "candidates": "candidate", "candidate": "candidate",
    "persons": "person", "person": "person",
    "citizens": "citizen", "citizen": "citizen",
    "panchayats": "panchayat", "panchayat": "panchayat",
    "scholarships": "scholarship", "scholarship": "scholarship",
    "connections": "connection", "connection": "connection",
    "houses": "house", "house": "house",
    "homes": "home", "home": "home",
    "cylinders": "cylinder", "cylinder": "cylinder",
    "patients": "patient", "patient": "patient",
    "treatments": "treatment", "treatment": "treatment",
    "verticals": "vertical", "vertical": "vertical",
    "components": "component", "component": "component",
}

_WORD_TO_NUM: dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0, "fifteen": 15.0,
    "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0,
}
_NUM_OR_WORD = r'(?:\d+(?:,\d+)*(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)'


# ── Parsing Helpers ───────────────────────────────────────────────────────────

def parse_indian_number(num_str: str, scale_str: str | None = None) -> float:
    """
    Parse an Indian number string (with optional commas, word numbers, and scale word) into a float.

    Examples
    --------
    >>> parse_indian_number("6,000")
    6000.0
    >>> parse_indian_number("1,00,000")
    100000.0
    >>> parse_indian_number("1.5", "lakh")
    150000.0
    >>> parse_indian_number("2", "crore")
    20000000.0
    >>> parse_indian_number("six", "crore")
    60000000.0
    """
    cleaned = num_str.replace(",", "").strip().lower()
    if cleaned in _WORD_TO_NUM:
        base_val = _WORD_TO_NUM[cleaned]
    else:
        try:
            base_val = float(cleaned)
        except ValueError as exc:
            raise FactNormalizationError(f"Cannot parse numeric string: {num_str!r}") from exc

    if scale_str:
        norm_scale = scale_str.strip().lower()
        multiplier = _SCALE_MULTIPLIERS.get(norm_scale, 1.0)
        base_val *= multiplier

    return round(base_val, 4)


# ── Fact Normalizer Engine ────────────────────────────────────────────────────

class FactNormalizer:
    """
    Normalizes raw extracted facts into canonical units, values, and formats.
    """

    def normalize(self, fact: Fact) -> Fact:
        """
        Produce a normalized version of the supplied Fact.

        Returns a new Fact instance with normalized_value, normalized_unit,
        and currency populated.
        """
        if fact.fact_type == FactType.CURRENCY:
            return self._normalize_currency(fact)
        elif fact.fact_type == FactType.PERCENTAGE:
            return self._normalize_percentage(fact)
        elif fact.fact_type == FactType.PERCENTILE:
            return self._normalize_percentile(fact)
        elif fact.fact_type == FactType.DATE:
            return self._normalize_date(fact)
        elif fact.fact_type == FactType.YEAR:
            return self._normalize_year(fact)
        elif fact.fact_type == FactType.DURATION:
            return self._normalize_duration(fact)
        elif fact.fact_type == FactType.QUANTITY:
            return self._normalize_quantity(fact)
        elif fact.fact_type == FactType.POLARITY:
            return self._normalize_polarity(fact)
        return fact

    # ── Category Normalizers ──────────────────────────────────────────────────

    def _normalize_currency(self, fact: Fact) -> Fact:
        text = fact.original_text

        # Extract number and scale
        match = re.search(
            r'(\d+(?:,\d+)*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|thousand|k)?',
            text,
            re.IGNORECASE,
        )
        if not match:
            return fact

        num_part = match.group(1)
        scale_part = match.group(2)
        val = parse_indian_number(num_part, scale_part)

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit="INR",
            currency="INR",
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=fact.metadata,
        )

    def _normalize_percentage(self, fact: Fact) -> Fact:
        text = fact.original_text
        match = re.search(r'(\d+(?:\.\d+)?)', text)
        if not match:
            return fact

        val = float(match.group(1))
        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit="%",
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=fact.metadata,
        )

    def _normalize_percentile(self, fact: Fact) -> Fact:
        raw_val = fact.metadata.get("raw_value")
        if raw_val is None:
            match = re.search(r'(\d+(?:\.\d+)?)', fact.original_text)
            raw_val = float(match.group(1)) if match else 0.0
        else:
            raw_val = float(raw_val)

        op = str(fact.metadata.get("boundary_operator", fact.metadata.get("direction", "EXACTLY"))).upper()
        direction = str(fact.metadata.get("direction", "EXACT")).upper()

        # Canonicalize complementary formulations and determine normalized operator and cutoff
        if op in ("TOP_COHORT", "TOP"):
            normalized_cutoff = round(100.0 - raw_val, 2)
            normalized_direction = "ABOVE"
            normalized_op = "TOP_COHORT"
        elif op in ("BOTTOM_COHORT", "BOTTOM"):
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "BELOW"
            normalized_op = "BOTTOM_COHORT"
        elif op == "ABOVE":
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "ABOVE"
            normalized_op = "ABOVE"
        elif op == "AT_LEAST":
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "ABOVE"
            normalized_op = "AT_LEAST"
        elif op == "BELOW":
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "BELOW"
            normalized_op = "BELOW"
        elif op == "AT_MOST":
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "BELOW"
            normalized_op = "AT_MOST"
        elif op == "APPROXIMATELY":
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "APPROXIMATE"
            normalized_op = "APPROXIMATELY"
        else:
            normalized_cutoff = round(raw_val, 2)
            normalized_direction = "EXACT"
            normalized_op = "EXACTLY"

        meta = dict(fact.metadata)
        meta.update(
            {
                "raw_value": raw_val,
                "direction": direction,
                "raw_direction": direction,
                "boundary_operator": op,
                "raw_boundary_operator": op,
                "normalized_cutoff": normalized_cutoff,
                "normalized_direction": normalized_direction,
                "normalized_boundary_operator": normalized_op,
            }
        )

        return Fact(
            fact_id=fact.fact_id,
            fact_type=FactType.PERCENTILE,
            original_text=fact.original_text,
            normalized_value=normalized_cutoff,
            normalized_unit="percentile",
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=meta,
        )

    def _normalize_date(self, fact: Fact) -> Fact:
        text = fact.original_text.strip()
        iso_val: str | None = None

        # 1. YYYY-MM-DD
        m_iso = re.match(r'^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$', text)
        if m_iso:
            y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            try:
                dt = date(y, m, d)
                iso_val = dt.isoformat()
            except ValueError:
                iso_val = None

        # 2. DD-MM-YYYY or DD/MM/YYYY
        if not iso_val:
            m_num = re.match(r'^(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.](\d{4})$', text)
            if m_num:
                d, m, y = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
                try:
                    dt = date(y, m, d)
                    iso_val = dt.isoformat()
                except ValueError:
                    iso_val = None

        # 3. Textual month (e.g. 1 April 2024, 01st April 2024)
        if not iso_val:
            m_txt = re.match(
                r'^(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+([a-zA-Z]+)\s+(\d{4})$',
                text,
                re.IGNORECASE,
            )
            if m_txt:
                d = int(m_txt.group(1))
                m_str = m_txt.group(2).lower()
                y = int(m_txt.group(3))
                m_int = _MONTH_NAMES.get(m_str)
                if m_int:
                    try:
                        dt = date(y, m_int, d)
                        iso_val = dt.isoformat()
                    except ValueError:
                        iso_val = None

        # 4. Textual month reversed (e.g. April 1, 2024)
        if not iso_val:
            m_txt_rev = re.match(
                r'^([a-zA-Z]+)\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(\d{4})$',
                text,
                re.IGNORECASE,
            )
            if m_txt_rev:
                m_str = m_txt_rev.group(1).lower()
                d = int(m_txt_rev.group(2))
                y = int(m_txt_rev.group(3))
                m_int = _MONTH_NAMES.get(m_str)
                if m_int:
                    try:
                        dt = date(y, m_int, d)
                        iso_val = dt.isoformat()
                    except ValueError:
                        iso_val = None

        meta = dict(fact.metadata)
        if iso_val is None:
            meta["ambiguous_date"] = True

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=iso_val,
            normalized_unit="date",
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=meta,
        )

    def _normalize_year(self, fact: Fact) -> Fact:
        text = fact.original_text.strip()
        val: int | None = None
        try:
            val = int(text)
        except ValueError:
            val = None

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit="year",
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=fact.metadata,
        )

    def _normalize_duration(self, fact: Fact) -> Fact:
        text = fact.original_text
        match = re.search(r'(' + _NUM_OR_WORD + r')\s*[-\s]?\s*([a-zA-Z]+)', text, re.IGNORECASE)
        if not match:
            return fact

        num_token = match.group(1).lower()
        if num_token in _WORD_TO_NUM:
            val = _WORD_TO_NUM[num_token]
        else:
            try:
                val = float(num_token)
            except ValueError:
                return fact

        raw_unit = match.group(2).lower()
        std_unit = _DURATION_UNIT_MAP.get(raw_unit, raw_unit)

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit=std_unit,
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=fact.metadata,
        )

    def _normalize_quantity(self, fact: Fact) -> Fact:
        text = fact.original_text
        match = re.search(
            r'(' + _NUM_OR_WORD + r')\s*(?:\([0-9]+\)\s*)?(lakhs?|lacs?|crores?|millions?|billions?|thousand|k)?\s*(?:(?:fresh|new|eligible|annual|total|additional|free|equal|distinct|senior)\s+)*([a-zA-Z_]+)',
            text,
            re.IGNORECASE,
        )
        if not match:
            return fact

        num_str = match.group(1)
        scale_str = match.group(2)
        raw_noun = match.group(3).lower()

        val = parse_indian_number(num_str, scale_str)
        std_noun = _NOUN_SINGULAR_MAP.get(raw_noun, raw_noun)

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit=std_noun,
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=fact.polarity,
            metadata=fact.metadata,
        )

    def _normalize_polarity(self, fact: Fact) -> Fact:
        # Polarity already has boolean polarity and standardized predicate unit set by extractor
        val = fact.polarity
        unit = fact.normalized_unit or "polarity"

        return Fact(
            fact_id=fact.fact_id,
            fact_type=fact.fact_type,
            original_text=fact.original_text,
            normalized_value=val,
            normalized_unit=unit,
            currency=None,
            start_char=fact.start_char,
            end_char=fact.end_char,
            context_text=fact.context_text,
            polarity=val,
            metadata=fact.metadata,
        )


# ── Functional Entry Points ───────────────────────────────────────────────────

_GLOBAL_NORMALIZER = FactNormalizer()


def normalize_fact(fact: Fact) -> Fact:
    """Convenience function to normalize a single Fact."""
    return _GLOBAL_NORMALIZER.normalize(fact)


def normalize_facts(facts: Sequence[Fact]) -> list[Fact]:
    """Convenience function to normalize a sequence of Facts."""
    return [_GLOBAL_NORMALIZER.normalize(f) for f in facts]
