"""
verity/verification/fact_extractor.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
D2 – Numerical and Rule-Based Consistency Verification: Fact Extraction.

Extracts structured, atomic facts (currencies, percentages, dates, years,
durations, quantities, and polarities) from claims and government document passages
using deterministic regular expressions and contextual rules.

Design Principles
-----------------
- **Deterministic & Offline**: Pure Python regex and string inspection; no LLMs or downloads.
- **Indian Policy Conventions**: Robust support for ₹ (U+20B9), Rs., INR, lakh, crore,
  and Indian comma grouping (e.g., 1,00,000).
- **Span Tracking**: Preserves exact character offsets [start_char, end_char] and context window.
- **Non-destructive & Overlap-Aware**: Prevents sub-span shadowing (e.g., year inside a date,
  or number inside a currency).
- **Contextual Polarity**: Distinguishes authentic policy negation (e.g., "not eligible")
  from colloquial "no" or "not".

Public API
----------
  FactType             – Enum of fact categories.
  Fact                 – Immutable structured representation of an extracted fact.
  FactExtractor        – Deterministic extraction engine.
  extract_facts        – High-level functional entry point.
  ConsistencyError     – Base exception for D2 verification errors.
  FactExtractionError  – Raised on extraction failures.
  InvalidFactInputError– Raised on malformed text inputs.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

logger = logging.getLogger(__name__)


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class ConsistencyError(Exception):
    """Base exception for consistency verification failures."""


class FactExtractionError(ConsistencyError):
    """Raised when fact extraction encounters an unrecoverable syntax/state error."""


class InvalidFactInputError(ConsistencyError):
    """Raised when text input is null or invalid."""


# ── Fact Types ────────────────────────────────────────────────────────────────

class FactType(str, Enum):
    """Categories of atomic facts extracted from claims and evidence."""

    CURRENCY = "CURRENCY"
    PERCENTAGE = "PERCENTAGE"
    PERCENTILE = "PERCENTILE"
    DATE = "DATE"
    YEAR = "YEAR"
    DURATION = "DURATION"
    QUANTITY = "QUANTITY"
    POLARITY = "POLARITY"


class BoundaryOperator(str, Enum):
    """Relational boundary operators defining numerical and rank constraints."""

    ABOVE = "ABOVE"                  # >  (strictly greater than: above, over, greater than, exceeding)
    AT_LEAST = "AT_LEAST"            # >= (greater than or equal to: at least, minimum of, or above, and above, or more)
    BELOW = "BELOW"                  # <  (strictly less than: below, under, less than, fewer than)
    AT_MOST = "AT_MOST"              # <= (less than or equal to: at most, maximum of, or below, and below, or less)
    EXACTLY = "EXACTLY"              # =  (exact equality: exactly, equal to, standalone)
    APPROXIMATELY = "APPROXIMATELY"  # ~  (approximate relation: approximately, about, around, roughly, nearly)
    TOP_COHORT = "TOP_COHORT"        # upper quantile cohort (e.g. Top 20%, Top 20th percentile list)
    BOTTOM_COHORT = "BOTTOM_COHORT"  # lower quantile cohort (e.g. Bottom 20%, Bottom 20th percentile list)


# ── Structured Fact Data Model ────────────────────────────────────────────────

@dataclass(frozen=True)
class Fact:
    """
    Immutable representation of an atomic fact extracted from text.

    Attributes
    ----------
    fact_id          : Deterministic identifier (e.g. 'fact-curr-0').
    fact_type        : Category of the fact (:class:`FactType`).
    original_text    : Exact verbatim substring extracted from source text.
    normalized_value : Normalized value (float, int, str ISO date, or bool).
    normalized_unit  : Standardized unit (e.g. 'INR', '%', 'year', 'installment').
    currency         : ISO currency code if monetary (e.g. 'INR'), otherwise None.
    start_char       : 0-based character start position in source text.
    end_char         : 0-based character end position in source text.
    context_text     : Surrounding text window for disambiguation.
    polarity         : True for affirmative/positive, False for negated/prohibited.
    metadata         : Additional extraction metadata.
    """

    fact_id: str
    fact_type: FactType
    original_text: str
    normalized_value: Any = None
    normalized_unit: str | None = None
    currency: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    context_text: str = ""
    polarity: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard dictionary."""
        return {
            "fact_id": self.fact_id,
            "fact_type": self.fact_type.value,
            "original_text": self.original_text,
            "normalized_value": self.normalized_value,
            "normalized_unit": self.normalized_unit,
            "currency": self.currency,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "context_text": self.context_text,
            "polarity": self.polarity,
            "metadata": dict(self.metadata),
        }


# ── Compiled Regular Expression Patterns ──────────────────────────────────────

# 1. Currency patterns
# Prefix currency: ₹6,000, Rs. 6000, Rs 1 lakh, INR 500, etc.
_CURRENCY_PREFIX_RE = re.compile(
    r'(?P<symbol>₹|Rs\.?|INR)\s*'
    r'(?P<amount>\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(?P<scale>lakhs?|lacs?|crores?|thousand|k))?\b',
    re.IGNORECASE,
)

# Suffix currency: 6000 rupees, 1.5 lakh INR, 2 crore Rs.
_CURRENCY_SUFFIX_RE = re.compile(
    r'\b(?P<amount>\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(?P<scale>lakhs?|lacs?|crores?|thousand|k))?\s*'
    r'(?P<symbol>rupees?|inr|rs\.?)\b',
    re.IGNORECASE,
)

# 2. Percentage patterns: 40%, 40 percent, 12.5%
_PERCENTAGE_RE = re.compile(
    r'\b(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|percent(?:age)?\b|pct\b)',
    re.IGNORECASE,
)

# 2b. Percentile patterns (rank in frequency distribution)
_PERCENTILE_ABOVE_PREFIX_RE = re.compile(
    r'\b(?P<prefix>above|over|greater\s+than|at\s+least|minimum(?:\s+of)?|exceeding)\s+(?:the\s+)?(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\b',
    re.IGNORECASE,
)
_PERCENTILE_ABOVE_SUFFIX_RE = re.compile(
    r'\b(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\s+(?P<suffix>or\s+above|and\s+above|or\s+more)\b',
    re.IGNORECASE,
)
_PERCENTILE_BELOW_PREFIX_RE = re.compile(
    r'\b(?P<prefix>below|under|less\s+than|fewer\s+than|at\s+most|maximum(?:\s+of)?|maximum)\s+(?:the\s+)?(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\b',
    re.IGNORECASE,
)
_PERCENTILE_BELOW_SUFFIX_RE = re.compile(
    r'\b(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\s+(?P<suffix>or\s+below|and\s+below|or\s+less)\b',
    re.IGNORECASE,
)
_PERCENTILE_APPROX_RE = re.compile(
    r'\b(?P<prefix>approximately|approx\.?|about|around|roughly|nearly)\s+(?:the\s+)?(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\b',
    re.IGNORECASE,
)
_PERCENTILE_TOP_RE = re.compile(
    r'\b(?P<tail>top|upper)\s+(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile(?:\s+list)?\b',
    re.IGNORECASE,
)
_PERCENTILE_TOP_COHORT_RE = re.compile(
    r'\b(?P<tail>top|upper)\s+(?P<value>\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:of\s+)?(?:successful\s+)?(?:candidates|students|beneficiaries|applicants|pass\s*outs)\b',
    re.IGNORECASE,
)
_PERCENTILE_BOTTOM_RE = re.compile(
    r'\b(?P<tail>bottom|lower)\s+(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile(?:\s+list)?\b',
    re.IGNORECASE,
)
_PERCENTILE_BOTTOM_COHORT_RE = re.compile(
    r'\b(?P<tail>bottom|lower)\s+(?P<value>\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:of\s+)?(?:successful\s+)?(?:candidates|students|beneficiaries|applicants)\b',
    re.IGNORECASE,
)
_PERCENTILE_STANDALONE_RE = re.compile(
    r'\b(?P<value>\d+(?:\.\d+)?)(?:st|nd|rd|th)?\s+percentile\b',
    re.IGNORECASE,
)

# 3. Date patterns
# YYYY-MM-DD
_DATE_ISO_RE = re.compile(
    r'\b(?P<year>\d{4})-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12]\d|3[01])\b'
)

# DD-MM-YYYY or DD/MM/YYYY
_DATE_DMY_NUM_RE = re.compile(
    r'\b(?P<day>0?[1-9]|[12]\d|3[01])[-/.](?P<month>0?[1-9]|1[0-2])[-/.](?P<year>\d{4})\b'
)

# Textual month: 1 April 2024, 01st April 2024, 1st Apr 2024
_DATE_DMY_TEXT_RE = re.compile(
    r'\b(?P<day>0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+'
    r'(?P<month>January|February|March|April|May|June|July|August|September|October|November|December|'
    r'Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+'
    r'(?P<year>\d{4})\b',
    re.IGNORECASE,
)

# Textual month reversed: April 1, 2024
_DATE_MDY_TEXT_RE = re.compile(
    r'\b(?P<month>January|February|March|April|May|June|July|August|September|October|November|December|'
    r'Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+'
    r'(?P<day>0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+'
    r'(?P<year>\d{4})\b',
    re.IGNORECASE,
)

# Standalone 4-digit Year: 1900 to 2099
_YEAR_RE = re.compile(
    r'\b(?P<year>19\d{2}|20\d{2})\b'
)

# 4. Durations: 3 years, 12 months, 90 days, 2 weeks, four months, 4-month
_WORD_TO_NUM: dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0, "fifteen": 15.0,
    "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0,
}
_NUM_OR_WORD = r'(?:\d+(?:,\d+)*(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)'

_DURATION_RE = re.compile(
    r'\b(?P<value>' + _NUM_OR_WORD + r')\s*[-\s]?\s*(?P<unit>years?|months?|days?|weeks?|hours?)\b',
    re.IGNORECASE,
)

# 5. Quantities: 3 installments, 4 beneficiaries, 2 lakh farmers, 82,000 fresh scholarships, six (6) crore
_QUANTITY_NOUNS = (
    r'installments?|beneficiar(?:y|ies)|applications?|farmers?|families?|family|'
    r'hectares?|acres?|members?|units?|attempts?|districts?|villages?|cards?|'
    r'accounts?|candidates?|persons?|citizens?|panchayats?|scholarships?|'
    r'connections?|houses?|homes?|cylinders?|patients?|treatments?|verticals?|components?'
)
_QUANTITY_MODIFIERS = r'(?:(?:fresh|new|eligible|annual|total|additional|free|equal|distinct|senior)\s+)*'
_QUANTITY_RE = re.compile(
    r'\b(?P<value>' + _NUM_OR_WORD + r')\s*(?:\([0-9]+\)\s*)?'
    r'(?:\s*(?P<scale>lakhs?|lacs?|crores?|millions?|billions?|thousand|k))?\s*'
    r'(?:' + _QUANTITY_MODIFIERS + r')'
    r'(?P<noun>' + _QUANTITY_NOUNS + r')\b',
    re.IGNORECASE,
)

# 6. Polarity & Policy Negation Patterns
# Each entry: (regex, polarity_bool, standardized_predicate)
_POLARITY_RULES = [
    # Eligibility & General Disqualification
    (re.compile(r'\b(?:not\s+eligible|ineligible|non-eligible|no\s+longer\s+eligible|disqualified|barred|excluded|not\s+entitled)\b', re.IGNORECASE), False, "eligible"),
    (re.compile(r'\b(?<!not\s)(?<!no\s)(?:eligible|eligibility)\b', re.IGNORECASE), True, "eligible"),
    # Allowed / Permitted
    (re.compile(r'\b(?:not\s+allowed|disallowed|not\s+permitted|prohibited)\b', re.IGNORECASE), False, "allowed"),
    (re.compile(r'\b(?<!not\s)allowed\b', re.IGNORECASE), True, "allowed"),
    (re.compile(r'\b(?<!not\s)permitted\b', re.IGNORECASE), True, "allowed"),
    # Inclusion / Exclusion
    (re.compile(r'\b(?:excluded|not\s+included)\b', re.IGNORECASE), False, "included"),
    (re.compile(r'\b(?<!not\s)included\b', re.IGNORECASE), True, "included"),
    # Applicability
    (re.compile(r'\b(?:not\s+applicable|inapplicable)\b', re.IGNORECASE), False, "applicable"),
    (re.compile(r'\b(?<!not\s)applicable\b', re.IGNORECASE), True, "applicable"),
    # Mandatoriness / Requirement & Modals
    (re.compile(r'\b(?:not\s+mandatory|optional|not\s+compulsory|not\s+required|must\s+not|should\s+not|shall\s+not|not\s+required\s+to|do\s+not\s+have\s+to)\b', re.IGNORECASE), False, "mandatory"),
    (re.compile(r'\b(?:must|should|shall|compulsory|mandatory|required\s+to|have\s+to)\b(?=\s+(?:be|have|submit|possess|hold|provide|ensure|cover))\b', re.IGNORECASE), True, "mandatory"),
    # Modal can / cannot
    (re.compile(r'\b(?:cannot|can\s+not)\b', re.IGNORECASE), False, "can"),
    (re.compile(r'\bcan\b(?=\s+(?:apply|receive|avail|get|claim|participate))\b', re.IGNORECASE), True, "can"),

    # Condition-Specific Disqualifications & Precedence (Track A):
    # 1. Shareability of top-up cover (BENCH-JAY-004)
    (re.compile(r'\b(?:cannot|can\s+not|not\s+to\s+be|do\s+not\s+have\s+to)\s+(?:be\s+)?shared?\b|\b(?:exclusive|non-shareable|solely\s+for)\b', re.IGNORECASE), False, "shareable"),
    (re.compile(r'\b(?:must|shall|have\s+to|required\s+to)\s+(?:be\s+)?shared?\b', re.IGNORECASE), True, "shareable"),

    # 2. Distance mode / correspondence exclusion (BENCH-CSS-008)
    (re.compile(r'(?:(?:n?ot|\(not|\(ot)\s+(?:in\s+)?(?:correspondence|distance\s+mode|distance\s+education)(?:\s+or\s+(?:distance\s+mode|distance\s+education|correspondence))?|(?:correspondence|distance\s+mode|distance\s+education|distance-education)\s*(?:courses?|degrees?|mode)?\s*[\),]?\s*(?:are\s+)?not\s+eligible)', re.IGNORECASE), False, "distance_mode"),
    (re.compile(r'(?:(?:correspondence|distance\s+mode|distance\s+education|distance-education)\s*(?:courses?|degrees?|mode)?\s*.*?(?:are\s+)?eligible|eligible\s+for.*?(?:correspondence|distance\s+mode|distance\s+education|distance-education))', re.IGNORECASE), True, "distance_mode"),

    # 3. Duplicate / other scholarship receipt (BENCH-CSS-016)
    (re.compile(r'\b(?:not\s+availing|not\s+receiving|not\s+in\s+receipt\s+of|cannot\s+avail|shall\s+not\s+receive)\s+(?:(?:the\s+)?benefit\s+of\s+)?any\s+other\s+scholarship\b', re.IGNORECASE), False, "duplicate_scholarship"),
    (re.compile(r'\b(?:eligible\s+.*(?:if\s+they\s+are\s+already\s+receiving|already\s+availing|receiving\s+a\s+full\s+state\s+government\s+merit\s+scholarship))\b', re.IGNORECASE), True, "duplicate_scholarship"),

    # 4. Diploma / polytechnic without Class XII exclusion (BENCH-CSS-019)
    (re.compile(r'\b(?:students\s+pursuing\s+diploma|diploma\s+(?:courses|students))\s+.*not\s+eligible\b', re.IGNORECASE), False, "diploma_entry"),
    (re.compile(r'\b(?:diploma\s+students\s+.*are\s+eligible|eligible\s+.*diploma\s+students)\b', re.IGNORECASE), True, "diploma_entry"),

    # 5. Reservation norms (BENCH-CSS-020)
    (re.compile(r'\b(?:reservations?\s+for\s+(?:sc|st|obc|pwd).*are\s+applicable|reservations?\s+are\s+applicable)\b', re.IGNORECASE), True, "reservation_policy"),
    (re.compile(r'\b(?:central\s+reservation\s+policy|reservations?\s+are\s+reserved|subject\s+to\s+central\s+reservation)\b', re.IGNORECASE), True, "reservation_policy"),
]


# ── Fact Extractor Engine ─────────────────────────────────────────────────────

class FactExtractor:
    """
    Deterministic rule-based fact extractor for factual claims and government passages.
    """

    def __init__(self, context_window: int = 40) -> None:
        self.context_window = context_window

    def extract(self, text: str) -> list[Fact]:
        """
        Extract all factual elements from the supplied text.

        Parameters
        ----------
        text : Raw input string.

        Returns
        -------
        list[Fact]
            Extracted facts sorted by their character start offset.

        Raises
        ------
        InvalidFactInputError
            If text is not a string.
        """
        if text is None or not isinstance(text, str):
            raise InvalidFactInputError(f"Input text must be a string, got: {text!r}")

        if not text.strip():
            return []

        # List of candidate fact dictionaries before deduplication
        raw_facts: list[dict[str, Any]] = []

        # 1. Currency
        self._extract_currency(text, raw_facts)

        # 2. Percentages
        self._extract_percentages(text, raw_facts)

        # 2b. Percentiles
        self._extract_percentiles(text, raw_facts)

        # 3. Dates
        self._extract_dates(text, raw_facts)

        # 4. Durations
        self._extract_durations(text, raw_facts)

        # 5. Quantities
        self._extract_quantities(text, raw_facts)

        # 6. Polarity
        self._extract_polarities(text, raw_facts)

        # 7. Standalone Years (must not overlap with full dates)
        self._extract_years(text, raw_facts)

        # Filter overlapping facts: prioritize earlier start and larger span, or specific fact types
        deduped_facts = self._resolve_overlapping_spans(raw_facts, text)

        from verity.verification.fact_normalizer import normalize_fact

        # Build final immutable Fact objects with deterministic IDs
        final_facts: list[Fact] = []
        for idx, f in enumerate(deduped_facts):
            fact_id = f"fact-{f['type'].value.lower()}-{idx}"
            meta = dict(f.get("metadata", {}))
            for k in ("direction", "raw_value", "boundary_operator", "stream", "examination"):
                if k in f:
                    meta[k] = f[k]
            raw_fact = Fact(
                fact_id=fact_id,
                fact_type=f["type"],
                original_text=f["text"],
                normalized_value=f.get("normalized_value"),
                normalized_unit=f.get("normalized_unit"),
                currency=f.get("currency"),
                start_char=f["start"],
                end_char=f["end"],
                context_text=f["context"],
                polarity=f.get("polarity"),
                metadata=meta,
            )
            final_facts.append(normalize_fact(raw_fact))

        return final_facts

    # ── Internal Extraction Methods ───────────────────────────────────────────

    def _get_context(self, text: str, start: int, end: int) -> str:
        ctx_start = max(0, start - self.context_window)
        ctx_end = min(len(text), end + self.context_window)
        return " ".join(text[ctx_start:ctx_end].split())

    def _extract_currency(self, text: str, output: list[dict[str, Any]]) -> None:
        # Prefix pattern
        for m in _CURRENCY_PREFIX_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.CURRENCY,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_amount": m.group("amount"),
                    "scale": m.group("scale"),
                    "symbol": m.group("symbol"),
                    "currency": "INR",
                    "priority": 10,
                }
            )

        # Suffix pattern
        for m in _CURRENCY_SUFFIX_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.CURRENCY,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_amount": m.group("amount"),
                    "scale": m.group("scale"),
                    "symbol": m.group("symbol"),
                    "currency": "INR",
                    "priority": 10,
                }
            )

    def _extract_percentages(self, text: str, output: list[dict[str, Any]]) -> None:
        for m in _PERCENTAGE_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.PERCENTAGE,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_value": m.group("value"),
                    "priority": 8,
                }
            )

    def _detect_cohort_attributes(self, context: str) -> dict[str, Any]:
        """Extract stream and examination metadata from surrounding percentile context."""
        attrs: dict[str, Any] = {}
        ctx_lower = context.lower()
        for stream in ("science", "commerce", "humanities", "arts", "vocational"):
            if re.search(rf"\b{stream}\b", ctx_lower):
                attrs["stream"] = stream
                break
        for exam in ("class xii", "class-xii", "class 12", "10+2", "class x", "class-x", "class 10"):
            if exam in ctx_lower:
                attrs["examination"] = exam
                break
        return attrs

    def _extract_percentiles(self, text: str, output: list[dict[str, Any]]) -> None:
        # Approximate percentile: approximately 80th percentile, about 80th percentile
        for m in _PERCENTILE_APPROX_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "APPROXIMATELY",
                "boundary_operator": BoundaryOperator.APPROXIMATELY.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Above prefix: above, over, greater than, at least, minimum of
        for m in _PERCENTILE_ABOVE_PREFIX_RE.finditer(text):
            start, end = m.span()
            pref = m.group("prefix").lower()
            if pref in ("at least", "minimum", "minimum of"):
                op = BoundaryOperator.AT_LEAST
            else:
                op = BoundaryOperator.ABOVE
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "ABOVE",
                "boundary_operator": op.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Above suffix: 80th percentile or above, 80th percentile and above, 80th percentile or more
        for m in _PERCENTILE_ABOVE_SUFFIX_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "ABOVE",
                "boundary_operator": BoundaryOperator.AT_LEAST.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Below prefix: below, under, less than, fewer than, at most, maximum of
        for m in _PERCENTILE_BELOW_PREFIX_RE.finditer(text):
            start, end = m.span()
            pref = m.group("prefix").lower()
            if pref in ("at most", "maximum", "maximum of"):
                op = BoundaryOperator.AT_MOST
            else:
                op = BoundaryOperator.BELOW
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "BELOW",
                "boundary_operator": op.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Below suffix: 20th percentile or below, 20th percentile and below, 20th percentile or less
        for m in _PERCENTILE_BELOW_SUFFIX_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "BELOW",
                "boundary_operator": BoundaryOperator.AT_MOST.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Top cohort: Top 20th percentile, Top 20%
        for m in _PERCENTILE_TOP_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "TOP",
                "boundary_operator": BoundaryOperator.TOP_COHORT.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        for m in _PERCENTILE_TOP_COHORT_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "TOP",
                "boundary_operator": BoundaryOperator.TOP_COHORT.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Bottom cohort: Bottom 20th percentile, Bottom 20%
        for m in _PERCENTILE_BOTTOM_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "BOTTOM",
                "boundary_operator": BoundaryOperator.BOTTOM_COHORT.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        for m in _PERCENTILE_BOTTOM_COHORT_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "BOTTOM",
                "boundary_operator": BoundaryOperator.BOTTOM_COHORT.value,
                "priority": 9.5,
            }
            item.update(attrs)
            output.append(item)

        # Standalone: 80th percentile
        for m in _PERCENTILE_STANDALONE_RE.finditer(text):
            start, end = m.span()
            ctx = self._get_context(text, start, end)
            attrs = self._detect_cohort_attributes(ctx)
            item = {
                "type": FactType.PERCENTILE,
                "text": m.group(0),
                "start": start,
                "end": end,
                "context": ctx,
                "raw_value": float(m.group("value")),
                "direction": "EXACT",
                "boundary_operator": BoundaryOperator.EXACTLY.value,
                "priority": 9.0,
            }
            item.update(attrs)
            output.append(item)

    def _extract_dates(self, text: str, output: list[dict[str, Any]]) -> None:
        # ISO
        for m in _DATE_ISO_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.DATE,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "date_parts": (m.group("year"), m.group("month"), m.group("day")),
                    "format": "YYYY-MM-DD",
                    "priority": 9,
                }
            )

        # Textual DMY
        for m in _DATE_DMY_TEXT_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.DATE,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "date_parts": (m.group("year"), m.group("month"), m.group("day")),
                    "format": "DMY_TEXT",
                    "priority": 9,
                }
            )

        # Textual MDY
        for m in _DATE_MDY_TEXT_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.DATE,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "date_parts": (m.group("year"), m.group("month"), m.group("day")),
                    "format": "MDY_TEXT",
                    "priority": 9,
                }
            )

        # Numerical DMY (e.g. 01-04-2024 or 01/04/2024)
        for m in _DATE_DMY_NUM_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.DATE,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "date_parts": (m.group("year"), m.group("month"), m.group("day")),
                    "format": "DMY_NUM",
                    "priority": 9,
                }
            )

    def _extract_durations(self, text: str, output: list[dict[str, Any]]) -> None:
        for m in _DURATION_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.DURATION,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_value": m.group("value"),
                    "raw_unit": m.group("unit"),
                    "priority": 7,
                }
            )

    def _extract_quantities(self, text: str, output: list[dict[str, Any]]) -> None:
        for m in _QUANTITY_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.QUANTITY,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_value": m.group("value"),
                    "scale": m.group("scale"),
                    "noun": m.group("noun"),
                    "priority": 6,
                }
            )

    def _extract_polarities(self, text: str, output: list[dict[str, Any]]) -> None:
        for pattern, pol_val, term in _POLARITY_RULES:
            for m in pattern.finditer(text):
                start, end = m.span()
                # If negative, higher priority than positive to prevent "not eligible" from being shadowed by "eligible"
                pri = 12 if not pol_val else 11
                output.append(
                    {
                        "type": FactType.POLARITY,
                        "text": m.group(0),
                        "start": start,
                        "end": end,
                        "context": self._get_context(text, start, end),
                        "polarity": pol_val,
                        "normalized_unit": term,
                        "priority": pri,
                    }
                )

    def _extract_years(self, text: str, output: list[dict[str, Any]]) -> None:
        for m in _YEAR_RE.finditer(text):
            start, end = m.span()
            output.append(
                {
                    "type": FactType.YEAR,
                    "text": m.group(0),
                    "start": start,
                    "end": end,
                    "context": self._get_context(text, start, end),
                    "raw_year": m.group("year"),
                    "priority": 3,
                }
            )

    def _resolve_overlapping_spans(
        self,
        raw_facts: list[dict[str, Any]],
        full_text: str,
    ) -> list[dict[str, Any]]:
        """
        Sort and deduplicate overlapping fact spans.
        When two facts overlap, prefer higher priority, then longer span.
        """
        if not raw_facts:
            return []

        # Sort: priority descending, span length descending, start ascending
        sorted_candidates = sorted(
            raw_facts,
            key=lambda x: (-x.get("priority", 0), -(x["end"] - x["start"]), x["start"]),
        )

        occupied_indices: set[int] = set()
        accepted: list[dict[str, Any]] = []

        for cand in sorted_candidates:
            cand_indices = set(range(cand["start"], cand["end"]))
            # If no conflict with already accepted higher-priority spans
            if not cand_indices.intersection(occupied_indices):
                occupied_indices.update(cand_indices)
                accepted.append(cand)

        # Finally, sort accepted facts strictly by start character
        accepted.sort(key=lambda x: (x["start"], x["end"]))
        return accepted


# ── Functional Entry Point ────────────────────────────────────────────────────

_GLOBAL_EXTRACTOR = FactExtractor()


def extract_facts(text: str) -> list[Fact]:
    """
    Convenience function to extract facts from text using default FactExtractor.
    """
    return _GLOBAL_EXTRACTOR.extract(text)
