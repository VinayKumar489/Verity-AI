"""
verity/search/query_builder.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Formulates targeted search queries for Tavily Search API to discover official
Indian government scheme guidelines, notifications, and gazette releases.
"""
from __future__ import annotations

import re
from typing import Optional

from verity.config import get_settings

# Mapping of scheme names to primary official domains
SCHEME_PRIMARY_DOMAINS: dict[str, list[str]] = {
    "PM-KISAN": ["pmkisan.gov.in", "agricoop.nic.in", "pib.gov.in"],
    "Ayushman Bharat PM-JAY": ["pmjay.gov.in", "nha.gov.in", "pib.gov.in"],
    "PM Awas Yojana Urban": ["pmay-urban.gov.in", "mohua.gov.in", "pib.gov.in"],
    "PM Ujjwala Yojana": ["pmuy.gov.in", "mopng.gov.in", "pib.gov.in"],
    "National Scholarship Portal - CSSS": ["scholarships.gov.in", "education.gov.in", "pib.gov.in"],
}

_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "to", "in", "on",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "from", "up", "down", "of",
})


class SearchQueryBuilder:
    """
    Constructs focused web search queries and domain allowlists for official document discovery.
    """

    def __init__(self, allowed_domains: Optional[list[str]] = None) -> None:
        if allowed_domains is not None:
            self.allowed_domains = allowed_domains
        else:
            try:
                self.allowed_domains = get_settings().allowed_gov_domains
            except Exception:
                self.allowed_domains = ["gov.in", "nic.in"]

    def extract_keywords(self, text: str, max_words: int = 8) -> str:
        """Extract high-information alphanumeric keywords from raw claim text."""
        tokens = re.findall(r"[A-Za-z0-9₹,.\-/]+", text)
        filtered = [t for t in tokens if t.lower() not in _STOPWORDS and len(t) > 1]
        return " ".join(filtered[:max_words])

    def build_query(
        self,
        claim_text: str,
        scheme: Optional[str] = None,
        category: Optional[str] = None,
        reference_date: Optional[str] = None,
    ) -> tuple[str, list[str]]:
        """
        Build a focused query string and domain allowlist.

        Parameters
        ----------
        claim_text     : The atomic claim to find evidence for.
        scheme         : Canonical government scheme name (if known).
        category       : Claim category (e.g. 'financial', 'eligibility', 'temporal').
        reference_date : Optional reference date string (YYYY or YYYY-MM-DD).

        Returns
        -------
        tuple[str, list[str]] : (query_string, include_domains)
        """
        keywords = self.extract_keywords(claim_text)
        parts: list[str] = []

        if scheme:
            parts.append(scheme)
        else:
            parts.append("Government of India scheme")

        parts.append(keywords)

        # Contextual modifiers by category
        if category:
            cat_lower = category.lower()
            if "financial" in cat_lower or "monetary" in cat_lower:
                parts.append("guidelines outlay installment")
            elif "eligibility" in cat_lower:
                parts.append("beneficiary eligibility criteria")
            elif "temporal" in cat_lower or "date" in cat_lower:
                parts.append("notification extension deadline")
            else:
                parts.append("official operational guidelines")
        else:
            parts.append("official guidelines")

        if reference_date:
            year_match = re.search(r"\b(20\d\d)\b", reference_date)
            if year_match:
                parts.append(year_match.group(1))

        query_str = " ".join(parts).strip()

        # Domain selection
        domains = list(self.allowed_domains)
        if scheme and scheme in SCHEME_PRIMARY_DOMAINS:
            for d in SCHEME_PRIMARY_DOMAINS[scheme]:
                if d not in domains:
                    domains.append(d)

        return query_str, domains

