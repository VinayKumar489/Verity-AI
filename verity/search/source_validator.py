"""
verity/search/source_validator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
External Source Validation Layer.

Validates candidate URLs and domains returned by Tavily against official government
domain allowlists, checks for SSRF/security threats, and assigns provisional
authority tiers.
"""
from __future__ import annotations

import ipaddress
import logging
import re
from typing import Optional
from urllib.parse import urlparse

from verity.config import get_settings
from verity.search.schemas import SourceCandidate, SourceValidationStatus, TavilySearchResult

logger = logging.getLogger(__name__)

# Dangerous or non-document file extensions
_DISALLOWED_EXTENSIONS: frozenset[str] = frozenset({
    ".exe", ".bat", ".cmd", ".sh", ".bin", ".zip", ".tar", ".gz",
    ".apk", ".msi", ".py", ".js", ".vbs", ".dll", ".iso", ".scr",
})

# Suspicious path segments (blogs, forums, commercial promos)
_SUSPICIOUS_PATH_KEYWORDS: frozenset[str] = frozenset({
    "blog", "wp-content", "forum", "opinion", "editorial", "commentary",
    "affiliate", "sponsor", "advertisement", "ad", "track",
})

# Authority Tier 1 specific domains (central ministries & official press)
_TIER_1_DOMAINS: frozenset[str] = frozenset({
    "pmkisan.gov.in",
    "pmjay.gov.in",
    "pmay-urban.gov.in",
    "pmuy.gov.in",
    "scholarships.gov.in",
    "pib.gov.in",
    "egazette.gov.in",
    "india.gov.in",
    "nha.gov.in",
    "education.gov.in",
    "agricoop.nic.in",
    "mohua.gov.in",
    "mopng.gov.in",
})


class ExternalSourceValidator:
    """
    Evaluates candidate search results to ensure only authentic, safe, and authoritative
    government sources are accepted for original document acquisition.
    """

    def __init__(self, allowed_domains: Optional[list[str]] = None) -> None:
        if allowed_domains is not None:
            self.allowed_domains = [d.lower().strip() for d in allowed_domains]
        else:
            try:
                self.allowed_domains = [d.lower().strip() for d in get_settings().allowed_gov_domains]
            except Exception:
                self.allowed_domains = ["gov.in", "nic.in"]

    def _is_ip_address_or_private(self, host: str) -> bool:
        """Check if hostname is an IP address or private/loopback/link-local address."""
        # Strip port if present
        host_clean = host.split(":")[0]
        try:
            ip = ipaddress.ip_address(host_clean)
            return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
        except ValueError:
            return False

    def is_allowed_domain(self, domain: str) -> bool:
        """Check whether the domain ends with an allowed government suffix."""
        domain_lower = domain.lower()
        for allowed in self.allowed_domains:
            if domain_lower == allowed or domain_lower.endswith("." + allowed):
                return True
        return False

    def determine_authority_tier(self, domain: str) -> int:
        """Assign an authority tier (1, 2, or 3) based on domain governance."""
        domain_lower = domain.lower()
        if domain_lower in _TIER_1_DOMAINS or any(domain_lower.endswith("." + t1) for t1 in _TIER_1_DOMAINS):
            return 1
        if ".state.gov.in" in domain_lower or ".nic.in" in domain_lower:
            return 2
        return 3

    def validate_candidate(
        self,
        result: TavilySearchResult,
        scheme: Optional[str] = None,
    ) -> SourceCandidate:
        """
        Perform rigorous security and authority validation on a search result.

        Parameters
        ----------
        result : Raw TavilySearchResult object.
        scheme : Scheme name for contextual relevance check.

        Returns
        -------
        SourceCandidate : Decorated result with validation status and rejection rationale.
        """
        raw_url = result.url.strip()

        # 1. Syntax and Scheme Validation
        try:
            parsed = urlparse(raw_url)
        except Exception:
            return SourceCandidate(
                url=raw_url,
                domain="",
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.INVALID_URL,
                rejection_reason="Malformed URL syntax.",
                is_valid=False,
            )

        if parsed.scheme.lower() not in ("http", "https"):
            return SourceCandidate(
                url=raw_url,
                domain=parsed.netloc,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.INVALID_URL,
                rejection_reason=f"Unsupported URL scheme: {parsed.scheme!r} (must be http or https).",
                is_valid=False,
            )

        host = parsed.hostname or ""
        if not host:
            return SourceCandidate(
                url=raw_url,
                domain="",
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.INVALID_URL,
                rejection_reason="URL lacks a valid hostname.",
                is_valid=False,
            )

        # 2. SSRF / Private IP rejection
        if host in ("localhost", "127.0.0.1", "169.254.169.254") or self._is_ip_address_or_private(host):
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.INVALID_URL,
                rejection_reason=f"Forbidden private, loopback, or cloud-metadata host: {host!r}.",
                is_valid=False,
            )

        # 3. Domain Allowlist Check
        if not self.is_allowed_domain(host):
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.UNTRUSTED_DOMAIN,
                rejection_reason=f"Domain {host!r} is not in the approved government domain allowlist.",
                is_valid=False,
            )

        # 4. Dangerous Extension Check
        path_lower = parsed.path.lower()
        for ext in _DISALLOWED_EXTENSIONS:
            if path_lower.endswith(ext):
                return SourceCandidate(
                    url=raw_url,
                    domain=host,
                    title=result.title,
                    snippet=result.content,
                    score=result.score,
                    status=SourceValidationStatus.SUSPICIOUS_EXTENSION,
                    rejection_reason=f"Disallowed file extension: {ext!r}.",
                    is_valid=False,
                )

        # 5. Suspicious Path Segments Check
        path_segments = set(re.findall(r"[a-z0-9\-]+", path_lower))
        if path_segments & _SUSPICIOUS_PATH_KEYWORDS:
            matched_keywords = path_segments & _SUSPICIOUS_PATH_KEYWORDS
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.UNTRUSTED_DOMAIN,
                rejection_reason=f"Path contains opinion/blog keywords: {sorted(matched_keywords)}.",
                is_valid=False,
            )

        # 6. Scheme Relevance Verification (Soft heuristic to reject completely off-topic links)
        if scheme:
            scheme_norm = scheme.lower().replace("-", "").replace(" ", "")
            text_context = (result.title + " " + parsed.path + " " + result.content).lower()
            text_norm = text_context.replace("-", "").replace(" ", "")
            
            # Key acronyms per scheme
            acronyms = {
                "pmkisan": ["kisan", "pmkisan", "farmer", "agriculture"],
                "ayushmanbharatpmjay": ["pmjay", "ayushman", "health", "aroogya", "nha"],
                "pmawasyojanaurban": ["pmay", "awas", "urban", "housing"],
                "pmujjwalayojana": ["pmuy", "ujjwala", "lpg", "cylinder", "gas"],
                "nationalscholarshipportalcsss": ["scholarship", "csss", "nsp", "education", "student"],
            }
            expected_tokens = acronyms.get(scheme_norm, [scheme.lower().split()[0]])
            if not any(t in text_norm for t in expected_tokens):
                return SourceCandidate(
                    url=raw_url,
                    domain=host,
                    title=result.title,
                    snippet=result.content,
                    score=result.score,
                    status=SourceValidationStatus.RELEVANCE_MISMATCH,
                    rejection_reason=f"Content lacks core relevance keywords for scheme {scheme!r}.",
                    is_valid=False,
                )

        # Candidate is accepted as an authentic official government source
        tier = self.determine_authority_tier(host)
        return SourceCandidate(
            url=raw_url,
            domain=host,
            title=result.title,
            snippet=result.content,
            score=result.score,
            published_date=result.published_date,
            status=SourceValidationStatus.VALID,
            authority_tier=tier,
            rejection_reason=None,
            is_valid=True,
        )

    def validate_batch(
        self,
        results: list[TavilySearchResult],
        scheme: Optional[str] = None,
    ) -> list[SourceCandidate]:
        """Validate a list of candidate results, de-duplicating by URL."""
        seen_urls: set[str] = set()
        candidates: list[SourceCandidate] = []
        for r in results:
            clean_url = r.url.strip()
            if clean_url in seen_urls:
                continue
            seen_urls.add(clean_url)
            candidates.append(self.validate_candidate(r, scheme=scheme))
        return candidates

