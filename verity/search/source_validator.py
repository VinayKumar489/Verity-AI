"""
verity/search/source_validator.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
External Source Validation Layer.

Validates candidate URLs and domains returned by Tavily against official government
domain allowlists, checks for SSRF/security threats, and assigns provisional
authority tiers.

Separates:
1. Domain Eligibility (allowlist matching with strict hostname boundaries).
2. Source Authority (Tier 1 central ministry vs Tier 2 general gov vs Tier 3 external).
3. Scheme Relevance (contextual terminology and acronym alignment).
4. Document Authenticity & Integrity (structural, cryptographic, and MIME checks at acquisition).
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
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

# Default Tier 1 central statutory & scheme-specific nodal ministry portals
_DEFAULT_TIER_1_DOMAINS: frozenset[str] = frozenset({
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


def is_private_or_restricted_ip(ip_str: str) -> bool:
    """
    Check if an IP address string belongs to a private, loopback, link-local,
    multicast, unspecified, or reserved range for both IPv4 and IPv6.
    """
    clean_ip = ip_str.strip().strip("[]")
    # Strip port if present in IPv4 (e.g., 127.0.0.1:8000)
    if ":" in clean_ip and not clean_ip.startswith(":") and clean_ip.count(":") == 1:
        clean_ip = clean_ip.split(":")[0]

    try:
        ip = ipaddress.ip_address(clean_ip)
    except ValueError:
        return False

    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or not getattr(ip, "is_global", True)
    )


def check_dns_resolution_safety(host: str) -> tuple[bool, Optional[str]]:
    """
    Resolve host via DNS and verify that no resolved IP belongs to a private
    or restricted network range.

    Returns (is_safe, error_or_resolved_ip).
    """
    clean_host = host.strip().strip("[]").split(":")[0]
    # If host is already an IP literal, test directly
    try:
        ip = ipaddress.ip_address(clean_host)
        if is_private_or_restricted_ip(clean_host):
            return False, f"Host is a private/restricted IP literal: {clean_host}"
        return True, str(ip)
    except ValueError:
        pass

    try:
        addrinfo = socket.getaddrinfo(clean_host, None, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM)
        for _fam, _type, _proto, _canon, sockaddr in addrinfo:
            resolved_ip = sockaddr[0]
            if is_private_or_restricted_ip(resolved_ip):
                return False, f"Host {clean_host!r} resolves to restricted/internal IP {resolved_ip}"
        return True, None
    except Exception as exc:
        # DNS lookup failure or offline environment
        logger.debug("DNS resolution lookup for %r: %s", clean_host, exc)
        return True, None


class ExternalSourceValidator:
    """
    Evaluates candidate search results to ensure only authentic, safe, and authoritative
    government sources are accepted for original document acquisition.
    """

    def __init__(
        self,
        allowed_domains: Optional[list[str]] = None,
        tier_1_domains: Optional[list[str]] = None,
    ) -> None:
        if allowed_domains is not None:
            self.allowed_domains = [d.lower().strip().strip(".") for d in allowed_domains]
        else:
            try:
                self.allowed_domains = [
                    d.lower().strip().strip(".") for d in get_settings().allowed_gov_domains
                ]
            except Exception:
                self.allowed_domains = ["gov.in", "nic.in"]

        if tier_1_domains is not None:
            self.tier_1_domains = frozenset(d.lower().strip().strip(".") for d in tier_1_domains)
        else:
            try:
                cfg_t1 = get_settings().search.tier_1_domains
                if cfg_t1:
                    self.tier_1_domains = frozenset(d.lower().strip().strip(".") for d in cfg_t1)
                else:
                    self.tier_1_domains = _DEFAULT_TIER_1_DOMAINS
            except Exception:
                self.tier_1_domains = _DEFAULT_TIER_1_DOMAINS

    def is_allowed_domain(self, domain: str) -> bool:
        """
        Check whether the domain exactly matches or is a valid subdomain of an allowed suffix.
        Enforces strict boundary matching (e.g. rejects example.gov.in.attacker.com).
        """
        clean_domain = domain.lower().strip().rstrip(".")
        if not clean_domain:
            return False

        for allowed in self.allowed_domains:
            clean_allowed = allowed.lower().strip().rstrip(".")
            if clean_domain == clean_allowed or clean_domain.endswith("." + clean_allowed):
                return True
        return False

    def determine_authority_tier(self, domain: str) -> int:
        """
        Assign an authority tier (1, 2, or 3) based on domain governance.

        Tier 1: Central statutory and scheme-specific nodal ministry portals.
        Tier 2: General official government domains (*.gov.in, *.nic.in, *.state.gov.in).
        Tier 3: External non-governmental or third-party sources.
        """
        clean_domain = domain.lower().strip().rstrip(".")

        # Check Tier 1
        for t1 in self.tier_1_domains:
            clean_t1 = t1.lower().strip().rstrip(".")
            if clean_domain == clean_t1 or clean_domain.endswith("." + clean_t1):
                return 1

        # Check Tier 2: Valid government domain not in Tier 1
        if self.is_allowed_domain(clean_domain):
            return 2

        # Non-governmental / external
        return 3

    def validate_candidate(
        self,
        result: TavilySearchResult,
        scheme: Optional[str] = None,
        check_dns: bool = False,
    ) -> SourceCandidate:
        """
        Perform rigorous security and authority validation on a search result.

        Parameters
        ----------
        result    : Raw TavilySearchResult object.
        scheme    : Scheme name for contextual relevance check.
        check_dns : Whether to perform live DNS resolution checks (defaults to False for offline tests).

        Returns
        -------
        SourceCandidate : Decorated result with validation status and rejection rationale.
        """
        raw_url = result.url.strip()

        # 1. Syntax, Scheme and Host Validation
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

        host = (parsed.hostname or "").lower().strip().rstrip(".")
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

        # Deceptive URL checks (e.g. userinfo like http://user:pass@evil.com)
        if "@" in parsed.netloc:
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.INVALID_URL,
                rejection_reason="Deceptive URL: userinfo credentials embedded in authority component.",
                is_valid=False,
            )

        # 2. SSRF / Private IP rejection
        if host in ("localhost", "127.0.0.1", "169.254.169.254", "::1", "0.0.0.0") or is_private_or_restricted_ip(host):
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

        # Optional DNS resolution check for internal IP rebinding
        if check_dns:
            dns_safe, dns_err = check_dns_resolution_safety(host)
            if not dns_safe:
                return SourceCandidate(
                    url=raw_url,
                    domain=host,
                    title=result.title,
                    snippet=result.content,
                    score=result.score,
                    status=SourceValidationStatus.INVALID_URL,
                    rejection_reason=f"SSRF threat detected: {dns_err}",
                    is_valid=False,
                )

        # 3. Domain Eligibility Check (Strict Boundary)
        tier = self.determine_authority_tier(host)
        if not self.is_allowed_domain(host):
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.UNTRUSTED_DOMAIN,
                authority_tier=tier,
                rejection_reason=f"Domain {host!r} is not in the approved government domain allowlist.",
                is_valid=False,
            )

        # 4. Authority Tier Determination
        tier = self.determine_authority_tier(host)
        if tier == 3:
            return SourceCandidate(
                url=raw_url,
                domain=host,
                title=result.title,
                snippet=result.content,
                score=result.score,
                status=SourceValidationStatus.UNTRUSTED_DOMAIN,
                authority_tier=3,
                rejection_reason=f"Domain {host!r} is classified as non-governmental Tier 3 and cannot serve as official verification evidence.",
                is_valid=False,
            )

        # 5. Dangerous Extension Check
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
                    authority_tier=tier,
                    rejection_reason=f"Disallowed file extension: {ext!r}.",
                    is_valid=False,
                )

        # 6. Suspicious Path Segments Check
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
                authority_tier=tier,
                rejection_reason=f"Path contains opinion/blog keywords: {sorted(matched_keywords)}.",
                is_valid=False,
            )

        # 7. Scheme Relevance Verification
        if scheme:
            scheme_norm = scheme.lower().replace("-", "").replace(" ", "")
            text_context = (result.title + " " + parsed.path + " " + result.content).lower()
            text_norm = text_context.replace("-", "").replace(" ", "")

            acronyms = {
                "pmkisan": ["kisan", "pmkisan", "farmer", "agriculture"],
                "ayushmanbharatpmjay": ["pmjay", "ayushman", "health", "arogya", "nha"],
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
                    authority_tier=tier,
                    rejection_reason=f"Content lacks core relevance keywords for scheme {scheme!r}.",
                    is_valid=False,
                )

        # Candidate is accepted as an authentic official government source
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
        check_dns: bool = False,
    ) -> list[SourceCandidate]:
        """Validate a list of candidate results, de-duplicating by URL."""
        seen_urls: set[str] = set()
        candidates: list[SourceCandidate] = []
        for r in results:
            clean_url = r.url.strip()
            if clean_url in seen_urls:
                continue
            seen_urls.add(clean_url)
            candidates.append(self.validate_candidate(r, scheme=scheme, check_dns=check_dns))
        return candidates
