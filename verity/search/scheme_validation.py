"""
verity/search/scheme_validation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Validation, privacy screening, consent gating, and cache-key isolation helpers
for Phase 11.8.2 EXTERNAL_OFFICIAL retrieval mode.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from verity.config import get_settings

RETRIEVAL_MODE_LOCAL = "LOCAL_C4"
RETRIEVAL_MODE_EXTERNAL = "EXTERNAL_OFFICIAL"
SUPPORTED_RETRIEVAL_MODES: tuple[str, str] = (RETRIEVAL_MODE_LOCAL, RETRIEVAL_MODE_EXTERNAL)
GOVERNMENT_LEVELS: tuple[str, str] = ("CENTRAL", "STATE")
EXT_RUNTIME_PROFILE = "EXT-OFFICIAL-V1"

CANONICAL_SCHEMES: tuple[str, ...] = (
    "PM-KISAN",
    "Ayushman Bharat PM-JAY",
    "PM Awas Yojana Urban",
    "PM Ujjwala Yojana",
    "National Scholarship Portal - CSSS",
)

INDIAN_STATES_AND_UTS: dict[str, str] = {
    s.lower(): s
    for s in (
        "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
        "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
        "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
        "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
        "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
        "Uttar Pradesh", "Uttarakhand", "West Bengal",
        "Andaman and Nicobar Islands", "Chandigarh",
        "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
        "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
    )
}

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),       # Aadhaar-like 12 digits
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),               # PAN
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),             # IFSC
    re.compile(r"\b\d{9,18}\b"),                         # Bank account / long numeric ID
    re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"),        # Indian mobile number
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # Email
    re.compile(r"(?i)\b(?:password|passwd|api[_-]?key|secret|bearer|tvly-|AIza)[=:\s]*\S*"),  # Credentials
)

_URL_PATTERN = re.compile(r"(?i)(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|org|net|in|gov|nic|io|co)\b)")
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x1f\x7f]")
_SEARCH_OPERATOR_PATTERN = re.compile(r'(?i)(?:\bsite:|\binurl:|\bintitle:|\bfiletype:|\bext:|["*<>|;])')


class ExternalSearchValidationError(ValueError):
    """Base validation error for external search requests (maps to HTTP 400)."""


class ExternalSearchDisabledError(PermissionError):
    """Raised when server-side external search feature flag is disabled (HTTP 403)."""


class ExternalSearchConsentError(PermissionError):
    """Raised when explicit user consent is required but not provided (HTTP 403)."""


class ExternalSearchNotConfiguredError(RuntimeError):
    """Raised when TAVILY_API_KEY is missing on the backend (HTTP 503)."""


class SensitiveInfoBlockedError(ExternalSearchValidationError):
    """Raised when PII or credentials are detected before cloud/external transmission (HTTP 400)."""


@dataclass(frozen=True)
class ValidatedSchemeContext:
    retrieval_mode: str
    scheme: str
    effective_scheme_name: str
    government_level: Optional[str]
    state: Optional[str]
    is_external_mode: bool


_GENERIC_SCHEME_TOKENS: frozenset[str] = frozenset({
    "national", "pradhan", "mantri", "yojana", "yojna", "scheme", "schemes",
    "welfare", "government", "govt", "india", "indian", "central", "state",
    "ministry", "department", "financial", "assistance", "mission", "program",
    "programme", "abhiyan", "nidhi", "portal", "pension", "benefit", "benefits",
    "fund", "credit", "loan", "pm", "the", "for", "and", "under", "of", "in", "to",
    "student", "students", "women", "farmer", "farmers", "family", "families",
    "housing", "health", "education", "rural", "urban", "card", "cash", "subsidy",
})

_KNOWN_SCHEME_ALIASES: dict[str, tuple[str, ...]] = {
    "pmkisan": ("pmkisan", "pm-kisan", "kisan samman", "kisan"),
    "ayushmanbharatpmjay": ("pmjay", "pm-jay", "ayushman", "arogya", "nha"),
    "pmawasyojanaurban": ("pmay", "pmay-u", "awas yojana", "housing for all"),
    "pmujjwalayojana": ("pmuy", "ujjwala", "lpg"),
    "nationalscholarshipportalcsss": ("csss", "nsp", "central sector scheme of scholarship"),
}


def extract_distinctive_scheme_tokens(scheme_name: str) -> tuple[list[str], list[str]]:
    """
    Split a scheme name into:
    - code_tokens: alphanumeric identifier codes containing digits (e.g. 'xzq847', '2025')
    - distinctive_tokens: non-generic content tokens (length >= 3)
    """
    raw_tokens = re.findall(r"[a-z0-9]+", (scheme_name or "").lower())
    code_tokens: list[str] = []
    distinctive_tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen:
            continue
        seen.add(tok)
        if any(ch.isdigit() for ch in tok) and len(tok) >= 3:
            code_tokens.append(tok)
            distinctive_tokens.append(tok)
        elif len(tok) >= 3 and tok not in _GENERIC_SCHEME_TOKENS:
            distinctive_tokens.append(tok)
    return code_tokens, distinctive_tokens


def matches_scheme_relevance(scheme_name: str, text: str) -> bool:
    """
    Determine whether a candidate title/path/body genuinely concerns `scheme_name`.
    Rejects broad generic words ('national', 'welfare', 'scheme', 'student', etc.)
    and requires any alphanumeric scheme identifier token to appear exactly.
    """
    if not scheme_name or not text:
        return False
    text_l = text.lower()
    text_norm = re.sub(r"[^a-z0-9]", "", text_l)
    scheme_norm = re.sub(r"[^a-z0-9]", "", scheme_name.lower())

    if scheme_norm in _KNOWN_SCHEME_ALIASES:
        return any(
            alias in text_l or re.sub(r"[^a-z0-9]", "", alias) in text_norm
            for alias in _KNOWN_SCHEME_ALIASES[scheme_norm]
        )

    code_tokens, distinctive_tokens = extract_distinctive_scheme_tokens(scheme_name)

    # Every identifier code (e.g. 'xzq847') must appear in the text
    for code in code_tokens:
        if code not in text_norm and code not in text_l:
            return False

    if not distinctive_tokens:
        # Fallback only if scheme name consists solely of generic terms: require exact phrase
        phrase = " ".join(re.findall(r"[a-z0-9]+", scheme_name.lower()))
        return phrase in re.sub(r"\s+", " ", text_l) if phrase else False

    text_tokens = set(re.findall(r"[a-z0-9]+", text_l))
    matched = sum(1 for tok in distinctive_tokens if tok in text_tokens or tok in text_norm)

    if len(distinctive_tokens) == 1:
        return matched == 1
    return matched >= min(2, len(distinctive_tokens))


def contains_sensitive_info(text: str) -> bool:
    """Detect PII, financial identifiers, emails, mobile numbers, or credential-like tokens."""
    if not text:
        return False
    return any(pat.search(text) for pat in _SENSITIVE_PATTERNS)


def normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def validate_custom_scheme_name(raw_name: str) -> str:
    if not isinstance(raw_name, str):
        raise ExternalSearchValidationError("custom_scheme_name must be a string.")
    if _CONTROL_CHAR_PATTERN.search(raw_name):
        raise ExternalSearchValidationError("custom_scheme_name contains unsafe control characters.")
    cleaned = normalize_whitespace(raw_name)
    if len(cleaned) < 2 or len(cleaned) > 150:
        raise ExternalSearchValidationError("custom_scheme_name must be between 2 and 150 characters.")
    if _URL_PATTERN.search(cleaned):
        raise ExternalSearchValidationError("custom_scheme_name must not be a URL or domain name.")
    if _SEARCH_OPERATOR_PATTERN.search(cleaned):
        raise ExternalSearchValidationError("custom_scheme_name contains disallowed search operators.")
    if contains_sensitive_info(cleaned):
        raise SensitiveInfoBlockedError("custom_scheme_name appears to contain sensitive personal information or credentials.")
    return cleaned


def validate_indian_state(raw_state: str) -> str:
    if not isinstance(raw_state, str) or not raw_state.strip():
        raise ExternalSearchValidationError("state is required for STATE government schemes.")
    cleaned = normalize_whitespace(raw_state).lower()
    canonical = INDIAN_STATES_AND_UTS.get(cleaned)
    if not canonical:
        raise ExternalSearchValidationError(
            f"Unsupported or invalid Indian state/UT '{raw_state}'. Provide an official Indian state or union territory name."
        )
    return canonical


def resolve_scheme_context(
    *,
    scheme: Optional[str],
    custom_scheme_name: Optional[str] = None,
    government_level: Optional[str] = None,
    state: Optional[str] = None,
    retrieval_mode: Optional[str] = None,
    enable_external_search: Optional[bool] = None,
) -> ValidatedSchemeContext:
    """Resolve and validate canonical LOCAL_C4 vs custom EXTERNAL_OFFICIAL scheme context."""
    mode = (retrieval_mode or RETRIEVAL_MODE_LOCAL).strip().upper()
    if mode not in SUPPORTED_RETRIEVAL_MODES:
        raise ExternalSearchValidationError(
            f"Unsupported retrieval_mode '{retrieval_mode}'. Allowed: {', '.join(SUPPORTED_RETRIEVAL_MODES)}."
        )

    raw_scheme = normalize_whitespace(scheme or "")
    is_other = raw_scheme.upper() == "OTHER"

    if mode == RETRIEVAL_MODE_LOCAL and not is_other:
        if raw_scheme and raw_scheme not in CANONICAL_SCHEMES:
            raise ExternalSearchValidationError(
                f"Unsupported scheme '{raw_scheme}'. Use one of the 5 canonical schemes or set scheme='OTHER' with retrieval_mode='EXTERNAL_OFFICIAL'."
            )
        return ValidatedSchemeContext(
            retrieval_mode=RETRIEVAL_MODE_LOCAL,
            scheme=raw_scheme,
            effective_scheme_name=raw_scheme,
            government_level=None,
            state=None,
            is_external_mode=False,
        )

    # EXTERNAL_OFFICIAL mode (or scheme='OTHER')
    if mode == RETRIEVAL_MODE_LOCAL and is_other:
        raise ExternalSearchValidationError(
            "scheme='OTHER' requires retrieval_mode='EXTERNAL_OFFICIAL' and explicit external search opt-in."
        )

    if not custom_scheme_name or not str(custom_scheme_name).strip():
        raise ExternalSearchValidationError("custom_scheme_name is required when retrieval_mode='EXTERNAL_OFFICIAL'.")
    clean_custom = validate_custom_scheme_name(custom_scheme_name)

    gov_lvl = (government_level or "").strip().upper()
    if gov_lvl not in GOVERNMENT_LEVELS:
        raise ExternalSearchValidationError(
            f"Invalid government_level '{government_level}'. Allowed: 'CENTRAL', 'STATE'."
        )

    clean_state: Optional[str] = None
    if gov_lvl == "STATE":
        clean_state = validate_indian_state(state or "")
    elif state and str(state).strip():
        clean_state = validate_indian_state(state)

    return ValidatedSchemeContext(
        retrieval_mode=RETRIEVAL_MODE_EXTERNAL,
        scheme="OTHER",
        effective_scheme_name=clean_custom,
        government_level=gov_lvl,
        state=clean_state,
        is_external_mode=True,
    )


def enforce_external_search_gates(
    *,
    target: str,  # "assistant" or "verification"
    enable_external_search: bool,
    external_search_consent: bool,
    text_to_screen: str,
    scheme_name: str = "",
) -> None:
    """Enforce server-side feature flags, explicit consent, API key presence, and PII screening."""
    settings = get_settings()
    sc = settings.search

    if not enable_external_search:
        raise ExternalSearchDisabledError(
            "External official web search requires enable_external_search=true."
        )
    if not sc.enabled:
        raise ExternalSearchDisabledError(
            "External official web search is disabled by server configuration (search.enabled=false)."
        )
    if target == "assistant" and not sc.assistant_enabled:
        raise ExternalSearchDisabledError(
            "External web search for AI Assistant is disabled by server configuration (search.assistant_enabled=false)."
        )
    if target == "verification" and not sc.verification_enabled:
        raise ExternalSearchDisabledError(
            "External web search for Verification is disabled by server configuration (search.verification_enabled=false)."
        )
    if sc.require_explicit_consent and not external_search_consent:
        raise ExternalSearchConsentError(
            "Explicit user consent (external_search_consent=true) is required before querying Tavily web search."
        )
    if contains_sensitive_info(scheme_name) or contains_sensitive_info(text_to_screen):
        raise SensitiveInfoBlockedError(
            "Request appears to contain sensitive personal, financial, or credential data and cannot be sent to external web search."
        )
    if not settings.tavily_api_key:
        raise ExternalSearchNotConfiguredError(
            "TAVILY_API_KEY is not configured on the backend server."
        )


def compute_external_cache_key(
    *,
    retrieval_mode: str,
    scheme_name: str,
    government_level: Optional[str],
    state: Optional[str],
    reference_date: Optional[str],
    provider: Optional[str],
    prompt_version: str = "",
    evidence_hash: str = "",
    text: str = "",
) -> str:
    payload: dict[str, Any] = {
        "retrieval_mode": retrieval_mode,
        "scheme_name": normalize_whitespace(scheme_name).lower(),
        "government_level": (government_level or "").upper(),
        "state": normalize_whitespace(state or "").lower(),
        "reference_date": (reference_date or "").strip(),
        "provider": (provider or "").strip().lower(),
        "prompt_version": prompt_version,
        "evidence_hash": evidence_hash,
        "text": normalize_whitespace(text),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
