"""
verity/search/external_policy_service.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Request-scoped EXTERNAL_OFFICIAL evidence retrieval orchestrator wrapping the
existing verity/search/* pipeline with:
- Operation-level search budget enforcement (max_search_requests_per_operation)
- Separate tracking of logical search calls vs physical HTTP attempts
- Minimized policy-focused queries (never sending full multi-claim answers)
- Discovery-only handling of Tavily titles/snippets (acquired official docs only)
- Cross-scheme and cross-state consistency filtering
- Deduplication and rich external provenance metadata
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field, is_dataclass, replace
from datetime import datetime, timezone
from typing import Any, Optional

from verity.config import get_settings
from verity.search.external_retriever import ExternalEvidenceRetriever
from verity.search.scheme_validation import (
    RETRIEVAL_MODE_EXTERNAL,
    ValidatedSchemeContext,
    contains_sensitive_info,
    matches_scheme_relevance,
    normalize_whitespace,
    SensitiveInfoBlockedError,
)
from verity.search.tavily_client import (
    TavilyAuthError,
    TavilyConnectionError,
    TavilyError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
)

logger = logging.getLogger(__name__)


@dataclass
class ExternalRetrievalTelemetry:
    logical_search_calls: int = 0
    http_attempts: int = 0
    candidates_discovered: int = 0
    candidates_validated: int = 0
    candidates_rejected: int = 0
    documents_acquired: int = 0
    documents_failed: int = 0
    passages_returned: int = 0
    query_used: Optional[str] = None
    summary_status: str = "NOT_ATTEMPTED"
    failure_category: Optional[str] = None
    retrieval_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class ExternalPolicyEvidenceService:
    """
    Shared request-scoped orchestrator for EXTERNAL_OFFICIAL evidence retrieval.
    Reuses an injected or lazy ExternalEvidenceRetriever singleton so no duplicate
    embedding models are loaded.
    """

    def __init__(self, retriever: Optional[ExternalEvidenceRetriever] = None) -> None:
        self._retriever = retriever

    @property
    def retriever(self) -> ExternalEvidenceRetriever:
        if self._retriever is None:
            self._retriever = ExternalEvidenceRetriever()
        return self._retriever

    @staticmethod
    def build_minimized_query(text: str, ctx: ValidatedSchemeContext) -> str:
        """Build a concise policy-focused query string (never forwards full multi-paragraph answers)."""
        parts = [ctx.effective_scheme_name]
        if ctx.government_level == "STATE" and ctx.state:
            parts.append(ctx.state)
        elif ctx.government_level == "CENTRAL":
            parts.append("Government of India")
        # Extract concise prefix tokens from user query
        clean_words = normalize_whitespace(text).split()[:12]
        if clean_words:
            parts.append(" ".join(clean_words))
        query = " ".join(parts).strip()
        if contains_sensitive_info(query):
            raise SensitiveInfoBlockedError("Minimized search query still contains sensitive information.")
        return query[:240]

    @staticmethod
    def _matches_scheme_and_state(ev: Any, ctx: ValidatedSchemeContext) -> bool:
        """Reject unrelated schemes or wrong-state documents even if publisher is gov.in."""
        text_l = str(getattr(ev, "evidence_text", "") or "")
        title_l = str(getattr(ev, "doc_title", "") or "")
        url_l = str(getattr(ev, "source_url", "") or "")
        combined = f"{title_l} {url_l} {text_l}"

        if not matches_scheme_relevance(ctx.effective_scheme_name, combined):
            return False

        if ctx.government_level == "STATE" and ctx.state:
            state_l = ctx.state.lower()
            if state_l not in combined.lower():
                return False
        return True

    @staticmethod
    def _stamp_external_provenance(
        ev: Any,
        ctx: ValidatedSchemeContext,
        retrieval_ts: str,
    ) -> Any:
        raw_text = str(getattr(ev, "evidence_text", "") or "")
        existing_meta = dict(getattr(ev, "metadata", None) or {})
        doc_hash = (
            existing_meta.get("document_content_hash")
            or existing_meta.get("content_sha256")
            or getattr(ev, "document_content_hash", None)
            or hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        )
        url = getattr(ev, "source_url", None) or existing_meta.get("external_url")
        domain = ""
        if url:
            try:
                from urllib.parse import urlparse
                domain = urlparse(str(url)).hostname or ""
            except Exception:
                domain = ""

        # Populate immutable provenance dictionary without mutating frozen EvidenceResult
        ext_fields = {
            "is_external": True,
            "retrieval_provider": "tavily",
            "retrieval_mode": RETRIEVAL_MODE_EXTERNAL,
            "retrieval_timestamp": retrieval_ts,
            "government_level": ctx.government_level,
            "state": ctx.state,
            "original_url": existing_meta.get("original_url") or url,
            "final_validated_url": existing_meta.get("final_validated_url") or url,
            "domain": existing_meta.get("domain") or domain,
            "document_content_hash": doc_hash,
            "content_sha256": doc_hash,
        }
        updated_meta = {**existing_meta, **ext_fields}

        # Never fabricate effective_date or published_date from retrieval_timestamp
        eff_date = getattr(ev, "effective_date", None)
        pub_date = getattr(ev, "published_date", None)
        if is_dataclass(ev) and not isinstance(ev, type):
            field_names = set(ev.__dataclass_fields__.keys())
            replace_kwargs: dict[str, Any] = {}
            if "metadata" in field_names:
                replace_kwargs["metadata"] = updated_meta
            if "effective_date" in field_names and not eff_date:
                replace_kwargs["effective_date"] = None
            if "published_date" in field_names and not pub_date:
                replace_kwargs["published_date"] = None
            # Only pass ext_fields that are actual dataclass fields
            for k, v in ext_fields.items():
                if k in field_names:
                    replace_kwargs[k] = v
            return replace(ev, **replace_kwargs)

        # Fallback for non-dataclass test doubles: avoid mutating frozen originals
        ev.metadata = updated_meta
        for k, v in ext_fields.items():
            setattr(ev, k, v)
        return ev

    @staticmethod
    def _classify_summary_failure(status: str) -> Optional[str]:
        mapping = {
            "AUTH_ERROR": "SEARCH_AUTHENTICATION_FAILED",
            "RATE_LIMITED": "SEARCH_QUOTA_EXCEEDED",
            "CONNECTION_ERROR": "SEARCH_UNAVAILABLE",
            "API_ERROR": "SEARCH_UNAVAILABLE",
            "NOT_CONFIGURED": "SEARCH_UNAVAILABLE",
            "ACQUISITION_FAILED": "DOCUMENT_ACQUISITION_FAILED",
            "CHUNKING_FAILED": "DOCUMENT_PROCESSING_FAILED",
            "EMBEDDING_ERROR": "DOCUMENT_PROCESSING_FAILED",
        }
        return mapping.get(status)

    def discover_pool(
        self,
        *,
        query_text: str,
        ctx: ValidatedSchemeContext,
        reference_date: Optional[str] = None,
        top_k: int = 5,
    ) -> tuple[list[Any], ExternalRetrievalTelemetry]:
        """
        Execute at most max_search_requests_per_operation Tavily discovery call
        and return deduplicated, validated, provenance-stamped official passages.
        """
        settings = get_settings()
        sc = settings.search
        telemetry = ExternalRetrievalTelemetry()
        budget = max(1, int(sc.max_search_requests_per_operation))

        if telemetry.logical_search_calls >= budget:
            telemetry.warnings.append("External search budget exhausted for this operation.")
            return [], telemetry

        minimized_q = self.build_minimized_query(query_text, ctx)
        telemetry.logical_search_calls += 1
        telemetry.http_attempts += 1

        try:
            raw_evidence, ext_summary = self.retriever.discover_and_retrieve(
                claim=minimized_q,
                scheme=ctx.effective_scheme_name,
                reference_date=reference_date,
                top_k=max(top_k, 1),
            )
        except (TavilyNotConfiguredError, TavilyAuthError, TavilyRateLimitError, TavilyConnectionError, TavilyError):
            raise

        # Capture summary metrics safely (support both ExternalSearchSummary field names)
        summary_status = str(getattr(ext_summary, "status", "UNKNOWN") or "UNKNOWN")
        telemetry.summary_status = summary_status
        telemetry.query_used = getattr(ext_summary, "query_used", None) or minimized_q
        telemetry.failure_category = self._classify_summary_failure(summary_status)
        telemetry.candidates_discovered = int(
            getattr(ext_summary, "candidate_count", 0)
            or getattr(ext_summary, "candidates_discovered", 0)
            or 0
        )
        telemetry.candidates_validated = int(
            getattr(ext_summary, "validated_count", 0)
            or getattr(ext_summary, "candidates_validated", 0)
            or 0
        )
        telemetry.candidates_rejected = int(getattr(ext_summary, "rejected_count", 0) or 0)
        telemetry.documents_acquired = int(
            getattr(ext_summary, "acquired_count", 0)
            or getattr(ext_summary, "documents_acquired", 0)
            or 0
        )
        for w in getattr(ext_summary, "warnings", []) or []:
            telemetry.warnings.append(str(w))
            if "Could not acquire document from" in str(w):
                telemetry.documents_failed += 1

        # Deduplicate & enforce scheme/state consistency
        filtered: list[Any] = []
        seen_prefixes: set[str] = set()
        for ev in raw_evidence or []:
            # Explicitly ignore snippet-only records that lack acquired content
            if getattr(ev, "is_snippet_only", False):
                continue
            txt = str(getattr(ev, "evidence_text", "") or "").strip()
            if not txt:
                continue
            if not self._matches_scheme_and_state(ev, ctx):
                telemetry.warnings.append(
                    f"Excluded external passage not matching {ctx.effective_scheme_name}"
                    + (f" ({ctx.state})" if ctx.state else "")
                )
                continue
            pref = " ".join(txt.lower().split())[:160]
            if pref in seen_prefixes:
                continue
            seen_prefixes.add(pref)
            filtered.append(self._stamp_external_provenance(ev, ctx, telemetry.retrieval_timestamp))

        telemetry.passages_returned = len(filtered)
        return filtered[:top_k], telemetry
