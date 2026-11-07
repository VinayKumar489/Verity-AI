"""
verity/search/document_acquirer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Original Document Acquisition Module.

Safely fetches original government PDF and HTML documents identified by the Tavily
search discovery workflow, enforcing size limits, timeouts, redirect domain validation,
and parsing into structured PageContent streams.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

import httpx
import pymupdf
from bs4 import BeautifulSoup

from verity.ingestion.cleaner import normalize_whitespace
from verity.ingestion.loader import PageContent
from verity.search.schemas import AcquiredDocument, AcquisitionStatus, SourceCandidate

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT: float = 10.0
DEFAULT_MAX_BYTES: int = 15 * 1024 * 1024  # 15 MB max document size
MAX_REDIRECTS: int = 3

_ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset({
    "application/pdf",
    "text/html",
    "application/xhtml+xml",
    "text/plain",
})

_HTML_NOISE_TAGS: tuple[str, ...] = (
    "script", "style", "noscript", "nav", "footer", "header", "aside", "iframe"
)


class DocumentAcquisitionError(Exception):
    """Base exception for document acquisition failures."""


class DocumentAcquirer:
    """
    Safely retrieves and parses original documents from approved official government URLs.

    Parameters
    ----------
    timeout        : Request timeout in seconds.
    max_size_bytes : Maximum allowed response payload size in bytes.
    http_client    : Optional pre-configured httpx.Client (enables test mocking).
    allowed_domains: Allowed domain suffixes for redirect target safety.
    """

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_size_bytes: int = DEFAULT_MAX_BYTES,
        http_client: Optional[httpx.Client] = None,
        allowed_domains: Optional[list[str]] = None,
    ) -> None:
        self.timeout = timeout
        self.max_size_bytes = max_size_bytes
        self._client = http_client
        self.allowed_domains = allowed_domains or ["gov.in", "nic.in"]

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
            max_redirects=MAX_REDIRECTS,
            headers={"User-Agent": "VerityAI-EvidenceVerification/1.0 (+https://github.com/verity-ai)"},
        )

    def _is_allowed_redirect(self, target_url: str) -> bool:
        """Verify that redirect destination remains within approved government domains."""
        try:
            parsed = urlparse(target_url)
            host = (parsed.hostname or "").lower()
            return any(host == d or host.endswith("." + d) for d in self.allowed_domains)
        except Exception:
            return False

    def acquire_document(
        self,
        candidate: SourceCandidate,
        scheme: str,
    ) -> AcquiredDocument:
        """
        Download and parse the original document for an approved candidate.

        Parameters
        ----------
        candidate : Validated SourceCandidate.
        scheme    : The relevant government scheme.

        Returns
        -------
        AcquiredDocument : Populated with structured PageContent or failure status.
        """
        url = candidate.url
        now_iso = datetime.now(timezone.utc).isoformat()
        source_id = f"EXT_{candidate.domain.replace('.', '_')[:24]}_{hashlib.sha256(url.encode()).hexdigest()[:8]}"

        if not candidate.is_valid:
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type="unknown",
                status=AcquisitionStatus.SKIPPED,
                error_message=f"Candidate was rejected during source validation: {candidate.rejection_reason}",
                retrieved_at=now_iso,
            )

        client = self._get_client()
        logger.info("Acquiring original official document from: %s", url)

        try:
            # Stream the response to enforce the max_size_bytes limit safely
            with client.stream("GET", url) as resp:
                # Redirect domain safety check
                final_url = str(resp.url)
                if not self._is_allowed_redirect(final_url):
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="unknown",
                        status=AcquisitionStatus.DOWNLOAD_FAILED,
                        error_message=f"Redirected to unapproved domain: {final_url}",
                        retrieved_at=now_iso,
                    )

                if resp.status_code != 200:
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="unknown",
                        status=AcquisitionStatus.DOWNLOAD_FAILED,
                        error_message=f"HTTP download returned status code {resp.status_code}",
                        retrieved_at=now_iso,
                    )

                raw_content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()

                # Infer from URL if content-type header is ambiguous
                is_pdf = (
                    "application/pdf" in raw_content_type
                    or url.lower().endswith(".pdf")
                    or ".pdf?" in url.lower()
                )
                is_html = (
                    "text/html" in raw_content_type
                    or "application/xhtml+xml" in raw_content_type
                    or url.lower().endswith((".html", ".htm"))
                )

                if not is_pdf and not is_html:
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="unknown",
                        status=AcquisitionStatus.UNSUPPORTED_CONTENT_TYPE,
                        error_message=f"Unsupported MIME content-type: {raw_content_type!r}",
                        retrieved_at=now_iso,
                    )

                # Check Content-Length header if present
                content_length = resp.headers.get("content-length")
                if content_length and int(content_length) > self.max_size_bytes:
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="pdf" if is_pdf else "html",
                        status=AcquisitionStatus.SIZE_LIMIT_EXCEEDED,
                        error_message=f"Document size ({content_length} bytes) exceeds limit ({self.max_size_bytes} bytes).",
                        retrieved_at=now_iso,
                    )

                # Download bytes up to limit
                chunks: list[bytes] = []
                total_downloaded = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total_downloaded += len(chunk)
                    if total_downloaded > self.max_size_bytes:
                        return AcquiredDocument(
                            url=url,
                            source_id=source_id,
                            scheme=scheme,
                            title=candidate.title,
                            domain=candidate.domain,
                            file_type="pdf" if is_pdf else "html",
                            status=AcquisitionStatus.SIZE_LIMIT_EXCEEDED,
                            error_message=f"Downloaded payload exceeded limit ({self.max_size_bytes} bytes).",
                            retrieved_at=now_iso,
                        )
                    chunks.append(chunk)

                content_bytes = b"".join(chunks)

            # Compute content SHA-256
            content_hash = hashlib.sha256(content_bytes).hexdigest()

            # Parse content into PageContent
            if is_pdf:
                pages = self._parse_pdf(content_bytes, url)
                file_type = "pdf"
            else:
                pages = self._parse_html(content_bytes, url)
                file_type = "html"

            if not pages:
                return AcquiredDocument(
                    url=url,
                    source_id=source_id,
                    scheme=scheme,
                    title=candidate.title,
                    domain=candidate.domain,
                    file_type=file_type,
                    status=AcquisitionStatus.PARSE_ERROR,
                    content_sha256=content_hash,
                    page_count=0,
                    pages=[],
                    error_message="Document parsed successfully but contained 0 non-empty text characters.",
                    retrieved_at=now_iso,
                )

            logger.info("Successfully acquired [%s] (%s): %d pages, %d bytes", source_id, file_type, len(pages), len(content_bytes))
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type=file_type,
                status=AcquisitionStatus.ACQUIRED,
                content_sha256=content_hash,
                page_count=len(pages),
                pages=pages,
                error_message=None,
                retrieved_at=now_iso,
            )

        except httpx.TimeoutException:
            logger.warning("Acquisition timeout for URL: %s", url)
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type="unknown",
                status=AcquisitionStatus.TIMEOUT,
                error_message="HTTP request timed out while downloading original document.",
                retrieved_at=now_iso,
            )
        except Exception as exc:
            logger.warning("Failed to acquire original document from %s: %s", url, exc)
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type="unknown",
                status=AcquisitionStatus.DOWNLOAD_FAILED,
                error_message=f"Acquisition error: {exc}",
                retrieved_at=now_iso,
            )

    def _parse_pdf(self, content_bytes: bytes, url: str) -> list[PageContent]:
        """Extract text page-by-page from raw PDF bytes using PyMuPDF."""
        pages: list[PageContent] = []
        try:
            doc = pymupdf.open(stream=content_bytes, filetype="pdf")
            total_pages = doc.page_count
            with doc:
                for idx in range(total_pages):
                    page = doc.load_page(idx)
                    raw_text = page.get_text()
                    text = normalize_whitespace(raw_text)
                    if text:
                        pages.append(PageContent(page_number=idx + 1, text=text))
        except Exception as exc:
            logger.warning("PyMuPDF failed to parse PDF bytes from %s: %s", url, exc)
            raise DocumentAcquisitionError(f"PDF parsing error: {exc}") from exc
        return pages

    def _parse_html(self, content_bytes: bytes, url: str) -> list[PageContent]:
        """Extract main body text from raw HTML bytes using BeautifulSoup."""
        try:
            soup = BeautifulSoup(content_bytes, "html.parser")
            for tag_name in _HTML_NOISE_TAGS:
                for node in soup.find_all(tag_name):
                    node.decompose()

            raw_text = soup.get_text(separator="\n")
            text = normalize_whitespace(raw_text)
            if not text:
                return []
            return [PageContent(page_number=1, text=text)]
        except Exception as exc:
            logger.warning("BeautifulSoup failed to parse HTML bytes from %s: %s", url, exc)
            raise DocumentAcquisitionError(f"HTML parsing error: {exc}") from exc

