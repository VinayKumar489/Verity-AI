"""
verity/search/document_acquirer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Original Document Acquisition Module.

Safely fetches original government PDF and HTML documents identified by the Tavily
search discovery workflow, enforcing size limits, timeouts, manual redirect loops,
DNS SSRF pre-flight validation, and parsing into structured PageContent streams.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
import pymupdf
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

from verity.ingestion.cleaner import normalize_whitespace
from verity.ingestion.loader import PageContent
from verity.search.schemas import AcquiredDocument, AcquisitionStatus, SourceCandidate
from verity.search.source_validator import check_dns_resolution_safety, is_private_or_restricted_ip

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT: float = 10.0
DEFAULT_MAX_BYTES: int = 25 * 1024 * 1024  # 25 MiB max external document size (26,214,400 bytes)
MAX_REDIRECTS: int = 3
MAX_PDF_PAGES: int = 250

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
        max_size_bytes: Optional[int] = None,
        http_client: Optional[httpx.Client] = None,
        allowed_domains: Optional[list[str]] = None,
    ) -> None:
        self.timeout = timeout
        if max_size_bytes is not None:
            self.max_size_bytes = int(max_size_bytes)
        else:
            try:
                from verity.config import get_settings
                self.max_size_bytes = int(get_settings().search.max_document_bytes)
            except Exception:
                self.max_size_bytes = DEFAULT_MAX_BYTES
        self._client = http_client
        self.allowed_domains = [
            d.lower().strip().strip(".") for d in (allowed_domains or ["gov.in", "nic.in"])
        ]

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,  # Manual redirect loop enforces safety at each hop
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 (compatible; VerityAI/1.0)",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

    def _is_allowed_redirect(self, target_url: str) -> bool:
        """Verify that redirect destination remains within approved government domains with strict boundary matching."""
        try:
            parsed = urlparse(target_url)
            host = (parsed.hostname or "").lower().strip().rstrip(".")
            if not host:
                return False
            for allowed in self.allowed_domains:
                clean_allowed = allowed.lower().strip().rstrip(".")
                if host == clean_allowed or host.endswith("." + clean_allowed):
                    return True
            return False
        except Exception:
            return False

    def validate_destination_url(self, target_url: str) -> tuple[bool, Optional[str]]:
        """
        Validate destination URL against SSRF, dangerous schemes, deceptive authority,
        and domain boundary allowlists before network connection is established.
        """
        try:
            parsed = urlparse(target_url)
        except Exception as exc:
            return False, f"Malformed URL syntax: {exc}"

        if parsed.scheme.lower() not in ("http", "https"):
            return False, f"Unsupported URL scheme {parsed.scheme!r} (must be http or https)"

        host = (parsed.hostname or "").lower().strip().rstrip(".")
        if not host:
            return False, "URL lacks a valid hostname"

        if "@" in parsed.netloc:
            return False, "Deceptive URL: userinfo credentials embedded in authority component"

        # Check IP literal or restricted IP
        if is_private_or_restricted_ip(host):
            return False, f"Forbidden private, loopback, or cloud-metadata IP: {host}"

        # Domain boundary allowlist check
        if not self._is_allowed_redirect(target_url):
            return False, f"Destination domain {host!r} is not in allowed government domains"

        # DNS resolution safety check
        dns_safe, dns_err = check_dns_resolution_safety(host)
        if not dns_safe:
            return False, f"DNS SSRF threat: {dns_err}"

        return True, None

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

        current_url = url
        redirect_hops = 0

        try:
            while True:
                # 1. Validate destination safety before making network connection
                val_safe, val_reason = self.validate_destination_url(current_url)
                if not val_safe:
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="unknown",
                        status=AcquisitionStatus.DOWNLOAD_FAILED,
                        error_message=f"SSRF or invalid destination rejected: {val_reason}",
                        retrieved_at=now_iso,
                    )

                with client.stream("GET", current_url) as resp:
                    # Check for redirect status codes
                    if resp.status_code in (301, 302, 303, 307, 308):
                        redirect_hops += 1
                        if redirect_hops > MAX_REDIRECTS:
                            return AcquiredDocument(
                                url=url,
                                source_id=source_id,
                                scheme=scheme,
                                title=candidate.title,
                                domain=candidate.domain,
                                file_type="unknown",
                                status=AcquisitionStatus.DOWNLOAD_FAILED,
                                error_message=f"Too many redirects (exceeded limit of {MAX_REDIRECTS}).",
                                retrieved_at=now_iso,
                            )
                        location = resp.headers.get("location")
                        if not location:
                            return AcquiredDocument(
                                url=url,
                                source_id=source_id,
                                scheme=scheme,
                                title=candidate.title,
                                domain=candidate.domain,
                                file_type="unknown",
                                status=AcquisitionStatus.DOWNLOAD_FAILED,
                                error_message="Redirect response missing Location header.",
                                retrieved_at=now_iso,
                            )
                        current_url = urljoin(current_url, location)
                        continue

                    # In case of redirect followed by client internally or mocked
                    final_url = str(resp.url)
                    if final_url != current_url:
                        final_safe, final_reason = self.validate_destination_url(final_url)
                        if not final_safe:
                            return AcquiredDocument(
                                url=url,
                                source_id=source_id,
                                scheme=scheme,
                                title=candidate.title,
                                domain=candidate.domain,
                                file_type="unknown",
                                status=AcquisitionStatus.DOWNLOAD_FAILED,
                                error_message=f"Redirected to unapproved domain: {final_reason or final_url}",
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

                    is_pdf = (
                        "application/pdf" in raw_content_type
                        or current_url.lower().endswith(".pdf")
                        or ".pdf?" in current_url.lower()
                    )
                    is_html = (
                        "text/html" in raw_content_type
                        or "application/xhtml+xml" in raw_content_type
                        or current_url.lower().endswith((".html", ".htm"))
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

                    # Check Content-Length header if present (safely ignore malformed headers)
                    content_length = resp.headers.get("content-length")
                    if content_length:
                        try:
                            declared_len = int(content_length)
                        except (ValueError, TypeError):
                            declared_len = None
                        if declared_len is not None and declared_len > self.max_size_bytes:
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

                    # Download bytes safely up to strict streaming size limit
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
                    chunks.clear()
                    break

            # Compute content SHA-256 fingerprint
            content_hash = hashlib.sha256(content_bytes).hexdigest()

            # Validate PDF magic signature before parsing
            if is_pdf:
                if not content_bytes.lstrip().startswith(b"%PDF-"):
                    return AcquiredDocument(
                        url=url,
                        source_id=source_id,
                        scheme=scheme,
                        title=candidate.title,
                        domain=candidate.domain,
                        file_type="pdf",
                        status=AcquisitionStatus.PARSE_ERROR,
                        content_sha256=content_hash,
                        error_message="Downloaded payload lacks valid PDF signature (%PDF-).",
                        retrieved_at=now_iso,
                    )
                pages = self._parse_pdf(content_bytes, current_url)
                file_type = "pdf"
            else:
                pages = self._parse_html(content_bytes, current_url)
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

            logger.info(
                "Successfully acquired [%s] (%s): %d pages, %d bytes",
                source_id, file_type, len(pages), len(content_bytes),
            )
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
                retrieved_at=now_iso,
            )

        except httpx.TimeoutException as exc:
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type="unknown",
                status=AcquisitionStatus.DOWNLOAD_FAILED,
                error_message=f"Network timeout during document download: {exc}",
                retrieved_at=now_iso,
            )
        except Exception as exc:
            logger.error("Unexpected error acquiring document from %s: %s", url, exc, exc_info=True)
            err_str = str(exc)
            if "CERTIFICATE_VERIFY_FAILED" in err_str or "SSLError" in type(exc).__name__:
                user_msg = (
                    f"TLS certificate verification failed for '{candidate.domain}' "
                    f"(missing local issuer CA); strict HTTPS verification was preserved and this source was skipped."
                )
            else:
                user_msg = f"Download failed: {exc}"
            return AcquiredDocument(
                url=url,
                source_id=source_id,
                scheme=scheme,
                title=candidate.title,
                domain=candidate.domain,
                file_type="unknown",
                status=AcquisitionStatus.DOWNLOAD_FAILED,
                error_message=user_msg,
                retrieved_at=now_iso,
            )

    def _parse_pdf(self, content_bytes: bytes, url: str) -> list[PageContent]:
        """Extract text page-by-page from raw PDF bytes using PyMuPDF."""
        pages: list[PageContent] = []
        try:
            with pymupdf.open(stream=content_bytes, filetype="pdf") as doc:
                for page_idx, page in enumerate(doc, start=1):
                    if page_idx > MAX_PDF_PAGES:
                        logger.warning("Truncating PDF extraction at %d pages for %s", MAX_PDF_PAGES, url)
                        break
                    raw_text = page.get_text()
                    cleaned_text = normalize_whitespace(raw_text)
                    if cleaned_text:
                        pages.append(
                            PageContent(
                                page_number=page_idx,
                                text=cleaned_text,
                            )
                        )
        except Exception as exc:
            logger.warning("PyMuPDF failed to parse PDF from %s: %s", url, exc)
        return pages

    def _parse_html(self, content_bytes: bytes, url: str) -> list[PageContent]:
        """Extract main text from raw HTML bytes using BeautifulSoup4."""
        if BeautifulSoup is None:
            logger.warning("BeautifulSoup4 is not installed; cannot parse HTML from %s", url)
            return []
        try:
            soup = BeautifulSoup(content_bytes, "html.parser")
            for tag in soup(_HTML_NOISE_TAGS):
                tag.decompose()

            raw_text = soup.get_text(separator="\n")
            cleaned_text = normalize_whitespace(raw_text)
            if cleaned_text:
                return [
                    PageContent(
                        page_number=1,
                        text=cleaned_text,
                    )
                ]
        except Exception as exc:
            logger.warning("BeautifulSoup failed to parse HTML from %s: %s", url, exc)
        return []
