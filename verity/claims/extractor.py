"""
verity/claims/extractor.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
C1 – Claim Extraction Module.

Extracts atomic, verifiable factual claims from an LLM-generated answer.
Each claim represents an independent factual assertion (numbers, dates,
eligibility conditions, benefits, exclusions) stripped of conversational
pleasantries or rhetorical filler.

Design principles
-----------------
- **Atomic claims**: Compound sentences containing multiple factual assertions
  are split into standalone claims so each can be verified independently.
- **Strict preservation**: Numerical values, dates, currency symbols (₹),
  negations ("not", "cannot"), and eligibility conditions are preserved verbatim.
- **Deterministic IDs**: Claim IDs are deterministically derived from the
  answer ID and claim index (e.g., ``ans-1a2b3c4d-c0``), guaranteeing
  reproducibility across runs.
- **Traceability**: Each extracted claim maintains reference to the originating
  answer, its zero-based position index, and character offsets if located.
- **Safe error handling**: Empty/whitespace inputs return empty lists cleanly;
  LLM API failures or malformed model responses raise typed exceptions rather
  than silently returning false empty results.
- **Schema compatibility**: Can produce :class:`ExtractedClaim` instances or
  convert directly to canonical :class:`verity.schemas.Claim` models.

Public API
----------
  ClaimExtractionError    – Base exception for claim extraction failures.
  ExtractionAPIError      – Raised on LLM communication failures.
  ExtractionParsingError  – Raised when LLM output cannot be parsed into claims.
  ExtractedClaim          – Rich factual claim dataclass with full provenance.
  ClaimExtractor          – Class managing prompt building, LLM calls, and parsing.
  extract_claims()        – High-level functional entry point.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from verity.schemas import Claim

if TYPE_CHECKING:
    from verity.llm.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

# ── Extraction System Prompt ──────────────────────────────────────────────────

_EXTRACTION_SYSTEM_INSTRUCTION = """\
You are an expert factual claim extraction engine for Verity AI, an evidence-aware fact-checking system for Indian government schemes.

Your task:
Analyze the provided LLM-generated answer and extract every atomic, independently verifiable factual claim.

Rules:
1. Extract ONLY claims present in the supplied answer. Do NOT introduce outside knowledge or invent facts.
2. An atomic claim is a single factual assertion that can be evaluated as Supported, Refuted, or Outdated.
3. Split compound factual statements into individual atomic claims. For example:
   "The PM-KISAN scheme provides ₹6,000 per year and requires land ownership."
   -> Claim 1: "The PM-KISAN scheme provides ₹6,000 per year."
   -> Claim 2: "The PM-KISAN scheme requires land ownership."
4. PRESERVE exact details:
   - Numerical amounts, frequencies, and percentages (e.g., "₹6,000", "3 installments", "50%").
   - Dates, years, and deadlines (e.g., "2024", "1st April", "within 30 days").
   - Currency symbols and notation (₹, Rs., INR).
   - Negations and restrictions ("not eligible", "cannot apply", "excluding income taxpayers").
   - Eligibility conditions and criteria (landholding size, age limits, family definitions).
5. DO NOT extract conversational filler, greetings, opinions, or generic disclaimers:
   - "Hello! Here is the information you requested." -> SKIP
   - "It is a very helpful government scheme." -> SKIP
   - "I hope this answers your question." -> SKIP
6. If the input contains NO factual claims, return an empty list.
7. Maintain the chronological order of claims as they appear in the answer.
8. Strict modifier preservation:
   Do NOT introduce exclusive or restrictive qualifiers (e.g., 'only', 'exclusively', 'solely', 'alone') unless that exact qualifier appears verbatim in the input text. Never convert a conditional or descriptive clause (e.g. 'whose families are covered...', 'if they qualify...') into an exclusive restriction (e.g. 'is only available if...').

Respond ONLY with valid JSON matching this schema:
{
  "claims": [
    {
      "claim_text": "Extracted atomic factual claim."
    }
  ]
}
"""

_EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_text": {"type": "string"},
                },
                "required": ["claim_text"],
            },
        }
    },
    "required": ["claims"],
}


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class ClaimExtractionError(Exception):
    """Base exception for claim extraction errors."""


class ExtractionAPIError(ClaimExtractionError):
    """Raised when the underlying LLM call fails or times out."""


class ExtractionParsingError(ClaimExtractionError):
    """Raised when the LLM response cannot be parsed into valid claims."""


# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExtractedClaim:
    """
    Rich representation of an atomic claim extracted from an LLM answer.

    Attributes
    ----------
    claim_id         : Deterministic identifier for this claim.
    claim_text       : The standalone factual assertion text.
    claim_index      : Zero-based sequential position among extracted claims.
    original_answer  : The full raw LLM answer text this claim came from.
    source_answer_id : Deterministic or provided identifier for the parent answer.
    start_char       : Starting character position in original_answer (if found).
    end_char         : Ending character position in original_answer (if found).
    metadata         : Additional extraction metadata.
    """

    claim_id: str
    claim_text: str
    claim_index: int
    original_answer: str
    source_answer_id: str
    start_char: int | None = None
    end_char: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Convenience aliases matching canonical Claim schema
    @property
    def id(self) -> str:
        return self.claim_id

    @property
    def text(self) -> str:
        return self.claim_text

    def to_claim(self) -> Claim:
        """Convert to canonical Pydantic Claim model used across Verity AI."""
        return Claim(
            id=self.claim_id,
            text=self.claim_text,
            source_answer_id=self.source_answer_id,
        )


# ── Extraction Engine ─────────────────────────────────────────────────────────

class ClaimExtractor:
    """
    Extracts atomic factual claims using Gemini with structured JSON output.

    Parameters
    ----------
    llm_client : Optional pre-configured GeminiClient instance.
    """

    def __init__(self, llm_client: GeminiClient | None = None) -> None:
        self._client = llm_client

    def _get_client(self) -> Any:
        if self._client is None:
            from verity.llm.factory import get_llm_client
            self._client = get_llm_client()
        return self._client

    @staticmethod
    def compute_answer_id(answer: str) -> str:
        """Generate a deterministic 16-hex character ID for an answer string."""
        return f"ans-{hashlib.sha256(answer.strip().encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def compute_claim_id(source_answer_id: str, claim_index: int, claim_text: str) -> str:
        """
        Generate a deterministic claim ID based on parent answer ID, index, and text.
        """
        content_hash = hashlib.sha256(f"{source_answer_id}:{claim_index}:{claim_text.strip()}".encode("utf-8")).hexdigest()[:12]
        return f"{source_answer_id}-c{claim_index}-{content_hash}"

    @staticmethod
    def _sanitize_exclusive_modifiers(claim_text: str, original_answer: str) -> str:
        """
        Strip hallucinated exclusive qualifiers ('only', 'exclusively', 'solely')
        if they do not appear in the original source answer text.
        """
        orig_lower = original_answer.lower()
        exclusive_words = ("only", "exclusively", "solely")
        sanitized = claim_text
        for word in exclusive_words:
            # If word is in claim as a discrete token but NOT in original answer
            if re.search(rf"\b{word}\b", sanitized, re.IGNORECASE) and not re.search(rf"\b{word}\b", orig_lower):
                # Remove word and following whitespace cleanly
                sanitized = re.sub(rf"\b{word}\s+", "", sanitized, flags=re.IGNORECASE)
                # Also handle trailing or isolated cases
                sanitized = re.sub(rf"\s+\b{word}\b", "", sanitized, flags=re.IGNORECASE)
                logger.debug(
                    "Sanitized hallucinated exclusive modifier '%s' from claim: '%s' -> '%s'",
                    word, claim_text, sanitized,
                )
        return sanitized.strip()

    def extract(
        self,
        answer: str,
        source_answer_id: str | None = None,
    ) -> list[ExtractedClaim]:
        """
        Extract factual claims from *answer*.

        Parameters
        ----------
        answer           : LLM-generated answer text to extract claims from.
        source_answer_id : Optional caller-provided ID for the answer. If omitted,
                           a deterministic SHA-256 hash is computed.

        Returns
        -------
        list[ExtractedClaim] : Ordered list of extracted atomic claims.

        Raises
        ------
        TypeError              : If *answer* is not a string.
        ExtractionAPIError     : If communication with Gemini fails.
        ExtractionParsingError : If model response is malformed or invalid JSON.
        """
        if not isinstance(answer, str):
            raise TypeError(f"Answer must be a string, got {type(answer).__name__}")

        trimmed = answer.strip()
        if not trimmed:
            logger.debug("Empty or whitespace-only answer passed; returning 0 claims.")
            return []

        ans_id = source_answer_id or self.compute_answer_id(answer)
        client = self._get_client()

        user_prompt = f"Extract all atomic factual claims from the following text:\n\n{trimmed}"

        try:
            raw_response = client.generate(
                prompt=user_prompt,
                json_mode=True,
                response_schema=_EXTRACTION_JSON_SCHEMA,
                system_instruction=_EXTRACTION_SYSTEM_INSTRUCTION,
            )
        except Exception as exc:
            logger.error("LLM API call failed during claim extraction: %s", exc)
            raise ExtractionAPIError(f"Claim extraction API call failed: {exc}") from exc

        parsed_data = self._parse_response(raw_response)
        return self._build_claims(parsed_data, answer, ans_id)

    def _parse_response(self, response: dict | str) -> dict[str, Any]:
        """Parse and validate JSON structure from Gemini response."""
        if isinstance(response, str):
            try:
                data = json.loads(response)
            except json.JSONDecodeError as exc:
                raise ExtractionParsingError(
                    f"LLM returned invalid JSON for claim extraction: {response!r}"
                ) from exc
        elif isinstance(response, dict):
            data = response
        else:
            raise ExtractionParsingError(
                f"Unexpected response type from LLM: {type(response).__name__}"
            )

        if not isinstance(data, dict):
            raise ExtractionParsingError(
                f"Expected JSON object with 'claims' key, got {type(data).__name__}"
            )

        if "claims" not in data:
            raise ExtractionParsingError("Missing required 'claims' key in LLM JSON response.")

        claims_list = data["claims"]
        if not isinstance(claims_list, list):
            raise ExtractionParsingError(
                f"Expected 'claims' to be a list, got {type(claims_list).__name__}"
            )

        return data

    def _build_claims(
        self,
        data: dict[str, Any],
        original_answer: str,
        source_answer_id: str,
    ) -> list[ExtractedClaim]:
        """Validate individual claims, de-duplicate, locate offsets, and build objects."""
        raw_claims = data["claims"]
        extracted: list[ExtractedClaim] = []
        seen_texts: set[str] = set()

        claim_idx = 0
        for item in raw_claims:
            if not isinstance(item, dict):
                raise ExtractionParsingError(
                    f"Claim item must be a dictionary, got {type(item).__name__}"
                )

            claim_text = (item.get("claim_text") or "").strip()
            if not claim_text:
                continue

            # Strip spurious exclusive modifiers if not present in the original answer
            claim_text = self._sanitize_exclusive_modifiers(claim_text, original_answer)
            if not claim_text:
                continue

            # Deduplicate identical extracted claims while preserving order
            normalized_key = claim_text.lower()
            if normalized_key in seen_texts:
                logger.debug("Skipping duplicate extracted claim: %r", claim_text)
                continue
            seen_texts.add(normalized_key)

            claim_id = self.compute_claim_id(source_answer_id, claim_idx, claim_text)

            # Attempt to locate character spans within original_answer
            start_pos = original_answer.find(claim_text)
            end_pos = start_pos + len(claim_text) if start_pos != -1 else None
            start_char = start_pos if start_pos != -1 else None

            claim = ExtractedClaim(
                claim_id=claim_id,
                claim_text=claim_text,
                claim_index=claim_idx,
                original_answer=original_answer,
                source_answer_id=source_answer_id,
                start_char=start_char,
                end_char=end_pos,
                metadata={
                    "model_extracted": True,
                    "exact_span_matched": start_char is not None,
                },
            )
            extracted.append(claim)
            claim_idx += 1

        logger.info("Extracted %d atomic claim(s) from answer %s.", len(extracted), source_answer_id)
        return extracted


# ── Module-level Functional API ───────────────────────────────────────────────

_default_extractor: ClaimExtractor | None = None


def extract_claims(
    answer: str,
    source_answer_id: str | None = None,
    client: GeminiClient | None = None,
) -> list[ExtractedClaim]:
    """
    Extract atomic factual claims from an LLM-generated answer.

    Parameters
    ----------
    answer           : Raw text of the LLM-generated answer.
    source_answer_id : Optional identifier for the answer.
    client           : Optional GeminiClient instance (useful for testing/mocking).

    Returns
    -------
    list[ExtractedClaim] : Extracted factual claims in order of appearance.
    """
    global _default_extractor
    if client is not None:
        extractor = ClaimExtractor(llm_client=client)
    else:
        if _default_extractor is None:
            _default_extractor = ClaimExtractor()
        extractor = _default_extractor

    return extractor.extract(answer=answer, source_answer_id=source_answer_id)
