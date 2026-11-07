"""
verity/claims/classifier.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
C2 – Claim Classification Module.

Assigns functional policy categories to extracted factual claims so that
downstream evidence retrieval and verification can employ targeted,
category-specific strategies.

Classification Categories
-------------------------
1. ELIGIBILITY  : Who qualifies (land size, income limits, demographics, family definition).
2. FINANCIAL    : Monetary figures, subsidy percentages, installments, loan amounts.
3. TEMPORAL     : Cutoff dates, validity periods, deadlines, effective years.
4. BENEFIT      : Non-monetary entitlements, physical assets, rations, insurance.
5. EXCLUSION    : Explicit disqualifications, barred categories, ineligible groups.
6. PROCEDURAL   : Application steps, verification workflows, disbursement methods (DBT, eKYC).
7. DOCUMENTARY  : Identity proofs, required certificates, land records (Aadhaar, Khatoni).
8. OTHER        : Factual claims that do not fit into the primary seven categories.

Design principles
-----------------
- **Separation of concerns**: Classification determines the *type* of assertion,
  NEVER whether it is true or false. Verification is handled downstream.
- **Immutability**: Input claims are never mutated; frozen :class:`ClaimClassification`
  objects preserve original claim IDs, texts, and provenance.
- **Deterministic & Typed**: Validates categories against :class:`ClaimCategory` enum
  and confidence scores within [0.0, 1.0].
- **No silent fallbacks**: Malformed responses or API errors raise typed exceptions
  rather than defaulting to OTHER.

Public API
----------
  ClaimCategory              – Enum of the 8 canonical claim categories.
  ClassificationError        – Base exception for classification failures.
  ClassificationAPIError     – Raised on LLM communication failures.
  ClassificationParsingError – Raised on malformed response structures.
  InvalidCategoryError       – Raised when an unknown category is returned.
  InvalidConfidenceError     – Raised when confidence is outside [0.0, 1.0].
  ClaimClassification        – Immutable classification result dataclass.
  ClaimClassifier            – Engine managing classification prompts and parsing.
  classify_claim()           – Classify a single claim.
  classify_claims()          – Classify a list of claims in batch.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Sequence

from verity.claims.extractor import ExtractedClaim
from verity.schemas import Claim

if TYPE_CHECKING:
    from verity.llm.gemini_client import GeminiClient

logger = logging.getLogger(__name__)


# ── Categories ────────────────────────────────────────────────────────────────

class ClaimCategory(str, Enum):
    """The 8 canonical categories for Indian government scheme factual claims."""

    ELIGIBILITY = "ELIGIBILITY"
    FINANCIAL = "FINANCIAL"
    TEMPORAL = "TEMPORAL"
    BENEFIT = "BENEFIT"
    EXCLUSION = "EXCLUSION"
    PROCEDURAL = "PROCEDURAL"
    DOCUMENTARY = "DOCUMENTARY"
    OTHER = "OTHER"


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class ClassificationError(Exception):
    """Base class for all claim classification errors."""


class ClassificationAPIError(ClassificationError):
    """Raised when the LLM API call fails or times out."""


class ClassificationParsingError(ClassificationError):
    """Raised when the LLM output is malformed or missing required keys."""


class InvalidCategoryError(ClassificationError):
    """Raised when an unrecognized category string is returned."""


class InvalidConfidenceError(ClassificationError):
    """Raised when a confidence score is not a finite number in [0.0, 1.0]."""


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ClaimClassification:
    """
    Immutable classification result for a single claim.

    Attributes
    ----------
    claim_id             : Identifier of the classified claim.
    claim_text           : Text of the classified claim.
    primary_category     : The single primary :class:`ClaimCategory`.
    secondary_categories: Optional list of additional relevant categories.
    confidence           : Float score in [0.0, 1.0].
    rationale            : Concise explanation for the classification.
    metadata             : Additional context or flags.
    """

    claim_id: str
    claim_text: str
    primary_category: ClaimCategory
    secondary_categories: list[ClaimCategory] = field(default_factory=list)
    confidence: float = 1.0
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Classification Prompts ────────────────────────────────────────────────────

_CLASSIFICATION_SYSTEM_INSTRUCTION = """\
You are an expert factual claim categorization engine for Verity AI, an evidence-aware fact-checking system for Indian government schemes.

Your task:
Classify each supplied factual claim into EXACTLY ONE primary category and optional secondary categories from the allowed list.

Allowed categories:
1. ELIGIBILITY: Who qualifies (landholding criteria, income limits, target demographics, age bars, family definitions).
2. FINANCIAL: Direct monetary figures, budget amounts, subsidy percentages, installments, loan limits, interest rates.
3. TEMPORAL: Cut-off dates, deadlines, operational timeframes, scheme launch/revision years, validity durations.
4. BENEFIT: Non-monetary entitlements, physical deliverables, grain rations, insurance coverage, housing units.
5. EXCLUSION: Explicit disqualifications, ineligible groups, negative criteria (e.g. income taxpayers ineligible).
6. PROCEDURAL: Application process, verification steps, biometric eKYC, grievance redressal, DBT transfer mechanisms.
7. DOCUMENTARY: Required documents, certificates, proofs, or registrations (Aadhaar, land record Khatoni, ration card).
8. OTHER: Any factual claim that does not fit into the above 7 categories.

Rules:
- Classify ONLY the supplied claim. Do NOT decide whether the claim is true or false.
- Do NOT rewrite or alter the claim.
- Assign the single best PRIMARY category.
- Add SECONDARY categories ONLY when genuinely applicable (e.g., a monetary benefit has primary FINANCIAL and secondary BENEFIT).
- Confidence must be a float between 0.0 and 1.0.
- Keep rationale short, objective, and classification-focused.

Output must be strict JSON matching this schema:
{
  "classifications": [
    {
      "claim_index": 0,
      "primary_category": "FINANCIAL",
      "secondary_categories": ["BENEFIT"],
      "confidence": 0.95,
      "rationale": "Specifies monetary assistance amount provided under the scheme."
    }
  ]
}
"""

_CLASSIFICATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "classifications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_index": {"type": "integer"},
                    "primary_category": {"type": "string"},
                    "secondary_categories": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["claim_index", "primary_category", "confidence"],
            },
        }
    },
    "required": ["classifications"],
}


# ── Classifier Engine ─────────────────────────────────────────────────────────

class ClaimClassifier:
    """
    Classifies factual claims using Gemini structured JSON outputs.

    Parameters
    ----------
    llm_client : Optional pre-configured GeminiClient instance.
    """

    def __init__(self, llm_client: GeminiClient | None = None) -> None:
        self._client = llm_client

    def _get_client(self) -> Any:
        if self._client is None:
            from verity.llm.gemini_client import GeminiClient
            self._client = GeminiClient()
        return self._client

    @staticmethod
    def _extract_id_and_text(claim: ExtractedClaim | Claim | str, idx: int) -> tuple[str, str]:
        """Extract uniform (id, text) tuple from various supported claim input shapes."""
        if isinstance(claim, ExtractedClaim):
            return claim.claim_id, claim.claim_text
        if isinstance(claim, Claim):
            return claim.id, claim.text
        if isinstance(claim, str):
            text = claim.strip()
            return f"claim-str-{idx}", text
        raise TypeError(f"Unsupported claim type: {type(claim).__name__}")

    def classify_claim(
        self,
        claim: ExtractedClaim | Claim | str,
    ) -> ClaimClassification:
        """
        Classify a single claim.

        Parameters
        ----------
        claim : ExtractedClaim, Claim, or plain string.

        Returns
        -------
        ClaimClassification : The classification result.
        """
        results = self.classify_claims([claim])
        if not results:
            raise ClassificationError("No classification was returned for the claim.")
        return results[0]

    def classify_claims(
        self,
        claims: Sequence[ExtractedClaim | Claim | str],
    ) -> list[ClaimClassification]:
        """
        Classify a batch of claims preserving input order.

        Parameters
        ----------
        claims : Sequence of ExtractedClaim, Claim, or strings.

        Returns
        -------
        list[ClaimClassification] : Output classifications matching input order.

        Raises
        ------
        ClassificationAPIError     : If the LLM API fails.
        ClassificationParsingError : If model response cannot be parsed.
        InvalidCategoryError       : If model outputs an unknown category.
        InvalidConfidenceError     : If confidence is not in [0.0, 1.0].
        """
        if not claims:
            return []

        prepared: list[tuple[str, str]] = [
            self._extract_id_and_text(c, i) for i, c in enumerate(claims)
        ]

        formatted_claims = "\n".join(
            f"[{i}] {text}" for i, (_, text) in enumerate(prepared)
        )
        user_prompt = f"Classify the following factual claim(s):\n\n{formatted_claims}"

        client = self._get_client()

        try:
            raw_response = client.generate(
                prompt=user_prompt,
                json_mode=True,
                response_schema=_CLASSIFICATION_JSON_SCHEMA,
                system_instruction=_CLASSIFICATION_SYSTEM_INSTRUCTION,
            )
        except Exception as exc:
            logger.error("LLM API call failed during claim classification: %s", exc)
            raise ClassificationAPIError(f"Claim classification API call failed: {exc}") from exc

        parsed_data = self._parse_response(raw_response, expected_count=len(prepared))
        return self._build_results(parsed_data, prepared)

    def _parse_response(self, response: dict | str, expected_count: int) -> dict[str, Any]:
        """Parse raw response and validate envelope structure."""
        if isinstance(response, str):
            try:
                data = json.loads(response)
            except json.JSONDecodeError as exc:
                raise ClassificationParsingError(
                    f"LLM returned invalid JSON for classification: {response!r}"
                ) from exc
        elif isinstance(response, dict):
            data = response
        else:
            raise ClassificationParsingError(
                f"Unexpected response type from LLM: {type(response).__name__}"
            )

        if not isinstance(data, dict):
            raise ClassificationParsingError("Expected JSON object with 'classifications' key.")

        if "classifications" not in data:
            raise ClassificationParsingError("Missing 'classifications' key in model response.")

        items = data["classifications"]
        if not isinstance(items, list):
            raise ClassificationParsingError(
                f"Expected 'classifications' to be a list, got {type(items).__name__}"
            )

        return data

    def _build_results(
        self,
        data: dict[str, Any],
        prepared: list[tuple[str, str]],
    ) -> list[ClaimClassification]:
        """Validate fields, parse categories, check confidence, and return results."""
        raw_items = data["classifications"]

        # Map by claim_index for order alignment
        indexed: dict[int, dict[str, Any]] = {}
        for item in raw_items:
            if not isinstance(item, dict):
                raise ClassificationParsingError(f"Classification item must be a dict, got {type(item).__name__}")
            if "claim_index" not in item:
                raise ClassificationParsingError("Missing 'claim_index' in classification item.")
            idx = item["claim_index"]
            if not isinstance(idx, int):
                raise ClassificationParsingError(f"'claim_index' must be an integer, got {type(idx).__name__}")
            indexed[idx] = item

        results: list[ClaimClassification] = []

        for i, (claim_id, claim_text) in enumerate(prepared):
            item = indexed.get(i)
            if item is None:
                # Fallback to sequential position if claim_index wasn't 0-based aligned
                if i < len(raw_items) and isinstance(raw_items[i], dict):
                    item = raw_items[i]
                else:
                    raise ClassificationParsingError(
                        f"Missing classification entry for claim at index {i} ('{claim_id}')."
                    )

            # Validate primary category
            primary_raw = item.get("primary_category")
            if not primary_raw or not isinstance(primary_raw, str):
                raise ClassificationParsingError(
                    f"Missing or invalid 'primary_category' for claim '{claim_id}'."
                )

            primary_clean = primary_raw.strip().upper()
            try:
                primary_category = ClaimCategory(primary_clean)
            except ValueError:
                raise InvalidCategoryError(
                    f"Invalid primary category '{primary_raw}' for claim '{claim_id}'. "
                    f"Allowed: {[c.value for c in ClaimCategory]}"
                )

            # Validate secondary categories
            secondary_raw = item.get("secondary_categories", [])
            if not isinstance(secondary_raw, list):
                secondary_raw = []

            secondary_categories: list[ClaimCategory] = []
            for sec_str in secondary_raw:
                if not isinstance(sec_str, str):
                    continue
                sec_clean = sec_str.strip().upper()
                try:
                    sec_cat = ClaimCategory(sec_clean)
                    if sec_cat != primary_category and sec_cat not in secondary_categories:
                        secondary_categories.append(sec_cat)
                except ValueError:
                    raise InvalidCategoryError(
                        f"Invalid secondary category '{sec_str}' for claim '{claim_id}'. "
                        f"Allowed: {[c.value for c in ClaimCategory]}"
                    )

            # Validate confidence
            conf_val = item.get("confidence")
            if conf_val is None or not isinstance(conf_val, (int, float)):
                raise ClassificationParsingError(
                    f"Missing or non-numeric 'confidence' for claim '{claim_id}'."
                )

            conf_float = float(conf_val)
            if conf_float < 0.0 or conf_float > 1.0:
                raise InvalidConfidenceError(
                    f"Confidence {conf_float} for claim '{claim_id}' is outside valid range [0.0, 1.0]."
                )

            rationale = str(item.get("rationale") or "").strip()

            results.append(
                ClaimClassification(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    primary_category=primary_category,
                    secondary_categories=secondary_categories,
                    confidence=conf_float,
                    rationale=rationale,
                )
            )

        logger.info("Successfully classified %d claim(s).", len(results))
        return results


# ── Functional Shortcuts ──────────────────────────────────────────────────────

_default_classifier: ClaimClassifier | None = None


def classify_claim(
    claim: ExtractedClaim | Claim | str,
    client: GeminiClient | None = None,
) -> ClaimClassification:
    """Classify a single claim using default or provided Gemini client."""
    classifier = ClaimClassifier(llm_client=client) if client else _get_default_classifier()
    return classifier.classify_claim(claim)


def classify_claims(
    claims: Sequence[ExtractedClaim | Claim | str],
    client: GeminiClient | None = None,
) -> list[ClaimClassification]:
    """Classify a batch of claims using default or provided Gemini client."""
    classifier = ClaimClassifier(llm_client=client) if client else _get_default_classifier()
    return classifier.classify_claims(claims)


def _get_default_classifier() -> ClaimClassifier:
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = ClaimClassifier()
    return _default_classifier
