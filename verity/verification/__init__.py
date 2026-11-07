"""
verity.verification
~~~~~~~~~~~~~~~~~~~
D1 – Natural Language Inference (NLI) Verification Module.

Provides independent logical inference between factual claims and official
government document evidence using pretrained sequence classification models.
"""
from verity.verification.nli import (
    NLILabel,
    NLIResult,
    NLIVerifier,
    NLIError,
    NLIModelError,
    NLIInferenceError,
    NLIInputError,
    NLIConfigError,
    resolve_label_indices,
    verify_nli,
    verify_nli_batch,
    verify_evidence,
    get_nli_verifier,
)

__all__ = [
    "NLILabel",
    "NLIResult",
    "NLIVerifier",
    "NLIError",
    "NLIModelError",
    "NLIInferenceError",
    "NLIInputError",
    "NLIConfigError",
    "resolve_label_indices",
    "verify_nli",
    "verify_nli_batch",
    "verify_evidence",
    "get_nli_verifier",
]
