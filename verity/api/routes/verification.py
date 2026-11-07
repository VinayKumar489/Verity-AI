"""
verity/api/routes/verification.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
FastAPI route for claim-by-claim verification of LLM-generated answers.
Mounts under /api/v1/verify.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from verity.api.schemas import VerifyRequest, VerifyResponse
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    EvidenceRetrievalFailureError,
    InvalidVerificationRequestError,
    VerificationService,
    get_verification_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Verification"])


@router.post(
    "/verify",
    response_model=VerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify LLM Answer",
    description=(
        "Extracts atomic factual claims from an answer, retrieves official government evidence, "
        "and synthesizes independent verification signals (C1–C5, D1–D7) without issuing "
        "arbitrary true/false decisions."
    ),
)
async def verify_answer_endpoint(
    request: VerifyRequest,
    service: Annotated[VerificationService, Depends(get_verification_service)],
) -> VerifyResponse:
    """
    POST /api/v1/verify
    Executes the multi-stage verification pipeline in a worker threadpool
    to ensure the asynchronous event loop is never blocked by CPU/IO stages.
    """
    try:
        kwargs: dict[str, Any] = {
            "answer": request.answer,
            "scheme": request.scheme,
            "reference_date": request.reference_date,
            "source_answer_id": request.source_answer_id,
        }
        if request.enable_external_search is not None:
            kwargs["enable_external_search"] = request.enable_external_search
        if request.persist is not None:
            kwargs["persist"] = request.persist

        response = await asyncio.to_thread(service.verify_answer, **kwargs)
        return response

    except InvalidVerificationRequestError as exc:
        logger.warning("Invalid verification request: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except ClaimExtractionFailureError as exc:
        logger.error("Claim extraction error during verification: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Claim extraction upstream service failed. Please check LLM configuration.",
        ) from exc

    except EvidenceRetrievalFailureError as exc:
        logger.error("Evidence retrieval error during verification: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evidence retrieval stage encountered an internal failure.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected error in verify endpoint: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during verification processing.",
        ) from exc

