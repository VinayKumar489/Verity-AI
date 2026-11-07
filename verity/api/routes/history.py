"""
verity/api/routes/history.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Read-only REST API endpoints to retrieve previously persisted verification runs,
claims, retrieved evidence records, and verification signals from PostgreSQL.

Endpoints:
  GET /api/v1/verifications
  GET /api/v1/verifications/{verification_id}
  GET /api/v1/verifications/{verification_id}/claims
  GET /api/v1/claims/{claim_id}/evidence
  GET /api/v1/claims/{claim_id}/signals
"""
from __future__ import annotations

import logging
import uuid
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from verity.api.schemas import (
    ClaimHistoryResponse,
    EvidenceHistoryResponse,
    SignalHistoryResponse,
    VerificationListResponse,
    VerificationRunDetailResponse,
    VerificationRunSummaryResponse,
)
from verity.db.repositories import (
    ClaimRepository,
    EvidenceRepository,
    VerificationRepository,
    VerificationSignalRepository,
)
from verity.db.session import DatabaseError, get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Verification History"])


@router.get(
    "/verifications",
    response_model=VerificationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Verification Runs",
    description=(
        "Retrieves a paginated list of previously executed verification sessions ordered by creation date descending. "
        "Supports optional lifecycle status filtering."
    ),
)
def list_verification_runs(
    limit: Annotated[
        int,
        Query(
            description="Maximum number of verification runs to return (1 to 100).",
        ),
    ] = 50,
    offset: Annotated[
        int,
        Query(
            description="Number of verification runs to skip for pagination (>= 0).",
        ),
    ] = 0,
    status_filter: Annotated[
        Optional[str],
        Query(
            alias="status",
            description="Optional filter by lifecycle status (e.g. 'COMPLETED', 'FAILED', 'PROCESSING').",
        ),
    ] = None,
    db: Session = Depends(get_db),
) -> VerificationListResponse:
    """
    GET /api/v1/verifications
    Returns paged summary list of verification runs.
    """
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="limit must be between 1 and 100",
        )
    if offset < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="offset must be greater than or equal to 0",
        )

    try:
        repo = VerificationRepository(db)
        items = repo.list_runs(limit=limit, offset=offset, status=status_filter)
        total = repo.count_runs(status=status_filter)
        has_more = (offset + len(items)) < total

        return VerificationListResponse(
            items=[VerificationRunSummaryResponse.model_validate(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
            has_more=has_more,
        )
    except (DatabaseError, SQLAlchemyError) as exc:
        logger.error("Database error while listing verification runs: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable",
        ) from exc


@router.get(
    "/verifications/{verification_id}",
    response_model=VerificationRunDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Verification Run Details",
    description="Retrieves complete details for a single verification execution session by UUID.",
)
def get_verification_run(
    verification_id: Annotated[
        uuid.UUID,
        Path(description="Unique UUID of the verification run to retrieve."),
    ],
    db: Session = Depends(get_db),
) -> VerificationRunDetailResponse:
    """
    GET /api/v1/verifications/{verification_id}
    Returns detailed verification run information.
    """
    try:
        repo = VerificationRepository(db)
        run = repo.get_by_id(verification_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Verification run '{verification_id}' not found",
            )
        return VerificationRunDetailResponse.model_validate(run)
    except HTTPException:
        raise
    except (DatabaseError, SQLAlchemyError) as exc:
        logger.error("Database error while fetching verification run %s: %s", verification_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable",
        ) from exc


@router.get(
    "/verifications/{verification_id}/claims",
    response_model=list[ClaimHistoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List Claims for Verification Run",
    description="Retrieves all atomic factual claims extracted for a verification run, ordered by sequence index ascending.",
)
def list_claims_for_run(
    verification_id: Annotated[
        uuid.UUID,
        Path(description="Unique UUID of the parent verification run."),
    ],
    db: Session = Depends(get_db),
) -> list[ClaimHistoryResponse]:
    """
    GET /api/v1/verifications/{verification_id}/claims
    Returns ordered claims for the specified verification session.
    """
    try:
        v_repo = VerificationRepository(db)
        run = v_repo.get_by_id(verification_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Verification run '{verification_id}' not found",
            )

        claim_repo = ClaimRepository(db)
        claims = claim_repo.list_by_verification_id(verification_id)
        return [ClaimHistoryResponse.model_validate(c) for c in claims]
    except HTTPException:
        raise
    except (DatabaseError, SQLAlchemyError) as exc:
        logger.error("Database error while fetching claims for run %s: %s", verification_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable",
        ) from exc


@router.get(
    "/claims/{claim_id}/evidence",
    response_model=list[EvidenceHistoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List Evidence for Claim",
    description="Retrieves all evidence passages retrieved and ranked for a specific claim, ordered by rank ascending.",
)
def list_evidence_for_claim(
    claim_id: Annotated[
        uuid.UUID,
        Path(description="Unique UUID of the target claim."),
    ],
    db: Session = Depends(get_db),
) -> list[EvidenceHistoryResponse]:
    """
    GET /api/v1/claims/{claim_id}/evidence
    Returns ranked evidence items for the specified claim.
    """
    try:
        claim_repo = ClaimRepository(db)
        claim = claim_repo.get_by_id(claim_id)
        if claim is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim '{claim_id}' not found",
            )

        evidence_repo = EvidenceRepository(db)
        evidence_list = evidence_repo.list_by_claim_id(claim_id)
        return [EvidenceHistoryResponse.model_validate(e) for e in evidence_list]
    except HTTPException:
        raise
    except (DatabaseError, SQLAlchemyError) as exc:
        logger.error("Database error while fetching evidence for claim %s: %s", claim_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable",
        ) from exc


@router.get(
    "/claims/{claim_id}/signals",
    response_model=list[SignalHistoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List Signals for Claim",
    description="Retrieves all verification signals (D1–D7) produced for a specific claim, preserving structured diagnostics.",
)
def list_signals_for_claim(
    claim_id: Annotated[
        uuid.UUID,
        Path(description="Unique UUID of the target claim."),
    ],
    db: Session = Depends(get_db),
) -> list[SignalHistoryResponse]:
    """
    GET /api/v1/claims/{claim_id}/signals
    Returns module verification signals for the specified claim.
    """
    try:
        claim_repo = ClaimRepository(db)
        claim = claim_repo.get_by_id(claim_id)
        if claim is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Claim '{claim_id}' not found",
            )

        signal_repo = VerificationSignalRepository(db)
        signals = signal_repo.list_by_claim_id(claim_id)
        return [SignalHistoryResponse.model_validate(s) for s in signals]
    except HTTPException:
        raise
    except (DatabaseError, SQLAlchemyError) as exc:
        logger.error("Database error while fetching signals for claim %s: %s", claim_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable",
        ) from exc
