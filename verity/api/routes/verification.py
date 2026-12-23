"""
verity/api/routes/verification.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
FastAPI route for claim-by-claim verification of LLM-generated answers.
Mounts under /api/v1/verify.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from verity.api.concurrency import InferenceBusyError, get_inference_lock, run_serialized_inference
from verity.api.schemas import VerifyRequest, VerifyResponse
from verity.api.verify_jobs import compute_dedup_key, get_verify_job_manager
from verity.config import get_settings
from verity.services.verification_service import (
    ClaimExtractionFailureError,
    EvidenceRetrievalFailureError,
    InvalidVerificationRequestError,
    VerificationService,
    get_verification_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Verification"])
_verification_lock = get_inference_lock()
_progress_lock = threading.Lock()
_progress_store: dict[str, dict[str, Any]] = {}
_latest_progress_id: str | None = None


def _update_progress(
    key: str,
    *,
    active: bool,
    stage: str,
    started_at: float,
    completed_claims: int | None = None,
    total_claims: int | None = None,
    error: str | None = None,
) -> None:
    global _latest_progress_id
    with _progress_lock:
        _latest_progress_id = key
        _progress_store[key] = {
            "client_request_id": key,
            "active": active,
            "stage": stage,
            "completed_claims": completed_claims,
            "total_claims": total_claims,
            "elapsed_s": round(max(0.0, time.perf_counter() - started_at), 2),
            "error": error,
            "worker_busy": _verification_lock.locked(),
        }


@router.get(
    "/verify/progress",
    summary="Latest Verification Progress",
    description="Returns real backend stage progress for the latest verification request.",
)
async def get_latest_verify_progress() -> dict[str, Any]:
    with _progress_lock:
        if _latest_progress_id and _latest_progress_id in _progress_store:
            return dict(_progress_store[_latest_progress_id])
    return {
        "client_request_id": None,
        "active": False,
        "stage": "Idle",
        "completed_claims": None,
        "total_claims": None,
        "elapsed_s": 0.0,
        "error": None,
        "worker_busy": _verification_lock.locked(),
    }


@router.get(
    "/verify/progress/{client_request_id}",
    summary="Verification Request Progress",
    description="Returns real backend stage progress for a specific client_request_id.",
)
async def get_verify_progress(client_request_id: str) -> dict[str, Any]:
    with _progress_lock:
        if client_request_id in _progress_store:
            return dict(_progress_store[client_request_id])
    return {
        "client_request_id": client_request_id,
        "active": _verification_lock.locked(),
        "stage": "Idle",
        "completed_claims": None,
        "total_claims": None,
        "elapsed_s": 0.0,
        "error": None,
        "worker_busy": _verification_lock.locked(),
    }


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
    if _verification_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="A verification or AI Assistant job is already running on this local CPU worker. Please wait for it to finish.",
        )

    from verity.search.scheme_validation import (
        EXT_RUNTIME_PROFILE,
        ExternalSearchConsentError,
        ExternalSearchDisabledError,
        ExternalSearchNotConfiguredError,
        ExternalSearchValidationError,
        SensitiveInfoBlockedError,
        enforce_external_search_gates,
        resolve_scheme_context,
    )
    try:
        scheme_ctx = resolve_scheme_context(
            scheme=request.scheme,
            custom_scheme_name=request.custom_scheme_name,
            government_level=request.government_level,
            state=request.state,
            retrieval_mode=request.retrieval_mode,
            enable_external_search=request.enable_external_search,
        )
        if scheme_ctx.is_external_mode:
            enforce_external_search_gates(
                target="verification",
                enable_external_search=bool(request.enable_external_search),
                external_search_consent=bool(request.external_search_consent),
                text_to_screen=request.answer,
                scheme_name=scheme_ctx.effective_scheme_name,
            )
    except (ExternalSearchValidationError, SensitiveInfoBlockedError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (ExternalSearchDisabledError, ExternalSearchConsentError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ExternalSearchNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    prog_key = request.client_request_id or f"auto-{int(time.time() * 1000)}"
    t_start = time.perf_counter()

    def _run_sync() -> VerifyResponse:
        _update_progress(prog_key, active=True, stage="Request accepted", started_at=t_start)
        settings = get_settings()
        logger.info(
            "Starting verification request: provider=%s model=%s mode=%s scheme=%s",
            settings.llm.provider,
            settings.llm.ollama.model if settings.llm.provider == "ollama" else settings.llm.model,
            scheme_ctx.retrieval_mode,
            scheme_ctx.effective_scheme_name,
        )
        kwargs: dict[str, Any] = {
            "answer": request.answer,
            "scheme": scheme_ctx.effective_scheme_name or request.scheme,
            "reference_date": request.reference_date,
            "source_answer_id": request.source_answer_id,
        }
        if scheme_ctx.is_external_mode:
            kwargs["retrieval_mode"] = scheme_ctx.retrieval_mode
            kwargs["custom_scheme_name"] = scheme_ctx.effective_scheme_name
            kwargs["government_level"] = scheme_ctx.government_level
            kwargs["state"] = scheme_ctx.state
        if request.client_request_id is not None:
            kwargs["progress_callback"] = lambda st, comp, tot: _update_progress(
                prog_key,
                active=True,
                stage=st,
                started_at=t_start,
                completed_claims=comp,
                total_claims=tot,
            )
        if scheme_ctx.is_external_mode:
            kwargs["enable_external_search"] = True
        elif request.enable_external_search is not None:
            kwargs["enable_external_search"] = request.enable_external_search
        if request.persist is not None:
            kwargs["persist"] = request.persist
        resp = service.verify_answer(**kwargs)
        if scheme_ctx.is_external_mode:
            resp.retrieval_mode = scheme_ctx.retrieval_mode
            resp.runtime_profile = EXT_RUNTIME_PROFILE
            resp.custom_scheme_name = scheme_ctx.effective_scheme_name
            resp.government_level = scheme_ctx.government_level
            resp.state = scheme_ctx.state
        else:
            resp.runtime_profile = resp.runtime_profile or "O0"
        return resp

    try:
        response = await run_serialized_inference(_run_sync)
        _update_progress(
            prog_key,
            active=False,
            stage="Completed",
            started_at=t_start,
            completed_claims=response.claim_count,
            total_claims=response.claim_count,
        )
        return response

    except InferenceBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc

    except InvalidVerificationRequestError as exc:
        _update_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        logger.warning("Invalid verification request: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except ClaimExtractionFailureError as exc:
        _update_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        logger.error("Claim extraction error during verification: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Claim extraction upstream service failed. Please check LLM configuration.",
        ) from exc

    except EvidenceRetrievalFailureError as exc:
        _update_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        logger.error("Evidence retrieval error during verification: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evidence retrieval stage encountered an internal failure.",
        ) from exc

    except Exception as exc:
        _update_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        logger.exception("Unexpected error in verify endpoint: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during verification processing.",
        ) from exc


@router.post(
    "/verify/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Background Verification Job",
    description="Queues a single-worker verification job and returns HTTP 202 with durable job_id for status/result polling.",
)
async def submit_verify_job(
    request: VerifyRequest,
    service: Annotated[VerificationService, Depends(get_verification_service)],
) -> dict[str, Any]:
    if not isinstance(request.answer, str) or not request.answer.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Answer text must not be empty.")

    from verity.search.scheme_validation import (
        EXT_RUNTIME_PROFILE,
        ExternalSearchConsentError,
        ExternalSearchDisabledError,
        ExternalSearchNotConfiguredError,
        ExternalSearchValidationError,
        SensitiveInfoBlockedError,
        enforce_external_search_gates,
        resolve_scheme_context,
    )
    try:
        scheme_ctx = resolve_scheme_context(
            scheme=request.scheme,
            custom_scheme_name=request.custom_scheme_name,
            government_level=request.government_level,
            state=request.state,
            retrieval_mode=request.retrieval_mode,
            enable_external_search=request.enable_external_search,
        )
        if scheme_ctx.is_external_mode:
            enforce_external_search_gates(
                target="verification",
                enable_external_search=bool(request.enable_external_search),
                external_search_consent=bool(request.external_search_consent),
                text_to_screen=request.answer,
                scheme_name=scheme_ctx.effective_scheme_name,
            )
    except (ExternalSearchValidationError, SensitiveInfoBlockedError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (ExternalSearchDisabledError, ExternalSearchConsentError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ExternalSearchNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    mgr = get_verify_job_manager()
    dedup_key = compute_dedup_key(
        request.answer,
        request.scheme,
        request.reference_date,
        retrieval_mode=scheme_ctx.retrieval_mode,
        custom_scheme_name=scheme_ctx.effective_scheme_name if scheme_ctx.is_external_mode else request.custom_scheme_name,
        government_level=scheme_ctx.government_level,
        state=scheme_ctx.state,
    )
    existing = mgr.find_active_duplicate(dedup_key, request.client_request_id)
    if existing is not None:
        return {**existing, "deduplicated": True}

    if _verification_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="A verification or AI Assistant job is already running on this local CPU worker. Please wait for it to finish.",
        )

    job = mgr.create_job(
        dedup_key=dedup_key,
        client_request_id=request.client_request_id,
        scheme=scheme_ctx.effective_scheme_name or request.scheme,
        reference_date=request.reference_date,
        source_answer_id=request.source_answer_id,
        retrieval_mode=scheme_ctx.retrieval_mode,
        custom_scheme_name=scheme_ctx.effective_scheme_name if scheme_ctx.is_external_mode else None,
        government_level=scheme_ctx.government_level,
        state=scheme_ctx.state,
    )
    job_id = job["job_id"]
    prog_key = job["client_request_id"]
    t_start = time.perf_counter()

    def _run_sync() -> VerifyResponse:
        if mgr.is_cancelled(job_id):
            raise RuntimeError("Job cancelled before execution started.")
        mgr.update_job(job_id, status="RUNNING", stage="Request accepted", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        _update_progress(prog_key, active=True, stage="Request accepted", started_at=t_start)
        kwargs: dict[str, Any] = {
            "answer": request.answer,
            "scheme": scheme_ctx.effective_scheme_name or request.scheme,
            "reference_date": request.reference_date,
            "source_answer_id": request.source_answer_id,
            "retrieval_mode": scheme_ctx.retrieval_mode,
            "custom_scheme_name": scheme_ctx.effective_scheme_name if scheme_ctx.is_external_mode else request.custom_scheme_name,
            "government_level": scheme_ctx.government_level,
            "state": scheme_ctx.state,
            "progress_callback": lambda st, comp, tot: (
                _update_progress(prog_key, active=True, stage=st, started_at=t_start, completed_claims=comp, total_claims=tot),
                mgr.update_job(
                    job_id,
                    status="RUNNING",
                    stage=st,
                    completed_claims=comp,
                    total_claims=tot,
                    elapsed_s=round(max(0.0, time.perf_counter() - t_start), 2),
                ),
            ),
        }
        if scheme_ctx.is_external_mode:
            kwargs["enable_external_search"] = True
        elif request.enable_external_search is not None:
            kwargs["enable_external_search"] = request.enable_external_search
        if request.persist is not None:
            kwargs["persist"] = request.persist
        resp = service.verify_answer(**kwargs)
        resp.retrieval_mode = scheme_ctx.retrieval_mode
        resp.runtime_profile = EXT_RUNTIME_PROFILE if scheme_ctx.is_external_mode else "O0"
        if scheme_ctx.is_external_mode:
            resp.custom_scheme_name = scheme_ctx.effective_scheme_name
            resp.government_level = scheme_ctx.government_level
            resp.state = scheme_ctx.state
        return resp

    async def _execute_job() -> None:
        try:
            resp = await run_serialized_inference(_run_sync)
            elapsed_s = round(max(0.0, time.perf_counter() - t_start), 2)
            resp_dict = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            mgr.save_result(job_id, resp_dict)
            mgr.update_job(
                job_id,
                status="COMPLETED",
                stage="Completed",
                completed_claims=resp.claim_count,
                total_claims=resp.claim_count,
                elapsed_s=elapsed_s,
                verification_id=resp.verification_id,
                completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            _update_progress(
                prog_key,
                active=False,
                stage="Completed",
                started_at=t_start,
                completed_claims=resp.claim_count,
                total_claims=resp.claim_count,
            )
        except Exception as exc:
            if mgr.is_cancelled(job_id):
                return
            elapsed_s = round(max(0.0, time.perf_counter() - t_start), 2)
            mgr.update_job(
                job_id,
                status="FAILED",
                stage="Failed",
                elapsed_s=elapsed_s,
                error=str(exc),
                completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            _update_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))

    asyncio.create_task(_execute_job())
    return {**job, "deduplicated": False}


@router.get(
    "/verify/jobs/{job_id}",
    summary="Get Background Verification Job Status",
)
async def get_verify_job_status(job_id: str) -> dict[str, Any]:
    job = get_verify_job_manager().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Verification job '{job_id}' not found.")
    return job


@router.get(
    "/verify/jobs/{job_id}/result",
    summary="Get Completed Background Verification Job Result",
)
async def get_verify_job_result(job_id: str) -> Any:
    mgr = get_verify_job_manager()
    job = mgr.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Verification job '{job_id}' not found.")
    st = job.get("status")
    if st in ("QUEUED", "RUNNING"):
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=job)
    if st != "COMPLETED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=job.get("error") or f"Verification job '{job_id}' ended with status {st}.",
        )
    res = mgr.get_result(job_id)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Result payload for '{job_id}' not found.")
    return res


@router.post(
    "/verify/jobs/{job_id}/cancel",
    summary="Cancel Queued Verification Job",
)
async def cancel_verify_job(job_id: str) -> dict[str, Any]:
    state, job = get_verify_job_manager().cancel_queued_job(job_id)
    if state == "NOT_FOUND" or job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Verification job '{job_id}' not found.")
    if state == "CANCELLED":
        return {"cancel_status": "CANCELLED", "job": job}
    if state == "RUNNING":
        return {
            "cancel_status": "BROWSER_WAIT_ONLY",
            "detail": "In-flight synchronous inference cannot be aborted mid-execution; worker lock remains held until completion.",
            "job": job,
        }
    return {"cancel_status": state, "job": job}

