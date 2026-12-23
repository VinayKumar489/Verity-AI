"""
verity/api/routes/assistant.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
FastAPI routes for the Evidence-Grounded AI Assistant:
- POST /api/v1/assistant/generate
- GET  /api/v1/assistant/progress/{client_request_id}
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from verity.api.concurrency import InferenceBusyError, is_inference_busy, run_serialized_inference
from verity.services.assistant_service import (
    AssistantAuthError,
    AssistantGenerateResponse,
    AssistantGenerationError,
    AssistantQuotaError,
    AssistantService,
    AssistantTimeoutError,
    AssistantUnavailableError,
    AssistantUpstreamError,
    InvalidAssistantRequestError,
    get_assistant_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["AI Assistant"])

_MAX_PROGRESS_RECORDS = 100
_asst_progress_lock = threading.Lock()
_asst_progress_store: OrderedDict[str, dict[str, Any]] = OrderedDict()


class AssistantGenerateRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    scheme: str = Field(..., min_length=2, max_length=200)
    reference_date: Optional[str] = Field(default=None)
    provider: Optional[str] = Field(default=None, description="Optional assistant provider: 'gemini' or 'ollama'.")
    model: Optional[str] = Field(default=None, description="Optional validated model identifier for the chosen provider.")
    client_request_id: Optional[str] = Field(default=None, max_length=100)
    custom_scheme_name: Optional[str] = Field(default=None, max_length=150)
    government_level: Optional[str] = Field(default=None, description="CENTRAL or STATE for EXTERNAL_OFFICIAL mode.")
    state: Optional[str] = Field(default=None, max_length=100)
    retrieval_mode: Optional[str] = Field(default="LOCAL_C4", description="LOCAL_C4 or EXTERNAL_OFFICIAL.")
    enable_external_search: bool = Field(default=False)
    external_search_consent: bool = Field(default=False)


def _update_assistant_progress(
    key: str,
    *,
    active: bool,
    stage: str,
    started_at: float,
    error: str | None = None,
) -> None:
    with _asst_progress_lock:
        _asst_progress_store[key] = {
            "client_request_id": key,
            "active": active,
            "stage": stage,
            "elapsed_s": round(max(0.0, time.perf_counter() - started_at), 2),
            "error": error,
            "worker_busy": is_inference_busy(),
        }
        _asst_progress_store.move_to_end(key)
        # Bounded cleanup: evict oldest completed records beyond _MAX_PROGRESS_RECORDS
        while len(_asst_progress_store) > _MAX_PROGRESS_RECORDS:
            oldest_key, oldest_val = next(iter(_asst_progress_store.items()))
            if not oldest_val.get("active"):
                _asst_progress_store.pop(oldest_key, None)
            else:
                break


@router.get(
    "/assistant/progress/{client_request_id}",
    summary="AI Assistant Generation Progress",
    description="Returns real backend stage progress for a specific assistant client_request_id.",
)
async def get_assistant_progress(client_request_id: str) -> dict[str, Any]:
    with _asst_progress_lock:
        if client_request_id in _asst_progress_store:
            return dict(_asst_progress_store[client_request_id])
    return {
        "client_request_id": client_request_id,
        "active": False,
        "stage": "Idle",
        "elapsed_s": 0.0,
        "error": None,
        "worker_busy": is_inference_busy(),
    }


@router.post(
    "/assistant/generate",
    response_model=AssistantGenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Evidence-Grounded Policy Answer",
    description=(
        "Retrieves scheme-isolated, temporally valid official passages and generates an "
        "evidence-grounded answer with traceable citations. Generated answers remain NOT_YET_VERIFIED."
    ),
)
async def generate_assistant_answer(
    request: AssistantGenerateRequest,
    service: Annotated[AssistantService, Depends(get_assistant_service)],
) -> AssistantGenerateResponse:
    if is_inference_busy():
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="A verification or AI Assistant job is already running on this local CPU worker. Please wait for it to finish.",
        )

    prog_key = request.client_request_id or f"asst-auto-{int(time.time() * 1000)}"
    t_start = time.perf_counter()

    def _run_sync() -> AssistantGenerateResponse:
        _update_assistant_progress(prog_key, active=True, stage="Request accepted", started_at=t_start)
        return service.generate_answer(
            question=request.question,
            scheme=request.scheme,
            reference_date=request.reference_date,
            provider=request.provider,
            model=request.model,
            custom_scheme_name=request.custom_scheme_name,
            government_level=request.government_level,
            state=request.state,
            retrieval_mode=request.retrieval_mode,
            enable_external_search=request.enable_external_search,
            external_search_consent=request.external_search_consent,
            progress_callback=lambda st: _update_assistant_progress(
                prog_key,
                active=(st not in ("Completed", "Failed")),
                stage=st,
                started_at=t_start,
            ),
        )

    try:
        resp = await run_serialized_inference(_run_sync)
        _update_assistant_progress(prog_key, active=False, stage="Completed", started_at=t_start)
        return resp
    except InferenceBusyError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except InvalidAssistantRequestError as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AssistantAuthError as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        err_l = str(exc).lower()
        code = (
            status.HTTP_403_FORBIDDEN
            if ("403" in err_l or "permission" in err_l or "disabled" in err_l or "consent" in err_l)
            else status.HTTP_401_UNAUTHORIZED
        )
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except AssistantQuotaError as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except AssistantTimeoutError as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except AssistantUnavailableError as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (AssistantGenerationError, AssistantUpstreamError) as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except Exception as exc:
        _update_assistant_progress(prog_key, active=False, stage="Failed", started_at=t_start, error=str(exc))
        logger.exception("Unexpected error in assistant generate endpoint: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during assistant generation.",
        ) from exc
