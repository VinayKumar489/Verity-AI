"""
tests/test_step_11_6_2_ai_assistant.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phase 11.6.2 deterministic test suite for the Evidence-Grounded AI Assistant
backend (A1–A7), shared concurrency lock, progress tracking, and isolation.
Zero live Ollama inference calls.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from verity.api.concurrency import InferenceBusyError, get_inference_lock, run_serialized_inference
from verity.api.main import create_app
from verity.api.routes import assistant as assistant_route
from verity.llm.base import LLMConnectionError, LLMResponseParsingError, LLMTimeoutError
from verity.retrieval.retriever import EvidenceResult
from verity.services.assistant_service import (
    CANONICAL_ASSISTANT_SCHEMES,
    AssistantGenerationError,
    AssistantService,
    AssistantTimeoutError,
    AssistantUnavailableError,
    InvalidAssistantRequestError,
    get_assistant_service,
)
from verity.services.verification_service import get_verification_service
from verity.verification.source_reliability import AuthorityTier, ReliabilityLabel
from verity.verification.temporal import TemporalStatus


def _ev(
    eid: str = "e0",
    *,
    scheme: str = "PM-KISAN",
    source_id: str = "SRC-PMK-01",
    url: str = "https://pmkisan.gov.in/doc.pdf",
    text: str = "Eligible farmer families receive Rs. 6,000 per year in three equal instalments.",
    pub: str = "2020-03-29",
    eff: str = "2020-03-29",
    tier: int = 1,
) -> EvidenceResult:
    return EvidenceResult(
        evidence_id=eid,
        claim_id="q0",
        chunk_id=f"chk-{eid}",
        evidence_text=text,
        similarity_score=0.91,
        source_id=source_id,
        doc_title=f"Official {scheme} Guidelines",
        source_url=url,
        scheme=scheme,
        published_date=pub,
        effective_date=eff,
        version_label="v1",
        authority_tier=tier,
        start_page=1,
        end_page=1,
        source_file="guidelines.pdf",
    )


def _make_service(
    *,
    retrieved: list[EvidenceResult] | None = None,
    llm_return: Any = None,
    llm_side_effect: Exception | None = None,
    temporal_map: dict[str, TemporalStatus] | None = None,
    tier_map: dict[str, int] | None = None,
) -> tuple[AssistantService, MagicMock, MagicMock]:
    llm = MagicMock()
    if llm_side_effect is not None:
        llm.generate.side_effect = llm_side_effect
    else:
        llm.generate.return_value = llm_return if llm_return is not None else {
            "answer": "Eligible farmer families receive Rs. 6,000 per year.",
            "cited_indices": [0],
            "limitations": [],
        }

    retriever = MagicMock()
    retriever.retrieve_evidence.return_value = retrieved if retrieved is not None else [_ev("e0")]

    tmap = temporal_map or {}
    temporal = MagicMock()
    temporal.validate.side_effect = lambda evidence, reference_date=None: SimpleNamespace(
        temporal_status=tmap.get(evidence.evidence_id, TemporalStatus.VALID_AT_REFERENCE_DATE)
    )

    rmap = tier_map or {}
    rel = MagicMock()
    rel.assess_source.side_effect = lambda ev: SimpleNamespace(
        authority_tier=AuthorityTier(rmap.get(ev.evidence_id, getattr(ev, "authority_tier", 1) or 1)),
        reliability_label=ReliabilityLabel.HIGH,
    )

    svc = AssistantService(
        llm_client=llm,
        evidence_retriever=retriever,
        temporal_validator=temporal,
        source_reliability_assessor=rel,
    )
    return svc, llm, retriever


def test_01_valid_grounded_answer_generation_and_21_not_yet_verified_and_22_no_verify():
    svc, llm, retriever = _make_service()
    resp = svc.generate_answer(
        question="What financial benefit is provided under PM-KISAN?",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
    )
    assert resp.generation_status == "COMPLETED"
    assert resp.verification_status == "NOT_YET_VERIFIED"
    assert resp.runtime_profile == "O0"
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "SRC-PMK-01"
    assert resp.citations[0].source_url == "https://pmkisan.gov.in/doc.pdf"
    assert llm.generate.call_count == 1
    assert llm.generate.call_args.kwargs["extra_params"] == {"num_predict": 640, "temperature": 0.0}
    assert retriever.retrieve_evidence.call_count >= 1


@pytest.mark.parametrize("scheme", CANONICAL_ASSISTANT_SCHEMES)
def test_02_all_five_supported_schemes_accepted(scheme: str):
    svc, _, _ = _make_service(retrieved=[_ev("e0", scheme=scheme)])
    resp = svc.generate_answer(question="What are the key eligibility rules?", scheme=scheme, reference_date="2024-06-01")
    assert resp.scheme == scheme
    assert resp.generation_status == "COMPLETED"


def test_03_04_05_request_validation_rejects_invalid_scheme_question_date():
    svc, _, _ = _make_service()
    with pytest.raises(InvalidAssistantRequestError, match="Unsupported scheme"):
        svc.generate_answer(question="What is the benefit?", scheme="UNKNOWN-SCHEME")
    with pytest.raises(InvalidAssistantRequestError, match="Question must contain"):
        svc.generate_answer(question="hi", scheme="PM-KISAN")
    with pytest.raises(InvalidAssistantRequestError, match="Invalid reference_date"):
        svc.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="01-06-2024")


def test_06_07_08_09_cross_scheme_future_superseded_excluded_and_zero_llm_calls():
    evs = [
        _ev("e_cross", scheme="PM Ujjwala Yojana"),
        _ev("e_future", scheme="PM-KISAN", eff="2026-01-01"),
        _ev("e_super", scheme="PM-KISAN", eff="2018-01-01"),
        _ev("e_untrace", scheme="PM-KISAN", source_id="", url=""),
    ]
    svc, llm, _ = _make_service(
        retrieved=evs,
        temporal_map={
            "e_future": TemporalStatus.NOT_YET_EFFECTIVE,
            "e_super": TemporalStatus.SUPERSEDED,
        },
    )
    resp = svc.generate_answer(question="How much assistance is provided?", scheme="PM-KISAN", reference_date="2024-06-01")
    assert resp.generation_status == "INSUFFICIENT_EVIDENCE"
    assert resp.verification_status == "NOT_YET_VERIFIED"
    assert resp.citations == []
    assert llm.generate.call_count == 0
    assert any("future-effective" in w for w in resp.warnings)
    assert any("superseded" in w for w in resp.warnings)
    assert any("cross-scheme" in w for w in resp.warnings)


def test_10_citation_metadata_resolution_and_deduplication():
    svc, _, _ = _make_service(
        retrieved=[
            _ev("e0", source_id="SRC-A", text="Passage A about eligibility."),
            _ev("e1", source_id="SRC-B", text="Passage B about benefit amount."),
        ],
        llm_return={"answer": "Answer grounded in both.", "cited_indices": [1, 0, 1], "limitations": []},
    )
    resp = svc.generate_answer(question="Tell me about benefits.", scheme="PM-KISAN", reference_date="2024-06-01")
    assert [c.index for c in resp.citations] == [1, 0]
    assert [c.source_id for c in resp.citations] == ["SRC-B", "SRC-A"]


def test_11_12_13_14_citation_and_json_validation_failures():
    # Out-of-range
    svc, _, _ = _make_service(llm_return={"answer": "Test", "cited_indices": [5]})
    with pytest.raises(AssistantGenerationError, match="Out-of-range"):
        svc.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")

    # Boolean disguised as int
    svc_b, _, _ = _make_service(llm_return={"answer": "Test", "cited_indices": [True]})
    with pytest.raises(AssistantGenerationError, match="Invalid citation index type"):
        svc_b.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")

    # Missing citations
    svc_m, _, _ = _make_service(llm_return={"answer": "Substantive answer", "cited_indices": []})
    with pytest.raises(AssistantGenerationError, match="without valid 'cited_indices'"):
        svc_m.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")

    # Malformed JSON
    svc_j, _, _ = _make_service(llm_side_effect=LLMResponseParsingError("bad json"))
    with pytest.raises(AssistantGenerationError, match="malformed JSON"):
        svc_j.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")


def test_15_16_timeout_and_unavailability_errors():
    svc_t, _, _ = _make_service(llm_side_effect=LLMTimeoutError("timed out"))
    with pytest.raises(AssistantTimeoutError):
        svc_t.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")

    svc_u, _, _ = _make_service(llm_side_effect=LLMConnectionError("refused"))
    with pytest.raises(AssistantUnavailableError):
        svc_u.generate_answer(question="What is the benefit?", scheme="PM-KISAN", reference_date="2024-06-01")


def test_17_18_19_shared_concurrency_lock_exception_and_cancellation_safety():
    lock = get_inference_lock()
    assert not lock.locked()

    async def _run_checks():
        # Exception releases lock
        with pytest.raises(ValueError):
            await run_serialized_inference(lambda: (_ for _ in ()).throw(ValueError("boom")))
        assert not lock.locked()

        # Cancellation retains lock until underlying sync thread finishes
        started = threading.Event()
        release = threading.Event()

        def slow_sync():
            started.set()
            release.wait(timeout=2.0)
            return "done"

        t = asyncio.create_task(run_serialized_inference(slow_sync))
        await asyncio.sleep(0.05)
        assert started.is_set()
        assert lock.locked()

        # Busy contention raises InferenceBusyError
        with pytest.raises(InferenceBusyError):
            await run_serialized_inference(lambda: "second")

        t.cancel()
        await asyncio.sleep(0.05)
        # Lock MUST still be held because slow_sync hasn't finished yet!
        assert lock.locked()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert not lock.locked()

    asyncio.run(_run_checks())


def test_20_25_api_routes_progress_cleanup_and_429_contention():
    app = create_app()
    svc, _, _ = _make_service()
    app.dependency_overrides[get_assistant_service] = lambda: svc
    client = TestClient(app)

    # Progress cleanup bounded to _MAX_PROGRESS_RECORDS
    assistant_route._asst_progress_store.clear()
    for i in range(120):
        assistant_route._update_assistant_progress(f"req-{i}", active=False, stage="Completed", started_at=time.perf_counter())
    assert len(assistant_route._asst_progress_store) <= assistant_route._MAX_PROGRESS_RECORDS

    # Happy path POST /api/v1/assistant/generate
    r = client.post(
        "/api/v1/assistant/generate",
        json={"question": "What is the PM-KISAN benefit?", "scheme": "PM-KISAN", "reference_date": "2024-06-01", "client_request_id": "cid-1"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verification_status"] == "NOT_YET_VERIFIED"
    assert body["generation_status"] == "COMPLETED"

    # Progress endpoint & health endpoint
    pr = client.get("/api/v1/assistant/progress/cid-1")
    assert pr.status_code == 200
    assert pr.json()["stage"] == "Completed"
    assert client.get("/api/v1/health").status_code == 200

    # Lock contention returns HTTP 429 on /assistant/generate and /verify
    async def _hold_and_check():
        lock = get_inference_lock()
        async with lock:
            r_busy = client.post(
                "/api/v1/assistant/generate",
                json={"question": "What is the PM-KISAN benefit?", "scheme": "PM-KISAN"},
            )
            assert r_busy.status_code == 429

    asyncio.run(_hold_and_check())


def test_23_24_singleton_reuse_and_assistant_config_isolation():
    base = get_verification_service()
    asst = get_assistant_service()
    assert asst.llm_client is base.llm_client
    assert asst.evidence_retriever is base.evidence_retriever
    assert asst.temporal_validator is base.temporal_validator
    assert asst.max_output_tokens == 640
    assert asst.top_k == 5
    # Verify shared VerificationService O0 settings remain untouched
    from verity.config import get_settings
    s = get_settings()
    assert s.evidence.top_n_after_rerank == 3
    assert s.evidence.compact_schema is True


def test_26_http_error_mappings_and_reverse_lock_contention():
    app = create_app()
    client = TestClient(app)

    # 400 on unsupported scheme
    svc_real_val, _, _ = _make_service()
    app.dependency_overrides[get_assistant_service] = lambda: svc_real_val
    r400 = client.post("/api/v1/assistant/generate", json={"question": "What is the benefit?", "scheme": "INVALID"})
    assert r400.status_code == 400

    # 504 on timeout
    svc_to, _, _ = _make_service(llm_side_effect=LLMTimeoutError("timeout"))
    app.dependency_overrides[get_assistant_service] = lambda: svc_to
    r504 = client.post("/api/v1/assistant/generate", json={"question": "What is the benefit?", "scheme": "PM-KISAN"})
    assert r504.status_code == 504

    # 503 on Ollama unavailable
    svc_un, _, _ = _make_service(llm_side_effect=LLMConnectionError("down"))
    app.dependency_overrides[get_assistant_service] = lambda: svc_un
    r503 = client.post("/api/v1/assistant/generate", json={"question": "What is the benefit?", "scheme": "PM-KISAN"})
    assert r503.status_code == 503

    # 502 on citation failure
    svc_bad, _, _ = _make_service(llm_return={"answer": "Ungrounded", "cited_indices": [99]})
    app.dependency_overrides[get_assistant_service] = lambda: svc_bad
    r502 = client.post("/api/v1/assistant/generate", json={"question": "What is the benefit?", "scheme": "PM-KISAN"})
    assert r502.status_code == 502

    # Verify /api/v1/verify also returns 429 when shared lock is held
    async def _check_verify_429():
        lock = get_inference_lock()
        async with lock:
            r429 = client.post("/api/v1/verify", json={"answer": "PM-KISAN provides Rs. 6,000 per year."})
            assert r429.status_code == 429

    asyncio.run(_check_verify_429())
