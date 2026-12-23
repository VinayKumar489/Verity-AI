from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from verity.services.assistant_service import (
    AssistantGenerationError,
    AssistantService,
    InvalidAssistantRequestError,
    KeyFact,
    StructuredAnswer,
    StructuredBullet,
    StructuredSection,
    build_adaptive_answer_plan,
    detect_question_intent,
    detect_question_intents,
    render_structured_answer_markdown,
)


def _ev(
    chunk_id: str,
    text: str,
    *,
    source_id: str = "PMK_2020_GUIDELINES",
    scheme: str = "PM-KISAN",
    sim: float = 0.88,
    chunk_index: int | None = None,
    temporal_status: str = "VALID_AT_REFERENCE_DATE",
    authority_tier: int = 1,
):
    return SimpleNamespace(
        chunk_id=chunk_id,
        doc_id=source_id,
        source_id=source_id,
        doc_title=f"{source_id} Official Doc",
        source_file=f"{source_id}.pdf",
        evidence_text=text,
        source_url=f"https://example.gov.in/{source_id}",
        authority_tier=authority_tier,
        published_date="2020-03-29",
        effective_date="2020-03-29",
        version_label="v1",
        temporal_status=temporal_status,
        scheme=scheme,
        similarity_score=sim,
        chunk_index=chunk_index,
    )


def _make_service(hits=None, all_chunks=None, temporal_map=None) -> AssistantService:
    mock_ollama = MagicMock()
    mock_ollama.model = "qwen3:4b-instruct-2507-q4_K_M"
    mock_ollama.last_usage = None

    mock_retriever = MagicMock()
    mock_retriever.retrieve_evidence.return_value = hits if hits is not None else []
    if all_chunks is not None:
        mock_retriever.vector_store = SimpleNamespace(_chunks=all_chunks)

    def _validate_fn(*, evidence, reference_date):
        stat = (temporal_map or {}).get(evidence.chunk_id, getattr(evidence, "temporal_status", "VALID_AT_REFERENCE_DATE"))
        return SimpleNamespace(temporal_status=SimpleNamespace(value=stat))

    mock_temporal = MagicMock()
    mock_temporal.validate.side_effect = _validate_fn

    mock_rel = MagicMock()
    mock_rel.assess.return_value = SimpleNamespace(authority_tier=1)

    return AssistantService(
        evidence_retriever=mock_retriever,
        temporal_validator=mock_temporal,
        source_reliability_assessor=mock_rel,
        llm_client=mock_ollama,
    )


def test_multi_intent_detection_and_adaptive_plan():
    intents = detect_question_intents("Who is eligible for PM-KISAN, what are the exclusions, and what documents are needed?")
    assert "eligibility" in intents
    assert "exclusions" in intents
    assert "documentation" in intents

    plan_comp = build_adaptive_answer_plan(
        "Who is eligible to receive benefits under the PM-KISAN scheme?",
        "PM-KISAN",
        detect_question_intents("Who is eligible to receive benefits under the PM-KISAN scheme?"),
    )
    assert plan_comp["is_concise_factual"] is False
    assert "exclusion_criteria" in plan_comp["planned_subtopics"]
    assert len(plan_comp["retrieval_subqueries"]) <= 2

    plan_concise = build_adaptive_answer_plan(
        "How much financial assistance is provided annually under PM-KISAN?",
        "PM-KISAN",
        detect_question_intents("How much financial assistance is provided annually under PM-KISAN?"),
    )
    assert plan_concise["is_concise_factual"] is True
    assert detect_question_intent("How much financial assistance is provided annually under PM-KISAN?") == "benefits"

    oos = detect_question_intents("Check my personal bank balance and Aadhaar number of beneficiary")
    assert "out_of_scope" in oos


def test_subtopic_diversity_selects_exclusions_and_family_definition():
    hits = [
        _ev("c1", "PM-KISAN overview introduction passage.", source_id="PMK_CABINET_2026", sim=0.95),
        _ev("c2", "PM-KISAN portal home generic notice.", source_id="PMK_HOME", sim=0.93),
        _ev("c3", "Definition: a landholder farmer family means husband, wife and minor children.", source_id="PMK_2020_GUIDELINES", sim=0.87),
        _ev("c4", "Exclusion criteria: holders of constitutional posts, income tax payers, institutional landholders are ineligible.", source_id="PMK_2020_GUIDELINES", sim=0.86),
        _ev("c5", "Benefits: Rs. 6,000 per year in three equal instalments of Rs. 2,000.", source_id="PMK_CABINET_2019", sim=0.89),
        _ev("c6", "Another generic intro chunk.", source_id="PMK_CABINET_2026", sim=0.92),
        _ev("c7", "Third generic intro chunk.", source_id="PMK_CABINET_2026", sim=0.91),
        _ev("c8", "Exception: benefits temporarily withheld pending physical verification.", source_id="PMK_HOME", sim=0.88),
    ]
    svc = _make_service(hits=hits)
    fake_gemini = MagicMock()
    fake_gemini.last_usage = {"input_tokens": 200, "output_tokens": 80, "cache_hit": False}
    fake_gemini.generate.return_value = {
        "status": "ANSWERED",
        "direct_answer": "Landholding farmer families are eligible subject to statutory exclusions.",
        "sections": [
            {
                "heading": "Eligibility & Family Definition",
                "paragraphs": [],
                "bullets": [{"text": "Family means husband, wife and minor children.", "cited_indices": [0]}],
                "cited_indices": [0],
            }
        ],
        "key_facts": [{"label": "Annual Benefit", "value": "Rs. 6,000", "cited_indices": [1]}],
        "evidence_limitations": ["State land-record procedures vary."],
        "cited_indices": [0, 1],
    }

    with patch.object(svc, "_get_provider_client", return_value=fake_gemini):
        resp = svc.generate_answer(
            question="Who is eligible to receive benefits under the PM-KISAN scheme?",
            scheme="PM-KISAN",
            reference_date="2026-12-21",
            provider="gemini",
        )

    assert resp.generation_status == "COMPLETED"
    assert resp.verification_status == "NOT_YET_VERIFIED"
    assert resp.structured_answer is not None
    assert "### Eligibility & Family Definition" in resp.generated_answer
    assert "State land-record procedures vary." in resp.warnings
    assert len(resp.citations) == 2


def test_neighboring_chunk_boundary_expansion():
    all_chunks = [
        {
            "chunk_index": 0,
            "text": "The Central Government has launched PM-KISAN for all",
            "metadata": {"source_id": "PMK_2020_GUIDELINES", "scheme": "PM-KISAN", "chunk_index": 0},
        },
        {
            "chunk_index": 1,
            "text": "landholding farmer families having cultivable land.",
            "metadata": {"source_id": "PMK_2020_GUIDELINES", "scheme": "PM-KISAN", "chunk_index": 1},
        },
        {
            "chunk_index": 2,
            "text": "Under the scheme Rs. 6,000 per year is provided.",
            "metadata": {"source_id": "PMK_2020_GUIDELINES", "scheme": "PM-KISAN", "chunk_index": 2},
        },
    ]
    hit = _ev("c_mid", "landholding farmer families having cultivable land", chunk_index=1)
    svc = _make_service(hits=[hit], all_chunks=all_chunks)
    eligible = [(hit, "VALID_AT_REFERENCE_DATE", 1)]
    expanded = svc._expand_truncated_boundaries(eligible, "PM-KISAN", "2024-06-01")
    text = expanded[0][0].evidence_text
    assert "Central Government has launched" in text
    assert "Rs. 6,000 per year" in text


def test_cross_scheme_and_temporal_filtering_preserved():
    hits = [
        _ev("wrong_scheme", "PM-JAY provides Rs. 5 lakh.", source_id="PMJAY_1", scheme="Ayushman Bharat PM-JAY"),
        _ev("future_chunk", "Future amendment.", source_id="PMK_FUTURE", scheme="PM-KISAN", temporal_status="NOT_YET_EFFECTIVE"),
    ]
    svc = _make_service(hits=hits)
    resp = svc.generate_answer(
        question="Who is eligible under PM-KISAN?",
        scheme="PM-KISAN",
        reference_date="2024-06-01",
        provider="gemini",
    )
    assert resp.generation_status == "INSUFFICIENT_EVIDENCE"
    assert any("cross-scheme" in w for w in resp.warnings)
    assert any("future-effective" in w for w in resp.warnings)


def test_fabricated_or_out_of_range_citation_index_rejected():
    hits = [_ev("c1", "PM-KISAN gives Rs. 6,000 per year.")]
    svc = _make_service(hits=hits)
    fake_gemini = MagicMock()
    fake_gemini.last_usage = None
    fake_gemini.generate.return_value = {
        "status": "ANSWERED",
        "direct_answer": "Rs. 6,000 per year.",
        "sections": [],
        "key_facts": [],
        "evidence_limitations": [],
        "cited_indices": [9],
    }

    with patch.object(svc, "_get_provider_client", return_value=fake_gemini):
        with pytest.raises(AssistantGenerationError, match="Out-of-range"):
            svc.generate_answer(
                question="How much assistance is provided under PM-KISAN?",
                scheme="PM-KISAN",
                reference_date="2024-06-01",
                provider="gemini",
            )


def test_structured_markdown_rendering_and_handoff_compatibility():
    sa = StructuredAnswer(
        status="ANSWERED",
        direct_answer="PM-KISAN provides Rs. 6,000 per year.",
        sections=[
            StructuredSection(
                heading="Payment Schedule",
                paragraphs=["Transferred via Direct Benefit Transfer."],
                bullets=[StructuredBullet(text="Three equal instalments of Rs. 2,000.", cited_indices=[0])],
                cited_indices=[0],
            )
        ],
        key_facts=[KeyFact(label="Annual Amount", value="Rs. 6,000", cited_indices=[0])],
        evidence_limitations=[],
        cited_indices=[0],
    )
    md = render_structured_answer_markdown(sa)
    assert "PM-KISAN provides Rs. 6,000 per year." in md
    assert "### Payment Schedule" in md
    assert "- Three equal instalments of Rs. 2,000." in md


def test_pii_still_blocked_before_gemini():
    svc = _make_service(hits=[_ev("c1", "PM-KISAN text")])
    with pytest.raises(InvalidAssistantRequestError, match="sensitive personal"):
        svc.generate_answer(
            question="Check Aadhaar 1234 5678 9012 for PM-KISAN",
            scheme="PM-KISAN",
            provider="gemini",
        )
