"""
tests/test_retriever.py
~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive test suite for C3 – Evidence Retrieval Module.

Uses mock embedding models and synthetic vector store fixtures to ensure
100% offline, deterministic, and fast unit testing.

Coverage:
1.  Successful evidence retrieval
2.  Empty vector store results (returns [])
3.  Query embedding invocation check
4.  FAISS search invocation check
5.  Correct top_k limits
6.  Similarity ordering (descending score order)
7.  Claim ID preservation in results
8.  Chunk ID preservation in results
9.  Source metadata preservation (scheme, dates, url, etc.)
10. Page reference preservation (start_page, end_page)
11. Scheme filtering
12. Authority-tier filtering
13. Version filtering
14. Empty or whitespace claim handling (raises ValueError)
15. Invalid top_k handling (non-positive raises ValueError)
16. Batch retrieval execution
17. Input order preservation across batch retrieval
18. No cross-claim mixing (claim_id matches strictly)
19. Original claim object immutability
20. Error handling from embedding model failure
21. Error handling from vector store failure
22. Package-level exports from verity.retrieval
23. Regression checks for B1-B6 and C1-C2 exports
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pytest

from verity.claims import ExtractedClaim
from verity.retrieval import (
    EvidenceFilter,
    EvidenceResult,
    EvidenceRetriever,
    RetrievalQueryBuilder,
    VectorSearchResult,
    VectorStore,
    retrieve_evidence,
    retrieve_evidence_batch,
)


# ── Mocks & Synthetic Fixtures ────────────────────────────────────────────────

class MockEmbedder:
    """Mock embedder recording calls and returning deterministic vectors."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.calls: list[str] = []

    def embed_query(self, query: str) -> np.ndarray:
        self.calls.append(query)
        v = np.zeros(self.dim, dtype=np.float32)
        v[0] = 1.0
        return v


def _make_extracted_claim(claim_id: str, text: str) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_text=text,
        claim_index=0,
        original_answer=text,
        source_answer_id="ans-test",
    )


def _make_vector_search_result(
    chunk_id: str,
    text: str,
    score: float,
    scheme: str = "PM-KISAN",
    authority_tier: int = 1,
    version_label: str = "v1.0",
    start_page: int = 1,
    end_page: int = 1,
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source_file="data/raw/doc.pdf",
        file_type="pdf",
        start_page=start_page,
        end_page=end_page,
        chunk_index=0,
        metadata={
            "source_id": f"SRC-{chunk_id}",
            "scheme": scheme,
            "doc_title": f"Official Guidelines {scheme}",
            "source_url": "https://gov.in/doc.pdf",
            "published_date": "2020-02-01",
            "effective_date": "2020-02-01",
            "version_label": version_label,
            "authority_tier": authority_tier,
        },
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBasicEvidenceRetrieval:
    def test_successful_evidence_retrieval(self):
        """Test 1: Successful retrieval maps search results into EvidenceResults."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        match1 = _make_vector_search_result("c1", "Passage text 1", score=0.92)
        match2 = _make_vector_search_result("c2", "Passage text 2", score=0.85)

        # Mock search method of vector store
        mock_vs.search = lambda q, top_k=5: [match1, match2][:top_k]  # type: ignore[method-assign]
        mock_vs._chunks = [None, None]  # mock size > 0

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        claim = _make_extracted_claim("claim-001", "Farmers receive ₹6,000 annually.")

        results = retriever.retrieve_evidence(claim, top_k=2)

        assert len(results) == 2
        assert isinstance(results[0], EvidenceResult)
        assert results[0].claim_id == "claim-001"
        assert results[0].chunk_id == "c1"
        assert results[0].evidence_text == "Passage text 1"
        assert results[0].similarity_score == 0.92
        assert results[0].evidence_id == "ev-claim-001-c1"

    def test_empty_vector_store_results(self):
        """Test 2: Empty vector store returns empty list without error."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)  # size == 0

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        claim = _make_extracted_claim("c1", "Some claim")

        results = retriever.retrieve_evidence(claim)
        assert results == []

    def test_query_embedding_invocation(self):
        """Test 3: Query text is routed to embedder."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)
        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)

        claim = _make_extracted_claim("c1", "Cut-off date is Feb 1 2019.")
        retriever.retrieve_evidence(claim, scheme="PM-KISAN")

        assert len(embedder.calls) == 1
        assert "PM-KISAN: Cut-off date is Feb 1 2019." == embedder.calls[0]

    def test_faiss_search_invocation_and_top_k(self):
        """Test 4 & 5: FAISS search receives generated vector with top_k."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        search_calls: list[tuple[np.ndarray, int]] = []

        def fake_search(q, top_k=5):
            search_calls.append((q, top_k))
            return [_make_vector_search_result(f"chunk-{i}", f"T{i}", 0.9 - i * 0.1) for i in range(top_k)]

        mock_vs.search = fake_search  # type: ignore[method-assign]
        mock_vs._chunks = [None] * 10  # size=10

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        claim = _make_extracted_claim("c1", "Claim text")

        results = retriever.retrieve_evidence(claim, top_k=3)
        assert len(results) == 3
        assert len(search_calls) == 1
        assert search_calls[0][1] == 3

    def test_similarity_ordering(self):
        """Test 6: Results maintain descending similarity score order."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        matches = [
            _make_vector_search_result("c1", "T1", score=0.95),
            _make_vector_search_result("c2", "T2", score=0.88),
            _make_vector_search_result("c3", "T3", score=0.72),
        ]
        mock_vs.search = lambda q, top_k=5: matches[:top_k]  # type: ignore[method-assign]
        mock_vs._chunks = [None] * 3

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        results = retriever.retrieve_evidence(_make_extracted_claim("c", "Text"), top_k=3)

        scores = [r.similarity_score for r in results]
        assert scores == [0.95, 0.88, 0.72]
        assert scores == sorted(scores, reverse=True)


class TestProvenancePreservation:
    def test_claim_and_chunk_ids_preserved(self):
        """Test 7 & 8: EvidenceResult links claim_id and chunk_id."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)
        mock_vs.search = lambda q, top_k=5: [_make_vector_search_result("doc-chunk-88", "Text", 0.9)]  # type: ignore[method-assign]
        mock_vs._chunks = [None]

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        (res,) = retriever.retrieve_evidence(_make_extracted_claim("my-claim-42", "Query text"))

        assert res.claim_id == "my-claim-42"
        assert res.chunk_id == "doc-chunk-88"
        assert res.evidence_id == "ev-my-claim-42-doc-chunk-88"

    def test_source_metadata_preserved(self):
        """Test 9: Document title, published dates, authority tier, and URL preserved."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)
        mock_vs.search = lambda q, top_k=5: [_make_vector_search_result("c1", "Text", 0.9, scheme="PM-KISAN", authority_tier=1)]  # type: ignore[method-assign]
        mock_vs._chunks = [None]

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        (res,) = retriever.retrieve_evidence(_make_extracted_claim("c", "Text"))

        assert res.scheme == "PM-KISAN"
        assert res.authority_tier == 1
        assert res.published_date == "2020-02-01"
        assert res.source_url == "https://gov.in/doc.pdf"
        assert res.doc_title == "Official Guidelines PM-KISAN"

    def test_page_reference_preservation(self):
        """Test 10: start_page and end_page are preserved."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)
        mock_vs.search = lambda q, top_k=5: [_make_vector_search_result("c1", "Text", 0.9, start_page=4, end_page=5)]  # type: ignore[method-assign]
        mock_vs._chunks = [None]

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        (res,) = retriever.retrieve_evidence(_make_extracted_claim("c", "Text"))

        assert res.start_page == 4
        assert res.end_page == 5


class TestFiltering:
    def test_scheme_filtering(self):
        """Test 11: Scheme filter keeps only matching scheme documents."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        matches = [
            _make_vector_search_result("c1", "PMK text", 0.95, scheme="PM-KISAN"),
            _make_vector_search_result("c2", "PMAY text", 0.90, scheme="PMAY-G"),
            _make_vector_search_result("c3", "PMK text 2", 0.85, scheme="PM-KISAN"),
        ]
        mock_vs.search = lambda q, top_k=5: matches  # type: ignore[method-assign]
        mock_vs._chunks = [None] * 3

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        results = retriever.retrieve_evidence(
            _make_extracted_claim("c", "Text"),
            filters=EvidenceFilter(scheme="PM-KISAN"),
            top_k=5,
        )

        assert len(results) == 2
        assert all(r.scheme == "PM-KISAN" for r in results)

    def test_authority_tier_filtering(self):
        """Test 12: Authority tier filter filters by exact tier."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        matches = [
            _make_vector_search_result("c1", "Tier 1 text", 0.95, authority_tier=1),
            _make_vector_search_result("c2", "Tier 2 text", 0.90, authority_tier=2),
        ]
        mock_vs.search = lambda q, top_k=5: matches  # type: ignore[method-assign]
        mock_vs._chunks = [None] * 2

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        results = retriever.retrieve_evidence(
            _make_extracted_claim("c", "Text"),
            filters={"authority_tier": 1},
        )
        assert len(results) == 1
        assert results[0].authority_tier == 1

    def test_version_filtering(self):
        """Test 13: Version label filtering."""
        embedder = MockEmbedder(dim=4)
        mock_vs = VectorStore(dimension=4)

        matches = [
            _make_vector_search_result("c1", "v1.0 text", 0.95, version_label="v1.0"),
            _make_vector_search_result("c2", "v2.0 text", 0.90, version_label="v2.0"),
        ]
        mock_vs.search = lambda q, top_k=5: matches  # type: ignore[method-assign]
        mock_vs._chunks = [None] * 2

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        results = retriever.retrieve_evidence(
            _make_extracted_claim("c", "Text"),
            filters=EvidenceFilter(version_label="v2.0"),
        )
        assert len(results) == 1
        assert results[0].version_label == "v2.0"


class TestValidationAndErrorHandling:
    def test_empty_claim_raises_value_error(self):
        """Test 14: Empty or whitespace claim raises ValueError."""
        retriever = EvidenceRetriever(vector_store=VectorStore(dimension=4), embedder=MockEmbedder(4))
        with pytest.raises(ValueError, match="cannot be empty"):
            retriever.retrieve_evidence(_make_extracted_claim("c", ""))
        with pytest.raises(ValueError, match="cannot be empty"):
            retriever.retrieve_evidence("   ")

    def test_invalid_top_k_raises_value_error(self):
        """Test 15: Non-positive top_k raises ValueError."""
        retriever = EvidenceRetriever(vector_store=VectorStore(dimension=4), embedder=MockEmbedder(4))
        claim = _make_extracted_claim("c", "Valid claim")
        with pytest.raises(ValueError, match="positive integer"):
            retriever.retrieve_evidence(claim, top_k=0)
        with pytest.raises(ValueError, match="positive integer"):
            retriever.retrieve_evidence(claim, top_k=-2)

    def test_error_handling_from_embedding_model(self):
        """Test 20: Embedder failures propagate cleanly."""
        bad_embedder = MockEmbedder(4)
        bad_embedder.embed_query = lambda q: (_ for _ in ()).throw(RuntimeError("Embedding model crashed"))  # type: ignore[method-assign]

        retriever = EvidenceRetriever(vector_store=VectorStore(dimension=4), embedder=bad_embedder)
        with pytest.raises(RuntimeError, match="Embedding model crashed"):
            retriever.retrieve_evidence(_make_extracted_claim("c", "Claim text"))

    def test_error_handling_from_vector_store(self):
        """Test 21: VectorStore failures propagate cleanly."""
        embedder = MockEmbedder(4)
        bad_vs = VectorStore(dimension=4)
        bad_vs._chunks = [None]
        bad_vs.search = lambda q, top_k=5: (_ for _ in ()).throw(RuntimeError("FAISS corrupt"))  # type: ignore[method-assign]

        retriever = EvidenceRetriever(vector_store=bad_vs, embedder=embedder)
        with pytest.raises(RuntimeError, match="FAISS corrupt"):
            retriever.retrieve_evidence(_make_extracted_claim("c", "Claim text"))


class TestBatchRetrieval:
    def test_batch_retrieval_and_order_preservation(self):
        """Test 16 & 17: Batch retrieval preserves input order and maps by claim ID."""
        embedder = MockEmbedder(4)
        mock_vs = VectorStore(4)
        mock_vs.search = lambda q, top_k=5: [_make_vector_search_result("chunk-1", "Passage", 0.9)]  # type: ignore[method-assign]
        mock_vs._chunks = [None]

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        claims = [
            _make_extracted_claim("claim-A", "Text A"),
            _make_extracted_claim("claim-B", "Text B"),
            _make_extracted_claim("claim-C", "Text C"),
        ]

        batch_results = retriever.retrieve_evidence_batch(claims, top_k=1)

        assert list(batch_results.keys()) == ["claim-A", "claim-B", "claim-C"]
        assert len(batch_results["claim-A"]) == 1
        assert len(batch_results["claim-B"]) == 1
        assert len(batch_results["claim-C"]) == 1

    def test_no_cross_claim_mixing(self):
        """Test 18: Each EvidenceResult has claim_id strictly matching its parent."""
        embedder = MockEmbedder(4)
        mock_vs = VectorStore(4)
        mock_vs.search = lambda q, top_k=5: [_make_vector_search_result("c", "Text", 0.9)]  # type: ignore[method-assign]
        mock_vs._chunks = [None]

        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)
        claims = [
            _make_extracted_claim("c1", "Text 1"),
            _make_extracted_claim("c2", "Text 2"),
        ]
        batch = retriever.retrieve_evidence_batch(claims)

        assert all(ev.claim_id == "c1" for ev in batch["c1"])
        assert all(ev.claim_id == "c2" for ev in batch["c2"])

    def test_original_claim_immutability(self):
        """Test 19: Input claim objects remain unchanged."""
        embedder = MockEmbedder(4)
        mock_vs = VectorStore(4)
        retriever = EvidenceRetriever(vector_store=mock_vs, embedder=embedder)

        claim = _make_extracted_claim("c-immut", "Immutable claim")
        retriever.retrieve_evidence(claim)
        assert claim.claim_id == "c-immut"
        assert claim.claim_text == "Immutable claim"


class TestExportsAndRegressions:
    def test_package_exports_c3(self):
        """Test 22a: C3 symbols exported from verity.retrieval."""
        from verity.retrieval import (
            EvidenceResult,
            EvidenceFilter,
            RetrievalQueryBuilder,
            EvidenceRetriever,
            retrieve_evidence,
            retrieve_evidence_batch,
            get_evidence_retriever,
        )
        assert EvidenceResult is not None
        assert EvidenceRetriever is not None
        assert retrieve_evidence is not None

    def test_regressions_b1_b6_and_c1_c2(self):
        """Test 22b: Previous modules B1-B6 and C1-C2 exports intact."""
        from verity.ingestion import (
            load_document,
            clean_document,
            chunk_document,
            load_sources_csv,
            embed_chunks,
        )
        from verity.retrieval import VectorStore
        from verity.claims import extract_claims, classify_claim

        assert load_document is not None
        assert clean_document is not None
        assert chunk_document is not None
        assert load_sources_csv is not None
        assert embed_chunks is not None
        assert VectorStore is not None
        assert extract_claims is not None
        assert classify_claim is not None


class TestQueryBuilderEnhancements:
    def test_query_builder_scheme_typo_normalization(self):
        """Hyphenated or spaced scheme acronyms are normalized in retrieval queries."""
        from verity.retrieval.retriever import RetrievalQueryBuilder
        builder = RetrievalQueryBuilder()
        q = builder.build("The installments of the PM-KIS-AN scheme are paid every four months.")
        assert "PM-KISAN" in q
        assert "PM-KIS-AN" not in q

    def test_query_builder_periodicity_expansion(self):
        """Periodicity phrases ('every four months') are expanded to enrich dense embeddings."""
        from verity.retrieval.retriever import RetrievalQueryBuilder
        builder = RetrievalQueryBuilder()
        q = builder.build("PM-KISAN payments are disbursed every four months.")
        assert "three equal installments every 4 months" in q

    def test_query_builder_structural_verticals_expansion(self):
        """Structural mission vertical claims are expanded to enrich dense embeddings."""
        from verity.retrieval.retriever import RetrievalQueryBuilder
        builder = RetrievalQueryBuilder()
        q = builder.build("The mission consists of four distinct verticals.")
        assert "four verticals: In-situ Slum Redevelopment" in q


class TestTemporalAwareRetrievalAndSelection:
    """Step 9.2.9.9 Unit Tests: Reference-date-aware candidate selection and evidence integrity."""

    def test_historical_document_not_displaced_by_future_document_with_higher_similarity(self):
        """A historically applicable document is not displaced solely because a future document has higher similarity."""
        from verity.retrieval.retriever import EvidenceRetriever
        from verity.retrieval.vector_store import VectorSearchResult

        raw_matches = [
            VectorSearchResult(
                chunk_id="chunk-future-1",
                text="Future 2026 continuation",
                score=0.95,
                source_file="future.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_FUTURE", "effective_date": "2026-04-01"},
            ),
            VectorSearchResult(
                chunk_id="chunk-hist-1",
                text="Historical 2020 guidelines",
                score=0.85,
                source_file="hist.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_HIST", "effective_date": "2020-03-29"},
            ),
        ]

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=raw_matches,
            reference_date="2024-01-01",
            top_k=1,
        )

        assert len(selected) == 1
        assert selected[0].chunk_id == "chunk-hist-1"
        assert selected[0].score == 0.85  # Original score preserved verbatim

    def test_future_effective_document_retained_as_context_when_slots_remain(self):
        """Relevant future documents remain available as contextual evidence when slots remain."""
        from verity.retrieval.retriever import EvidenceRetriever
        from verity.retrieval.vector_store import VectorSearchResult

        raw_matches = [
            VectorSearchResult(
                chunk_id="chunk-future-1",
                text="Future 2026 continuation",
                score=0.92,
                source_file="future.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_FUTURE", "effective_date": "2026-04-01"},
            ),
            VectorSearchResult(
                chunk_id="chunk-hist-1",
                text="Historical 2020 guidelines",
                score=0.88,
                source_file="hist.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_HIST", "effective_date": "2020-03-29"},
            ),
        ]

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=raw_matches,
            reference_date="2024-01-01",
            top_k=2,
        )

        assert len(selected) == 2
        assert selected[0].chunk_id == "chunk-hist-1"
        assert selected[1].chunk_id == "chunk-future-1"

    def test_source_diversity_prevents_single_document_monopoly(self):
        """Passages from distinct sources are selected before a single source fills all slots."""
        from verity.retrieval.retriever import EvidenceRetriever
        from verity.retrieval.vector_store import VectorSearchResult

        raw_matches = [
            VectorSearchResult(
                chunk_id=f"chunk-srcA-{i}",
                text=f"Source A chunk {i}",
                score=0.90 - i * 0.01,
                source_file="a.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=i,
                metadata={"source_id": "SRC_A", "effective_date": "2020-01-01"},
            )
            for i in range(5)
        ] + [
            VectorSearchResult(
                chunk_id="chunk-srcB-0",
                text="Source B chunk 0",
                score=0.85,
                source_file="b.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_B", "effective_date": "2020-01-01"},
            )
        ]

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=raw_matches,
            reference_date="2024-01-01",
            top_k=3,
            max_per_source=1,
        )

        assert len(selected) == 3
        sids = [s.metadata["source_id"] for s in selected]
        assert "SRC_A" in sids
        assert "SRC_B" in sids

    def test_original_scores_and_provenance_strictly_preserved(self):
        """Original cosine scores and metadata dictionaries are strictly unaltered."""
        from verity.retrieval.retriever import EvidenceRetriever
        from verity.retrieval.vector_store import VectorSearchResult

        orig = VectorSearchResult(
            chunk_id="chunk-exact",
            text="Exact passage text",
            score=0.7654321,
            source_file="exact.pdf",
            file_type="pdf",
            start_page=12,
            end_page=14,
            chunk_index=3,
            metadata={"source_id": "SRC_EXACT", "effective_date": "2021-06-01", "authority_tier": 1},
        )

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=[orig],
            reference_date="2022-01-01",
            top_k=1,
        )

        assert len(selected) == 1
        res = selected[0]
        assert res.score == 0.7654321
        assert res.start_page == 12
        assert res.end_page == 14
        assert res.metadata["authority_tier"] == 1

    def test_scheme_isolation_prioritizes_same_scheme_over_cross_scheme(self):
        """Cross-scheme chunks are not selected over same-scheme chunks even when diversifying sources."""
        from verity.retrieval.retriever import EvidenceRetriever
        from verity.retrieval.vector_store import VectorSearchResult

        raw_matches = [
            VectorSearchResult(
                chunk_id="chunk-pmjay-1",
                text="AB PM-JAY senior citizen expansion chunk 1",
                score=0.93,
                source_file="pmjay.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_PMJAY", "scheme": "Ayushman Bharat PM-JAY", "effective_date": "2024-09-11"},
            ),
            VectorSearchResult(
                chunk_id="chunk-pmjay-2",
                text="AB PM-JAY senior citizen expansion chunk 2",
                score=0.91,
                source_file="pmjay.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=1,
                metadata={"source_id": "SRC_PMJAY", "scheme": "Ayushman Bharat PM-JAY", "effective_date": "2024-09-11"},
            ),
            VectorSearchResult(
                chunk_id="chunk-pmk-1",
                text="PM-KISAN farmers assistance chunk",
                score=0.88,
                source_file="pmk.pdf",
                file_type="pdf",
                start_page=1,
                end_page=1,
                chunk_index=0,
                metadata={"source_id": "SRC_PMK", "scheme": "PM-KISAN", "effective_date": "2019-05-31"},
            ),
        ]

        selected = EvidenceRetriever._select_reference_date_aware(
            raw_matches=raw_matches,
            reference_date="2024-10-01",
            top_k=2,
            scheme="Ayushman Bharat PM-JAY",
            max_per_source=1,
        )

        assert len(selected) == 2
        # Both selected chunks must belong to Ayushman Bharat PM-JAY (relaxing source limit within scheme)
        assert all(s.metadata["scheme"] == "Ayushman Bharat PM-JAY" for s in selected)
        assert selected[0].chunk_id == "chunk-pmjay-1"
        assert selected[1].chunk_id == "chunk-pmjay-2"
