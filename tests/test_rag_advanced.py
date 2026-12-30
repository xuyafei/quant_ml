"""Offline regression tests. Use real FAISS and jieba, no model downloads."""

import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from examples.day45_adaptive_weights import route
from examples.day45_time_audit import audit_retrieval
from scripts.run_advanced_rag import AS_OF, build_demo_documents
from src.llm.embedding import EmbeddingConfig, TextEmbedder
from src.llm.rag import FinancialRAGEngine
from src.llm.vector_store import SearchFilters
from src.rag_advanced.chunking import SlidingWindowChunker
from src.rag_advanced.metrics import evaluate_ranking, mean_metrics
from src.rag_advanced.ranking import BM25Retriever, reciprocal_rank_fusion, tokenize
from src.rag_advanced.retriever import AdvancedRetriever, RetrievalConfig

DOCS = build_demo_documents()
CURRENT = SearchFilters(
    stock_codes=("DEMO045",), as_of=datetime.fromisoformat(AS_OF)
)


class FakeModel:
    max_seq_length = 512

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        # Force the unavailable half-year report to be the closest match.
        return np.array([
            [1.0, 0.0] if "半年报" in t or t.startswith("为这个") else [0.6, 0.8]
            for t in texts
        ], dtype=np.float32)


class Reverse:
    def score(self, query, hits):
        return list(range(len(hits)))


def build(docs=DOCS, ranker=None, **options) -> AdvancedRetriever:
    encoder = TextEmbedder(EmbeddingConfig(), model=FakeModel())
    return AdvancedRetriever(docs, encoder, ranker, config=RetrievalConfig(**options))


def test_chunk_overlap():
    doc = replace(DOCS[0], content="甲乙丙丁戊己庚")
    chunks = SlidingWindowChunker(4, 2).split([doc])
    assert [(c.start, c.end) for c in chunks] == [(0, 4), (2, 6), (4, 7)]
    for c in chunks:
        assert c.row.content == doc.content[c.start:c.end]
        assert c.row.available_at == doc.available_at


@pytest.mark.parametrize("length,count", [(1, 1), (500, 1), (501, 2), (900, 2)])
def test_chunk_boundaries(length, count):
    doc = replace(DOCS[0], content="字" * length)
    assert len(SlidingWindowChunker().split([doc])) == count


@pytest.mark.parametrize("size,overlap", [(0, 0), (2, -1), (2, 2)])
def test_invalid_window(size, overlap):
    with pytest.raises(ValueError):
        SlidingWindowChunker(size, overlap)


def test_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        build(DOCS + DOCS)


def test_empty_corpus():
    with pytest.raises(ValueError):
        build([])


def test_tokenize():
    assert tokenize("600519.SH 2025Q3 ROE 1.25") == [
        "600519.sh", "2025q3", "roe", "1.25"
    ]


def test_filter_before_top_k():
    engine = build(dense_top_k=1)
    assert engine.search("半年报").dense_hits[0].chunk_id == "D006:0"
    result = engine.search("半年报", filters=CURRENT)
    assert len(result.dense_hits) == 1
    for stage in vars(result).values():
        assert all(h.chunk_id != "D006:0" for h in stage)
        assert all(h.document.stock_code == "DEMO045" for h in stage)


def test_future_does_not_change_idf_or_ranking():
    old = [d for d in DOCS if d.document_id != "D006"]
    query = "原材料成本下降"
    expected = build(old).search(query, filters=CURRENT).sparse_hits
    assert expected
    assert build(DOCS).search(query, filters=CURRENT).sparse_hits == expected


def test_time_boundary():
    at = datetime.fromisoformat("2026-03-20T10:05:00+00:00")
    engine = build()
    assert engine.search("回购", filters=replace(CURRENT, as_of=at)).final_hits
    before = replace(CURRENT, as_of=at.replace(minute=4))
    assert not engine.search("回购", filters=before).final_hits


def test_day42_and_type_filters():
    filters = SearchFilters(stock_codes=("DEMO005",), document_types=("announcement",))
    docs = build().retrieve("回购", top_k=2, filters=filters)
    assert [d.document_id for d in docs] == ["DOC005:0"]
    assert not build().retrieve("回购", top_k=2,
                                filters=replace(filters, document_types=("news",)))


def test_naive_timestamp():
    with pytest.raises(ValueError):
        SearchFilters(as_of=datetime(2026, 1, 1))


def test_bm25_no_match():
    assert not build().search("ZXY999", filters=CURRENT).sparse_hits
    with pytest.raises(ValueError):
        BM25Retriever([], b=1.5)


def test_rrf_math_and_duplicate():
    a, b, c, d = build().search("回购").dense_hits[:4]
    hits = reciprocal_rank_fusion([[a, b, c], [c, a, d, d]])
    assert [h.chunk_id for h in hits] == [h.chunk_id for h in (a, c, b, d)]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert hits[-1].score == pytest.approx(1 / 63)


def test_weight_zero():
    r = build(dense_weight=0).search("ZXY999")
    assert r.dense_hits and not r.final_hits


@pytest.mark.parametrize("weights", [[1], [0, 0], [1, -1], [1, float("nan")]])
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[], []], weights=weights)


def test_rerank_bounded_by_candidates():
    result = build(ranker=Reverse(), candidate_top_k=4).search("回购")
    assert result.final_hits[0].chunk_id == result.fused_hits[-1].chunk_id
    assert len(result.final_hits) == 3
    assert result.final_hits[0].score == 3
    assert result.final_hits[0].document.score <= 1


@pytest.mark.parametrize("bad", [[], [float("inf")]])
def test_invalid_reranker(bad):
    class Bad:
        def score(self, query, hits):
            return bad

    with pytest.raises(ValueError, match="reranker"):
        build(DOCS[:1], Bad()).search("回购")


def test_threshold_and_invalid_input():
    engine = build()
    assert not engine.retrieve("回购", filters=CURRENT, top_k=3, min_score=0.9)
    with pytest.raises(ValueError):
        engine.search(" ")
    with pytest.raises(ValueError):
        engine.search("回购", top_k=0)


def test_day44_engine():
    class Extract:
        def generate(self, *, system_prompt: str, user_prompt: str) -> str:
            item = json.loads(user_prompt)["evidence"][0]
            text = item["content"]
            return json.dumps({
                "status": "answered", "limitations": [],
                "claims": [{"kind": "fact", "text": text, "citations": [
                    {"citation_id": item["citation_id"], "quote": text}
                ]}],
            })

    rag = FinancialRAGEngine(
        retriever=build(ranker=Reverse()), generator=Extract(), require_as_of=True
    )
    result = rag.ask("回购", filters=CURRENT)
    assert result.answer.claims[0].citations[0].quote == result.evidence[0].document.content
    assert result.evidence[0].citation_id == "S1"
    assert result.retrieved_count == 5


def test_duplicate_and_short_ranking():
    m = evaluate_ranking(["A", "A", "C"], {"A", "C"}, 5)
    assert m.recall == 1 and m.precision == 0.4
    assert m.ndcg == pytest.approx(1.5 / (1 + 1 / np.log2(3)))
    assert evaluate_ranking(["X", "A"], {"A"}, 1).reciprocal_rank == 0


def test_mean_metrics():
    items = [evaluate_ranking(list(ids), set("ACE")) for ids in ("ABCDE", "BDACE")]
    assert mean_metrics(items).reciprocal_rank == pytest.approx(2 / 3)
    assert items[1].ndcg == pytest.approx(0.61829, abs=1e-5)
    with pytest.raises(ValueError):
        mean_metrics([])
    with pytest.raises(ValueError):
        evaluate_ranking([], set())


def test_adaptive_weights():
    cfg = RetrievalConfig()
    assert route("查600519.SH的PE", cfg)[1].sparse_weight == 1.4
    assert route("什么原因", cfg)[1].dense_weight == 1.4
    assert route("为什么营业收入下滑", cfg)[0] == "balanced"


def test_audit():
    docs = build().retrieve("半年报", top_k=1)
    bad = replace(docs[0], stock_code="OTHER")
    issues = audit_retrieval([bad, bad], CURRENT)
    assert {i.issue_type for i in issues} == {"duplicate", "stock_mismatch", "future_data"}
    with pytest.raises(ValueError):
        audit_retrieval([], SearchFilters())
