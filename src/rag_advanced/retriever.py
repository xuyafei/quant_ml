"""Day44-compatible retrieval with observable intermediate rankings."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.llm.embedding import FinancialDocument, TextEmbedder
from src.llm.rag import FinancialRetriever, RetrievedDocument
from src.llm.vector_store import FinancialVectorStore, SearchFilters

from .chunking import SlidingWindowChunker
from .ranking import BM25Retriever, Hit, Reranker, reciprocal_rank_fusion


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_k: int = 20
    sparse_top_k: int = 20
    candidate_top_k: int = 30
    final_top_k: int = 3
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    def __post_init__(self) -> None:
        sizes = (self.dense_top_k, self.sparse_top_k, self.candidate_top_k,
                 self.final_top_k, self.rrf_k)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Rank limits must be positive integers")
        if self.final_top_k > self.candidate_top_k:
            raise ValueError("final_top_k exceeds candidate_top_k")
        weights = self.dense_weight, self.sparse_weight
        if not any(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Invalid retrieval weights")


@dataclass(frozen=True)
class RetrievalResult:
    dense_hits: list[Hit]
    sparse_hits: list[Hit]
    fused_hits: list[Hit]
    final_hits: list[Hit]


class AdvancedRetriever:
    def __init__(
        self, documents: Sequence[FinancialDocument], embedder: TextEmbedder,
        reranker: Reranker | None = None, *,
        chunker: SlidingWindowChunker = SlidingWindowChunker(),
        config: RetrievalConfig = RetrievalConfig(),
    ) -> None:
        self.config = config
        self.reranker = reranker
        self.chunks = chunker.split(documents)
        rows = [c.row for c in self.chunks]
        store = FinancialVectorStore(
            embedder.encode_documents([r.text for r in rows]), rows,
            model_name=embedder.config.model_name,
            max_seq_length=embedder.max_seq_length,
            query_prefix=embedder.config.query_prefix,
        )
        self.dense = FinancialRetriever(embedder, store)
        self.sparse = BM25Retriever(rows)

    def search(
        self, question: str, *, filters: SearchFilters | None = None,
        top_k: int | None = None, min_score: float | None = None,
    ) -> RetrievalResult:
        cfg = self.config
        limit = cfg.final_top_k if top_k is None else top_k
        if type(limit) is not int or limit <= 0:
            raise ValueError("top_k must be a positive integer")
        question = question.strip()
        # Small-corpus exact search: preserve cosine even for sparse-only hits.
        # Apply metadata filters before truncating either ranking.
        eligible = self.dense.retrieve(
            question, top_k=len(self.chunks), filters=filters, min_score=min_score
        )
        eligible.sort(key=lambda d: (-d.score, d.document_id))
        dense = [Hit(d, d.score) for d in eligible[:cfg.dense_top_k]]
        sparse = self.sparse.search(question, eligible, cfg.sparse_top_k)
        fused = reciprocal_rank_fusion(
            [dense, sparse], cfg.rrf_k, cfg.candidate_top_k,
            (cfg.dense_weight, cfg.sparse_weight),
        )
        ordered = fused
        if self.reranker is not None and fused:
            scores = self.reranker.score(question, tuple(fused))
            if len(scores) != len(fused) or not all(map(math.isfinite, scores)):
                raise ValueError("Invalid reranker scores")
            ordered = [
                Hit(h.document, float(s)) for h, s in zip(fused, scores, strict=True)
            ]
            ordered.sort(key=lambda h: -h.score)
        return RetrievalResult(dense, sparse, fused, ordered[:limit])

    def retrieve(
        self, question: str, *, top_k: int, filters: SearchFilters | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:
        """Day44 uses the final order, but min_score still means cosine."""
        result = self.search(
            question, filters=filters, top_k=top_k, min_score=min_score
        )
        return [hit.document for hit in result.final_hits]
