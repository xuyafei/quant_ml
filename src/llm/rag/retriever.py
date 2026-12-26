"""Retriever adapter for the Day42/Day43 modules."""

from __future__ import annotations

from typing import Any, Protocol

from .models import RetrievedDocument


class RetrieverProtocol(Protocol):
    """Interface required by the RAG engine."""

    def retrieve(
        self,
        question: str,
        *,
        top_k: int,
        filters: Any = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve documents for a question."""
        raise NotImplementedError


class FinancialRetriever:
    """Connect a text embedder to a financial vector store."""

    def __init__(
        self,
        embedder: Any,
        vector_store: Any,
    ) -> None:

        self._embedder = embedder

        self._vector_store = vector_store

    def retrieve(
        self,
        question: str,
        *,
        top_k: int = 5,
        filters: Any = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty"
            )

        if (
            type(top_k) is not int
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        query_vector = (
            self._embedder.encode_query(
                question
            )
        )

        results = self._vector_store.search(
            query_vector,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
        )

        documents: list[RetrievedDocument] = []

        for result in results:

            document = result.document

            documents.append(
                RetrievedDocument(
                    document_id=document.document_id,
                    stock_code=document.stock_code,
                    title=document.title,
                    content=document.content,
                    document_type=document.document_type,
                    published_at=document.published_at,
                    available_at=document.available_at,
                    source=document.source,
                    score=float(result.score),
                )
            )

        return documents