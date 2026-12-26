"""Unit tests for Day44 financial RAG."""

from __future__ import annotations

import json
import sys

from argparse import Namespace
from dataclasses import replace
from datetime import datetime
from unittest.mock import Mock

import pytest

from scripts.run_rag_demo import (
    DEFAULT_QUESTION,
    DemoFilters,
    MockGenerator,
    MockRetriever,
    build_components,
    build_mock_documents,
)

from src.llm.rag import (
    AnswerStatus,
    ContextBuilder,
    FinancialRAGEngine,
    OpenAICompatibleGenerator,
    RAGError,
)


class StaticRetriever:

    def __init__(
        self,
        documents: list,
    ) -> None:

        self.documents = documents

        self.calls = 0

    def retrieve(
        self,
        question: str,
        *,
        top_k: int,
        filters=None,
        min_score=None,
    ) -> list:

        self.calls += 1

        return self.documents


class StaticGenerator:

    def __init__(
        self,
        response: str,
    ) -> None:

        self.response = response

        self.calls = 0

        self.last_user_prompt = None

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        self.calls += 1

        self.last_user_prompt = user_prompt

        return self.response


def valid_response() -> dict:

    return {
        "status": "answered",
        "claims": [
            {
                "kind": "fact",
                "text": "公司预计净利润增长。",
                "citations": [
                    {
                        "citation_id": "S1",
                        "quote": (
                            "同比增长20%至50%"
                        ),
                    }
                ],
            }
        ],
        "limitations": [],
    }


def create_engine(
    *,
    documents=None,
    response=None,
    **kwargs,
):

    if documents is None:

        documents = build_mock_documents()[:2]

    if response is None:

        response = json.dumps(
            valid_response(),
            ensure_ascii=False,
        )

    retriever = StaticRetriever(
        documents
    )

    generator = StaticGenerator(
        response
    )

    engine = FinancialRAGEngine(
        retriever=retriever,
        generator=generator,
        **kwargs,
    )

    return engine, retriever, generator


def test_context_creation():

    context = ContextBuilder().build(
        build_mock_documents()[:2]
    )

    assert len(context.evidence) == 2

    assert context.evidence[0].citation_id == "S1"

    assert context.evidence[1].citation_id == "S2"


def test_context_is_valid_json():

    context = ContextBuilder().build(
        build_mock_documents()
    )

    payload = json.loads(
        context.text
    )

    assert len(payload) == 3

    assert payload[0]["document_id"] == "MOCK001"


def test_context_deduplication():

    document = build_mock_documents()[0]

    context = ContextBuilder().build(
        [document, document]
    )

    assert len(context.evidence) == 1

    assert context.skipped_count == 1


def test_context_budget():

    documents = build_mock_documents()

    first_context = ContextBuilder().build(
        documents[:1]
    )

    builder = ContextBuilder(
        max_context_chars=first_context.char_count
    )

    context = builder.build(
        documents
    )

    assert context.char_count <= (
        builder.max_context_chars
    )

    assert len(context.evidence) == 1

    assert context.skipped_count == 2


def test_context_does_not_truncate():

    document = build_mock_documents()[0]

    context = ContextBuilder().build(
        [document]
    )

    payload = json.loads(
        context.text
    )

    assert (
        payload[0]["content"]
        == document.content
    )


def test_valid_answer():

    engine, _, generator = create_engine()

    result = engine.ask(
        "公司盈利情况如何？"
    )

    assert result.answer.status == (
        AnswerStatus.ANSWERED
    )

    assert len(result.answer.claims) == 1

    assert generator.calls == 1


def test_empty_question():

    engine, retriever, _ = create_engine()

    with pytest.raises(
        ValueError,
        match="Question",
    ):

        engine.ask("   ")

    assert retriever.calls == 0


def test_no_documents_skips_llm():

    engine, _, generator = create_engine(
        documents=[]
    )

    result = engine.ask(
        "公司盈利情况如何？"
    )

    assert result.answer.status == (
        AnswerStatus.INSUFFICIENT
    )

    assert generator.calls == 0


def test_no_context_skips_llm():

    engine, _, generator = create_engine(
        context_builder=ContextBuilder(2)
    )

    result = engine.ask(
        "公司盈利情况如何？"
    )

    assert result.answer.status == (
        AnswerStatus.INSUFFICIENT
    )

    assert generator.calls == 0


def test_unknown_citation():

    response = valid_response()

    response["claims"][0]["citations"][0][
        "citation_id"
    ] = "S99"

    engine, _, _ = create_engine(
        response=json.dumps(response)
    )

    with pytest.raises(
        RAGError,
        match="Unknown citation",
    ):

        engine.ask("盈利情况如何？")


def test_fabricated_quote():

    response = valid_response()

    response["claims"][0]["citations"][0][
        "quote"
    ] = "净利润增长500%"

    engine, _, _ = create_engine(
        response=json.dumps(response)
    )

    with pytest.raises(
        RAGError,
        match="quote not found",
    ):

        engine.ask("盈利情况如何？")


def test_invalid_json():

    engine, _, _ = create_engine(
        response="not json"
    )

    with pytest.raises(
        RAGError,
        match="Invalid structured",
    ):

        engine.ask("盈利情况如何？")


def test_missing_citations():

    response = valid_response()

    response["claims"][0][
        "citations"
    ] = []

    engine, _, _ = create_engine(
        response=json.dumps(response)
    )

    with pytest.raises(
        RAGError,
        match="Invalid structured",
    ):

        engine.ask("盈利情况如何？")


def test_insufficient_cannot_contain_claims():

    response = valid_response()

    response["status"] = "insufficient"

    response["limitations"] = [
        "证据不足"
    ]

    engine, _, _ = create_engine(
        response=json.dumps(response)
    )

    with pytest.raises(
        RAGError,
        match="Invalid structured",
    ):

        engine.ask("盈利情况如何？")


def test_partial_requires_limitations():

    response = valid_response()

    response["status"] = "partial"

    engine, _, _ = create_engine(
        response=json.dumps(response)
    )

    with pytest.raises(
        RAGError,
        match="Invalid structured",
    ):

        engine.ask("盈利情况如何？")


def test_historical_requires_as_of():

    engine, retriever, _ = create_engine(
        require_as_of=True
    )

    with pytest.raises(
        RAGError,
        match="requires as_of",
    ):

        engine.ask("盈利情况如何？")

    assert retriever.calls == 0


def test_future_document_rejected():

    engine, _, generator = create_engine(
        documents=build_mock_documents()
    )

    filters = DemoFilters(
        as_of=datetime.fromisoformat(
            "2025-01-03T15:00:00+08:00"
        )
    )

    with pytest.raises(
        RAGError,
        match="Future information",
    ):

        engine.ask(
            "公司情况如何？",
            filters=filters,
        )

    assert generator.calls == 0


def test_stock_filter_violation():

    engine, _, generator = create_engine()

    filters = DemoFilters(
        stock_codes=("OTHER",)
    )

    with pytest.raises(
        RAGError,
        match="stock filter",
    ):

        engine.ask(
            "公司情况如何？",
            filters=filters,
        )

    assert generator.calls == 0


def test_document_type_violation():

    engine, _, _ = create_engine()

    filters = DemoFilters(
        document_types=("news",)
    )

    with pytest.raises(
        RAGError,
        match="type filter",
    ):

        engine.ask(
            "公司情况如何？",
            filters=filters,
        )


def test_invalid_document_score():

    document = replace(
        build_mock_documents()[0],
        score=float("nan"),
    )

    engine, _, _ = create_engine(
        documents=[document]
    )

    with pytest.raises(
        RAGError,
        match="Invalid document similarity",
    ):

        engine.ask("公司情况如何？")


def test_min_score_violation():

    engine, _, _ = create_engine(
        min_score=0.99
    )

    with pytest.raises(
        RAGError,
        match="violated min_score",
    ):

        engine.ask("公司情况如何？")


def test_user_prompt_contains_evidence():

    engine, _, generator = create_engine()

    engine.ask(
        "公司盈利情况如何？"
    )

    payload = json.loads(
        generator.last_user_prompt
    )

    assert payload["question"] == (
        "公司盈利情况如何？"
    )

    assert len(payload["evidence"]) == 2


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_real_rag_configures_threads_before_model_load(monkeypatch, platform):
    from src.llm.embedding import TextEmbedder
    from src.llm.vector_store import FinancialVectorStore

    torch = Mock()
    store = Mock(model_name="test-model", max_seq_length=512, query_prefix="")
    monkeypatch.setattr(FinancialVectorStore, "load", Mock(return_value=store))
    monkeypatch.setattr(OpenAICompatibleGenerator, "from_env", Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(sys, "platform", platform)

    def load_model(self):
        if platform == "darwin":
            torch.set_num_threads.assert_called_once_with(1)
        else:
            torch.set_num_threads.assert_not_called()
        model = Mock(max_seq_length=512)
        model.get_embedding_dimension.return_value = 3
        return model

    monkeypatch.setattr(TextEmbedder, "_load_model", load_model)
    build_components(Namespace(mode="real", index_dir="test-index"), {})
    store.validate_encoder.assert_called_once_with(
        model_name="test-model", dimension=3, max_seq_length=512, query_prefix=""
    )


def test_mock_integration():

    engine = FinancialRAGEngine(
        retriever=MockRetriever(),
        generator=MockGenerator(),
        require_as_of=True,
    )

    result = engine.ask(
        DEFAULT_QUESTION,
        filters=DemoFilters(
            as_of=datetime.fromisoformat(
                "2025-01-03T15:00:00+08:00"
            )
        ),
    )

    assert result.answer.status == (
        AnswerStatus.ANSWERED
    )

    assert len(result.answer.claims) == 3

    assert len(result.evidence) == 2


def test_mock_partial_answer():

    engine = FinancialRAGEngine(
        retriever=MockRetriever(),
        generator=MockGenerator(),
        require_as_of=True,
    )

    result = engine.ask(
        DEFAULT_QUESTION,
        filters=DemoFilters(
            as_of=datetime.fromisoformat(
                "2025-01-02T10:00:00+08:00"
            )
        ),
    )

    assert result.answer.status == (
        AnswerStatus.PARTIAL
    )

    assert len(result.answer.claims) == 1

    assert result.answer.limitations
