"""Unit tests for the embedding module."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.llm.embedding import (
    EmbeddingConfig,
    TextEmbedder,
    l2_normalize,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
    build_demo_documents,
    filter_available_documents,
    save_embedding_corpus,
)


class FakeEmbeddingModel:
    """Deterministic model for offline testing."""

    max_seq_length = 512

    def __init__(self) -> None:
        self.last_texts: list[str] = []

    def get_sentence_embedding_dimension(
        self,
    ) -> int:
        return 3

    def encode(
        self,
        sentences: list[str],
        **kwargs,
    ) -> np.ndarray:

        self.last_texts = list(sentences)

        vectors: list[list[float]] = []

        for sentence in sentences:
            if (
                "盈利" in sentence
                or "利润" in sentence
            ):
                vectors.append(
                    [1.0, 0.0, 0.0]
                )

            elif (
                "债务" in sentence
                or "违约" in sentence
            ):
                vectors.append(
                    [0.0, 1.0, 0.0]
                )

            else:
                vectors.append(
                    [0.0, 0.0, 1.0]
                )

        result = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if kwargs.get(
            "normalize_embeddings",
            False,
        ):
            result = l2_normalize(result)

        return result


@pytest.fixture
def embedder() -> TextEmbedder:
    return TextEmbedder(
        EmbeddingConfig(),
        model=FakeEmbeddingModel(),
    )


def test_embedder_prefers_current_dimension_method() -> None:
    class CurrentModel(FakeEmbeddingModel):
        def get_embedding_dimension(self) -> int:
            return 4

    embedder = TextEmbedder(EmbeddingConfig(), model=CurrentModel())
    assert embedder.dimension == 4


def test_l2_normalize() -> None:
    vector = np.array(
        [3.0, 4.0],
        dtype=np.float32,
    )

    normalized = l2_normalize(vector)

    np.testing.assert_allclose(
        normalized,
        [0.6, 0.8],
        atol=1e-6,
    )

    assert np.linalg.norm(
        normalized
    ) == pytest.approx(1.0)


def test_cosine_same_direction() -> None:
    a = np.array([1.0, 2.0])
    b = np.array([10.0, 20.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(1.0)


def test_cosine_orthogonal() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(0.0)


def test_cosine_opposite() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(-1.0)


def test_zero_vector_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="zero vector",
    ):
        l2_normalize(
            np.array([0.0, 0.0])
        )


def test_non_finite_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="NaN or Inf",
    ):
        l2_normalize(
            np.array([1.0, np.nan])
        )


def test_dimension_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dimensions",
    ):
        cosine_similarity(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0, 3.0]),
        )


def test_similarity_matrix() -> None:
    queries = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    documents = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    scores = cosine_similarity_matrix(
        queries,
        documents,
    )

    expected = np.array([
        [1.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])

    assert scores.shape == (2, 3)

    np.testing.assert_allclose(
        scores,
        expected,
        atol=1e-6,
    )


def test_rank_by_similarity() -> None:
    query = np.array([1.0, 0.0])

    documents = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [-1.0, 0.0],
    ])

    results = rank_by_similarity(
        query,
        documents,
        top_k=2,
    )

    assert results[0][0] == 1

    assert results[0][1] == (
        pytest.approx(1.0)
    )

    assert results[1][0] == 0


def test_empty_documents() -> None:
    results = rank_by_similarity(
        np.array([1.0, 0.0]),
        np.empty((0, 2)),
    )

    assert results == []


def test_batch_encoding(
    embedder: TextEmbedder,
) -> None:

    vectors = embedder.encode_documents([
        "公司盈利增长",
        "公司债务违约",
        "董事长辞职",
    ])

    assert vectors.shape == (3, 3)
    assert vectors.dtype == np.float32

    np.testing.assert_allclose(
        vectors,
        np.eye(3),
    )


def test_empty_text(
    embedder: TextEmbedder,
) -> None:

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        embedder.encode_document("  ")


def test_empty_batch(
    embedder: TextEmbedder,
) -> None:

    result = embedder.encode_documents([])

    assert result.shape == (0, 3)


def test_query_prefix() -> None:
    model = FakeEmbeddingModel()

    embedder = TextEmbedder(
        EmbeddingConfig(),
        model=model,
    )

    embedder.encode_query(
        "公司盈利改善"
    )

    assert model.last_texts[0].startswith(
        embedder.config.query_prefix
    )

    embedder.encode_document(
        "公司盈利改善"
    )

    assert model.last_texts == [
        "公司盈利改善"
    ]


def test_point_in_time_filter() -> None:
    documents = build_demo_documents()

    as_of = datetime.fromisoformat(
        "2025-01-03T18:03:00+08:00"
    )

    available = filter_available_documents(
        documents,
        as_of,
    )

    assert len(available) == 2

    assert [
        doc.document_id
        for doc in available
    ] == [
        "DOC001",
        "DOC002",
    ]


def test_invalid_available_time() -> None:
    document = build_demo_documents()[0]

    with pytest.raises(
        ValueError,
        match="earlier",
    ):
        replace(
            document,
            available_at=(
                "2024-12-31T10:00:00+08:00"
            ),
        )


def test_save_embedding_corpus(
    tmp_path: Path,
    embedder: TextEmbedder,
) -> None:

    documents = build_demo_documents()[:3]

    vectors = embedder.encode_documents([
        document.text
        for document in documents
    ])

    manifest_path = save_embedding_corpus(
        documents,
        vectors,
        tmp_path,
        model_name="fake-model",
        normalized=True,
        max_seq_length=512,
        query_prefix="",
    )

    assert manifest_path.exists()

    loaded_vectors = np.load(
        tmp_path / "embeddings.npy",
        allow_pickle=False,
    )

    np.testing.assert_allclose(
        loaded_vectors,
        vectors,
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert manifest["document_count"] == 3
    assert manifest["dimension"] == 3
    assert manifest["normalized"] is True

    lines = (
        tmp_path / "documents.jsonl"
    ).read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 3

    first_record = json.loads(lines[0])

    assert first_record[
        "embedding_index"
    ] == 0

    assert first_record[
        "document_id"
    ] == documents[0].document_id


def test_save_count_mismatch(
    tmp_path: Path,
) -> None:

    documents = build_demo_documents()[:2]

    with pytest.raises(
        ValueError,
        match="count",
    ):
        save_embedding_corpus(
            documents,
            np.array([[1.0, 0.0]]),
            tmp_path,
            model_name="fake-model",
            normalized=True,
            max_seq_length=512,
            query_prefix="",
        )
