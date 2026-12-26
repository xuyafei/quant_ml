"""Unit tests for the financial vector store."""

from __future__ import annotations

import json

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.llm.embedding import (
    build_demo_documents,
    save_embedding_corpus,
)

from src.llm.vector_store import (
    FinancialVectorStore,
    SearchFilters,
    VectorDocument,
    VectorStoreError,
)


@pytest.fixture
def documents() -> list[VectorDocument]:

    demo_documents = (
        build_demo_documents()[:4]
    )

    return [
        VectorDocument(
            embedding_index=index,
            **asdict(document),
            content_hash=document.content_hash,
        )
        for index, document
        in enumerate(demo_documents)
    ]


@pytest.fixture
def vectors() -> np.ndarray:

    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def store(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> FinancialVectorStore:

    return FinancialVectorStore(
        embeddings=vectors,
        documents=documents,
        model_name="fake-model",
        max_seq_length=512,
        query_prefix="",
    )


def test_store_creation(
    store: FinancialVectorStore,
) -> None:

    assert store.size == 4

    assert store.dimension == 3

    assert store.model_name == "fake-model"


def test_exact_search(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=2,
    )

    assert len(results) == 2

    assert (
        results[0].document.document_id
        == "DOC001"
    )

    assert (
        results[1].document.document_id
        == "DOC002"
    )

    assert results[0].score == (
        pytest.approx(1.0)
    )

    assert results[1].score == (
        pytest.approx(0.8)
    )


def test_query_normalization(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([10.0, 0.0, 0.0]),
        top_k=1,
    )

    assert results[0].score == (
        pytest.approx(1.0)
    )


def test_top_k_larger_than_store(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=100,
    )

    assert len(results) == 4


def test_stock_code_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=3,
        filters=SearchFilters(
            stock_codes=("DEMO002",),
        ),
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC002"
    )

    assert results[0].score == (
        pytest.approx(0.8)
    )


def test_document_type_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            document_types=("announcement",),
        ),
    )

    assert len(results) == 3

    assert all(
        result.document.document_type
        == "announcement"
        for result in results
    )


def test_point_in_time_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([0.0, 1.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            as_of=datetime.fromisoformat(
                "2025-01-03T18:03:00+08:00"
            ),
        ),
    )

    assert len(results) == 2

    assert {
        result.document.document_id
        for result in results
    } == {
        "DOC001",
        "DOC002",
    }


def test_combined_filters(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            stock_codes=(
                "DEMO001",
                "DEMO002",
                "DEMO003",
            ),
            document_types=("announcement",),
            as_of=datetime.fromisoformat(
                "2025-01-03T18:03:00+08:00"
            ),
        ),
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC001"
    )


def test_available_from_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            available_from=datetime.fromisoformat(
                "2025-01-03T00:00:00+08:00"
            ),
        ),
    )

    assert {
        result.document.document_id
        for result in results
    } == {
        "DOC003",
        "DOC004",
    }


def test_no_matching_documents(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        filters=SearchFilters(
            stock_codes=("NOT_FOUND",),
        ),
    )

    assert results == []


def test_empty_filter_tuple(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        filters=SearchFilters(
            stock_codes=(),
        ),
    )

    assert results == []


def test_minimum_score(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=4,
        min_score=0.9,
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC001"
    )


def test_invalid_query_dimension(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="dimension",
    ):

        store.search(
            np.array([1.0, 0.0])
        )


def test_zero_query_vector(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="zero vectors",
    ):

        store.search(
            np.zeros(3)
        )


def test_non_finite_query(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="NaN or Inf",
    ):

        store.search(
            np.array(
                [1.0, np.nan, 0.0]
            )
        )


def test_invalid_top_k(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="top_k",
    ):

        store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=0,
        )


def test_invalid_score_threshold(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="min_score",
    ):

        store.search(
            np.array([1.0, 0.0, 0.0]),
            min_score=1.5,
        )


def test_naive_datetime_rejected() -> None:

    with pytest.raises(
        ValueError,
        match="timezone",
    ):

        SearchFilters(
            as_of=datetime(
                2025, 1, 1
            )
        )


def test_invalid_time_range() -> None:

    with pytest.raises(
        ValueError,
        match="later",
    ):

        SearchFilters(
            available_from=datetime.fromisoformat(
                "2025-01-05T00:00:00+08:00"
            ),
            as_of=datetime.fromisoformat(
                "2025-01-01T00:00:00+08:00"
            ),
        )


def test_document_index_mismatch(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> None:

    invalid_documents = list(
        documents
    )

    invalid_documents[0] = replace(
        invalid_documents[0],
        embedding_index=99,
    )

    with pytest.raises(
        ValueError,
        match="vector row",
    ):

        FinancialVectorStore(
            vectors,
            invalid_documents,
            model_name="fake-model",
            max_seq_length=512,
            query_prefix="",
        )


def test_duplicate_document_id(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> None:

    invalid_documents = list(
        documents
    )

    invalid_documents[1] = replace(
        invalid_documents[1],
        document_id=documents[0].document_id,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        FinancialVectorStore(
            vectors,
            invalid_documents,
            model_name="fake-model",
            max_seq_length=512,
            query_prefix="",
        )


def test_encoder_mismatch(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        VectorStoreError,
        match="incompatible",
    ):

        store.validate_encoder(
            model_name="different-model",
            dimension=3,
            max_seq_length=512,
            query_prefix="",
        )


def test_encoder_compatible(
    store: FinancialVectorStore,
) -> None:

    store.validate_encoder(
        model_name="fake-model",
        dimension=3,
        max_seq_length=512,
        query_prefix="",
    )


def test_save_and_load(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    manifest_path = store.save(
        output_dir
    )

    assert manifest_path.exists()

    assert (
        output_dir / "index.faiss"
    ).exists()

    restored = FinancialVectorStore.load(
        output_dir
    )

    assert restored.size == store.size

    assert restored.dimension == (
        store.dimension
    )

    query = np.array(
        [1.0, 0.0, 0.0]
    )

    before = store.search(
        query,
        top_k=2,
    )

    after = restored.search(
        query,
        top_k=2,
    )

    assert [
        item.document.document_id
        for item in before
    ] == [
        item.document.document_id
        for item in after
    ]

    np.testing.assert_allclose(
        [item.score for item in before],
        [item.score for item in after],
        atol=1e-6,
    )


def test_snapshot_overwrite_rejected(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    store.save(output_dir)

    with pytest.raises(
        FileExistsError
    ):

        store.save(output_dir)


def test_corrupted_file_rejected(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    store.save(output_dir)

    with (
        output_dir / "index.faiss"
    ).open("ab") as file:

        file.write(
            b"corrupted-data"
        )

    with pytest.raises(
        VectorStoreError,
        match="checksum",
    ):

        FinancialVectorStore.load(
            output_dir
        )


def test_manifest_dimension_mismatch(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    manifest_path = store.save(
        output_dir
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    manifest["dimension"] = 99

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        VectorStoreError,
        match="format mismatch",
    ):

        FinancialVectorStore.load(
            output_dir
        )


def test_import_day42_corpus(
    vectors: np.ndarray,
    tmp_path: Path,
) -> None:

    documents = (
        build_demo_documents()[:4]
    )

    corpus_dir = (
        tmp_path / "day42"
    )

    save_embedding_corpus(
        documents,
        vectors,
        corpus_dir,
        model_name="fake-model",
        normalized=True,
        max_seq_length=512,
        query_prefix="",
    )

    store = (
        FinancialVectorStore
        .from_embedding_corpus(
            corpus_dir
        )
    )

    assert store.size == 4

    assert store.dimension == 3

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1,
    )

    assert (
        results[0].document.document_id
        == "DOC001"
    )