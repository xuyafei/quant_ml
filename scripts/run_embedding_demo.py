"""Day 42: financial text embedding demonstration."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.llm.embedding import (
    EmbeddingConfig,
    TextEmbedder,
    build_demo_documents,
    filter_available_documents,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
    save_embedding_corpus,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
    / "day42"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Financial text embedding demonstration"
        )
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Custom financial search query",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--as-of",
        type=str,
        default="2025-01-10T09:30:00+08:00",
        help="Point-in-time research timestamp",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    return parser.parse_args()


def run() -> None:
    args = parse_args()

    if args.top_k <= 0:
        raise ValueError(
            "top-k must be greater than zero"
        )

    as_of = datetime.fromisoformat(
        args.as_of
    )

    config = EmbeddingConfig.from_env()

    print("=" * 65)
    print("Day42 Financial Embedding Demo")
    print("=" * 65)

    print(f"Model: {config.model_name}")
    print(f"Device: {config.device}")
    print(f"Batch size: {config.batch_size}")
    print(f"As of: {as_of.isoformat()}")

    documents = build_demo_documents()

    documents = filter_available_documents(
        documents,
        as_of,
    )

    if not documents:
        raise RuntimeError(
            "No documents available at this timestamp"
        )

    print(
        f"Available documents: {len(documents)}"
    )

    print("\nLoading embedding model...")

    embedder = TextEmbedder(config)

    print(
        f"Embedding dimension: "
        f"{embedder.dimension}"
    )

    print(
        f"Max sequence length: "
        f"{embedder.max_seq_length}"
    )

    texts = [
        document.text
        for document in documents
    ]

    print("\nEncoding financial documents...")

    document_vectors = (
        embedder.encode_documents(texts)
    )

    print(
        f"Embedding shape: "
        f"{document_vectors.shape}"
    )

    print(
        f"Embedding dtype: "
        f"{document_vectors.dtype}"
    )

    print(
        f"Vector storage: "
        f"{document_vectors.nbytes} bytes"
    )

    print("\nFirst document:")
    print(documents[0].title)

    print("First 10 embedding values:")

    print(
        np.array2string(
            document_vectors[0][:10],
            precision=6,
        )
    )

    print("\nVector norms:")

    norms = np.linalg.norm(
        document_vectors,
        axis=1,
    )

    print(
        np.round(norms, 6)
    )

    if len(documents) >= 2:
        score = cosine_similarity(
            document_vectors[0],
            document_vectors[1],
        )

        print(
            "\nSimilarity between first "
            "two documents:"
        )

        print(
            f"{documents[0].title} <-> "
            f"{documents[1].title}: "
            f"{score:.6f}"
        )

    similarity_matrix = (
        cosine_similarity_matrix(
            document_vectors,
            document_vectors,
        )
    )

    print("\nDocument similarity matrix:")

    print(
        np.round(
            similarity_matrix,
            3,
        )
    )

    queries = (
        [args.query]
        if args.query is not None
        else [
            "哪些公司盈利能力有所改善？",
            "哪些公司存在债务违约风险？",
            "上市公司高管发生变动",
        ]
    )

    query_vectors = (
        embedder.encode_queries(queries)
    )

    for query, query_vector in zip(
        queries,
        query_vectors,
    ):
        print("\n" + "-" * 65)
        print(f"Query: {query}")

        results = rank_by_similarity(
            query_vector,
            document_vectors,
            top_k=args.top_k,
        )

        for rank, (
            document_index,
            score,
        ) in enumerate(
            results,
            start=1,
        ):
            document = documents[
                document_index
            ]

            print(
                f"\nRank {rank} | "
                f"Score: {score:.6f}"
            )

            print(
                f"Document: "
                f"{document.document_id}"
            )

            print(
                f"Stock: "
                f"{document.stock_code}"
            )

            print(
                f"Title: "
                f"{document.title}"
            )

            print(
                f"Content: "
                f"{document.content}"
            )

    manifest_path = save_embedding_corpus(
        documents,
        document_vectors,
        args.output_dir,
        model_name=config.model_name,
        normalized=config.normalize,
        max_seq_length=(
            embedder.max_seq_length
        ),
        query_prefix=config.query_prefix,
    )

    print("\n" + "=" * 65)
    print("Embedding corpus saved successfully")
    print(f"Output: {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    print("=" * 65)


def main() -> int:
    try:
        run()
        return 0

    except Exception as exc:
        print(
            f"Error: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())