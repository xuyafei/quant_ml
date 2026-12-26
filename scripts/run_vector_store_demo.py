"""Day43: build and search a financial vector store."""

from __future__ import annotations

import argparse
import sys

from datetime import datetime
from pathlib import Path

from src.llm.vector_store import (
    FinancialVectorStore,
    SearchFilters,
)
from src.llm.vector_store.query_encoder import build_query_encoder


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


DEFAULT_CORPUS_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
    / "day42"
)


DEFAULT_INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "vector_store"
    / "day43"
)


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Financial vector store demo"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Build a FAISS vector store",
    )

    build_parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
    )

    build_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Search financial documents",
    )

    search_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    search_parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    search_parser.add_argument(
        "--stock-code",
        action="append",
        default=None,
    )

    search_parser.add_argument(
        "--document-type",
        action="append",
        choices=[
            "announcement",
            "news",
            "financial_report",
            "research_report",
        ],
        default=None,
    )

    search_parser.add_argument(
        "--as-of",
        type=str,
        default=None,
    )

    search_parser.add_argument(
        "--available-from",
        type=str,
        default=None,
    )

    search_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
    )

    return parser.parse_args()


def build_store(
    args: argparse.Namespace,
) -> None:

    print("=" * 65)
    print("Day43 Build Financial Vector Store")
    print("=" * 65)

    print(
        f"Corpus: {args.corpus_dir}"
    )

    store = (
        FinancialVectorStore
        .from_embedding_corpus(
            args.corpus_dir
        )
    )

    print(
        f"Model: {store.model_name}"
    )

    print(
        f"Dimension: {store.dimension}"
    )

    print(
        f"Document count: {store.size}"
    )

    print(
        f"Index type: {store.INDEX_TYPE}"
    )

    manifest_path = store.save(
        args.index_dir
    )

    print("\nVector store saved successfully")

    print(
        f"Index directory: {args.index_dir}"
    )

    print(
        f"Manifest: {manifest_path}"
    )


def search_store(
    args: argparse.Namespace,
) -> None:

    if not args.query.strip():
        raise ValueError(
            "Query cannot be empty"
        )

    if args.top_k <= 0:
        raise ValueError(
            "top-k must be positive"
        )

    filters = SearchFilters(
        stock_codes=(
            tuple(args.stock_code)
            if args.stock_code is not None
            else None
        ),
        document_types=(
            tuple(args.document_type)
            if args.document_type is not None
            else None
        ),
        available_from=(
            datetime.fromisoformat(
                args.available_from
            )
            if args.available_from
            else None
        ),
        as_of=(
            datetime.fromisoformat(
                args.as_of
            )
            if args.as_of
            else None
        ),
    )

    print("=" * 65)
    print("Day43 Financial Vector Search")
    print("=" * 65)

    store = FinancialVectorStore.load(
        args.index_dir
    )

    print(
        f"Loaded documents: {store.size}"
    )

    print(
        f"Embedding model: {store.model_name}"
    )

    print("\nLoading embedding model...")
    embedder = build_query_encoder(store)

    print(
        f"\nQuery: {args.query}"
    )

    print(
        f"Top-K: {args.top_k}"
    )

    print(
        f"Filters: {filters}"
    )

    if filters.as_of is None:

        print(
            "Warning: no historical as_of cutoff. "
            "Do not use this query directly "
            "for point-in-time backtesting."
        )

    query_vector = embedder.encode_query(
        args.query
    )

    results = store.search(
        query_vector,
        top_k=args.top_k,
        filters=filters,
        min_score=args.min_score,
    )

    if not results:

        print(
            "\nNo matching documents."
        )

        return

    print(
        f"\nFound {len(results)} documents."
    )

    for result in results:

        document = result.document

        print("\n" + "-" * 65)

        print(
            f"Rank: {result.rank}"
        )

        print(
            f"Similarity: {result.score:.6f}"
        )

        print(
            f"Document ID: "
            f"{document.document_id}"
        )

        print(
            f"Stock code: "
            f"{document.stock_code}"
        )

        print(
            f"Document type: "
            f"{document.document_type}"
        )

        print(
            f"Title: {document.title}"
        )

        print(
            f"Published at: "
            f"{document.published_at}"
        )

        print(
            f"Available at: "
            f"{document.available_at}"
        )

        print(
            f"Source: {document.source}"
        )

        print(
            f"Content: {document.content}"
        )


def main() -> int:

    try:

        args = parse_args()

        if args.command == "build":

            build_store(args)

        elif args.command == "search":

            search_store(args)

        else:

            raise ValueError(
                f"Unsupported command: "
                f"{args.command}"
            )

        return 0

    except Exception as exc:

        print(
            f"Error: {exc}",
            file=sys.stderr,
        )

        if exc.__cause__ is not None:

            print(
                f"Cause: {exc.__cause__}",
                file=sys.stderr,
            )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
