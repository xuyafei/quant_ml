"""Day44 financial RAG demo."""

from __future__ import annotations

import argparse
import json
import sys

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.llm.rag import (
    ContextBuilder,
    FinancialRAGEngine,
    FinancialRetriever,
    OpenAICompatibleGenerator,
    RetrievedDocument,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

DEFAULT_INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "vector_store"
    / "day43"
)

DEFAULT_QUESTION = (
    "公司预计净利润和经营现金流情况如何？"
)


@dataclass(frozen=True)
class DemoFilters:

    stock_codes: tuple[str, ...] | None = None

    document_types: tuple[str, ...] | None = None

    available_from: datetime | None = None

    as_of: datetime | None = None


def build_mock_documents() -> list[RetrievedDocument]:

    return [
        RetrievedDocument(
            document_id="MOCK001",
            stock_code="DEMO001",
            title="年度业绩预增公告",
            content=(
                "公司预计年度净利润为12亿元至15亿元，"
                "同比增长20%至50%。"
            ),
            document_type="announcement",
            published_at=(
                "2025-01-01T18:00:00+08:00"
            ),
            available_at=(
                "2025-01-01T18:05:00+08:00"
            ),
            source="Day44模拟公告",
            score=0.92,
        ),
        RetrievedDocument(
            document_id="MOCK002",
            stock_code="DEMO001",
            title="经营现金流情况说明",
            content=(
                "公司第三季度经营现金流净额为负2.3亿元，"
                "主要由于应收账款增加。"
            ),
            document_type="announcement",
            published_at=(
                "2025-01-02T18:00:00+08:00"
            ),
            available_at=(
                "2025-01-02T18:05:00+08:00"
            ),
            source="Day44模拟公告",
            score=0.88,
        ),
        RetrievedDocument(
            document_id="MOCK003",
            stock_code="DEMO001",
            title="债务风险提示",
            content=(
                "公司部分债务存在延期偿付风险，"
                "目前尚未确认发生违约。"
            ),
            document_type="announcement",
            published_at=(
                "2025-01-05T18:00:00+08:00"
            ),
            available_at=(
                "2025-01-05T18:05:00+08:00"
            ),
            source="Day44模拟公告",
            score=0.75,
        ),
    ]


class MockRetriever:
    """Deterministic fixture, not semantic retrieval."""

    def retrieve(
        self,
        question: str,
        *,
        top_k: int,
        filters: Any = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:

        documents = build_mock_documents()

        selected: list[RetrievedDocument] = []

        for document in documents:

            available = datetime.fromisoformat(
                document.available_at
            )

            stock_codes = getattr(
                filters,
                "stock_codes",
                None,
            )

            document_types = getattr(
                filters,
                "document_types",
                None,
            )

            as_of = getattr(
                filters,
                "as_of",
                None,
            )

            available_from = getattr(
                filters,
                "available_from",
                None,
            )

            if (
                stock_codes is not None
                and document.stock_code
                not in stock_codes
            ):

                continue

            if (
                document_types is not None
                and document.document_type
                not in document_types
            ):

                continue

            if (
                as_of is not None
                and available > as_of
            ):

                continue

            if (
                available_from is not None
                and available < available_from
            ):

                continue

            if (
                min_score is not None
                and document.score < min_score
            ):

                continue

            selected.append(document)

        return selected[:top_k]


class MockGenerator:
    """Return deterministic answers for the demo question."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        payload = json.loads(
            user_prompt
        )

        evidence = {
            item["document_id"]: item
            for item in payload["evidence"]
        }

        claims: list[dict] = []

        limitations: list[str] = []

        if "MOCK001" in evidence:

            item = evidence["MOCK001"]

            claims.append({
                "kind": "fact",
                "text": (
                    "公司预计年度净利润为12亿元至15亿元，"
                    "同比增长20%至50%。"
                ),
                "citations": [
                    {
                        "citation_id": item[
                            "citation_id"
                        ],
                        "quote": item["content"],
                    }
                ],
            })

        else:

            limitations.append(
                "缺少年度业绩预告证据。"
            )

        if "MOCK002" in evidence:

            item = evidence["MOCK002"]

            claims.append({
                "kind": "fact",
                "text": (
                    "第三季度经营现金流净额为负2.3亿元。"
                ),
                "citations": [
                    {
                        "citation_id": item[
                            "citation_id"
                        ],
                        "quote": item["content"],
                    }
                ],
            })

        else:

            limitations.append(
                "缺少经营现金流证据。"
            )

        if (
            "MOCK001" in evidence
            and "MOCK002" in evidence
        ):

            claims.append({
                "kind": "inference",
                "text": (
                    "预计盈利增长与经营现金流承压"
                    "同时存在，值得进一步研究盈利质量。"
                ),
                "citations": [
                    {
                        "citation_id": evidence[
                            "MOCK001"
                        ]["citation_id"],
                        "quote": evidence[
                            "MOCK001"
                        ]["content"],
                    },
                    {
                        "citation_id": evidence[
                            "MOCK002"
                        ]["citation_id"],
                        "quote": evidence[
                            "MOCK002"
                        ]["content"],
                    },
                ],
            })

        if not claims:

            status = "insufficient"

        elif limitations:

            status = "partial"

        else:

            status = "answered"

        return json.dumps(
            {
                "status": status,
                "claims": claims,
                "limitations": limitations,
            },
            ensure_ascii=False,
        )


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Day44 Financial RAG"
    )

    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
    )

    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    parser.add_argument(
        "--stock-code",
        action="append",
    )

    parser.add_argument(
        "--document-type",
        action="append",
    )

    parser.add_argument(
        "--as-of",
        default=None,
    )

    parser.add_argument(
        "--available-from",
        default=None,
    )

    parser.add_argument(
        "--historical",
        action="store_true",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=12000,
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    return parser.parse_args()


def parse_time(
    value: str | None,
) -> datetime | None:

    if value is None:

        return None

    result = datetime.fromisoformat(
        value
    )

    if (
        result.tzinfo is None
        or result.utcoffset() is None
    ):

        raise ValueError(
            "Timestamp must contain timezone"
        )

    return result


def build_components(
    args: argparse.Namespace,
    filter_values: dict,
) -> tuple[Any, Any, Any]:

    if args.mode == "mock":

        if args.question != DEFAULT_QUESTION:

            raise ValueError(
                "Mock mode supports only the "
                "default demo question"
            )

        return (
            MockRetriever(),
            MockGenerator(),
            DemoFilters(**filter_values),
        )

    # Import heavy dependencies only in real mode.
    from src.llm.vector_store import (
        FinancialVectorStore,
        SearchFilters,
    )
    from src.llm.vector_store.query_encoder import build_query_encoder

    store = FinancialVectorStore.load(
        args.index_dir
    )

    embedder = build_query_encoder(store)

    return (
        FinancialRetriever(
            embedder,
            store,
        ),
        OpenAICompatibleGenerator.from_env(),
        SearchFilters(**filter_values),
    )


def main() -> int:

    try:

        args = parse_args()

        as_of = parse_time(
            args.as_of
        )

        available_from = parse_time(
            args.available_from
        )

        if (
            as_of is not None
            and available_from is not None
            and available_from > as_of
        ):

            raise ValueError(
                "Invalid research time range"
            )

        filter_values = {
            "stock_codes": (
                tuple(args.stock_code)
                if args.stock_code is not None
                else None
            ),
            "document_types": (
                tuple(args.document_type)
                if args.document_type is not None
                else None
            ),
            "as_of": as_of,
            "available_from": available_from,
        }

        retriever, generator, filters = (
            build_components(
                args,
                filter_values,
            )
        )

        engine = FinancialRAGEngine(
            retriever=retriever,
            generator=generator,
            context_builder=ContextBuilder(
                args.max_context_chars
            ),
            top_k=args.top_k,
            min_score=args.min_score,
            require_as_of=args.historical,
        )

        result = engine.ask(
            args.question,
            filters=filters,
        )

        if args.json:

            print(
                json.dumps(
                    result.to_dict(),
                    ensure_ascii=False,
                    indent=2,
                )
            )

            return 0

        print("=" * 65)
        print("Day44 Financial RAG")
        print("=" * 65)

        print(
            f"Mode: {args.mode}"
        )

        if args.mode == "mock":

            print(
                "Mock data and deterministic generator; "
                "not a real LLM experiment."
            )

        if as_of is None:

            print(
                "Warning: no historical cutoff."
            )

        print(
            f"Question: {result.question}"
        )

        print(
            f"Status: {result.answer.status.value}"
        )

        print(
            f"Retrieved: {result.retrieved_count}"
        )

        print(
            f"Context documents: {len(result.evidence)}"
        )

        print(
            f"Context chars: {result.context_chars}"
        )

        print("\nAnswer:")

        for claim in result.answer.claims:

            kind = (
                "事实"
                if claim.kind.value == "fact"
                else "推断"
            )

            citation_ids = list(
                dict.fromkeys(
                    item.citation_id
                    for item in claim.citations
                )
            )

            references = "".join(
                f"[{item}]"
                for item in citation_ids
            )

            print(
                f"  {kind}："
                f"{claim.text} "
                f"{references}"
            )

        if result.answer.limitations:

            print("\nLimitations:")

            for item in result.answer.limitations:

                print(
                    f"  - {item}"
                )

        print("\nSources:")

        for item in result.evidence:

            document = item.document

            print(
                f"  [{item.citation_id}] "
                f"{document.title}"
            )

            print(
                f"    Document: "
                f"{document.document_id}"
            )

            print(
                f"    Stock: "
                f"{document.stock_code}"
            )

            print(
                f"    Available: "
                f"{document.available_at}"
            )

            print(
                f"    Source: "
                f"{document.source}"
            )

        return 0

    except Exception as exc:

        print(
            f"Error: {exc}",
            file=sys.stderr,
        )

        if exc.__cause__ is not None:

            print(
                "Cause type: "
                f"{type(exc.__cause__).__name__}",
                file=sys.stderr,
            )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
