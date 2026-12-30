from __future__ import annotations

import argparse
import json

from pathlib import Path

from src.llm.document_ingestion import (
    KnowledgeBaseBuilder,
    load_metadata,
    parse_datetime,
)


DEFAULT_INPUT = Path(
    "data/raw/financial_documents/day46_demo"
)

DEFAULT_OUTPUT = Path(
    "data/knowledge_base/day46"
)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="构建金融文档知识库"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        help="带时区的 ISO 8601 时间",
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="解析异常或警告时立即终止",
    )

    args = parser.parse_args()

    metadata_path = (
        args.input_dir / "metadata.json"
    )

    metadata_records = load_metadata(
        metadata_path
    )

    as_of = (
        parse_datetime(args.as_of)
        if args.as_of is not None
        else None
    )

    builder = KnowledgeBaseBuilder(
        root_dir=args.input_dir
    )

    result = builder.build(
        metadata_records=metadata_records,
        as_of=as_of,
        strict=args.strict,
    )

    manifest_path = builder.save(
        result=result,
        output_dir=args.output_dir,
        as_of=as_of,
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    print("=" * 60)
    print("金融文档知识库构建完成")
    print("=" * 60)

    print(
        "输入文档数:",
        len(metadata_records),
    )

    print(
        "成功文档数:",
        manifest["document_count"],
    )

    print(
        "文档块数量:",
        manifest["block_count"],
    )

    print(
        "表格数量:",
        manifest["table_count"],
    )

    print(
        "解析警告数:",
        manifest["warning_count"],
    )

    print(
        "重复文档数:",
        manifest["duplicate_count"],
    )

    print(
        "未来文档过滤数:",
        manifest["future_skipped"],
    )

    print(
        "解析错误数:",
        manifest["error_count"],
    )

    print(
        "输出目录:",
        args.output_dir,
    )

    print("\n文档明细:")

    for document in result.documents:

        metadata = document.metadata

        print("-" * 60)

        print(
            "ID:",
            metadata.document_id,
        )

        print(
            "股票:",
            metadata.stock_code,
        )

        print(
            "标题:",
            metadata.title,
        )

        print(
            "类型:",
            metadata.document_type,
        )

        print(
            "可得时间:",
            metadata.available_at,
        )

        print(
            "Block 数:",
            len(document.blocks),
        )

        print(
            "Table 数:",
            document.table_count,
        )

        print(
            "内容哈希:",
            document.content_hash[:16],
        )

        for warning in document.warnings:
            print(
                "WARNING:",
                warning,
            )

    for error in result.errors:

        print(
            "\nERROR:",
            error["document_id"],
            error["message"],
        )

    if result.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()