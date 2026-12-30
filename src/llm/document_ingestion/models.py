from __future__ import annotations

import hashlib
import json

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal


BlockType = Literal["heading", "paragraph", "table"]

DocumentType = Literal[
    "annual_report",
    "quarterly_report",
    "announcement",
    "research_report",
    "news",
]


ALLOWED_DOCUMENT_TYPES = {
    "annual_report",
    "quarterly_report",
    "announcement",
    "research_report",
    "news",
}


def parse_datetime(value: str) -> datetime:
    """
    解析带时区的 ISO 8601 时间。
    """
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"无效时间格式: {value}"
        ) from exc

    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError(
            f"时间必须包含时区: {value}"
        )

    return result


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def serialize_table(
    rows: list[list[str]],
) -> str:
    """
    将规则二维表格转换为适合 RAG 的文本。

    第一行作为列名。
    原始矩阵仍应独立保存。
    """
    if not rows:
        return ""

    width = max(len(row) for row in rows)

    if width == 0:
        return ""

    normalized = [
        row + [""] * (width - len(row))
        for row in rows
    ]

    headers = [
        value.strip() or f"列{index + 1}"
        for index, value in enumerate(normalized[0])
    ]

    lines = [
        "表头：" + " | ".join(headers)
    ]

    for row in normalized[1:]:
        fields = [
            f"{header}：{value}"
            for header, value in zip(headers, row)
        ]

        lines.append("；".join(fields))

    return "\n".join(lines)


@dataclass(frozen=True)
class DocumentMetadata:
    document_id: str
    stock_code: str
    title: str
    document_type: DocumentType
    published_at: str
    available_at: str
    source: str
    file_path: str
    report_period: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        required_fields = (
            "document_id",
            "stock_code",
            "title",
            "document_type",
            "published_at",
            "available_at",
            "source",
            "file_path",
        )

        for name in required_fields:
            value = getattr(self, name)

            if not isinstance(value, str):
                raise ValueError(
                    f"{name} 必须是字符串"
                )

            if not value.strip():
                raise ValueError(
                    f"{name} 不能为空"
                )

        if self.document_type not in ALLOWED_DOCUMENT_TYPES:
            raise ValueError(
                f"不支持的文档类型: {self.document_type}"
            )

        published = parse_datetime(
            self.published_at
        )

        available = parse_datetime(
            self.available_at
        )

        if available < published:
            raise ValueError(
                "available_at 不能早于 published_at"
            )

        if self.report_period is not None:
            date.fromisoformat(
                self.report_period
            )

        if (
            type(self.version) is not int
            or self.version < 1
        ):
            raise ValueError(
                "version 必须为正整数"
            )


@dataclass
class DocumentBlock:
    block_type: BlockType
    text: str
    page: int | None = None
    section: str = ""
    rows: list[list[str]] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        if self.block_type not in {
            "heading",
            "paragraph",
            "table",
        }:
            raise ValueError(
                f"无效 block_type: {self.block_type}"
            )

        if self.page is not None and self.page < 1:
            raise ValueError(
                "page 必须从 1 开始"
            )

        if self.block_type == "table" and not self.rows:
            raise ValueError(
                "table block 必须包含 rows"
            )


@dataclass
class ParseResult:
    blocks: list[DocumentBlock]

    warnings: list[str] = field(
        default_factory=list
    )


@dataclass
class ParsedDocument:
    metadata: DocumentMetadata
    blocks: list[DocumentBlock]
    file_hash: str
    ingested_at: str

    warnings: list[str] = field(
        default_factory=list
    )

    @property
    def content(self) -> str:
        return "\n\n".join(
            block.text
            for block in self.blocks
            if block.text.strip()
        )

    @property
    def text(self) -> str:
        """
        与 Day 42 FinancialDocument.text
        的表达方式保持一致。
        """
        return (
            f"标题：{self.metadata.title}\n"
            f"正文：{self.content}"
        )

    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)

    @property
    def structure_hash(self) -> str:
        """
        结构哈希包含原始表格矩阵。
        """
        payload = [
            {
                "block_type": block.block_type,
                "text": block.text,
                "rows": block.rows,
            }
            for block in self.blocks
        ]

        return sha256_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    @property
    def table_count(self) -> int:
        return sum(
            block.block_type == "table"
            for block in self.blocks
        )

    def to_embedding_record(self) -> dict:
        """
        输出与 Day 42 FinancialDocument
        核心字段兼容的记录。

        额外字段需要由调用方显式筛选。
        """
        metadata = self.metadata

        return {
            "document_id": metadata.document_id,
            "stock_code": metadata.stock_code,
            "title": metadata.title,
            "content": self.content,
            "document_type": metadata.document_type,
            "published_at": metadata.published_at,
            "available_at": metadata.available_at,
            "source": metadata.source,
            "report_period": metadata.report_period,
            "version": metadata.version,
            "file_path": metadata.file_path,
            "file_hash": self.file_hash,
            "content_hash": self.content_hash,
            "structure_hash": self.structure_hash,
            "ingested_at": self.ingested_at,
            "block_count": len(self.blocks),
            "table_count": self.table_count,
            "warnings": self.warnings,
        }