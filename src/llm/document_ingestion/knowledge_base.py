from __future__ import annotations

import hashlib
import json
import os
import tempfile

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .models import (
    DocumentMetadata,
    ParsedDocument,
    parse_datetime,
)
from .parsers import ParserRouter


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:
            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def write_jsonl(
    path: Path,
    records: list[dict],
) -> None:

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )

            file.write("\n")


def load_metadata(
    manifest_path: Path,
) -> list[DocumentMetadata]:

    payload = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(payload, list):
        raise ValueError(
            "metadata.json 必须是 JSON 数组"
        )

    records = [
        DocumentMetadata(**item)
        for item in payload
    ]

    ids = [
        item.document_id
        for item in records
    ]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "metadata 中存在重复 document_id"
        )

    return records


@dataclass
class BuildResult:
    documents: list[ParsedDocument]
    errors: list[dict]
    duplicates: list[dict]
    future_skipped: int = 0


class KnowledgeBaseBuilder:

    def __init__(
        self,
        root_dir: Path,
        router: ParserRouter | None = None,
    ) -> None:

        self.root_dir = Path(
            root_dir
        ).resolve()

        self.router = (
            router
            if router is not None
            else ParserRouter()
        )

    def resolve_path(
        self,
        relative_path: str,
    ) -> Path:

        path = (
            self.root_dir / relative_path
        ).resolve()

        if not path.is_relative_to(
            self.root_dir
        ):
            raise ValueError(
                "文档路径超出允许的根目录"
            )

        return path

    def parse_document(
        self,
        metadata: DocumentMetadata,
    ) -> ParsedDocument:

        path = self.resolve_path(
            metadata.file_path
        )

        before_hash = sha256_file(
            path
        )

        parsed = self.router.parse(
            path
        )

        after_hash = sha256_file(
            path
        )

        if before_hash != after_hash:
            raise RuntimeError(
                "文件在解析期间发生变化"
            )

        document = ParsedDocument(
            metadata=metadata,
            blocks=parsed.blocks,
            file_hash=before_hash,
            ingested_at=datetime.now(
                timezone.utc
            ).isoformat(),
            warnings=parsed.warnings,
        )

        if not document.content.strip():
            raise ValueError(
                "解析结果为空"
            )

        return document

    def build(
        self,
        metadata_records: list[DocumentMetadata],
        as_of: datetime | None = None,
        strict: bool = False,
    ) -> BuildResult:

        if as_of is not None:

            if (
                as_of.tzinfo is None
                or as_of.utcoffset() is None
            ):
                raise ValueError(
                    "as_of 必须包含时区"
                )

        ids = [
            record.document_id
            for record in metadata_records
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "存在重复 document_id"
            )

        documents: list[ParsedDocument] = []
        errors: list[dict] = []
        duplicates: list[dict] = []

        seen: dict[tuple, str] = {}

        future_skipped = 0

        for metadata in metadata_records:

            available = parse_datetime(
                metadata.available_at
            )

            if (
                as_of is not None
                and available > as_of
            ):
                future_skipped += 1
                continue

            try:
                document = self.parse_document(
                    metadata
                )

                if strict and document.warnings:
                    raise ValueError(
                        "严格模式拒绝带解析警告的文档: "
                        + "; ".join(
                            document.warnings
                        )
                    )

                key = (
                    metadata.stock_code,
                    metadata.document_type,
                    metadata.title,
                    metadata.report_period,
                    metadata.version,
                    metadata.source,
                    parse_datetime(
                        metadata.published_at
                    ),
                    available,
                    document.file_hash,
                    document.structure_hash,
                )

                if key in seen:
                    duplicates.append({
                        "document_id": (
                            metadata.document_id
                        ),
                        "duplicate_of": seen[key],
                        "file_path": metadata.file_path,
                    })

                    continue

                seen[key] = (
                    metadata.document_id
                )

                documents.append(
                    document
                )

            except Exception as exc:

                errors.append({
                    "document_id": (
                        metadata.document_id
                    ),
                    "file_path": metadata.file_path,
                    "error_type": (
                        type(exc).__name__
                    ),
                    "message": str(exc),
                })

                if strict:
                    raise

        return BuildResult(
            documents=documents,
            errors=errors,
            duplicates=duplicates,
            future_skipped=future_skipped,
        )

    def save(
        self,
        result: BuildResult,
        output_dir: Path,
        as_of: datetime | None = None,
    ) -> Path:

        output_dir = Path(
            output_dir
        ).resolve()

        if output_dir.exists():
            raise FileExistsError(
                f"输出目录已存在: {output_dir}。"
                "请使用新的输出目录，"
                "避免覆盖已有知识库。"
            )

        output_dir.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        document_records = [
            document.to_embedding_record()
            for document in result.documents
        ]

        block_records = []

        for document in result.documents:

            metadata = document.metadata

            for index, block in enumerate(
                document.blocks,
                start=1,
            ):
                block_records.append({
                    "block_id": (
                        f"{metadata.document_id}"
                        f":{index:04d}"
                    ),
                    "document_id": (
                        metadata.document_id
                    ),
                    "stock_code": metadata.stock_code,
                    "title": metadata.title,
                    "document_type": (
                        metadata.document_type
                    ),
                    "published_at": (
                        metadata.published_at
                    ),
                    "available_at": (
                        metadata.available_at
                    ),
                    "report_period": (
                        metadata.report_period
                    ),
                    "source": metadata.source,
                    "version": metadata.version,
                    "file_path": metadata.file_path,
                    "file_hash": document.file_hash,
                    **asdict(block),
                })

        with tempfile.TemporaryDirectory(
            dir=output_dir.parent
        ) as temp_root:

            staging = (
                Path(temp_root) / "kb"
            )

            staging.mkdir()

            documents_path = (
                staging / "documents.jsonl"
            )

            blocks_path = (
                staging / "blocks.jsonl"
            )

            errors_path = (
                staging / "errors.jsonl"
            )

            write_jsonl(
                documents_path,
                document_records,
            )

            write_jsonl(
                blocks_path,
                block_records,
            )

            write_jsonl(
                errors_path,
                result.errors,
            )

            manifest = {
                "schema_version": 1,
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "as_of": (
                    as_of.isoformat()
                    if as_of is not None
                    else None
                ),
                "document_count": len(
                    document_records
                ),
                "block_count": len(
                    block_records
                ),
                "table_count": sum(
                    document.table_count
                    for document in result.documents
                ),
                "warning_count": sum(
                    len(document.warnings)
                    for document in result.documents
                ),
                "error_count": len(
                    result.errors
                ),
                "duplicate_count": len(
                    result.duplicates
                ),
                "future_skipped": (
                    result.future_skipped
                ),
                "duplicates": (
                    result.duplicates
                ),
                "files": {
                    "documents.jsonl": sha256_file(
                        documents_path
                    ),
                    "blocks.jsonl": sha256_file(
                        blocks_path
                    ),
                    "errors.jsonl": sha256_file(
                        errors_path
                    ),
                },
            }

            manifest_path = (
                staging / "manifest.json"
            )

            manifest_path.write_text(
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            os.rename(
                staging,
                output_dir,
            )

        return output_dir / "manifest.json"