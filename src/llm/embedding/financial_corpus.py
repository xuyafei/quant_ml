"""Financial documents and embedding persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np


def _parse_datetime(value: str) -> datetime:
    """Parse an ISO timestamp with timezone information."""

    result = datetime.fromisoformat(value)

    if result.tzinfo is None:
        raise ValueError(
            "Timestamp must contain timezone information"
        )

    if result.utcoffset() is None:
        raise ValueError(
            "Invalid timezone information"
        )

    return result


@dataclass(frozen=True)
class FinancialDocument:
    """A financial text document with point-in-time metadata."""

    document_id: str
    stock_code: str
    title: str
    content: str
    document_type: str
    published_at: str
    available_at: str
    source: str

    def __post_init__(self) -> None:
        fields = {
            "document_id": self.document_id,
            "stock_code": self.stock_code,
            "title": self.title,
            "content": self.content,
            "document_type": self.document_type,
            "source": self.source,
        }

        for name, value in fields.items():
            if not isinstance(value, str):
                raise TypeError(
                    f"{name} must be a string"
                )

            if not value.strip():
                raise ValueError(
                    f"{name} cannot be empty"
                )

        published = _parse_datetime(
            self.published_at
        )

        available = _parse_datetime(
            self.available_at
        )

        if available < published:
            raise ValueError(
                "available_at cannot be earlier "
                "than published_at"
            )

    @property
    def text(self) -> str:
        """Text passed to the embedding model."""

        return (
            f"标题：{self.title}\n"
            f"正文：{self.content}"
        )

    @property
    def content_hash(self) -> str:
        """Stable fingerprint of the encoded text."""

        return hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()


def build_demo_documents() -> list[FinancialDocument]:
    """Create synthetic financial texts for teaching.

    These documents do not describe real companies
    or actual market events.
    """

    records = [
        (
            "DOC001",
            "DEMO001",
            "年度业绩预增公告",
            "公司预计年度净利润同比增长30%至50%，"
            "主要原因是主营业务收入增加及毛利率改善。",
            "announcement",
        ),
        (
            "DOC002",
            "DEMO002",
            "公司盈利水平显著改善",
            "受益于产品销量提升和生产成本下降，"
            "企业全年盈利能力明显增强。",
            "news",
        ),
        (
            "DOC003",
            "DEMO003",
            "年度业绩预减公告",
            "公司预计年度净利润同比下降40%，"
            "主要受到市场需求疲软和原材料成本上涨影响。",
            "announcement",
        ),
        (
            "DOC004",
            "DEMO004",
            "董事长辞职公告",
            "公司董事长因个人原因辞去相关职务，"
            "董事会将按照规定选举新任董事长。",
            "announcement",
        ),
        (
            "DOC005",
            "DEMO005",
            "股份回购计划",
            "公司计划使用自有资金回购部分股份，"
            "回购资金总额预计为人民币两亿元。",
            "announcement",
        ),
        (
            "DOC006",
            "DEMO006",
            "公司债务违约风险提示",
            "公司因流动性紧张未能按期偿还部分债务，"
            "正在与债权人协商债务重组方案。",
            "announcement",
        ),
        (
            "DOC007",
            "DEMO007",
            "新能源汽车行业需求增长",
            "新能源汽车市场销量持续提升，"
            "行业需求增长带动产业链企业订单增加。",
            "news",
        ),
        (
            "DOC008",
            "DEMO008",
            "货币政策调整",
            "相关政策提出保持流动性合理充裕，"
            "进一步降低实体经济融资成本。",
            "news",
        ),
    ]

    documents: list[FinancialDocument] = []

    for index, record in enumerate(records):
        (
            document_id,
            stock_code,
            title,
            content,
            document_type,
        ) = record

        day = index + 1

        documents.append(
            FinancialDocument(
                document_id=document_id,
                stock_code=stock_code,
                title=title,
                content=content,
                document_type=document_type,
                published_at=(
                    f"2025-01-{day:02d}T18:00:00+08:00"
                ),
                available_at=(
                    f"2025-01-{day:02d}T18:05:00+08:00"
                ),
                source="synthetic_demo",
            )
        )

    return documents


def filter_available_documents(
    documents: Sequence[FinancialDocument],
    as_of: datetime,
) -> list[FinancialDocument]:
    """Return documents available at the research timestamp."""

    if (
        as_of.tzinfo is None
        or as_of.utcoffset() is None
    ):
        raise ValueError(
            "as_of must contain timezone information"
        )

    return [
        document
        for document in documents
        if _parse_datetime(
            document.available_at
        ) <= as_of
    ]


def save_embedding_corpus(
    documents: Sequence[FinancialDocument],
    embeddings: np.ndarray,
    output_dir: Path,
    *,
    model_name: str,
    normalized: bool,
    max_seq_length: int,
    query_prefix: str,
) -> Path:
    """Save embeddings, metadata and a corpus manifest."""

    vectors = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if not model_name.strip():
        raise ValueError(
            "model_name cannot be empty"
        )

    if vectors.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D matrix"
        )

    if len(documents) != len(vectors):
        raise ValueError(
            "Document count and embedding count differ"
        )

    if len(documents) == 0:
        raise ValueError(
            "Cannot save an empty corpus"
        )

    if vectors.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero"
        )

    if not np.all(np.isfinite(vectors)):
        raise ValueError(
            "Embeddings contain NaN or Inf"
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    if np.any(norms <= 1e-12):
        raise ValueError(
            "Embeddings contain zero vectors"
        )

    if normalized and not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise ValueError(
            "Expected normalized embeddings"
        )

    document_ids = [
        doc.document_id
        for doc in documents
    ]

    if len(set(document_ids)) != len(document_ids):
        raise ValueError(
            "Duplicate document IDs"
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_path = (
        output_dir / "embeddings.npy"
    )

    document_path = (
        output_dir / "documents.jsonl"
    )

    manifest_path = (
        output_dir / "manifest.json"
    )

    np.save(
        vector_path,
        vectors,
        allow_pickle=False,
    )

    with document_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for index, document in enumerate(documents):
            record = {
                "embedding_index": index,
                **asdict(document),
                "content_hash": document.content_hash,
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest = {
        "schema_version": 1,
        "model_name": model_name,
        "dimension": int(vectors.shape[1]),
        "document_count": len(documents),
        "dtype": str(vectors.dtype),
        "normalized": normalized,
        "max_seq_length": max_seq_length,
        "query_prefix": query_prefix,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_file": vector_path.name,
        "document_file": document_path.name,
        "embedding_sha256": hashlib.sha256(
            vector_path.read_bytes()
        ).hexdigest(),
        "document_sha256": hashlib.sha256(
            document_path.read_bytes()
        ).hexdigest(),
    }

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return manifest_path