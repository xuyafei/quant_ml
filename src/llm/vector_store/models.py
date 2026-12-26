"""Data models for financial vector search."""

from __future__ import annotations

import hashlib
import math

from dataclasses import dataclass
from datetime import datetime
from typing import Any


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO timestamp with timezone information."""

    if not isinstance(value, str):
        raise TypeError("Timestamp must be a string")

    result = datetime.fromisoformat(value)

    if (
        result.tzinfo is None
        or result.utcoffset() is None
    ):
        raise ValueError(
            "Timestamp must contain timezone information"
        )

    return result


@dataclass(frozen=True)
class VectorDocument:
    """Document metadata aligned with a vector row."""

    embedding_index: int
    document_id: str
    stock_code: str
    title: str
    content: str
    document_type: str
    published_at: str
    available_at: str
    source: str
    content_hash: str

    def __post_init__(self) -> None:

        if (
            type(self.embedding_index) is not int
            or self.embedding_index < 0
        ):
            raise ValueError(
                "embedding_index must be a non-negative integer"
            )

        fields = {
            "document_id": self.document_id,
            "stock_code": self.stock_code,
            "title": self.title,
            "content": self.content,
            "document_type": self.document_type,
            "source": self.source,
            "content_hash": self.content_hash,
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

        published = parse_timestamp(
            self.published_at
        )

        available = parse_timestamp(
            self.available_at
        )

        if available < published:
            raise ValueError(
                "available_at cannot be earlier "
                "than published_at"
            )

        expected_hash = hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()

        if self.content_hash != expected_hash:
            raise ValueError(
                f"Content hash mismatch: "
                f"{self.document_id}"
            )

    @property
    def text(self) -> str:

        return (
            f"标题：{self.title}\n"
            f"正文：{self.content}"
        )

    @property
    def available_datetime(self) -> datetime:

        return parse_timestamp(
            self.available_at
        )

    @classmethod
    def from_dict(
        cls,
        record: dict[str, Any],
    ) -> VectorDocument:

        return cls(**record)


@dataclass(frozen=True)
class SearchFilters:
    """Metadata filters applied before vector search."""

    stock_codes: tuple[str, ...] | None = None

    document_types: tuple[str, ...] | None = None

    available_from: datetime | None = None

    as_of: datetime | None = None

    def __post_init__(self) -> None:

        for name, values in (
            ("stock_codes", self.stock_codes),
            ("document_types", self.document_types),
        ):

            if values is None:
                continue

            if not isinstance(values, tuple):
                raise TypeError(
                    f"{name} must be a tuple"
                )

            for value in values:

                if (
                    not isinstance(value, str)
                    or not value.strip()
                ):
                    raise ValueError(
                        f"Invalid value in {name}"
                    )

        for name, value in (
            ("available_from", self.available_from),
            ("as_of", self.as_of),
        ):

            if value is None:
                continue

            if not isinstance(value, datetime):
                raise TypeError(
                    f"{name} must be a datetime"
                )

            if (
                value.tzinfo is None
                or value.utcoffset() is None
            ):
                raise ValueError(
                    f"{name} must contain timezone information"
                )

        if (
            self.available_from is not None
            and self.as_of is not None
            and self.available_from > self.as_of
        ):
            raise ValueError(
                "available_from cannot be later than as_of"
            )

    @property
    def is_active(self) -> bool:

        return any(
            value is not None
            for value in (
                self.stock_codes,
                self.document_types,
                self.available_from,
                self.as_of,
            )
        )

    def matches(
        self,
        document: VectorDocument,
    ) -> bool:

        if (
            self.stock_codes is not None
            and document.stock_code
            not in self.stock_codes
        ):
            return False

        if (
            self.document_types is not None
            and document.document_type
            not in self.document_types
        ):
            return False

        available = document.available_datetime

        if (
            self.available_from is not None
            and available < self.available_from
        ):
            return False

        if (
            self.as_of is not None
            and available > self.as_of
        ):
            return False

        return True


@dataclass(frozen=True)
class SearchResult:
    """A ranked financial document."""

    rank: int
    score: float
    document: VectorDocument

    def __post_init__(self) -> None:

        if self.rank <= 0:
            raise ValueError(
                "rank must be positive"
            )

        if not math.isfinite(self.score):
            raise ValueError(
                "score must be finite"
            )

        if not -1.0 <= self.score <= 1.0:
            raise ValueError(
                "score must be between -1 and 1"
            )