"""Build bounded evidence context for financial RAG."""

from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Sequence

from .models import (
    Evidence,
    RetrievedDocument,
)


@dataclass(frozen=True)
class BuiltContext:

    text: str

    evidence: tuple[Evidence, ...]

    skipped_count: int

    @property
    def char_count(self) -> int:

        return len(self.text)


class ContextBuilder:
    """Build JSON evidence without truncating documents."""

    def __init__(
        self,
        max_context_chars: int = 12000,
    ) -> None:

        if (
            type(max_context_chars) is not int
            or max_context_chars < 2
        ):
            raise ValueError(
                "max_context_chars must be at least 2"
            )

        self.max_context_chars = (
            max_context_chars
        )

    @staticmethod
    def _serialize(
        evidence: Sequence[Evidence],
    ) -> str:

        return json.dumps(
            [
                item.to_dict()
                for item in evidence
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def build(
        self,
        documents: Sequence[RetrievedDocument],
    ) -> BuiltContext:

        selected: list[Evidence] = []

        seen_ids: set[str] = set()

        skipped_count = 0

        for document in documents:

            if document.document_id in seen_ids:

                skipped_count += 1

                continue

            candidate = Evidence(
                citation_id=(
                    f"S{len(selected) + 1}"
                ),
                document=document,
            )

            candidate_context = self._serialize(
                [*selected, candidate]
            )

            if (
                len(candidate_context)
                > self.max_context_chars
            ):

                skipped_count += 1

                continue

            selected.append(candidate)

            seen_ids.add(
                document.document_id
            )

        context = self._serialize(
            selected
        )

        return BuiltContext(
            text=context,
            evidence=tuple(selected),
            skipped_count=skipped_count,
        )