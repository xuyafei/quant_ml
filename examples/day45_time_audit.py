"""Exercise 5: independently audit returned evidence, including duplicates."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from src.llm.rag import RetrievedDocument
from src.llm.vector_store import SearchFilters
from src.llm.vector_store.models import parse_timestamp


@dataclass(frozen=True)
class AuditIssue:
    chunk_id: str
    issue_type: str


def audit_retrieval(
    hits: Sequence[RetrievedDocument], filters: SearchFilters
) -> list[AuditIssue]:
    if filters.as_of is None:
        raise ValueError("Historical audit requires as_of")
    seen = set()
    allowed = None if filters.stock_codes is None else set(filters.stock_codes)
    issues = []
    for doc in hits:
        key = doc.document_id
        if key in seen:
            issues.append(AuditIssue(key, "duplicate"))
        seen.add(key)
        if allowed is not None and doc.stock_code not in allowed:
            issues.append(AuditIssue(key, "stock_mismatch"))
        available = parse_timestamp(doc.available_at)
        if available > filters.as_of:
            issues.append(AuditIssue(key, "future_data"))
        if available < parse_timestamp(doc.published_at):
            issues.append(AuditIssue(key, "invalid_time_order"))
    return issues


def main() -> None:
    filters = SearchFilters(
        stock_codes=("DEMO045",),
        as_of=datetime.fromisoformat("2026-02-01T15:00:00+08:00"),
    )
    docs = []
    for key, day in zip("ABC", ("2025-10-28", "2026-03-20", "2026-04-25"),
                        strict=True):
        at = day + "T18:00:00+08:00"
        docs.append(RetrievedDocument(
            document_id=key + ":0", stock_code="DEMO045", title="模拟公告",
            content="教学记录", document_type="announcement",
            published_at=at, available_at=at, source="synthetic", score=0.8,
        ))
    for issue in audit_retrieval(docs, filters):
        print(issue.chunk_id, issue.issue_type)
    valid = [d for d in docs if not audit_retrieval([d], filters)]
    assert not audit_retrieval(valid, filters)
    print("Valid:", [doc.document_id for doc in valid])


if __name__ == "__main__":
    main()
