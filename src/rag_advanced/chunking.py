"""Split Day42 documents into traceable Day43 index rows."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from src.llm.embedding import FinancialDocument
from src.llm.vector_store import VectorDocument


@dataclass(frozen=True)
class Chunk:
    parent_id: str
    start: int
    end: int
    row: VectorDocument


@dataclass(frozen=True)
class SlidingWindowChunker:
    chunk_size: int = 500
    overlap: int = 100

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if type(self.overlap) is not int or not 0 <= self.overlap < self.chunk_size:
            raise ValueError("expected 0 <= overlap < chunk_size")

    def split(self, documents: Iterable[FinancialDocument]) -> list[Chunk]:
        chunks = []
        seen = set()
        for doc in documents:
            if doc.document_id in seen:
                raise ValueError(f"Duplicate document ID: {doc.document_id}")
            seen.add(doc.document_id)
            text = doc.content
            step = self.chunk_size - self.overlap
            for i, start in enumerate(range(0, len(text), step)):
                end = min(start + self.chunk_size, len(text))
                piece = text[start:end]
                if piece.strip():
                    part = replace(
                        doc, document_id=f"{doc.document_id}:{i}", content=piece
                    )
                    row = VectorDocument(
                        **asdict(part), embedding_index=len(chunks),
                        content_hash=part.content_hash,
                    )
                    chunks.append(Chunk(doc.document_id, start, end, row))
                if end == len(text):
                    break
        if not chunks:
            raise ValueError("Empty corpus")
        return chunks
