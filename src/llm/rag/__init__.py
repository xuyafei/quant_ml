"""Financial retrieval-augmented generation."""

from .models import (
    AnswerStatus,
    Citation,
    Claim,
    ClaimKind,
    Evidence,
    RAGAnswer,
    RAGResult,
    RetrievedDocument,
)

from .context_builder import ContextBuilder
from .engine import FinancialRAGEngine, RAGError
from .generator import OpenAICompatibleGenerator
from .retriever import FinancialRetriever

__all__ = [
    "AnswerStatus",
    "Citation",
    "Claim",
    "ClaimKind",
    "Evidence",
    "RAGAnswer",
    "RAGResult",
    "RetrievedDocument",
    "ContextBuilder",
    "FinancialRAGEngine",
    "RAGError",
    "OpenAICompatibleGenerator",
    "FinancialRetriever",
]