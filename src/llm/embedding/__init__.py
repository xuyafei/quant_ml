"""Financial text embedding package."""

from .encoder import EmbeddingConfig, TextEmbedder
from .similarity import (
    l2_normalize,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
)
from .financial_corpus import (
    FinancialDocument,
    build_demo_documents,
    filter_available_documents,
    save_embedding_corpus,
)

__all__ = [
    "EmbeddingConfig",
    "TextEmbedder",
    "l2_normalize",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "rank_by_similarity",
    "FinancialDocument",
    "build_demo_documents",
    "filter_available_documents",
    "save_embedding_corpus",
]