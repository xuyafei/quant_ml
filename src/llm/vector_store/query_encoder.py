"""Build a query encoder compatible with a FAISS snapshot."""

import sys

from src.llm.embedding import EmbeddingConfig, TextEmbedder

from .faiss_store import FinancialVectorStore


def build_query_encoder(store: FinancialVectorStore) -> TextEmbedder:
    """Use the snapshot's model settings and the local runtime device."""
    runtime = EmbeddingConfig.from_env()
    config = EmbeddingConfig(
        model_name=store.model_name,
        device=runtime.device,
        batch_size=runtime.batch_size,
        normalize=True,
        max_seq_length=store.max_seq_length,
        query_prefix=store.query_prefix,
    )

    if sys.platform == "darwin":
        # FAISS and PyTorch can load separate libomp copies on macOS.
        # Limit PyTorch's process-wide CPU parallelism before inference.
        import torch

        torch.set_num_threads(1)

    embedder = TextEmbedder(config)
    store.validate_encoder(
        model_name=config.model_name,
        dimension=embedder.dimension,
        max_seq_length=embedder.max_seq_length,
        query_prefix=config.query_prefix,
    )
    return embedder
