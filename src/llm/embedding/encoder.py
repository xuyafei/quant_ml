"""Local text embedding encoder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

DEFAULT_QUERY_PREFIX = (
    "为这个句子生成表示以用于检索相关文章："
)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the local embedding model."""

    model_name: str = DEFAULT_MODEL_NAME
    device: str = "cpu"
    batch_size: int = 16
    normalize: bool = True
    max_seq_length: int = 512
    query_prefix: str = DEFAULT_QUERY_PREFIX

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty")

        if not self.device.strip():
            raise ValueError("device cannot be empty")

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero"
            )

        if self.max_seq_length <= 0:
            raise ValueError(
                "max_seq_length must be greater than zero"
            )

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        """Create configuration from environment variables."""

        model_name = os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_MODEL_NAME,
        )

        # The default prefix is specific to our BGE model.
        # Other models may require a different instruction.
        default_prefix = (
            DEFAULT_QUERY_PREFIX
            if model_name == DEFAULT_MODEL_NAME
            else ""
        )

        return cls(
            model_name=model_name,
            device=os.getenv(
                "EMBEDDING_DEVICE",
                "cpu",
            ),
            batch_size=int(
                os.getenv(
                    "EMBEDDING_BATCH_SIZE",
                    "16",
                )
            ),
            max_seq_length=int(
                os.getenv(
                    "EMBEDDING_MAX_LENGTH",
                    "512",
                )
            ),
            query_prefix=os.getenv(
                "EMBEDDING_QUERY_PREFIX",
                default_prefix,
            ),
        )


class TextEmbedder:
    """Encode documents and queries into dense vectors."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        model: Any | None = None,
    ) -> None:

        self.config = (
            config or EmbeddingConfig.from_env()
        )

        # Dependency injection allows offline unit testing.
        self._model = (
            model
            if model is not None
            else self._load_model()
        )

        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if get_dimension is None:
            # Older sentence-transformers versions use the original name.
            get_dimension = self._model.get_sentence_embedding_dimension
        dimension = get_dimension()

        if dimension is None or int(dimension) <= 0:
            raise RuntimeError(
                "Invalid embedding dimension"
            )

        self._dimension = int(dimension)

        model_limit = getattr(
            self._model,
            "max_seq_length",
            None,
        )

        if model_limit is not None:
            self._model.max_seq_length = min(
                int(model_limit),
                self.config.max_seq_length,
            )
        else:
            self._model.max_seq_length = (
                self.config.max_seq_length
            )

    def _load_model(self) -> Any:
        """Load the SentenceTransformer model."""

        try:
            from sentence_transformers import (
                SentenceTransformer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it with: "
                "pip install sentence-transformers"
            ) from exc

        try:
            return SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                trust_remote_code=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load embedding model: "
                f"{self.config.model_name}, "
                f"device={self.config.device}"
            ) from exc

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_seq_length(self) -> int:
        return int(self._model.max_seq_length)

    @staticmethod
    def _validate_texts(
        texts: Sequence[str],
    ) -> list[str]:
        """Validate and clean input texts."""

        if isinstance(texts, str):
            raise TypeError(
                "Expected a sequence of strings, "
                "not a single string"
            )

        cleaned: list[str] = []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(
                    f"Text at index {index} "
                    "must be a string"
                )

            value = text.strip()

            if not value:
                raise ValueError(
                    f"Text at index {index} is empty"
                )

            cleaned.append(value)

        return cleaned

    def _encode(
        self,
        texts: Sequence[str],
        *,
        is_query: bool,
    ) -> np.ndarray:
        """Internal batch encoding implementation."""

        cleaned = self._validate_texts(texts)

        if not cleaned:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        if is_query and self.config.query_prefix:
            cleaned = [
                self.config.query_prefix + text
                for text in cleaned
            ]

        try:
            embeddings = self._model.encode(
                cleaned,
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=(
                    self.config.normalize
                ),
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "Embedding inference failed"
            ) from exc

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(cleaned),
            self.dimension,
        )

        if vectors.shape != expected_shape:
            raise RuntimeError(
                "Unexpected embedding shape: "
                f"{vectors.shape}, "
                f"expected {expected_shape}"
            )

        if not np.all(np.isfinite(vectors)):
            raise RuntimeError(
                "Embedding contains NaN or Inf"
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
        )

        if np.any(norms <= 1e-12):
            raise RuntimeError(
                "Embedding contains zero vectors"
            )

        if self.config.normalize:
            if not np.allclose(
                norms,
                1.0,
                atol=1e-4,
            ):
                raise RuntimeError(
                    "Embedding normalization failed"
                )

        return vectors

    def encode_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """Encode a batch of document texts."""

        return self._encode(
            texts,
            is_query=False,
        )

    def encode_queries(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """Encode a batch of search queries."""

        return self._encode(
            texts,
            is_query=True,
        )

    def encode_document(
        self,
        text: str,
    ) -> np.ndarray:
        """Encode a single document."""

        return self.encode_documents([text])[0]

    def encode_query(
        self,
        text: str,
    ) -> np.ndarray:
        """Encode a single query."""

        return self.encode_queries([text])[0]
