"""FAISS-based local financial vector store."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from .models import (
    SearchFilters,
    SearchResult,
    VectorDocument,
)


class VectorStoreError(RuntimeError):
    """Base exception for vector store operations."""


def sha256_file(path: Path) -> str:
    """Calculate a file checksum without loading it all."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def verify_file(
    path: Path,
    expected_hash: str,
) -> None:

    if not path.is_file():
        raise VectorStoreError(
            f"Missing file: {path}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        raise VectorStoreError(
            f"File checksum mismatch: {path}"
        )


def read_json(path: Path) -> dict[str, Any]:

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        result = json.load(file)

    if not isinstance(result, dict):
        raise VectorStoreError(
            f"Expected JSON object: {path}"
        )

    return result


def read_documents(
    path: Path,
) -> list[VectorDocument]:

    documents: list[VectorDocument] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            if not line.strip():
                raise VectorStoreError(
                    f"Empty document line: {line_number}"
                )

            try:

                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "Expected document object"
                    )

                document = VectorDocument.from_dict(
                    record
                )

            except (
                ValueError,
                TypeError,
                KeyError,
            ) as exc:

                raise VectorStoreError(
                    f"Invalid document at line "
                    f"{line_number}"
                ) from exc

            documents.append(document)

    return documents


def normalize_matrix(
    vectors: np.ndarray,
) -> np.ndarray:
    """Return finite contiguous float32 unit vectors."""

    matrix = np.asarray(
        vectors,
        dtype=np.float32,
    )

    if matrix.ndim != 2:
        raise ValueError(
            "Expected a 2D vector matrix"
        )

    if matrix.shape[1] == 0:
        raise ValueError(
            "Vector dimension cannot be zero"
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Vectors contain NaN or Inf"
        )

    # Use float64 for norm calculation.
    norms = np.linalg.norm(
        matrix.astype(np.float64),
        axis=1,
        keepdims=True,
    )

    if np.any(norms <= 1e-12):
        raise ValueError(
            "Cannot normalize zero vectors"
        )

    normalized = matrix / norms

    return np.ascontiguousarray(
        normalized,
        dtype=np.float32,
    )


class FinancialVectorStore:
    """Exact cosine search with metadata pre-filtering."""

    SCHEMA_VERSION = 1

    INDEX_TYPE = "IndexFlatIP"

    def __init__(
        self,
        embeddings: np.ndarray,
        documents: Sequence[VectorDocument],
        *,
        model_name: str,
        max_seq_length: int,
        query_prefix: str,
    ) -> None:

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):
            raise ValueError(
                "model_name cannot be empty"
            )

        if (
            type(max_seq_length) is not int
            or max_seq_length <= 0
        ):
            raise ValueError(
                "max_seq_length must be positive"
            )

        if not isinstance(query_prefix, str):
            raise TypeError(
                "query_prefix must be a string"
            )

        vectors = normalize_matrix(
            embeddings
        )

        if len(vectors) == 0:
            raise ValueError(
                "Cannot build an empty vector store"
            )

        if len(vectors) != len(documents):
            raise ValueError(
                "Vector count and document count differ"
            )

        document_ids: set[str] = set()

        for index, document in enumerate(
            documents
        ):

            if not isinstance(
                document,
                VectorDocument,
            ):
                raise TypeError(
                    "Invalid document type"
                )

            if document.embedding_index != index:
                raise ValueError(
                    "Document index does not match "
                    f"vector row: {index}"
                )

            if document.document_id in document_ids:
                raise ValueError(
                    "Duplicate document ID: "
                    f"{document.document_id}"
                )

            document_ids.add(
                document.document_id
            )

        self._vectors = vectors

        self._documents = tuple(documents)

        self._model_name = model_name

        self._max_seq_length = max_seq_length

        self._query_prefix = query_prefix

        self._index = faiss.IndexFlatIP(
            self.dimension
        )

        self._index.add(
            self._vectors
        )

        if self._index.ntotal != len(
            self._documents
        ):
            raise VectorStoreError(
                "FAISS index count mismatch"
            )

    @property
    def dimension(self) -> int:

        return int(
            self._vectors.shape[1]
        )

    @property
    def size(self) -> int:

        return len(self._documents)

    @property
    def model_name(self) -> str:

        return self._model_name

    @property
    def max_seq_length(self) -> int:

        return self._max_seq_length

    @property
    def query_prefix(self) -> str:

        return self._query_prefix

    @property
    def documents(
        self,
    ) -> tuple[VectorDocument, ...]:

        return self._documents

    def validate_encoder(
        self,
        *,
        model_name: str,
        dimension: int,
        max_seq_length: int,
        query_prefix: str,
    ) -> None:
        """Reject incompatible query encoders."""

        expected = (
            self.model_name,
            self.dimension,
            self.max_seq_length,
            self.query_prefix,
        )

        actual = (
            model_name,
            dimension,
            max_seq_length,
            query_prefix,
        )

        if expected != actual:
            raise VectorStoreError(
                "Embedding encoder is incompatible "
                "with the vector store. "
                f"Expected {expected!r}, "
                f"received {actual!r}"
            )

    @classmethod
    def from_embedding_corpus(
        cls,
        corpus_dir: Path,
    ) -> FinancialVectorStore:
        """Import the Day42 embedding corpus."""

        corpus_dir = Path(corpus_dir)

        try:

            manifest = read_json(
                corpus_dir / "manifest.json"
            )

            if manifest["schema_version"] != 1:
                raise VectorStoreError(
                    "Unsupported corpus schema"
                )

            if (
                manifest["embedding_file"]
                != "embeddings.npy"
                or manifest["document_file"]
                != "documents.jsonl"
            ):
                raise VectorStoreError(
                    "Unexpected corpus filenames"
                )

            vector_path = (
                corpus_dir / "embeddings.npy"
            )

            document_path = (
                corpus_dir / "documents.jsonl"
            )

            verify_file(
                vector_path,
                manifest["embedding_sha256"],
            )

            verify_file(
                document_path,
                manifest["document_sha256"],
            )

            vectors = np.load(
                vector_path,
                allow_pickle=False,
            )

            documents = read_documents(
                document_path
            )

            expected_shape = (
                manifest["document_count"],
                manifest["dimension"],
            )

            if vectors.shape != expected_shape:
                raise VectorStoreError(
                    "Corpus vector shape mismatch"
                )

            if len(documents) != expected_shape[0]:
                raise VectorStoreError(
                    "Corpus document count mismatch"
                )

            if (
                str(vectors.dtype)
                != manifest["dtype"]
            ):
                raise VectorStoreError(
                    "Corpus vector dtype mismatch"
                )

            if manifest["normalized"] is True:

                norms = np.linalg.norm(
                    vectors.astype(np.float64),
                    axis=1,
                )

                if not np.allclose(
                    norms,
                    1.0,
                    atol=1e-4,
                ):
                    raise VectorStoreError(
                        "Corpus claims normalized vectors "
                        "but vector norms are invalid"
                    )

            return cls(
                embeddings=vectors,
                documents=documents,
                model_name=manifest["model_name"],
                max_seq_length=manifest[
                    "max_seq_length"
                ],
                query_prefix=manifest[
                    "query_prefix"
                ],
            )

        except VectorStoreError:
            raise

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:

            raise VectorStoreError(
                f"Failed to load embedding corpus: "
                f"{corpus_dir}"
            ) from exc

    def _candidate_indices(
        self,
        filters: SearchFilters | None,
    ) -> np.ndarray:

        if (
            filters is None
            or not filters.is_active
        ):
            return np.arange(
                self.size,
                dtype=np.int64,
            )

        indices = [
            index
            for index, document
            in enumerate(self._documents)
            if filters.matches(document)
        ]

        return np.asarray(
            indices,
            dtype=np.int64,
        )

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        filters: SearchFilters | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """Search the eligible document universe."""

        if (
            type(top_k) is not int
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        if min_score is not None:

            if (
                not math.isfinite(min_score)
                or not -1.0 <= min_score <= 1.0
            ):
                raise ValueError(
                    "min_score must be between -1 and 1"
                )

        query = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query.shape != (self.dimension,):
            raise ValueError(
                "Query vector dimension mismatch: "
                f"expected {(self.dimension,)}, "
                f"received {query.shape}"
            )

        query = normalize_matrix(
            query.reshape(1, -1)
        )

        candidates = self._candidate_indices(
            filters
        )

        if len(candidates) == 0:
            return []

        k = min(
            top_k,
            len(candidates),
        )

        if len(candidates) == self.size:

            index = self._index

        else:

            # Exact search over the filtered universe.
            filtered_vectors = np.ascontiguousarray(
                self._vectors[candidates],
                dtype=np.float32,
            )

            index = faiss.IndexFlatIP(
                self.dimension
            )

            index.add(
                filtered_vectors
            )

        scores, local_indices = index.search(
            query,
            k,
        )

        results: list[SearchResult] = []

        for score, local_index in zip(
            scores[0],
            local_indices[0],
        ):

            local_index = int(local_index)

            # FAISS can use -1 for missing results.
            if local_index < 0:
                continue

            if local_index >= len(candidates):
                raise VectorStoreError(
                    "FAISS returned invalid document index"
                )

            global_index = int(
                candidates[local_index]
            )

            similarity = float(
                np.clip(score, -1.0, 1.0)
            )

            if (
                min_score is not None
                and similarity < min_score
            ):
                continue

            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    score=similarity,
                    document=self._documents[
                        global_index
                    ],
                )
            )

        return results

    def save(
        self,
        output_dir: Path,
    ) -> Path:
        """Save a new immutable vector store snapshot."""

        output_dir = Path(output_dir)

        if output_dir.exists():
            raise FileExistsError(
                f"Output directory already exists: "
                f"{output_dir}. "
                "Use a new snapshot directory."
            )

        output_dir.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=".vector_store_",
                dir=output_dir.parent,
            )
        )

        try:

            index_path = (
                staging_dir / "index.faiss"
            )

            vector_path = (
                staging_dir / "embeddings.npy"
            )

            document_path = (
                staging_dir / "documents.jsonl"
            )

            manifest_path = (
                staging_dir / "manifest.json"
            )

            faiss.write_index(
                self._index,
                str(index_path),
            )

            np.save(
                vector_path,
                self._vectors,
                allow_pickle=False,
            )

            with document_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                for document in self._documents:

                    file.write(
                        json.dumps(
                            asdict(document),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            manifest = {
                "schema_version": self.SCHEMA_VERSION,
                "index_type": self.INDEX_TYPE,
                "metric": "cosine_via_inner_product",
                "model_name": self.model_name,
                "dimension": self.dimension,
                "document_count": self.size,
                "dtype": "float32",
                "normalized": True,
                "max_seq_length": self.max_seq_length,
                "query_prefix": self.query_prefix,
                "faiss_version": getattr(
                    faiss,
                    "__version__",
                    "unknown",
                ),
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "files": {
                    "index.faiss": sha256_file(
                        index_path
                    ),
                    "embeddings.npy": sha256_file(
                        vector_path
                    ),
                    "documents.jsonl": sha256_file(
                        document_path
                    ),
                },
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

            if output_dir.exists():
                raise FileExistsError(
                    f"Output directory already exists: "
                    f"{output_dir}"
                )

            staging_dir.rename(
                output_dir
            )

        finally:

            if staging_dir.exists():

                shutil.rmtree(
                    staging_dir,
                    ignore_errors=True,
                )

        return (
            output_dir / "manifest.json"
        )

    @classmethod
    def load(
        cls,
        index_dir: Path,
    ) -> FinancialVectorStore:
        """Load a trusted local vector store snapshot."""

        index_dir = Path(index_dir)

        try:

            manifest = read_json(
                index_dir / "manifest.json"
            )

            if (
                manifest["schema_version"]
                != cls.SCHEMA_VERSION
            ):
                raise VectorStoreError(
                    "Unsupported vector store schema"
                )

            if (
                manifest["index_type"]
                != cls.INDEX_TYPE
            ):
                raise VectorStoreError(
                    "Unsupported FAISS index type"
                )

            if (
                manifest["metric"]
                != "cosine_via_inner_product"
                or manifest["normalized"] is not True
                or manifest["dtype"] != "float32"
            ):
                raise VectorStoreError(
                    "Invalid vector store configuration"
                )

            expected_files = {
                "index.faiss",
                "embeddings.npy",
                "documents.jsonl",
            }

            if set(manifest["files"]) != expected_files:
                raise VectorStoreError(
                    "Unexpected snapshot file list"
                )

            for filename in expected_files:

                verify_file(
                    index_dir / filename,
                    manifest["files"][filename],
                )

            vectors = np.load(
                index_dir / "embeddings.npy",
                allow_pickle=False,
            )

            expected_shape = (
                manifest["document_count"],
                manifest["dimension"],
            )

            if (
                vectors.shape != expected_shape
                or vectors.dtype != np.float32
            ):
                raise VectorStoreError(
                    "Snapshot vector format mismatch"
                )

            norms = np.linalg.norm(
                vectors.astype(np.float64),
                axis=1,
            )

            if not np.allclose(
                norms,
                1.0,
                atol=1e-4,
            ):
                raise VectorStoreError(
                    "Snapshot vectors are not normalized"
                )

            documents = read_documents(
                index_dir / "documents.jsonl"
            )

            if len(documents) != expected_shape[0]:
                raise VectorStoreError(
                    "Snapshot document count mismatch"
                )

            store = cls(
                embeddings=vectors,
                documents=documents,
                model_name=manifest["model_name"],
                max_seq_length=manifest[
                    "max_seq_length"
                ],
                query_prefix=manifest[
                    "query_prefix"
                ],
            )

            # Only deserialize locally trusted FAISS files.
            loaded_index = faiss.read_index(
                str(index_dir / "index.faiss")
            )

            if not isinstance(
                loaded_index,
                faiss.IndexFlatIP,
            ):
                raise VectorStoreError(
                    "Loaded index is not IndexFlatIP"
                )

            if loaded_index.d != store.dimension:
                raise VectorStoreError(
                    "Loaded index dimension mismatch"
                )

            if loaded_index.ntotal != store.size:
                raise VectorStoreError(
                    "Loaded index count mismatch"
                )

            if (
                loaded_index.metric_type
                != faiss.METRIC_INNER_PRODUCT
            ):
                raise VectorStoreError(
                    "Loaded index metric mismatch"
                )

            # Verify index rows still match saved vectors.
            for start in range(
                0,
                store.size,
                4096,
            ):

                count = min(
                    4096,
                    store.size - start,
                )

                reconstructed = (
                    loaded_index.reconstruct_n(
                        start,
                        count,
                    )
                )

                expected = store._vectors[
                    start:start + count
                ]

                if not np.allclose(
                    reconstructed,
                    expected,
                    atol=1e-6,
                    rtol=1e-5,
                ):
                    raise VectorStoreError(
                        "Index vectors do not match "
                        "snapshot vectors"
                    )

            store._index = loaded_index

            return store

        except VectorStoreError:
            raise

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:

            raise VectorStoreError(
                f"Failed to load vector store: "
                f"{index_dir}"
            ) from exc