"""Vector similarity utilities."""

from __future__ import annotations

import numpy as np


EPSILON = 1e-12


def _validate_array(
    values: np.ndarray,
) -> np.ndarray:
    """Convert input to a finite float32 array."""

    array = np.asarray(
        values,
        dtype=np.float32,
    )

    if array.ndim not in (1, 2):
        raise ValueError(
            "Expected a 1D or 2D array"
        )

    if array.shape[-1] == 0:
        raise ValueError(
            "Vector dimension cannot be zero"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Vector contains NaN or Inf"
        )

    return array


def l2_normalize(
    vectors: np.ndarray,
) -> np.ndarray:
    """Normalize vectors along their last axis."""

    array = _validate_array(vectors)

    norms = np.linalg.norm(
        array,
        axis=-1,
        keepdims=True,
    )

    if np.any(norms <= EPSILON):
        raise ValueError(
            "Cannot normalize a zero vector"
        )

    return (
        array / norms
    ).astype(np.float32)


def cosine_similarity(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    """Calculate cosine similarity between two vectors."""

    a = _validate_array(vector_a)
    b = _validate_array(vector_b)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(
            "Both inputs must be 1D vectors"
        )

    if a.shape != b.shape:
        raise ValueError(
            "Vector dimensions do not match"
        )

    a = l2_normalize(a)
    b = l2_normalize(b)

    score = np.dot(a, b)

    return float(
        np.clip(score, -1.0, 1.0)
    )


def cosine_similarity_matrix(
    queries: np.ndarray,
    documents: np.ndarray,
) -> np.ndarray:
    """Calculate pairwise cosine similarities.

    Input:
        queries:   (Q, D)
        documents: (N, D)

    Output:
        scores:    (Q, N)
    """

    q = _validate_array(queries)
    d = _validate_array(documents)

    if q.ndim != 2 or d.ndim != 2:
        raise ValueError(
            "Queries and documents must be 2D matrices"
        )

    if q.shape[1] != d.shape[1]:
        raise ValueError(
            "Embedding dimensions do not match"
        )

    q = l2_normalize(q)
    d = l2_normalize(d)

    scores = q @ d.T

    return np.clip(
        scores,
        -1.0,
        1.0,
    ).astype(np.float32)


def rank_by_similarity(
    query: np.ndarray,
    documents: np.ndarray,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Rank documents by cosine similarity.

    Returns:
        A list of (document_index, similarity_score).
    """

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero"
        )

    q = _validate_array(query)
    d = _validate_array(documents)

    if q.ndim != 1:
        raise ValueError(
            "Query must be a 1D vector"
        )

    if d.ndim != 2:
        raise ValueError(
            "Documents must be a 2D matrix"
        )

    if q.shape[0] != d.shape[1]:
        raise ValueError(
            "Embedding dimensions do not match"
        )

    if len(d) == 0:
        return []

    scores = cosine_similarity_matrix(
        q.reshape(1, -1),
        d,
    )[0]

    k = min(top_k, len(scores))

    # Stable sorting makes tied results reproducible.
    indices = np.argsort(
        -scores,
        kind="stable",
    )[:k]

    return [
        (
            int(index),
            float(scores[index]),
        )
        for index in indices
    ]