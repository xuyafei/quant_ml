"""Binary relevance, with every metric evaluated at the same cutoff."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from statistics import fmean


@dataclass(frozen=True)
class RetrievalMetrics:
    recall: float
    precision: float
    hit_rate: float
    reciprocal_rank: float
    ndcg: float


def evaluate_ranking(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5
) -> RetrievalMetrics:
    if type(k) is not int or k <= 0 or not relevant_ids:
        raise ValueError("Require a positive integer k and nonempty relevant IDs")
    seen = set()
    ranks = []
    for rank, key in enumerate(retrieved_ids[:k], 1):
        if key in relevant_ids and key not in seen:
            ranks.append(rank)
            seen.add(key)
    dcg = sum(1 / math.log2(r + 1) for r in ranks)
    ideal = min(k, len(relevant_ids))
    idcg = sum(1 / math.log2(r + 1) for r in range(1, ideal + 1))
    return RetrievalMetrics(
        recall=len(ranks) / len(relevant_ids), precision=len(ranks) / k,
        hit_rate=float(bool(ranks)), reciprocal_rank=1 / ranks[0] if ranks else 0.0,
        ndcg=dcg / idcg,
    )


def mean_metrics(items: Sequence[RetrievalMetrics]) -> RetrievalMetrics:
    if not items:
        raise ValueError("No queries to average")
    return RetrievalMetrics(**{
        f.name: fmean(getattr(item, f.name) for item in items)
        for f in fields(RetrievalMetrics)
    })
