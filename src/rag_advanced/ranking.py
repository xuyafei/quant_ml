"""Lexical ranking, weighted reciprocal rank fusion and neural reranking."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import jieba
import numpy as np

from src.llm.rag import RetrievedDocument
from src.llm.vector_store import VectorDocument


@dataclass(frozen=True)
class Hit:
    document: RetrievedDocument  # Day44 score always remains cosine.
    score: float                 # Current stage's score.

    @property
    def chunk_id(self) -> str:
        return self.document.document_id


TOKEN = re.compile(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for part in TOKEN.findall(text):
        if part.isascii():
            tokens.append(part.lower())
        else:
            tokens.extend(jieba.lcut(part))
    return tokens


class BM25Retriever:
    def __init__(
        self, rows: Sequence[VectorDocument], k1: float = 1.5, b: float = 0.75
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.k1, self.b = k1, b
        self.terms = {
            r.document_id: Counter(tokenize(f"{r.stock_code} {r.title} {r.content}"))
            for r in rows
        }

    def search(
        self, query: str, eligible: Sequence[RetrievedDocument], top_k: int
    ) -> list[Hit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        terms = list(dict.fromkeys(tokenize(query)))
        if not eligible or not terms:
            return []
        # Only eligible chunks contribute to N, average length and IDF.
        bags = [self.terms[d.document_id] for d in eligible]
        n = len(bags)
        lengths = [bag.total() for bag in bags]
        avg = sum(lengths) / n
        if not avg:
            return []
        idf = {}
        for term in terms:
            df = sum(term in bag for bag in bags)
            idf[term] = math.log1p((n - df + 0.5) / (df + 0.5))
        hits = []
        for doc, bag, length in zip(eligible, bags, lengths, strict=True):
            penalty = self.k1 * (1 - self.b + self.b * length / avg)
            score = sum(
                idf[t] * bag[t] * (self.k1 + 1) / (bag[t] + penalty)
                for t in terms if bag[t]
            )
            if score > 0:
                hits.append(Hit(doc, score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]], k: int = 60, top_k: int = 30,
    weights: Sequence[float] | None = None,
) -> list[Hit]:
    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings) or not any(weights):
        raise ValueError("Supply one weight per list, at least one positive")
    scores = defaultdict(float)
    docs = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be finite and non-negative")
        if not weight:
            continue
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk_id
            if key in seen:
                continue
            seen.add(key)
            scores[key] += weight / (k + rank)
            docs[key] = hit.document
    keys = sorted(scores, key=lambda key: (-scores[key], key))
    return [Hit(docs[key], scores[key]) for key in keys[:top_k]]


class Reranker(Protocol):
    def score(self, query: str, hits: Sequence[Hit]) -> Sequence[float]:
        """One score per pair, in input order."""
        raise NotImplementedError


class CrossEncoderReranker:
    def __init__(
        self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name, device=device, max_length=512, trust_remote_code=False
        )

    def score(self, query: str, hits: Sequence[Hit]) -> list[float]:
        pairs = [
            (query, f"{h.document.title}\n{h.document.content}") for h in hits
        ]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        return np.asarray(scores).reshape(-1).tolist()
