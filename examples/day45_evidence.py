"""Inspect real retrieval and Day44 citation checks without a chat API."""

import json
import os
import sys
from datetime import datetime

if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from scripts.run_advanced_rag import AS_OF, QUESTION, build_retriever
from src.llm.rag import FinancialRAGEngine
from src.llm.vector_store import SearchFilters
from src.rag_advanced.metrics import evaluate_ranking


class EvidenceEcho:
    """Quote every selected chunk in this short synthetic corpus."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        claims = []
        for item in json.loads(user_prompt)["evidence"]:
            quote = item["content"]
            claims.append({
                "kind": "fact", "text": quote,
                "citations": [{"citation_id": item["citation_id"], "quote": quote}],
            })
        return json.dumps({
            "status": "partial", "claims": claims,
            "limitations": ["仅回显原文，用于验证引用链，不做因果推断。"],
        }, ensure_ascii=False)


def main() -> None:
    retriever = build_retriever()
    filters = SearchFilters(stock_codes=("DEMO045",),
                            as_of=datetime.fromisoformat(AS_OF))
    relevant = {"D001:0", "D002:0", "D003:0"}
    for k in (3, 4):
        engine = FinancialRAGEngine(
            retriever=retriever, generator=EvidenceEcho(),
            top_k=k, require_as_of=True,
        )
        result = engine.ask(QUESTION, filters=filters)
        ids = [e.document.document_id for e in result.evidence]
        metrics = evaluate_ranking(ids, relevant, k)
        print(f"K={k} recall={metrics.recall:.3f} "
              f"precision={metrics.precision:.3f} chars={result.context_chars}")
        for e in result.evidence:
            print(e.citation_id, e.document.document_id, e.document.content)


if __name__ == "__main__":
    main()
