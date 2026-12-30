"""Compare four rankings without changing questions, cutoff or timestamps."""

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime

# Keep the CLI stable with macOS FAISS and PyTorch in the same process.
if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")


from scripts.run_advanced_rag import AS_OF, QUESTION, build_retriever
from src.llm.vector_store import SearchFilters
from src.rag_advanced.metrics import evaluate_ranking, mean_metrics

CASES = [
    (QUESTION, {"D001:0", "D002:0", "D003:0"}),
    ("公司股份回购计划金额是多少？", {"D004:0"}),
    ("经营现金流下降的原因是什么？", {"D005:0"}),
    ("新生产线预计要花多少钱？", {"D007:0"}),
    ("海外业务面临什么外汇风险？", {"D008:0"}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    engine = build_retriever(args.device, not args.no_rerank)
    filters = SearchFilters(
        stock_codes=("DEMO045",), as_of=datetime.fromisoformat(AS_OF)
    )
    results = defaultdict(list)
    for query, relevant in CASES:
        trace = engine.search(query, filters=filters)
        stages = {
            "Dense": trace.dense_hits, "BM25": trace.sparse_hits,
            "Hybrid": trace.fused_hits,
        }
        if not args.no_rerank:
            stages["Rerank"] = trace.final_hits
        print(query)
        for stage, hits in stages.items():
            ids = [h.chunk_id for h in hits]
            print(stage, ids[:3])
            results[stage].append(evaluate_ranking(ids, relevant, k=3))
    print("method   Recall@3 Precision@3 Hit@3 MRR@3 NDCG@3")
    for stage, items in results.items():
        avg = mean_metrics(items)
        print(f"{stage:8} {avg.recall:.4f}   {avg.precision:.4f}      "
              f"{avg.hit_rate:.4f} {avg.reciprocal_rank:.4f} {avg.ndcg:.4f}")


if __name__ == "__main__":
    main()
