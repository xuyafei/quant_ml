"""Day45 demo. All records are synthetic. No external chat API calls."""

import argparse
import os
import sys
from datetime import datetime

# Keep the CLI stable with macOS FAISS and PyTorch in the same process.
if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")


from src.llm.embedding import (
    EmbeddingConfig, FinancialDocument, TextEmbedder,
    build_demo_documents as day42_documents,
)
from src.llm.vector_store import SearchFilters
from src.rag_advanced.ranking import CrossEncoderReranker
from src.rag_advanced.retriever import AdvancedRetriever, RetrievalConfig

QUESTION = "为什么营业收入增长，归母净利润却下降？"
AS_OF = "2026-04-30T15:00:00+08:00"


def build_demo_documents() -> list[FinancialDocument]:
    # Separate issuer so Day42's forecast and today's results cannot be conflated.
    docs = day42_documents()
    records = [
        ("D001", "年度营业收入", "2025 年营业收入同比增长 18%。"),
        ("D002", "年度净利润", "2025 年归母净利润同比下降 12%。"),
        ("D003", "管理层经营分析", "原材料采购成本上涨导致毛利率下降，"
         "是增收但归母净利润下降的主要原因。"),
        ("D004", "股份回购计划", "公司拟以自有资金回购股份，金额上限为三亿元。"),
        ("D005", "经营现金流", "受客户回款延迟影响，经营现金流净额下降 25%。"),
        ("D006", "半年报", "2026 年上半年净利润增长的原因是原材料成本下降。"),
        ("D007", "资本开支", "公司将新增两条产线，预算总额为六亿元。"),
        ("D008", "风险提示", "汇率波动可能影响境外销售收入。"),
    ]
    for key, title, content in records:
        day = "2026-08-20" if key == "D006" else "2026-03-20"
        docs.append(FinancialDocument(
            document_id=key, stock_code="DEMO045", title=title, content=content,
            document_type="announcement", published_at=day + "T18:00:00+08:00",
            available_at=day + "T18:05:00+08:00", source="synthetic_day45",
        ))
    return docs


def build_retriever(
    device: str = "cpu", rerank: bool = True,
    config: RetrievalConfig = RetrievalConfig(),
) -> AdvancedRetriever:
    embedder = TextEmbedder(EmbeddingConfig(device=device))
    ranker = CrossEncoderReranker(device=device) if rerank else None
    return AdvancedRetriever(build_demo_documents(), embedder, ranker, config=config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=QUESTION)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--stock-code", default="DEMO045")
    parser.add_argument("--as-of", type=datetime.fromisoformat, default=AS_OF)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    try:
        filters = SearchFilters(stock_codes=(args.stock_code,), as_of=args.as_of)
        if not args.query.strip():
            raise ValueError("Query cannot be empty")
        config = RetrievalConfig(final_top_k=args.top_k)
        engine = build_retriever(args.device, not args.no_rerank, config)
        result = engine.search(args.query, filters=filters)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print("Synthetic documents |", args.query, "|", args.as_of.isoformat())
    for name, hits in vars(result).items():
        print(f"\n{name} ({len(hits)})")
        for i, hit in enumerate(hits, 1):
            print(f"{i}. {hit.chunk_id} {hit.score:.5f} {hit.document.title}")
            if name == "final_hits":
                print("  ", hit.document.content)
    print("Reranked:", engine.reranker is not None and bool(result.fused_hits))


if __name__ == "__main__":
    main()
