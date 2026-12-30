"""Exercise 4: a transparent heuristic, not a learned router."""

import re
from dataclasses import replace

from src.rag_advanced.retriever import RetrievalConfig

EXACT = re.compile(
    r"(?<![A-Z0-9])(?:[0-9]{6}(?:.(?:SH|SZ|BJ))?|20[0-9]{2}Q[1-4]|"
    r"ROE|EPS|PE|PB)(?![A-Z0-9])|20[0-9]{2}年|第[一二三四]季度|"
    r"归母净利润|扣非净利润|营业收入", re.I
)
SEMANTIC = re.compile("为什么|原因|影响|如何|是否|意味着")


def route(query: str, config: RetrievalConfig) -> tuple[str, RetrievalConfig]:
    if not query.strip():
        raise ValueError("Empty query")
    exact = bool(EXACT.search(query))
    semantic = bool(SEMANTIC.search(query))
    if exact == semantic:
        return "balanced", replace(config, dense_weight=1.0, sparse_weight=1.0)
    if exact:
        return "exact", replace(config, dense_weight=0.6, sparse_weight=1.4)
    return "semantic", replace(config, dense_weight=1.4, sparse_weight=0.6)


def main() -> None:
    for query in ("600519.SH 2025Q3 归母净利润", "为什么公司盈利能力变差了？",
                  "公司经营情况", "为什么营业收入下降？"):
        label, cfg = route(query, RetrievalConfig())
        print(query, label, cfg.dense_weight, cfg.sparse_weight)


if __name__ == "__main__":
    main()
