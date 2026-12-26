
from __future__ import annotations

import argparse
import sys

from pathlib import Path

from src.llm.financial_schema import (
    SourceDocument,
    FinancialReportAnalysis,
    AnnouncementAnalysis,
)

from src.llm.structured_output import (
    DeepSeekJSONClient,
    StructuredOutputService,
    StructuredOutputError,
    save_analysis,
)


# ============================================================
# 1. 项目根目录
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "llm"
    / "structured"
)


# ============================================================
# 2. 模拟财报
# ============================================================

FINANCIAL_REPORT_TEXT = """
华辰科技股份有限公司（虚构公司）
2025年年度报告摘要

报告期：2025年度。

公司2025年营业收入为120亿元，
上年同期营业收入为100亿元。

归属于上市公司股东的净利润为8亿元，
上年同期为9亿元。

经营活动产生的现金流量净额为5亿元，
上年同期为12亿元。

以上财务金额均以人民币计量。

公司营业收入保持增长，
但盈利能力和经营现金流有所下降。
""".strip()


# ============================================================
# 3. 模拟公告
# ============================================================

ANNOUNCEMENT_TEXT = """
华辰科技股份有限公司（虚构公司）
关于回购公司股份方案的公告

公告日期：2026年4月10日。

公司董事会于2026年4月9日审议通过
关于回购公司股份方案的议案。

公司拟使用自有资金回购公司股份，
回购资金总额上限为人民币2亿元。

本次回购尚未实际实施，
最终回购金额以实际执行结果为准。

回购股份拟用于员工持股计划。
""".strip()


# ============================================================
# 4. 创建文档
# ============================================================

def create_demo_documents() -> list[SourceDocument]:

    financial_report = SourceDocument(
        document_id="demo_report_2025",
        document_type="financial_report",
        source="synthetic_financial_report",
        available_at="2026-03-31T18:00:00+08:00",
        text=FINANCIAL_REPORT_TEXT,
    )

    announcement = SourceDocument(
        document_id="demo_announcement_20260410",
        document_type="announcement",
        source="synthetic_announcement",
        available_at="2026-04-10T18:00:00+08:00",
        text=ANNOUNCEMENT_TEXT,
    )

    return [
        financial_report,
        announcement,
    ]


# ============================================================
# 5. 打印分析摘要
# ============================================================

def print_analysis(result) -> None:

    analysis = result.analysis

    print("\n" + "=" * 60)

    print(f"文档 ID: {result.document_id}")
    print(f"模型: {result.model}")
    print(f"尝试次数: {result.attempts}")
    print(f"公司: {analysis.company_name}")
    print(f"摘要: {analysis.summary}")

    if isinstance(
        analysis,
        FinancialReportAnalysis,
    ):

        print(
            f"报告期: {analysis.report_period}"
        )

        print("\n财务指标：")

        for metric in analysis.metrics:

            print(
                f"  {metric.name}: "
                f"本期={metric.current}, "
                f"上期={metric.previous}, "
                f"单位={metric.unit}, "
                f"币种={metric.currency}, "
                f"同比={metric.growth_pct}%"
                if metric.growth_pct is not None
                else
                f"  {metric.name}: "
                f"本期={metric.current}, "
                f"上期={metric.previous}, "
                f"单位={metric.unit}, "
                "同比=N/A"
            )

    elif isinstance(
        analysis,
        AnnouncementAnalysis,
    ):

        print("\n公告事件：")

        for event in analysis.events:

            print(
                f"  事件类型: {event.event_type}"
            )

            print(
                f"  事件描述: {event.description}"
            )

            print(
                f"  事件日期: {event.event_date}"
            )

            print(
                f"  涉及金额: {event.amount} "
                f"{event.amount_unit}"
            )

            print(
                f"  标准化金额: {event.amount_base}"
            )


# ============================================================
# 6. 程序入口
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description="Day40 金融文档结构化分析"
    )

    parser.add_argument(
        "--type",
        choices=[
            "financial_report",
            "announcement",
            "all",
        ],
        default="all",
        help="需要分析的文档类型",
    )

    args = parser.parse_args()

    try:

        client = DeepSeekJSONClient()

        service = StructuredOutputService(
            client=client,
            max_attempts=3,
            max_tokens=2000,
            token_limit=4000,
        )

    except Exception as exc:

        print(
            f"客户端初始化失败: {exc}",
            file=sys.stderr,
        )

        return 1

    documents = create_demo_documents()

    failures = 0

    for document in documents:

        if (
            args.type != "all"
            and args.type != document.document_type
        ):
            continue

        print(
            f"\n开始分析: {document.document_id}"
        )

        try:

            result = service.analyze(document)

            output_path = (
                OUTPUT_DIR
                / f"{document.document_type}.json"
            )

            save_analysis(
                result=result,
                output_path=output_path,
            )

            print_analysis(result)

            print(
                f"\nJSON 已保存至: {output_path}"
            )

        except StructuredOutputError as exc:

            failures += 1

            print(
                f"结构化分析失败: {exc}",
                file=sys.stderr,
            )

        except Exception as exc:

            failures += 1

            print(
                f"分析异常: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
