from __future__ import annotations

import argparse
import json

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


DEFAULT_OUTPUT = Path(
    "data/raw/financial_documents/day46_demo"
)


def create_pdf(path: Path) -> None:

    styles = getSampleStyleSheet()

    document = SimpleDocTemplate(
        str(path)
    )

    story = [
        Paragraph(
            "DEMO Corporation 2025 Annual Report",
            styles["Title"],
        ),
        Spacer(1, 20),
        Paragraph(
            "The following financial data "
            "is synthetic and for teaching only.",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph(
            "Unit: CNY million.",
            styles["Normal"],
        ),
        Spacer(1, 12),
    ]

    rows = [
        [
            "Metric",
            "2025",
            "2024",
            "YoY",
        ],
        [
            "Revenue",
            "15000",
            "12000",
            "25%",
        ],
        [
            "Net Profit",
            "1800",
            "1500",
            "20%",
        ],
        [
            "Operating Cash Flow",
            "2200",
            "1700",
            "29.41%",
        ],
    ]

    table = Table(
        rows,
        colWidths=[
            150,
            80,
            80,
            80,
        ],
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                1,
                colors.black,
            ),
            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "RIGHT",
            ),
        ])
    )

    story.append(table)

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Risk factors include raw material "
            "price volatility.",
            styles["Normal"],
        )
    )

    document.build(story)


def create_html(path: Path) -> None:

    html = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <title>业绩预增公告</title>
</head>
<body>
    <nav>首页 | 登录 | 网站导航</nav>

    <article>
        <h1>2025年度业绩预增公告</h1>

        <p>本公告为虚构教学数据。</p>

        <h2>一、业绩预告情况</h2>

        <p>公司预计2025年度归母净利润
        为17亿元至19亿元。</p>

        <table>
            <tr>
                <th>指标</th>
                <th>预计下限</th>
                <th>预计上限</th>
            </tr>
            <tr>
                <td>归母净利润</td>
                <td>17亿元</td>
                <td>19亿元</td>
            </tr>
        </table>

        <h2>二、业绩变化原因</h2>

        <p>主营业务收入增长，
        产品结构有所改善。</p>

        <h2>三、风险提示</h2>

        <p>上述数据未经审计，
        不代表最终年度报告结果。</p>
    </article>

    <footer>网站版权信息</footer>
    <script>console.log("ignore");</script>
</body>
</html>
"""

    path.write_text(
        html.strip(),
        encoding="utf-8",
    )


def create_markdown(path: Path) -> None:

    markdown = """
# DEMO公司研究报告

本报告仅用于教学，所有数据均为模拟数据。

## 一、经营分析

公司主营业务收入保持增长，
但原材料价格波动可能影响利润率。

## 二、盈利预测

| 财务指标 | 2026E | 2027E |
| --- | --- | --- |
| 营业收入 | 180亿元 | 210亿元 |
| 归母净利润 | 22亿元 | 26亿元 |

## 三、风险因素

- 行业竞争加剧。
- 原材料成本上升。
- 盈利预测存在不确定性。
"""

    path.write_text(
        markdown.strip(),
        encoding="utf-8",
    )


def create_metadata(path: Path) -> None:

    records = [
        {
            "document_id": "DEMO_AR_2025_V1",
            "stock_code": "DEMO001",
            "title": "DEMO公司2025年度报告",
            "document_type": "annual_report",
            "published_at": (
                "2026-03-20T18:00:00+08:00"
            ),
            "available_at": (
                "2026-03-20T18:05:00+08:00"
            ),
            "source": "synthetic_demo",
            "file_path": "annual_report.pdf",
            "report_period": "2025-12-31",
            "version": 1,
        },
        {
            "document_id": "DEMO_ANN_2025_V1",
            "stock_code": "DEMO001",
            "title": "2025年度业绩预增公告",
            "document_type": "announcement",
            "published_at": (
                "2026-01-25T18:00:00+08:00"
            ),
            "available_at": (
                "2026-01-25T18:05:00+08:00"
            ),
            "source": "synthetic_demo",
            "file_path": "announcement.html",
            "report_period": "2025-12-31",
            "version": 1,
        },
        {
            "document_id": "DEMO_RESEARCH_2026_V1",
            "stock_code": "DEMO001",
            "title": "DEMO公司研究报告",
            "document_type": "research_report",
            "published_at": (
                "2026-03-23T08:00:00+08:00"
            ),
            "available_at": (
                "2026-03-23T08:10:00+08:00"
            ),
            "source": "synthetic_demo",
            "file_path": "research_report.md",
            "report_period": None,
            "version": 1,
        },
    ]

    path.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="生成 Day46 金融文档教学数据"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    output_dir = args.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    create_pdf(
        output_dir / "annual_report.pdf"
    )

    create_html(
        output_dir / "announcement.html"
    )

    create_markdown(
        output_dir / "research_report.md"
    )

    create_metadata(
        output_dir / "metadata.json"
    )

    print("Day46 教学文档生成完成")

    for path in sorted(
        output_dir.iterdir()
    ):
        if path.is_file():
            print(
                f"{path.name}: "
                f"{path.stat().st_size} bytes"
            )

    print(
        f"输出目录: {output_dir}"
    )


if __name__ == "__main__":
    main()