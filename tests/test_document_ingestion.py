from __future__ import annotations

import json

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from reportlab.pdfgen import canvas

from scripts.create_day46_demo import (
    create_pdf,
)

from src.llm.document_ingestion import (
    DocumentMetadata,
    DocumentParseError,
    KnowledgeBaseBuilder,
    ParserRouter,
    clean_table,
    clean_text,
    load_metadata,
    parse_datetime,
    serialize_table,
    sha256_file,
)


@pytest.fixture
def metadata() -> DocumentMetadata:

    return DocumentMetadata(
        document_id="DOC001",
        stock_code="DEMO001",
        title="测试公告",
        document_type="announcement",
        published_at=(
            "2026-01-01T18:00:00+08:00"
        ),
        available_at=(
            "2026-01-01T18:05:00+08:00"
        ),
        source="synthetic_test",
        file_path="test.txt",
        report_period="2025-12-31",
    )


def test_clean_text_preserves_financial_values():

    original = (
        "  净利润  -12.5%  \r\n"
        "金额：1,234.56万元"
    )

    result = clean_text(
        original
    )

    assert "-12.5%" in result
    assert "1,234.56万元" in result

    assert result == (
        "净利润 -12.5%\n"
        "金额：1,234.56万元"
    )


def test_clean_text_preserves_negation():

    text = "公司不存在重大经营风险"

    assert clean_text(text) == text


def test_clean_table_preserves_missing():

    rows = [
        ["指标", "金额"],
        ["净利润", None],
        ["收入", "0"],
    ]

    result = clean_table(
        rows
    )

    assert result[1][1] == ""
    assert result[2][1] == "0"


def test_serialize_table():

    rows = [
        ["指标", "2025年"],
        ["净利润", "18亿元"],
    ]

    text = serialize_table(
        rows
    )

    assert (
        "指标：净利润；2025年：18亿元"
        in text
    )


def test_datetime_requires_timezone():

    with pytest.raises(ValueError):
        parse_datetime(
            "2026-01-01T18:00:00"
        )


def test_invalid_available_time(
    metadata,
):

    with pytest.raises(ValueError):
        replace(
            metadata,
            available_at=(
                "2026-01-01T17:00:00+08:00"
            ),
        )


def test_invalid_report_period(
    metadata,
):

    with pytest.raises(ValueError):
        replace(
            metadata,
            report_period="2025-02-30",
        )


def test_html_parser(
    tmp_path: Path,
):

    path = tmp_path / "test.html"

    path.write_text(
        """
        <html>
            <body>
                <nav>网站导航</nav>
                <article>
                    <h1>业绩公告</h1>
                    <h2>财务指标</h2>
                    <p>净利润增长20%</p>
                    <table>
                        <tr>
                            <th>指标</th>
                            <th>金额</th>
                        </tr>
                        <tr>
                            <td>净利润</td>
                            <td>18亿元</td>
                        </tr>
                    </table>
                </article>
                <footer>版权信息</footer>
            </body>
        </html>
        """,
        encoding="utf-8",
    )

    result = ParserRouter().parse(
        path
    )

    text = "\n".join(
        block.text
        for block in result.blocks
    )

    assert "网站导航" not in text
    assert "版权信息" not in text
    assert "净利润增长20%" in text

    tables = [
        block
        for block in result.blocks
        if block.block_type == "table"
    ]

    assert len(tables) == 1

    assert tables[0].rows[1] == [
        "净利润",
        "18亿元",
    ]

    assert tables[0].section == (
        "业绩公告 / 财务指标"
    )


def test_html_merged_cells_warning(
    tmp_path: Path,
):

    path = tmp_path / "merged.html"

    path.write_text(
        """
        <table>
            <tr>
                <th colspan="2">财务指标</th>
            </tr>
            <tr>
                <td>净利润</td>
                <td>18亿元</td>
            </tr>
        </table>
        """,
        encoding="utf-8",
    )

    result = ParserRouter().parse(
        path
    )

    assert result.warnings

    assert not any(
        block.block_type == "table"
        for block in result.blocks
    )


def test_markdown_parser(
    tmp_path: Path,
):

    path = tmp_path / "test.md"

    path.write_text(
        """
# 公司研究报告

## 财务分析

| 指标 | 金额 |
| --- | --- |
| 收入 | 150亿元 |
        """.strip(),
        encoding="utf-8",
    )

    result = ParserRouter().parse(
        path
    )

    tables = [
        block
        for block in result.blocks
        if block.block_type == "table"
    ]

    assert len(tables) == 1

    assert tables[0].rows[1] == [
        "收入",
        "150亿元",
    ]


def test_pdf_parser(
    tmp_path: Path,
):

    path = tmp_path / "report.pdf"

    create_pdf(path)

    result = ParserRouter().parse(
        path
    )

    assert result.blocks

    assert all(
        block.page == 1
        for block in result.blocks
    )

    tables = [
        block
        for block in result.blocks
        if block.block_type == "table"
    ]

    assert len(tables) == 1

    assert [
        "Net Profit",
        "1800",
        "1500",
        "20%",
    ] in tables[0].rows

    assert not result.warnings


def test_blank_pdf_raises(
    tmp_path: Path,
):

    path = tmp_path / "blank.pdf"

    pdf = canvas.Canvas(
        str(path)
    )

    pdf.showPage()
    pdf.save()

    with pytest.raises(
        DocumentParseError
    ):
        ParserRouter().parse(
            path
        )


def test_unsupported_format(
    tmp_path: Path,
):

    path = tmp_path / "test.xyz"

    path.write_text(
        "test",
        encoding="utf-8",
    )

    with pytest.raises(
        DocumentParseError
    ):
        ParserRouter().parse(
            path
        )


def test_empty_text(
    tmp_path: Path,
):

    path = tmp_path / "empty.txt"

    path.write_text(
        " \n ",
        encoding="utf-8",
    )

    with pytest.raises(
        DocumentParseError
    ):
        ParserRouter().parse(
            path
        )


def test_point_in_time(
    tmp_path: Path,
    metadata,
):

    path = tmp_path / "test.txt"

    path.write_text(
        "净利润同比增长20%",
        encoding="utf-8",
    )

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    result = builder.build(
        [metadata],
        as_of=parse_datetime(
            "2026-01-01T18:03:00+08:00"
        ),
    )

    assert len(result.documents) == 0
    assert result.future_skipped == 1


def test_point_in_time_boundary(
    tmp_path: Path,
    metadata,
):

    path = tmp_path / "test.txt"

    path.write_text(
        "净利润同比增长20%",
        encoding="utf-8",
    )

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    result = builder.build(
        [metadata],
        as_of=parse_datetime(
            metadata.available_at
        ),
    )

    assert len(result.documents) == 1
    assert result.future_skipped == 0


def test_naive_as_of_rejected(
    tmp_path: Path,
    metadata,
):

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    with pytest.raises(ValueError):
        builder.build(
            [metadata],
            as_of=datetime(
                2026,
                1,
                1,
            ),
        )


def test_duplicate_detection(
    tmp_path: Path,
    metadata,
):

    content = "净利润增长20%"

    for name in [
        "test.txt",
        "copy.txt",
    ]:
        (tmp_path / name).write_text(
            content,
            encoding="utf-8",
        )

    duplicate = replace(
        metadata,
        document_id="DOC002",
        file_path="copy.txt",
    )

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    result = builder.build([
        metadata,
        duplicate,
    ])

    assert len(result.documents) == 1
    assert len(result.duplicates) == 1


def test_different_version_preserved(
    tmp_path: Path,
    metadata,
):

    (tmp_path / "test.txt").write_text(
        "净利润增长20%",
        encoding="utf-8",
    )

    version_two = replace(
        metadata,
        document_id="DOC002",
        version=2,
    )

    result = KnowledgeBaseBuilder(
        tmp_path
    ).build([
        metadata,
        version_two,
    ])

    assert len(result.documents) == 2


def test_duplicate_document_id_rejected(
    tmp_path: Path,
    metadata,
):

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    with pytest.raises(ValueError):
        builder.build([
            metadata,
            metadata,
        ])


def test_missing_file_recorded(
    tmp_path: Path,
    metadata,
):

    result = KnowledgeBaseBuilder(
        tmp_path
    ).build([
        metadata
    ])

    assert len(result.documents) == 0
    assert len(result.errors) == 1

    assert result.errors[0][
        "error_type"
    ] == "FileNotFoundError"


def test_strict_mode(
    tmp_path: Path,
    metadata,
):

    with pytest.raises(
        FileNotFoundError
    ):
        KnowledgeBaseBuilder(
            tmp_path
        ).build(
            [metadata],
            strict=True,
        )


def test_path_traversal_rejected(
    tmp_path: Path,
):

    builder = KnowledgeBaseBuilder(
        tmp_path
    )

    with pytest.raises(ValueError):
        builder.resolve_path(
            "../outside.txt"
        )


def test_save_knowledge_base(
    tmp_path: Path,
    metadata,
):

    input_dir = (
        tmp_path / "input"
    )

    input_dir.mkdir()

    (input_dir / "test.txt").write_text(
        "净利润增长20%",
        encoding="utf-8",
    )

    builder = KnowledgeBaseBuilder(
        input_dir
    )

    result = builder.build([
        metadata
    ])

    output_dir = (
        tmp_path / "output"
    )

    manifest_path = builder.save(
        result,
        output_dir,
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert manifest[
        "document_count"
    ] == 1

    assert manifest[
        "block_count"
    ] == 1

    documents_path = (
        output_dir / "documents.jsonl"
    )

    assert sha256_file(
        documents_path
    ) == manifest["files"][
        "documents.jsonl"
    ]

    record = json.loads(
        documents_path.read_text(
            encoding="utf-8"
        )
    )

    assert record[
        "document_id"
    ] == "DOC001"

    assert record[
        "content"
    ] == "净利润增长20%"

    with pytest.raises(
        FileExistsError
    ):
        builder.save(
            result,
            output_dir,
        )


def test_load_metadata(
    tmp_path: Path,
    metadata,
):

    from dataclasses import asdict

    path = tmp_path / "metadata.json"

    path.write_text(
        json.dumps([
            asdict(metadata)
        ]),
        encoding="utf-8",
    )

    records = load_metadata(
        path
    )

    assert len(records) == 1
    assert records[0] == metadata