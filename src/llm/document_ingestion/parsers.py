from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pdfplumber

from bs4 import BeautifulSoup, Tag
from markdown_it import MarkdownIt

from .cleaner import clean_table, clean_text
from .models import (
    DocumentBlock,
    ParseResult,
    serialize_table,
)


class DocumentParseError(RuntimeError):
    pass


class DocumentParser(Protocol):

    def parse(
        self,
        path: Path,
    ) -> ParseResult:
        raise NotImplementedError


class PDFParser:

    def parse(
        self,
        path: Path,
    ) -> ParseResult:

        blocks: list[DocumentBlock] = []
        warnings: list[str] = []

        with pdfplumber.open(path) as pdf:

            for page_number, page in enumerate(
                pdf.pages,
                start=1,
            ):
                tables = page.find_tables()

                table_boxes = [
                    table.bbox
                    for table in tables
                ]

                def outside_tables(obj: dict) -> bool:
                    """
                    排除表格区域内的字符，
                    避免正文和表格重复提取。
                    """
                    if obj.get("object_type") != "char":
                        return True

                    x = (
                        obj["x0"] + obj["x1"]
                    ) / 2

                    y = (
                        obj["top"] + obj["bottom"]
                    ) / 2

                    return not any(
                        x0 <= x <= x1
                        and top <= y <= bottom
                        for x0, top, x1, bottom
                        in table_boxes
                    )

                filtered_page = page.filter(
                    outside_tables
                )

                raw_text = (
                    filtered_page.extract_text()
                    or ""
                )

                text = clean_text(raw_text)

                page_has_content = False

                if text:
                    blocks.append(
                        DocumentBlock(
                            block_type="paragraph",
                            text=text,
                            page=page_number,
                        )
                    )

                    page_has_content = True

                for table_index, table in enumerate(
                    tables,
                    start=1,
                ):
                    rows = clean_table(
                        table.extract()
                    )

                    if not rows:
                        continue

                    table_text = serialize_table(
                        rows
                    )

                    if not table_text:
                        continue

                    blocks.append(
                        DocumentBlock(
                            block_type="table",
                            text=table_text,
                            page=page_number,
                            section=(
                                f"第{page_number}页"
                                f"表格{table_index}"
                            ),
                            rows=rows,
                        )
                    )

                    page_has_content = True

                if not page_has_content:
                    warnings.append(
                        f"第 {page_number} 页无可提取内容，"
                        "可能为空白页或需要 OCR"
                    )

        if not blocks:
            raise DocumentParseError(
                f"PDF 无可提取内容: {path.name}"
            )

        return ParseResult(
            blocks=blocks,
            warnings=warnings,
        )


class HTMLParser:

    REMOVED_TAGS = (
        "script",
        "style",
        "nav",
        "footer",
        "aside",
        "noscript",
        "iframe",
    )

    HEADING_TAGS = (
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    )

    CONTENT_TAGS = (
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "li",
        "pre",
        "table",
    )

    def parse(
        self,
        path: Path,
    ) -> ParseResult:

        html = path.read_text(
            encoding="utf-8"
        )

        return self.parse_html(html)

    def parse_html(
        self,
        html: str,
    ) -> ParseResult:

        soup = BeautifulSoup(
            html,
            "html.parser",
        )

        for tag in soup.find_all(
            self.REMOVED_TAGS
        ):
            tag.decompose()

        root = (
            soup.find("article")
            or soup.find("main")
            or soup.body
            or soup
        )

        blocks: list[DocumentBlock] = []
        warnings: list[str] = []

        section_stack: list[
            tuple[int, str]
        ] = []

        for tag in root.find_all(
            self.CONTENT_TAGS
        ):
            if not isinstance(tag, Tag):
                continue

            if tag.name != "table" and tag.find_parent(
                "table"
            ):
                continue

            if tag.name == "table" and tag.find_parent(
                "table"
            ):
                continue

            if tag.name in {"p", "li", "pre"}:
                if tag.find_parent(
                    ["p", "li", "pre"]
                ):
                    continue

            if tag.name in self.HEADING_TAGS:

                text = clean_text(
                    tag.get_text(" ", strip=True)
                )

                if not text:
                    continue

                level = int(tag.name[1])

                while (
                    section_stack
                    and section_stack[-1][0] >= level
                ):
                    section_stack.pop()

                section_stack.append(
                    (level, text)
                )

                section = " / ".join(
                    title
                    for _, title in section_stack
                )

                blocks.append(
                    DocumentBlock(
                        block_type="heading",
                        text=text,
                        section=section,
                    )
                )

                continue

            section = " / ".join(
                title
                for _, title in section_stack
            )

            if tag.name == "table":

                complex_table = any(
                    cell.get("rowspan", "1") != "1"
                    or cell.get("colspan", "1") != "1"
                    for cell in tag.find_all(
                        ["td", "th"]
                    )
                )

                if complex_table:
                    warnings.append(
                        "检测到合并单元格，"
                        "当前版本保留原始 HTML，"
                        "不推断行列对应关系"
                    )

                    blocks.append(
                        DocumentBlock(
                            block_type="paragraph",
                            text=str(tag),
                            section=section,
                        )
                    )

                    continue

                rows = []

                for tr in tag.find_all("tr"):
                    if tr.find_parent("table") is not tag:
                        continue

                    cells = tr.find_all(
                        ["td", "th"],
                        recursive=False,
                    )

                    if not cells:
                        continue

                    rows.append([
                        cell.get_text(
                            " ",
                            strip=True,
                        )
                        for cell in cells
                    ])

                rows = clean_table(rows)

                if not rows:
                    continue

                text = serialize_table(rows)

                if text:
                    blocks.append(
                        DocumentBlock(
                            block_type="table",
                            text=text,
                            section=section,
                            rows=rows,
                        )
                    )

                continue

            text = clean_text(
                tag.get_text(
                    " ",
                    strip=True,
                )
            )

            if text:
                blocks.append(
                    DocumentBlock(
                        block_type="paragraph",
                        text=text,
                        section=section,
                    )
                )

        if not blocks:
            fallback = clean_text(
                root.get_text(
                    "\n",
                    strip=True,
                )
            )

            if fallback:
                blocks.append(
                    DocumentBlock(
                        block_type="paragraph",
                        text=fallback,
                    )
                )

                warnings.append(
                    "未识别标准正文标签，"
                    "已使用纯文本回退"
                )

        if not blocks:
            raise DocumentParseError(
                "HTML 无可提取内容"
            )

        return ParseResult(
            blocks=blocks,
            warnings=warnings,
        )


class MarkdownParser:

    def __init__(self) -> None:
        self.markdown = MarkdownIt(
            "commonmark",
            {"html": False},
        ).enable("table")

        self.html_parser = HTMLParser()

    def parse(
        self,
        path: Path,
    ) -> ParseResult:

        markdown_text = path.read_text(
            encoding="utf-8"
        )

        html = self.markdown.render(
            markdown_text
        )

        return self.html_parser.parse_html(
            html
        )


class TextParser:

    def parse(
        self,
        path: Path,
    ) -> ParseResult:

        text = clean_text(
            path.read_text(
                encoding="utf-8"
            )
        )

        if not text:
            raise DocumentParseError(
                f"空文本文件: {path.name}"
            )

        blocks = [
            DocumentBlock(
                block_type="paragraph",
                text=paragraph,
            )
            for paragraph in text.split("\n\n")
            if paragraph.strip()
        ]

        return ParseResult(
            blocks=blocks
        )


class ParserRouter:

    def __init__(self) -> None:
        self.parsers: dict[
            str,
            DocumentParser,
        ] = {
            ".pdf": PDFParser(),
            ".html": HTMLParser(),
            ".htm": HTMLParser(),
            ".md": MarkdownParser(),
            ".markdown": MarkdownParser(),
            ".txt": TextParser(),
        }

    def parse(
        self,
        path: Path,
    ) -> ParseResult:

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"文档不存在: {path}"
            )

        suffix = path.suffix.lower()

        parser = self.parsers.get(
            suffix
        )

        if parser is None:
            raise DocumentParseError(
                f"不支持的文档格式: {suffix}"
            )

        return parser.parse(path)