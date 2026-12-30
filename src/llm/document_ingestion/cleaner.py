from __future__ import annotations

import re
import unicodedata


CONTROL_CHAR_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

HORIZONTAL_SPACE_PATTERN = re.compile(
    r"[ \t]+"
)

MULTIPLE_NEWLINE_PATTERN = re.compile(
    r"\n{3,}"
)


def clean_text(text: str) -> str:
    """
    保守清洗金融文本。

    保留：
    - 数字
    - 正负号
    - 百分号
    - 括号
    - 日期
    - 股票代码
    - 金融单位
    """
    if not isinstance(text, str):
        raise TypeError(
            "text 必须为字符串"
        )

    text = unicodedata.normalize(
        "NFC",
        text,
    )

    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    text = text.replace(
        "\u00a0",
        " ",
    )

    text = text.replace(
        "\u3000",
        " ",
    )

    text = CONTROL_CHAR_PATTERN.sub(
        "",
        text,
    )

    lines = []

    for line in text.split("\n"):
        line = HORIZONTAL_SPACE_PATTERN.sub(
            " ",
            line,
        ).strip()

        lines.append(line)

    text = "\n".join(lines)

    text = MULTIPLE_NEWLINE_PATTERN.sub(
        "\n\n",
        text,
    )

    return text.strip()


def clean_table(
    rows: list[list[str | None]],
) -> list[list[str]]:
    """
    清洗表格单元格。

    None 转换为空字符串，而不是 0。
    """
    result = []

    for row in rows:
        cleaned_row = []

        for cell in row:
            value = (
                ""
                if cell is None
                else str(cell)
            )

            cleaned_row.append(
                clean_text(value)
            )

        result.append(cleaned_row)

    return result