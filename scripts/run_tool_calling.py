
from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import pandas as pd

from src.llm.stock_tools import (
    StockDataRepository,
    StockTools,
)

from src.llm.tool_registry import (
    build_stock_registry,
)

from src.llm.tool_calling import (
    DeepSeekToolClient,
    ToolCallingRunner,
    ToolRunResult,
)


# ============================================================
# 1. 工程路径
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

DEFAULT_MARKET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "stock_daily_unadjusted.parquet"
)


# ============================================================
# 2. 教学模拟行情
# ============================================================

def create_demo_market() -> pd.DataFrame:
    """
    所有价格均为教学模拟值。

    股票代码采用真实格式，
    但价格不代表对应股票的真实行情。
    """

    dates = [
        "20251201",
        "20251202",
        "20251203",
        "20251204",
        "20251205",
    ]

    rows = []

    samples = {
        "600519.SH": [
            100.0,
            102.0,
            101.0,
            105.0,
            108.0,
        ],
        "000858.SZ": [
            100.0,
            99.0,
            98.0,
            101.0,
            103.0,
        ],
    }

    for symbol, prices in samples.items():

        for trade_date, close in zip(
            dates,
            prices,
            strict=True,
        ):

            rows.append(
                {
                    "ts_code": symbol,
                    "trade_date": trade_date,
                    "close": close,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# 3. 创建行情仓库
# ============================================================

def create_repository(
    args: argparse.Namespace,
) -> StockDataRepository:

    if args.demo:

        return StockDataRepository(
            frame=create_demo_market(),
            as_of=args.as_of,
            source="synthetic_demo_market",
            price_basis="synthetic_unadjusted",
        )

    return StockDataRepository.from_parquet(
        path=Path(args.market_path),
        as_of=args.as_of,
        symbol_col=args.symbol_col,
        date_col=args.date_col,
        close_col=args.close_col,
    )


# ============================================================
# 4. 打印执行结果
# ============================================================

def print_result(
    result: ToolRunResult,
) -> None:

    print("\n" + "=" * 60)

    print(
        f"模型请求次数: "
        f"{result.model_calls}"
    )

    print(
        f"工具执行次数: "
        f"{len(result.tool_executions)}"
    )

    for index, execution in enumerate(
        result.tool_executions,
        start=1,
    ):

        print(
            f"\n[Tool {index}] "
            f"{execution.name}"
        )

        print(
            f"Call ID: "
            f"{execution.call_id}"
        )

        print(
            f"Arguments: "
            f"{execution.arguments}"
        )

        print("Result:")

        print(
            json.dumps(
                execution.result,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )

    print("\n" + "=" * 60)

    print("金融研究助手最终回答：")

    print(result.answer)


# ============================================================
# 5. 程序入口
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Day41 DeepSeek金融工具调用助手"
        )
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用教学模拟行情",
    )

    parser.add_argument(
        "--market-path",
        default=str(DEFAULT_MARKET_PATH),
        help="未复权行情Parquet路径",
    )

    parser.add_argument(
        "--symbol-col",
        default="ts_code",
    )

    parser.add_argument(
        "--date-col",
        default="trade_date",
    )

    parser.add_argument(
        "--close-col",
        default="close",
    )

    parser.add_argument(
        "--as-of",
        required=True,
        help="研究截止日，YYYY-MM-DD",
    )

    parser.add_argument(
        "--question",
        required=True,
        help="金融研究问题",
    )

    parser.add_argument(
        "--require-tool",
        action="store_true",
        help="要求至少一次工具调用成功",
    )

    parser.add_argument(
        "--show-schema",
        action="store_true",
        help="打印注册工具的JSON Schema",
    )

    args = parser.parse_args()

    try:

        repository = create_repository(
            args
        )

        stock_tools = StockTools(
            repository
        )

        registry = build_stock_registry(
            stock_tools
        )

        print(
            f"数据来源: {repository.source}"
        )

        print(
            f"研究截止日: "
            f"{repository.as_of}"
        )

        print(
            f"已注册工具: "
            f"{registry.names()}"
        )

        if args.demo:

            print(
                "注意：当前使用教学模拟行情，"
                "不代表真实股票价格。"
            )

        if args.show_schema:

            print(
                json.dumps(
                    registry.schemas(),
                    ensure_ascii=False,
                    indent=2,
                )
            )

        client = DeepSeekToolClient()

        runner = ToolCallingRunner(
            client=client,
            registry=registry,
            as_of=repository.as_of.isoformat(),
            max_rounds=6,
            max_tool_calls=10,
            require_successful_tool=(
                args.require_tool
            ),
        )

        question = args.question

        if args.demo:

            question = (
                "本次数据为教学模拟行情，"
                "请在最终回答中明确说明。\n"
                + question
            )

        result = runner.run(question)

        print_result(result)

        return 0

    except Exception as exc:

        print(
            f"运行失败: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
