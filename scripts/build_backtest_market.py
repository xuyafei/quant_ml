from pathlib import Path

import pandas as pd

from src.data_loader import fetch_stocks


SOURCE_PATH = Path(
    "data/raw/stock_daily.parquet"
)

OUTPUT_PATH = Path(
    "data/raw/stock_daily_unadjusted.parquet"
)


def main():

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"找不到原始行情：{SOURCE_PATH}"
        )

    original = pd.read_parquet(
        SOURCE_PATH
    )

    required = {
        "trade_date",
        "symbol",
        "adjust",
    }

    missing = required - set(
        original.columns
    )

    if missing:
        raise ValueError(
            f"原始行情缺少字段：{sorted(missing)}"
        )

    if set(original["adjust"].dropna()) != {"hfq"}:
        raise ValueError(
            "原始行情并非全部后复权数据，"
            "请先检查数据来源"
        )

    original["trade_date"] = pd.to_datetime(
        original["trade_date"]
    )

    symbols = sorted(
        original["symbol"]
        .astype(str)
        .str.zfill(6)
        .unique()
        .tolist()
    )

    start_date = (
        original["trade_date"]
        .min()
        .strftime("%Y%m%d")
    )

    end_date = (
        original["trade_date"]
        .max()
        .strftime("%Y%m%d")
    )

    print("=" * 60)
    print("Day34：构建未复权交易行情")
    print("=" * 60)

    print("股票数量：", len(symbols))
    print("开始日期：", start_date)
    print("结束日期：", end_date)
    print("数据来源：Tencent")
    print("复权方式：未复权")

    market = fetch_stocks(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        adjust="",
    )

    if set(market["adjust"]) != {"none"}:
        raise ValueError(
            "下载结果复权标识异常"
        )

    if set(market["symbol"]) != set(symbols):
        raise ValueError(
            "下载股票池与原股票池不一致"
        )

    if market.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复股票日期"
        )

    # 比较原有数据与新数据的日期覆盖。
    original_keys = set(
        zip(
            original["symbol"]
            .astype(str)
            .str.zfill(6),
            original["trade_date"],
        )
    )

    market_keys = set(
        zip(
            market["symbol"],
            market["trade_date"],
        )
    )

    missing_keys = (
        original_keys - market_keys
    )

    if missing_keys:
        examples = sorted(
            missing_keys
        )[:10]

        raise ValueError(
            "未复权数据缺少原始行情日期，"
            f"缺失数量：{len(missing_keys)}，"
            f"示例：{examples}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    market.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print("\n下载完成！")
    print("保存位置：", OUTPUT_PATH)
    print("总记录数：", len(market))
    print(
        "股票数量：",
        market["symbol"].nunique(),
    )
    print(
        "复权方式：",
        market["adjust"].unique().tolist(),
    )

    print("\n行情示例：")
    print(
        market.head(5).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()