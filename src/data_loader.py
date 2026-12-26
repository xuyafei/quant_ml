import time

import akshare as ak
import pandas as pd


COLUMN_MAP = {
    "日期": "trade_date",
    "股票代码": "symbol",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "换手率": "turnover",
}

OUTPUT_COLUMNS = [
    "trade_date",
    "symbol",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "turnover",
    "source",
    "adjust",
]

VALID_ADJUST = {"hfq", "qfq", ""}


def fetch_stock(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str = "hfq",
) -> pd.DataFrame:
    """
    下载单只A股历史日线。

    adjust:
        "hfq" 后复权（默认，兼容原课程）
        "qfq" 前复权
        ""    未复权

    返回字段与原工程保持一致。

    volume:
        手

    turnover:
        百分数
    """

    symbol = str(symbol).zfill(6)

    if adjust not in VALID_ADJUST:
        raise ValueError(
            f"不支持的复权方式：{adjust!r}"
        )

    market = (
        "sh"
        if symbol.startswith(("6", "9"))
        else "sz"
    )

    df = ak.stock_zh_a_hist_tx(
        symbol=market + symbol,
        start_date=start_date,
        end_date=end_date,
        adjust=adjust,
        timeout=20,
    )

    if df is None or df.empty:
        raise ValueError(
            f"{symbol} 没有返回行情数据"
        )

    required = {
        "date",
        "open",
        "close",
        "high",
        "low",
        "volume",
        "amount",
        "turnover",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{symbol} 腾讯接口字段不完整："
            f"{sorted(missing)}"
        )

    df = df.rename(
        columns={"date": "trade_date"}
    ).copy()

    df["symbol"] = symbol

    # 与原工程保持一致：
    # 腾讯接口成交量为股，旧工程为手。
    df["volume"] = (
        pd.to_numeric(
            df["volume"],
            errors="raise",
        ) / 100.0
    )

    # 腾讯接口换手率为小数，
    # 旧工程使用百分数。
    df["turnover"] = (
        pd.to_numeric(
            df["turnover"],
            errors="raise",
        ) * 100.0
    )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "turnover",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="raise",
    )

    df["symbol"] = (
        df["symbol"]
        .astype(str)
        .str.zfill(6)
    )

    df["source"] = "tencent"
    df["adjust"] = (
        adjust if adjust else "none"
    )

    df = (
        df.sort_values("trade_date")
        .drop_duplicates(
            ["symbol", "trade_date"]
        )
        .reset_index(drop=True)
    )

    if df[numeric_columns].isna().any().any():
        raise ValueError(
            f"{symbol} 行情存在无效数值"
        )

    if (
        df[["open", "high", "low", "close"]]
        <= 0
    ).any().any():
        raise ValueError(
            f"{symbol} 存在非正价格"
        )

    return df[OUTPUT_COLUMNS].copy()


def fetch_stocks(
    symbols: list[str],
    start_date: str,
    end_date: str,
    adjust: str = "hfq",
) -> pd.DataFrame:
    """
    批量下载股票行情。

    默认hfq，兼容原有Day21～Day33。
    """

    if not symbols:
        raise ValueError(
            "股票列表不能为空"
        )

    frames = []
    failed = []

    for symbol in symbols:

        symbol = str(symbol).zfill(6)

        print(
            f"正在下载：{symbol}，"
            f"adjust={adjust!r}"
        )

        try:
            df = fetch_stock(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )

            frames.append(df)

            print(
                f"成功：{len(df)} 行"
            )

        except Exception as exc:
            failed.append(
                (symbol, str(exc))
            )

            print(
                f"下载失败：{symbol}，"
                f"原因：{exc}"
            )

        time.sleep(1)

    if failed:
        raise RuntimeError(
            "下载不完整，失败股票："
            f"{failed}"
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    return (
        result.sort_values(
            ["symbol", "trade_date"]
        )
        .reset_index(drop=True)
    )