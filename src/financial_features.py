import numpy as np
import pandas as pd


COLUMN_MAP = {
    "股票代码": "symbol",
    "代码": "symbol",

    "日期": "trade_date",
    "交易日期": "trade_date",

    "市盈率": "pe",
    "市盈率-动态": "pe",

    "市净率": "pb",

    "净资产收益率": "roe",
    "净资产收益率(%)": "roe",

    "20日动量": "momentum_20",
    "20日波动率": "volatility_20",
}


def normalize_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df = df.rename(
        columns=COLUMN_MAP
    )

    if df.columns.duplicated().any():
        raise ValueError(
            "字段标准化后存在重复列，请检查原始字段"
        )

    if "symbol" in df.columns:

        df["symbol"] = (
            df["symbol"]
            .astype("string")
            .str.zfill(6)
        )

    if "trade_date" in df.columns:

        df["trade_date"] = pd.to_datetime(
            df["trade_date"]
        )

    return df


def factor_quality_report(
    df: pd.DataFrame,
    factor_columns: list[str],
) -> pd.DataFrame:

    rows = []

    for col in factor_columns:

        if col not in df.columns:
            continue

        series = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        valid = series.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        rows.append({
            "factor": col,
            "count": valid.count(),
            "missing": valid.isna().sum(),
            "missing_ratio": valid.isna().mean(),
            "mean": valid.mean(),
            "std": valid.std(),
            "min": valid.min(),
            "p01": valid.quantile(0.01),
            "median": valid.median(),
            "p99": valid.quantile(0.99),
            "max": valid.max(),
        })

    return pd.DataFrame(rows)
