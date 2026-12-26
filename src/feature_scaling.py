import numpy as np
import pandas as pd


def validate_scaling_columns(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """
    检查标准化输入。
    """

    required = [
        "symbol",
        "trade_date",
    ]

    missing = [
        col
        for col in required + feature_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    if not feature_columns:
        raise ValueError(
            "feature_columns不能为空"
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "feature_columns存在重复字段"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    for col in feature_columns:

        if not pd.api.types.is_numeric_dtype(
            df[col]
        ):
            raise TypeError(
                f"{col}不是数值类型"
            )


def cross_sectional_zscore(
    df: pd.DataFrame,
    feature_columns: list[str],
    suffix: str = "_zscore",
) -> pd.DataFrame:
    """
    按交易日期计算截面Z-Score。

    使用总体标准差ddof=0。

    如果某日标准差为0，
    则有效观测值标准化为0。

    原始NaN仍保留NaN。
    """

    validate_scaling_columns(
        df,
        feature_columns,
    )

    data = df.copy()

    for col in feature_columns:

        grouped = data.groupby(
            "trade_date"
        )[col]

        mean = grouped.transform("mean")

        std = grouped.transform(
            lambda x: x.std(ddof=0)
        )

        result = (
            data[col] - mean
        ) / std.replace(0, np.nan)

        # 对零方差的有效观测赋值0
        zero_std = (
            std.eq(0)
            & data[col].notna()
        )

        result = result.mask(
            zero_std,
            0.0,
        )

        data[f"{col}{suffix}"] = result

    return data


def cross_sectional_robust_scale(
    df: pd.DataFrame,
    feature_columns: list[str],
    suffix: str = "_robust",
) -> pd.DataFrame:
    """
    按交易日期进行稳健缩放。

    公式：
    (X - Median) / IQR
    """

    validate_scaling_columns(
        df,
        feature_columns,
    )

    data = df.copy()

    for col in feature_columns:

        grouped = data.groupby(
            "trade_date"
        )[col]

        median = grouped.transform(
            "median"
        )

        q1 = grouped.transform(
            lambda x: x.quantile(0.25)
        )

        q3 = grouped.transform(
            lambda x: x.quantile(0.75)
        )

        iqr = q3 - q1

        result = (
            data[col] - median
        ) / iqr.replace(0, np.nan)

        zero_iqr = (
            iqr.eq(0)
            & data[col].notna()
        )

        result = result.mask(
            zero_iqr,
            0.0,
        )

        data[f"{col}{suffix}"] = result

    return data


def build_scaling_report(
    df: pd.DataFrame,
    feature_columns: list[str],
    suffix: str = "_zscore",
) -> pd.DataFrame:
    """
    生成标准化质量报告。
    """

    records = []

    for col in feature_columns:

        scaled_col = f"{col}{suffix}"

        series = df[scaled_col]

        records.append({
            "feature": col,
            "scaled_feature": scaled_col,
            "count": int(series.count()),
            "missing_count": int(
                series.isna().sum()
            ),
            "mean": float(
                series.mean()
            ),
            "std": float(
                series.std(ddof=0)
            ),
            "min": float(
                series.min()
            ),
            "max": float(
                series.max()
            ),
        })

    return pd.DataFrame(records)