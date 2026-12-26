import numpy as np
import pandas as pd


def validate_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    验证量化数据集基础结构。
    """

    required = [
        "symbol",
        "trade_date",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}"
        )

    data = df.copy()

    data["symbol"] = (
        data["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    data["trade_date"] = pd.to_datetime(
        data["trade_date"],
        errors="raise",
    )

    if data["symbol"].isna().any():
        raise ValueError("股票代码存在缺失")

    if data["trade_date"].isna().any():
        raise ValueError("交易日期存在缺失")

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    return data


def replace_infinite_values(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    将指定特征中的正负无穷值替换为NaN。
    """

    data = df.copy()

    data[feature_columns] = (
        data[feature_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    return data


def add_missing_indicators(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    为每个因子增加缺失标记。
    """

    data = df.copy()

    for col in feature_columns:

        data[f"{col}_missing"] = (
            data[col]
            .isna()
            .astype("int8")
        )

    return data


def winsorize_by_date(
    df: pd.DataFrame,
    feature_columns: list[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    """
    按交易日期进行截面分位数缩尾。
    """

    if not 0 <= lower_q < upper_q <= 1:
        raise ValueError(
            "分位数参数不合法"
        )

    data = df.copy()

    for col in feature_columns:

        grouped = data.groupby(
            "trade_date"
        )[col]

        lower = grouped.transform(
            lambda x: x.quantile(lower_q)
        )

        upper = grouped.transform(
            lambda x: x.quantile(upper_q)
        )

        data[col] = data[col].clip(
            lower=lower,
            upper=upper,
        )

    return data


def fill_missing_by_date(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    按交易日期使用截面中位数填充缺失值。

    如果某一天整个截面全部缺失，
    则保留NaN，不使用未来日期数据。
    """

    data = df.copy()

    for col in feature_columns:

        median = data.groupby(
            "trade_date"
        )[col].transform("median")

        data[col] = data[col].fillna(
            median
        )

    return data


def build_quality_report(
    before: pd.DataFrame,
    after: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    对比清洗前后的因子质量。
    """

    records = []

    for col in feature_columns:

        original = before[col]
        cleaned = after[col]

        records.append({
            "feature": col,
            "missing_before": int(
                original.isna().sum()
            ),
            "missing_after": int(
                cleaned.isna().sum()
            ),
            "missing_ratio_before": float(
                original.isna().mean()
            ),
            "missing_ratio_after": float(
                cleaned.isna().mean()
            ),
            "min_before": original.min(),
            "max_before": original.max(),
            "min_after": cleaned.min(),
            "max_after": cleaned.max(),
        })

    return pd.DataFrame(records)


def clean_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    统一执行量化因子清洗。

    流程：
    1. 基础验证
    2. 数值类型检查
    3. 无穷值处理
    4. 缺失标记
    5. 截面缩尾
    6. 截面中位数填充
    7. 质量报告
    """

    data = validate_dataset(df)

    missing_columns = [
        col
        for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少因子字段：{missing_columns}"
        )

    for col in feature_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="raise",
        )

    data = replace_infinite_values(
        data,
        feature_columns,
    )

    before = data.copy()

    data = add_missing_indicators(
        data,
        feature_columns,
    )

    data = winsorize_by_date(
        data,
        feature_columns,
        lower_q=lower_q,
        upper_q=upper_q,
    )

    data = fill_missing_by_date(
        data,
        feature_columns,
    )

    report = build_quality_report(
        before,
        data,
        feature_columns,
    )

    return data, report