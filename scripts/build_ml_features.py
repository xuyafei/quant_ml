"""对 Day21 日频因子表检查质量并导出，不执行 PIT 合并或未来泄漏审计。"""

from pathlib import Path

import pandas as pd

from src.financial_features import (
    normalize_columns,
    factor_quality_report,
)


INPUT_PATH = Path(
    "data/processed/features.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/ml_features.parquet"
)

REPORT_PATH = Path(
    "data/processed/factor_quality.csv"
)


def main():

    print("输入须为 Day21 日频因子表；单独的财务披露记录须先完成 PIT 合并。")
    print("本程序仅检查结构和质量；训练前仍须完成实际数据源的时间可得性审计。")

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"找不到Day21数据：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    df = normalize_columns(df)

    required_columns = [
        "symbol",
        "trade_date",
    ]

    for col in required_columns:

        if col not in df.columns:

            raise ValueError(
                f"缺少必要字段：{col}"
            )

        if df[col].isna().any():
            raise ValueError(f"必要字段存在缺失值：{col}")

    if df.empty:
        raise ValueError("日频因子表为空")

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    duplicates = df.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():

        raise ValueError(
            "存在重复的股票-交易日记录"
        )

    factor_columns = [
        "pe",
        "pb",
        "roe",
        "momentum_5",
        "momentum_20",
        "volatility_20",
        "amount_ratio_20",
    ]

    available_factors = [
        col
        for col in factor_columns
        if col in df.columns
    ]

    print("\n可用因子：")
    print(available_factors)

    if not available_factors:

        raise ValueError(
            "没有找到可用的因子字段"
        )

    print("\n因子质量报告：")

    report = factor_quality_report(
        df,
        available_factors,
    )

    print(report)

    # 保存质量报告
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    # 保留全部原始字段，方便后续追溯
    dataset = df.copy()

    # 不在此处用未来数据计算标准化参数
    # 不在此处构建未来收益标签
    # 不在此处随意删除所有缺失行

    dataset.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print("\n最终数据：")
    print(dataset.head())

    print("\nShape:")
    print(dataset.shape)

    print("\n股票数量:")
    print(dataset["symbol"].nunique())

    print("\n日期范围:")
    print(dataset["trade_date"].min())
    print(dataset["trade_date"].max())

    print("\n已保存：")
    print(OUTPUT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
