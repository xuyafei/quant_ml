from pathlib import Path

import pandas as pd

from src.data_cleaning import (
    clean_features,
)


DATA_DIR = Path("data/processed")

INPUT_PATH = (
    DATA_DIR / "ml_dataset.parquet"
)

OUTPUT_PATH = (
    DATA_DIR / "ml_dataset_cleaned.parquet"
)

REPORT_PATH = (
    DATA_DIR / "data_cleaning_report.csv"
)


# 明确指定需要清洗的特征
#
# 这里只列出Day21～22讨论过的常用因子。
# 实际使用哪些因子，以现有数据字段为准。
FEATURE_COLUMNS = [
    "pe",
    "pb",
    "roe",
    "momentum_5",
    "momentum_20",
    "volatility_20",
    "amount_ratio_20",
]


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    print("\n原始数据：")
    print(df.shape)

    # 只使用实际存在的候选特征
    feature_columns = [
        col
        for col in FEATURE_COLUMNS
        if col in df.columns
    ]

    missing_features = [
        col
        for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_features:
        print(
            "\n以下候选因子不存在：",
            missing_features,
        )

    if not feature_columns:
        raise ValueError(
            "没有找到可清洗的因子字段"
        )

    print("\n本次清洗因子：")
    print(feature_columns)

    cleaned, report = clean_features(
        df,
        feature_columns=feature_columns,
        lower_q=0.01,
        upper_q=0.99,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cleaned.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n清洗完成：")
    print(cleaned.shape)

    print("\n质量报告：")
    print(report.to_string(index=False))

    print("\n输出文件：")
    print(OUTPUT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()