from pathlib import Path

import pandas as pd

from src.feature_scaling import (
    cross_sectional_zscore,
    build_scaling_report,
)


DATA_DIR = Path("data/processed")

INPUT_PATH = (
    DATA_DIR / "ml_dataset_cleaned.parquet"
)

OUTPUT_PATH = (
    DATA_DIR / "ml_dataset_scaled.parquet"
)

REPORT_PATH = (
    DATA_DIR / "scaling_report.csv"
)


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
            f"找不到输入文件：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    print("\n输入数据：")
    print(df.shape)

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
            "\n不存在的候选因子：",
            missing_features,
        )

    if not feature_columns:
        raise ValueError(
            "没有可标准化的特征"
        )

    print("\n标准化因子：")
    print(feature_columns)

    scaled = cross_sectional_zscore(
        df,
        feature_columns,
    )

    report = build_scaling_report(
        scaled,
        feature_columns,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    scaled.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n标准化完成：")
    print(scaled.shape)

    print("\n标准化报告：")
    print(report.to_string(index=False))

    print("\n输出文件：")
    print(OUTPUT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()