from pathlib import Path
import sys

# 直接运行脚本时，Python 默认只将 scripts 目录加入模块搜索路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.labels import (
    calculate_forward_return,
)


DATA_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_PATH = (
    DATA_DIR / "ml_features.parquet"
)

LABEL_PATH = (
    DATA_DIR / "ml_labels.parquet"
)

DATASET_PATH = (
    DATA_DIR / "ml_dataset.parquet"
)

QUALITY_PATH = (
    DATA_DIR / "label_quality.csv"
)

HORIZON = 20

LABEL_COLUMN = (
    f"label_return_{HORIZON}d"
)


def validate_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "symbol",
        "trade_date",
        "close",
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
        data["trade_date"]
    )

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "Feature数据存在重复记录"
        )

    return data


def build_label_quality(
    labels: pd.DataFrame,
) -> pd.DataFrame:

    series = labels[
        LABEL_COLUMN
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    report = pd.DataFrame([
        {
            "label": LABEL_COLUMN,
            "total_count": len(series),
            "valid_count": series.count(),
            "missing_count": series.isna().sum(),
            "missing_ratio": series.isna().mean(),
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "p01": series.quantile(0.01),
            "median": series.median(),
            "p99": series.quantile(0.99),
            "max": series.max(),
        }
    ])

    return report


def main():

    if not FEATURE_PATH.exists():

        raise FileNotFoundError(
            f"找不到特征文件：{FEATURE_PATH}"
        )

    features = pd.read_parquet(
        FEATURE_PATH
    )

    features = validate_features(
        features
    )

    print("\nFeature Shape:")
    print(features.shape)

    # 计算标签
    labels = calculate_forward_return(
        features,
        horizon=HORIZON,
        price_col="close",
    )

    # 保存标签
    LABEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels.to_parquet(
        LABEL_PATH,
        index=False,
    )

    # 标签质量报告
    quality = build_label_quality(
        labels
    )

    quality.to_csv(
        QUALITY_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    # 防止已有数据中存在同名标签字段
    conflicting_columns = [
        col
        for col in labels.columns
        if col not in ["symbol", "trade_date"]
        and col in features.columns
    ]

    if conflicting_columns:
        raise ValueError(
            "Feature数据中存在标签字段冲突："
            f"{conflicting_columns}"
        )

    # 合并特征与标签
    dataset = features.merge(
        labels,
        on=[
            "symbol",
            "trade_date",
        ],
        how="left",
        validate="one_to_one",
    )

    dataset = dataset.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)

    dataset.to_parquet(
        DATASET_PATH,
        index=False,
    )

    print("\nLabel Quality:")
    print(quality)

    print("\nDataset Shape:")
    print(dataset.shape)

    print("\nDataset Preview:")
    print(
        dataset[
            [
                "symbol",
                "trade_date",
                "label_end_date",
                LABEL_COLUMN,
            ]
        ].head(10)
    )

    print("\n输出文件：")
    print(LABEL_PATH)
    print(DATASET_PATH)
    print(QUALITY_PATH)


if __name__ == "__main__":
    main()
