from pathlib import Path

import pandas as pd

from src.time_split import (
    chronological_split,
)


DATA_DIR = Path("data/processed")

INPUT_PATH = (
    DATA_DIR / "ml_dataset_scaled.parquet"
)

OUTPUT_DIR = (
    DATA_DIR / "splits"
)

LABEL_COLUMN = "label_return_20d"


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

    print("\n日期范围：")
    print(
        df["trade_date"].min(),
        "～",
        df["trade_date"].max(),
    )

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        label_col=LABEL_COLUMN,
        train_ratio=0.60,
        validation_ratio=0.20,
        embargo_days=0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train.to_parquet(
        OUTPUT_DIR / "train.parquet",
        index=False,
    )

    validation.to_parquet(
        OUTPUT_DIR / "validation.parquet",
        index=False,
    )

    test.to_parquet(
        OUTPUT_DIR / "test.parquet",
        index=False,
    )

    report = pd.DataFrame([
        {
            "dataset": "train",
            "rows": len(train),
            "unique_dates": (
                train["trade_date"].nunique()
            ),
            "start": train["trade_date"].min(),
            "end": train["trade_date"].max(),
            "label_end_max": (
                train["label_end_date"].max()
            ),
        },
        {
            "dataset": "validation",
            "rows": len(validation),
            "unique_dates": (
                validation["trade_date"].nunique()
            ),
            "start": (
                validation["trade_date"].min()
            ),
            "end": (
                validation["trade_date"].max()
            ),
            "label_end_max": (
                validation["label_end_date"].max()
            ),
        },
        {
            "dataset": "test",
            "rows": len(test),
            "unique_dates": (
                test["trade_date"].nunique()
            ),
            "start": test["trade_date"].min(),
            "end": test["trade_date"].max(),
            "label_end_max": (
                test["label_end_date"].max()
            ),
        },
    ])

    report.to_csv(
        OUTPUT_DIR / "split_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n数据切分完成：")

    print(
        report.to_string(index=False)
    )

    print("\n时间边界：")

    print(
        "Validation Boundary:",
        metadata["validation_boundary"],
    )

    print(
        "Test Boundary:",
        metadata["test_boundary"],
    )

    print("\n输出目录：")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()