from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


PREDICTION_DIR = Path(
    "data/predictions"
)

REPORT_DIR = Path("reports")

LABEL_COLUMN = "label_return_20d"

MODEL_NAMES = [
    "linear",
    "lightgbm",
    "catboost",
]

MIN_STOCKS = 2


def load_prediction(
    model_name,
    dataset_name,
):

    path = (
        PREDICTION_DIR
        / f"{model_name}_{dataset_name}.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = [
        "symbol",
        "trade_date",
        "prediction",
        LABEL_COLUMN,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path}缺少字段：{missing}"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            f"{path}存在重复预测记录"
        )

    result = df[required].copy()

    result["trade_date"] = pd.to_datetime(
        result["trade_date"]
    )

    result["symbol"] = result[
        "symbol"
    ].astype(str)

    return result


def compare_dataset(
    dataset_name,
):

    merged = None

    for model_name in MODEL_NAMES:

        df = load_prediction(
            model_name,
            dataset_name,
        )

        df = df.rename(
            columns={
                "prediction": (
                    f"prediction_{model_name}"
                ),
                LABEL_COLUMN: (
                    f"label_{model_name}"
                ),
            }
        )

        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on=[
                    "symbol",
                    "trade_date",
                ],
                how="inner",
                validate="one_to_one",
            )

    if merged is None or merged.empty:
        raise ValueError(
            f"{dataset_name}没有共同评价样本"
        )

    # 检查不同模型保存的真实标签一致
    reference_label = merged[
        "label_linear"
    ].to_numpy(dtype=float)

    for model_name in MODEL_NAMES[1:]:

        candidate = merged[
            f"label_{model_name}"
        ].to_numpy(dtype=float)

        if not np.allclose(
            reference_label,
            candidate,
            equal_nan=True,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(
                f"{model_name}的真实标签与"
                "Linear模型不一致"
            )

    rows = []

    for model_name in MODEL_NAMES:

        prediction_col = (
            f"prediction_{model_name}"
        )

        prediction = merged[
            prediction_col
        ].to_numpy(dtype=float)

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{model_name}预测存在非有限值"
            )

        regression = (
            calculate_regression_metrics(
                reference_label,
                prediction,
            )
        )

        ic_data = merged[
            [
                "trade_date",
                prediction_col,
                "label_linear",
            ]
        ].rename(
            columns={
                prediction_col: "prediction",
                "label_linear": LABEL_COLUMN,
            }
        )

        daily_ic = calculate_daily_ic(
            ic_data,
            prediction_col="prediction",
            label_col=LABEL_COLUMN,
            min_stocks=MIN_STOCKS,
        )

        ic_metrics = summarize_daily_ic(
            daily_ic
        )

        rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "samples": len(merged),
            "unique_dates": (
                merged["trade_date"].nunique()
            ),
            **regression,
            **ic_metrics,
        })

    return pd.DataFrame(rows)


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation = compare_dataset(
        "validation"
    )

    test = compare_dataset(
        "test"
    )

    report = pd.concat(
        [
            validation,
            test,
        ],
        ignore_index=True,
    )

    report.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n模型对比结果：")

    print(
        report[
            [
                "dataset",
                "model",
                "samples",
                "mse",
                "mae",
                "r2",
                "ic_mean",
                "rank_ic_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()