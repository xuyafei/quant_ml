import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.linear_model import (
    create_linear_model,
    create_ridge_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


SPLIT_DIR = Path(
    "data/processed/splits"
)

MODEL_DIR = Path("models")

PREDICTION_DIR = Path(
    "data/predictions"
)

REPORT_DIR = Path("reports")


LABEL_COLUMN = "label_return_20d"

FEATURE_COLUMNS = [
    "pe_zscore",
    "pb_zscore",
    "roe_zscore",
    "momentum_5_zscore",
    "momentum_20_zscore",
    "volatility_20_zscore",
    "amount_ratio_20_zscore",
]


def load_datasets():

    train = pd.read_parquet(
        SPLIT_DIR / "train.parquet"
    )

    validation = pd.read_parquet(
        SPLIT_DIR / "validation.parquet"
    )

    test = pd.read_parquet(
        SPLIT_DIR / "test.parquet"
    )

    return train, validation, test


def validate_features(
    datasets: dict,
):

    forbidden = [
        col
        for col in FEATURE_COLUMNS
        if col.startswith("label_")
    ]

    if forbidden:
        raise ValueError(
            f"标签字段不能作为特征：{forbidden}"
        )

    for name, df in datasets.items():

        required = (
            FEATURE_COLUMNS
            + [
                LABEL_COLUMN,
                "symbol",
                "trade_date",
            ]
        )

        missing = [
            col
            for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}缺少字段：{missing}"
            )


def prepare_xy(
    df: pd.DataFrame,
):

    X = df[
        FEATURE_COLUMNS
    ].copy()

    y = df[
        LABEL_COLUMN
    ].copy()

    # 本课基线要求特征完整
    # 不在这里使用未来数据进行填充
    valid = (
        X.notna().all(axis=1)
        & np.isfinite(
            X.to_numpy(dtype=float)
        ).all(axis=1)
        & y.notna()
        & np.isfinite(
            y.to_numpy(dtype=float)
        )
    )

    X = X.loc[valid]

    y = y.loc[valid]

    metadata = df.loc[
        valid,
        [
            "symbol",
            "trade_date",
        ],
    ].copy()

    return X, y, metadata


def evaluate_model(
    model,
    X,
    y,
    metadata,
    dataset_name,
    min_ic_stocks=3,
):

    prediction = model.predict(X)

    result = metadata.copy()

    result["prediction"] = prediction

    result[LABEL_COLUMN] = (
        y.to_numpy()
    )

    regression_metrics = (
        calculate_regression_metrics(
            y,
            prediction,
        )
    )

    daily_ic = calculate_daily_ic(
        result,
        prediction_col="prediction",
        label_col=LABEL_COLUMN,
        min_stocks=min_ic_stocks,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "dataset": dataset_name,
        "min_ic_stocks": min_ic_stocks,
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    parser = argparse.ArgumentParser(description="训练线性基线并按验证集RankIC选模")
    parser.add_argument(
        "--min-ic-stocks", type=int, default=3,
        help="每日计算IC所需的最少有效股票数（默认3，适配当前演示股票池）",
    )
    args = parser.parse_args()
    if args.min_ic_stocks < 3:
        parser.error("--min-ic-stocks 至少为3")
    print(f"每日IC最少有效股票数：{args.min_ic_stocks}")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, test = (
        load_datasets()
    )

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    validate_features(datasets)

    X_train, y_train, meta_train = (
        prepare_xy(train)
    )

    X_val, y_val, meta_val = (
        prepare_xy(validation)
    )

    X_test, y_test, meta_test = (
        prepare_xy(test)
    )

    for name, X in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if X.empty:
            raise ValueError(
                f"{name}没有有效训练或评价样本"
            )

    print("\n样本数量：")

    print(
        "Train:",
        len(X_train),
    )

    print(
        "Validation:",
        len(X_val),
    )

    print(
        "Test:",
        len(X_test),
    )

    # 模型候选
    candidates = {
        "linear": create_linear_model(),
        "ridge_0.1": create_ridge_model(
            alpha=0.1
        ),
        "ridge_1": create_ridge_model(
            alpha=1.0
        ),
        "ridge_10": create_ridge_model(
            alpha=10.0
        ),
    }

    validation_results = []

    fitted_models = {}

    # 只使用Train训练
    for name, model in candidates.items():

        print(
            f"\n训练模型：{name}"
        )

        model.fit(
            X_train,
            y_train,
        )

        fitted_models[name] = model

        _, metrics = evaluate_model(
            model,
            X_val,
            y_val,
            meta_val,
            dataset_name="validation",
            min_ic_stocks=args.min_ic_stocks,
        )

        metrics["model"] = name

        validation_results.append(
            metrics
        )

    validation_report = pd.DataFrame(
        validation_results
    )

    print("\n验证集模型比较：")

    print(
        validation_report[
            [
                "model",
                "mse",
                "mae",
                "r2",
                "rank_ic_mean",
            ]
        ].to_string(index=False)
    )

    # 根据验证集RankIC选择模型
    #
    # 不使用测试集参与模型选择
    valid_rank_ic = (
        validation_report.dropna(
            subset=["rank_ic_mean"]
        )
    )

    if valid_rank_ic.empty:
        raise ValueError(
            f"验证集无法计算RankIC：每日要求至少{args.min_ic_stocks}只有效股票，"
            f"实际每日有效股票数范围为{meta_val.groupby('trade_date').size().min()}"
            f"～{meta_val.groupby('trade_date').size().max()}；"
            "请检查股票数量以及每日预测值或标签是否为常数"
        )

    best_row = (
        valid_rank_ic.sort_values(
            "rank_ic_mean",
            ascending=False,
        ).iloc[0]
    )

    best_name = best_row["model"]

    best_model = fitted_models[
        best_name
    ]

    print(
        "\n选择模型：",
        best_name,
    )

    # 评价验证集
    val_prediction, val_metrics = (
        evaluate_model(
            best_model,
            X_val,
            y_val,
            meta_val,
            dataset_name="validation",
            min_ic_stocks=args.min_ic_stocks,
        )
    )

    # 最终测试集只评价一次
    test_prediction, test_metrics = (
        evaluate_model(
            best_model,
            X_test,
            y_test,
            meta_test,
            dataset_name="test",
            min_ic_stocks=args.min_ic_stocks,
        )
    )

    val_metrics["model"] = best_name

    test_metrics["model"] = best_name

    # 保存模型
    model_path = (
        MODEL_DIR
        / "linear_regression.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "label_column": LABEL_COLUMN,
            "min_ic_stocks": args.min_ic_stocks,
        },
        model_path,
    )

    # 保存预测结果
    val_prediction.to_parquet(
        PREDICTION_DIR
        / "linear_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "linear_test.parquet",
        index=False,
    )

    # 保存指标
    metrics_report = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    metrics_report.to_csv(
        REPORT_DIR / "linear_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 保存系数
    coefficients = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": best_model.coef_,
    })

    coefficients.to_csv(
        REPORT_DIR / "linear_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n最终评价：")

    print(
        metrics_report.to_string(
            index=False
        )
    )

    print("\n模型系数：")

    print(
        coefficients.to_string(
            index=False
        )
    )

    print("\n模型保存位置：")
    print(model_path)


if __name__ == "__main__":
    main()
