from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.lightgbm_model import (
    create_lightgbm_model,
    train_lightgbm_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


SPLIT_DIR = Path("data/processed/splits")
MODEL_DIR = Path("models")
PREDICTION_DIR = Path("data/predictions")
REPORT_DIR = Path("reports")

LABEL_COLUMN = "label_return_20d"

# 与Day27保持一致。
# 如果你已建立统一特征配置，请改为从配置导入。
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


def validate_dataset(df, name):

    required = (
        FEATURE_COLUMNS
        + [
            "symbol",
            "trade_date",
            LABEL_COLUMN,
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

    if LABEL_COLUMN in FEATURE_COLUMNS:
        raise ValueError(
            "标签不能作为模型特征"
        )

    if len(set(FEATURE_COLUMNS)) != len(
        FEATURE_COLUMNS
    ):
        raise ValueError(
            "特征列表存在重复字段"
        )


def prepare_xy(df):

    X = df[FEATURE_COLUMNS].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # LightGBM能够处理特征NaN。
    # 不在这里进行全历史均值填充。
    for col in FEATURE_COLUMNS:
        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    y = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="raise",
    )

    valid = (
        y.notna()
        & np.isfinite(y.to_numpy(dtype=float))
    )

    X = X.loc[valid].reset_index(drop=True)

    y = y.loc[valid].reset_index(drop=True)

    metadata = df.loc[
        valid,
        ["symbol", "trade_date"],
    ].reset_index(drop=True)

    return X, y, metadata


def evaluate(
    model,
    X,
    y,
    metadata,
    dataset_name,
):

    prediction = model.predict(
        X,
        num_iteration=model.best_iteration_,
    )

    result = metadata.copy()

    result["prediction"] = prediction

    result[LABEL_COLUMN] = y.to_numpy()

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
        min_stocks=5,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "dataset": dataset_name,
        "model": "lightgbm",
        "samples": len(result),
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    for directory in [
        MODEL_DIR,
        PREDICTION_DIR,
        REPORT_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    train, validation, test = (
        load_datasets()
    )

    for name, df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        validate_dataset(df, name)

    X_train, y_train, _ = prepare_xy(train)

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
                f"{name}数据集没有有效标签样本"
            )

    print("\n数据规模：")

    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    model = create_lightgbm_model()

    print("\n开始训练LightGBM...")

    model = train_lightgbm_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        early_stopping_rounds=30,
    )

    print(
        "最佳迭代次数：",
        model.best_iteration_,
    )

    # 评价验证集和测试集
    val_prediction, val_metrics = evaluate(
        model,
        X_val,
        y_val,
        meta_val,
        "validation",
    )

    test_prediction, test_metrics = evaluate(
        model,
        X_test,
        y_test,
        meta_test,
        "test",
    )

    metrics = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    print("\n模型评价：")

    print(
        metrics.to_string(index=False)
    )

    # 保存模型及特征定义
    joblib.dump(
        {
            "model": model,
            "model_name": "lightgbm",
            "feature_columns": FEATURE_COLUMNS,
            "label_column": LABEL_COLUMN,
            "best_iteration": model.best_iteration_,
        },
        MODEL_DIR / "lightgbm_model.joblib",
    )

    val_prediction.to_parquet(
        PREDICTION_DIR
        / "lightgbm_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "lightgbm_test.parquet",
        index=False,
    )

    metrics.to_csv(
        REPORT_DIR / "lightgbm_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 特征重要性：Gain
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_gain": (
            model.feature_importances_
        ),
    })

    importance = importance.sort_values(
        "importance_gain",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR
        / "lightgbm_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 训练过程中的验证误差
    history = model.evals_result_

    history_rows = []

    for dataset_name, metrics_dict in (
        history.items()
    ):
        for metric_name, values in (
            metrics_dict.items()
        ):
            for iteration, value in enumerate(
                values,
                start=1,
            ):
                history_rows.append({
                    "dataset": dataset_name,
                    "metric": metric_name,
                    "iteration": iteration,
                    "value": value,
                })

    pd.DataFrame(
        history_rows,
        columns=[
            "dataset",
            "metric",
            "iteration",
            "value",
        ],
    ).to_csv(
        REPORT_DIR
        / "lightgbm_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n特征重要性：")

    print(
        importance.to_string(index=False)
    )

    print("\n训练完成。")


if __name__ == "__main__":
    main()
