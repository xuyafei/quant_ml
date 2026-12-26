from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.catboost_model import (
    create_catboost_model,
    train_catboost_model,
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

LINEAR_MODEL_PATH = (
    MODEL_DIR / "linear_regression.joblib"
)


def load_feature_config():
    """
    复用Day27的特征定义。
    """

    if not LINEAR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"缺少Day27模型：{LINEAR_MODEL_PATH}"
        )

    artifact = joblib.load(
        LINEAR_MODEL_PATH
    )

    if not isinstance(artifact, dict):
        raise ValueError(
            "Day27模型文件不是预期的字典结构"
        )

    features = artifact.get(
        "feature_columns"
    )

    label = artifact.get(
        "label_column"
    )

    if not features or not label:
        raise ValueError(
            "Day27模型缺少特征或标签元数据"
        )

    if len(set(features)) != len(features):
        raise ValueError(
            "特征列表存在重复字段"
        )

    if label in features:
        raise ValueError(
            "标签不能作为输入特征"
        )

    return list(features), label


def load_datasets():

    datasets = {}

    for name in [
        "train",
        "validation",
        "test",
    ]:

        path = SPLIT_DIR / f"{name}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        datasets[name] = pd.read_parquet(
            path
        )

    return datasets


def validate_dataset(
    df,
    name,
    features,
    label,
):

    required = [
        "symbol",
        "trade_date",
        label,
        *features,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}缺少字段：{missing}"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            f"{name}存在重复股票日期"
        )


def prepare_xy(
    df,
    features,
    label,
):
    """
    与Day27保持一致：
    只使用特征完整且标签有效的样本。

    不进行全历史均值填充。
    """

    X = df[features].copy()

    for col in features:
        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = pd.to_numeric(
        df[label],
        errors="raise",
    )

    valid = (
        X.notna().all(axis=1)
        & y.notna()
        & np.isfinite(
            y.to_numpy(dtype=float)
        )
    )

    X = X.loc[valid].reset_index(
        drop=True
    )

    y = y.loc[valid].reset_index(
        drop=True
    )

    metadata = df.loc[
        valid,
        ["symbol", "trade_date"],
    ].reset_index(drop=True)

    return X, y, metadata


def evaluate_model(
    model,
    X,
    y,
    metadata,
    label,
    dataset_name,
    min_stocks,
):

    prediction = model.predict(X)

    result = metadata.copy()

    result["prediction"] = prediction
    result[label] = y.to_numpy()

    regression_metrics = (
        calculate_regression_metrics(
            y,
            prediction,
        )
    )

    daily_ic = calculate_daily_ic(
        result,
        prediction_col="prediction",
        label_col=label,
        min_stocks=min_stocks,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "model": "catboost",
        "dataset": dataset_name,
        "samples": len(result),
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    for path in [
        MODEL_DIR,
        PREDICTION_DIR,
        REPORT_DIR,
    ]:
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    features, label = load_feature_config()

    datasets = load_datasets()

    for name, df in datasets.items():
        validate_dataset(
            df,
            name,
            features,
            label,
        )

    X_train, y_train, _ = prepare_xy(
        datasets["train"],
        features,
        label,
    )

    X_val, y_val, meta_val = prepare_xy(
        datasets["validation"],
        features,
        label,
    )

    X_test, y_test, meta_test = prepare_xy(
        datasets["test"],
        features,
        label,
    )

    for name, X in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if X.empty:
            raise ValueError(
                f"{name}没有有效样本"
            )

    print("\n模型特征：")
    print(features)

    print("\n数据规模：")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    model = create_catboost_model()

    print("\n开始训练CatBoost...")

    model = train_catboost_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        early_stopping_rounds=30,
    )

    print(
        "最佳迭代：",
        model.get_best_iteration(),
    )

    # 与Day27、Day28使用相同的IC门槛。
    # 这里不根据数据规模偷偷修改。
    MIN_STOCKS = 2

    val_prediction, val_metrics = (
        evaluate_model(
            model,
            X_val,
            y_val,
            meta_val,
            label,
            "validation",
            MIN_STOCKS,
        )
    )

    test_prediction, test_metrics = (
        evaluate_model(
            model,
            X_test,
            y_test,
            meta_test,
            label,
            "test",
            MIN_STOCKS,
        )
    )

    metrics = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    print("\n评价结果：")
    print(
        metrics.to_string(index=False)
    )

    # CatBoost原生模型
    model.save_model(
        str(
            MODEL_DIR / "catboost_model.cbm"
        )
    )

    # 保存推理元数据
    joblib.dump(
        {
            "model_name": "catboost",
            "feature_columns": features,
            "label_column": label,
            "best_iteration": (
                model.get_best_iteration()
            ),
            "min_stocks": MIN_STOCKS,
        },
        MODEL_DIR / "catboost_metadata.joblib",
    )

    # 预测结果
    val_prediction.to_parquet(
        PREDICTION_DIR
        / "catboost_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "catboost_test.parquet",
        index=False,
    )

    # 评价指标
    metrics.to_csv(
        REPORT_DIR / "catboost_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 特征重要性
    importance = pd.DataFrame({
        "feature": features,
        "importance": (
            model.get_feature_importance()
        ),
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR
        / "catboost_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n特征重要性：")
    print(
        importance.to_string(index=False)
    )

    print("\nCatBoost训练完成。")


if __name__ == "__main__":
    main()