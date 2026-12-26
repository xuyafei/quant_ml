from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from src.explainability import (
    lightgbm_native_importance,
    permutation_importance_by_date,
    compute_tree_shap,
    summarize_shap,
)


MODEL_PATH = Path(
    "models/lightgbm_model.joblib"
)

TRAIN_PATH = Path(
    "data/processed/splits/train.parquet"
)

VALIDATION_PATH = Path(
    "data/processed/splits/validation.parquet"
)

OUTPUT_DIR = Path(
    "reports/explainability"
)

RANDOM_SEED = 42

BACKGROUND_SIZE = 100
SHAP_SAMPLE_SIZE = 300

# 正式研究可适当提高门槛。
MIN_STOCKS = 5


def prepare_data(
    df,
    features,
    label,
):
    """
    使用与Day27一致的完整样本口径。
    """

    required = [
        "symbol",
        "trade_date",
        label,
        *features,
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    X = df[features].apply(
        pd.to_numeric,
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = pd.to_numeric(
        df[label],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid = (
        X.notna().all(axis=1)
        & y.notna()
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


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            MODEL_PATH
        )

    artifact = joblib.load(
        MODEL_PATH
    )

    model = artifact["model"]

    features = artifact[
        "feature_columns"
    ]

    label = artifact[
        "label_column"
    ]

    train = pd.read_parquet(
        TRAIN_PATH
    )

    validation = pd.read_parquet(
        VALIDATION_PATH
    )

    X_train, _, _ = prepare_data(
        train,
        features,
        label,
    )

    X_val, y_val, meta_val = prepare_data(
        validation,
        features,
        label,
    )

    if X_train.empty or X_val.empty:
        raise ValueError(
            "训练或验证数据为空"
        )

    # 1. LightGBM原生重要性
    native = lightgbm_native_importance(
        model,
        features,
    )

    native.to_csv(
        OUTPUT_DIR / "native_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. 验证集置换重要性
    permutation = (
        permutation_importance_by_date(
            model,
            X_val,
            y_val,
            meta_val,
            n_repeats=5,
            random_state=RANDOM_SEED,
            min_stocks=MIN_STOCKS,
        )
    )

    permutation.to_csv(
        OUTPUT_DIR
        / "permutation_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. SHAP背景样本必须来自Train
    background = X_train.sample(
        n=min(
            BACKGROUND_SIZE,
            len(X_train),
        ),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    # 解释Validation中的代表性样本
    sampled_indices = X_val.sample(
        n=min(
            SHAP_SAMPLE_SIZE,
            len(X_val),
        ),
        random_state=RANDOM_SEED,
    ).index

    X_explain = X_val.loc[
        sampled_indices
    ].reset_index(drop=True)

    meta_explain = meta_val.loc[
        sampled_indices
    ].reset_index(drop=True)

    explanation = compute_tree_shap(
        model,
        X_explain,
        background,
    )

    shap_importance = summarize_shap(
        explanation,
        features,
    )

    shap_importance.to_csv(
        OUTPUT_DIR / "shap_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 保存每只股票的SHAP贡献
    shap_values = meta_explain.copy()

    for i, feature in enumerate(features):
        shap_values[
            f"shap_{feature}"
        ] = explanation.values[:, i]

    shap_values["base_value"] = (
        np.asarray(
            explanation.base_values
        ).reshape(-1)
    )

    shap_values["prediction"] = (
        model.predict(X_explain)
    )

    shap_values.to_parquet(
        OUTPUT_DIR / "shap_values.parquet",
        index=False,
    )

    # SHAP Beeswarm
    shap.plots.beeswarm(
        explanation,
        show=False,
        max_display=len(features),
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    # 单只股票的Waterfall
    shap.plots.waterfall(
        explanation[0],
        show=False,
        max_display=len(features),
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_waterfall.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    print("\nLightGBM原生重要性：")
    print(native.to_string(index=False))

    print("\nPermutation Importance：")
    print(
        permutation.to_string(index=False)
    )

    print("\nMean Absolute SHAP：")
    print(
        shap_importance.to_string(index=False)
    )

    print("\nDay31分析完成。")


if __name__ == "__main__":
    main()