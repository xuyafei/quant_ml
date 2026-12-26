from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.evaluation import (
    calculate_daily_ic,
)


def lightgbm_native_importance(
    model,
    feature_columns,
):
    """
    同时获取Split与Gain重要性。
    """

    booster = model.booster_

    split = booster.feature_importance(
        importance_type="split"
    )

    gain = booster.feature_importance(
        importance_type="gain"
    )

    result = pd.DataFrame({
        "feature": feature_columns,
        "split": split,
        "gain": gain,
    })

    total_gain = result["gain"].sum()

    result["gain_ratio"] = (
        result["gain"] / total_gain
        if total_gain > 0
        else 0.0
    )

    return result.sort_values(
        "gain",
        ascending=False,
    ).reset_index(drop=True)


def mean_rank_ic(
    model,
    X,
    y,
    metadata,
    min_stocks=5,
):
    """
    计算模型的日度平均RankIC。
    """

    prediction = model.predict(X)

    frame = metadata[
        ["trade_date"]
    ].copy()

    frame["prediction"] = prediction
    frame["label"] = np.asarray(y)

    daily = calculate_daily_ic(
        frame,
        prediction_col="prediction",
        label_col="label",
        min_stocks=min_stocks,
    )

    if daily.empty:
        return np.nan

    return float(
        daily["rank_ic"].mean()
    )


def permutation_importance_by_date(
    model,
    X,
    y,
    metadata,
    n_repeats=5,
    random_state=42,
    min_stocks=5,
):
    """
    在每个交易日内部打乱单个特征。

    使用Validation RankIC Mean的下降
    衡量置换重要性。
    """

    if n_repeats < 1:
        raise ValueError(
            "n_repeats必须至少为1"
        )

    if not X.index.equals(metadata.index):
        raise ValueError(
            "X与metadata索引必须一致"
        )

    if len(X) != len(y):
        raise ValueError(
            "X与y长度不一致"
        )

    baseline = mean_rank_ic(
        model,
        X,
        y,
        metadata,
        min_stocks=min_stocks,
    )

    if not np.isfinite(baseline):
        raise ValueError(
            "没有足够有效日期计算基准RankIC"
        )

    dates = pd.to_datetime(
        metadata["trade_date"]
    )

    groups = [
        np.asarray(indices, dtype=int)
        for indices in dates.groupby(
            dates,
            sort=False,
        ).indices.values()
    ]

    rng = np.random.default_rng(
        random_state
    )

    rows = []

    for feature in X.columns:

        drops = []

        for _ in range(n_repeats):

            X_permuted = X.copy()

            values = X_permuted[
                feature
            ].to_numpy(copy=True)

            for indices in groups:

                values[indices] = values[
                    rng.permutation(indices)
                ]

            X_permuted[feature] = values

            score = mean_rank_ic(
                model,
                X_permuted,
                y,
                metadata,
                min_stocks=min_stocks,
            )

            drops.append(
                baseline - score
            )

        rows.append({
            "feature": feature,
            "baseline_rank_ic": baseline,
            "importance_mean": float(
                np.mean(drops)
            ),
            "importance_std": float(
                np.std(drops, ddof=1)
            ) if n_repeats > 1 else 0.0,
        })

    return pd.DataFrame(
        rows
    ).sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)


def compute_tree_shap(
    model,
    X_explain,
    X_background,
):
    """
    使用固定训练背景计算LightGBM SHAP。

    回归模型输出应为单一预测值。
    """

    explainer = shap.TreeExplainer(
        model,
        data=X_background,
        feature_perturbation="interventional",
        model_output="raw",
    )

    explanation = explainer(
        X_explain
    )

    values = np.asarray(
        explanation.values
    )

    base_values = np.asarray(
        explanation.base_values
    )

    if values.ndim != 2:
        raise ValueError(
            "预期SHAP结果为二维数组"
        )

    prediction = np.asarray(
        model.predict(X_explain)
    )

    reconstructed = (
        base_values.reshape(-1)
        + values.sum(axis=1)
    )

    if not np.allclose(
        prediction,
        reconstructed,
        rtol=1e-4,
        atol=1e-5,
    ):
        raise ValueError(
            "SHAP加法分解与模型预测不一致"
        )

    return explanation


def summarize_shap(
    explanation,
    feature_columns,
):
    """
    使用Mean Absolute SHAP衡量全局重要性。
    """

    values = np.asarray(
        explanation.values
    )

    importance = np.abs(
        values
    ).mean(axis=0)

    return pd.DataFrame({
        "feature": feature_columns,
        "mean_abs_shap": importance,
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)