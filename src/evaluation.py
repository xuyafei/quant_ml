import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def calculate_regression_metrics(
    y_true,
    y_pred,
) -> dict:
    """
    计算回归指标。
    """

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "预测值与真实值长度不一致"
        )

    if len(y_true) == 0:
        raise ValueError(
            "评价数据不能为空"
        )

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "评价数据存在NaN或Inf"
        )

    return {
        "mse": mean_squared_error(
            y_true,
            y_pred,
        ),
        "mae": mean_absolute_error(
            y_true,
            y_pred,
        ),
        "r2": r2_score(
            y_true,
            y_pred,
        ),
    }


def calculate_daily_ic(
    df: pd.DataFrame,
    prediction_col: str = "prediction",
    label_col: str = "label_return_20d",
    min_stocks: int = 5,
) -> pd.DataFrame:
    """
    按交易日期计算截面IC和RankIC。

    IC：Pearson相关系数
    RankIC：Spearman相关系数
    """

    required = [
        "trade_date",
        prediction_col,
        label_col,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    records = []

    for date, group in df.groupby(
        "trade_date"
    ):

        valid = group[
            [
                prediction_col,
                label_col,
            ]
        ].replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if len(valid) < min_stocks:
            continue

        # 常数序列的相关系数没有定义
        if (
            valid[prediction_col].nunique() < 2
            or valid[label_col].nunique() < 2
        ):
            continue

        ic = valid[
            prediction_col
        ].corr(
            valid[label_col],
            method="pearson",
        )

        rank_ic = valid[
            prediction_col
        ].corr(
            valid[label_col],
            method="spearman",
        )

        records.append({
            "trade_date": date,
            "ic": ic,
            "rank_ic": rank_ic,
            "stock_count": len(valid),
        })

    return pd.DataFrame(
        records,
        columns=[
            "trade_date",
            "ic",
            "rank_ic",
            "stock_count",
        ],
    )


def summarize_daily_ic(
    daily_ic: pd.DataFrame,
) -> dict:
    """
    汇总日度截面IC。
    """

    if daily_ic.empty:
        return {
            "ic_mean": np.nan,
            "rank_ic_mean": np.nan,
            "ic_positive_ratio": np.nan,
            "rank_ic_positive_ratio": np.nan,
            "ic_days": 0,
        }

    return {
        "ic_mean": daily_ic["ic"].mean(),
        "rank_ic_mean": daily_ic[
            "rank_ic"
        ].mean(),
        "ic_positive_ratio": (
            daily_ic["ic"] > 0
        ).mean(),
        "rank_ic_positive_ratio": (
            daily_ic["rank_ic"] > 0
        ).mean(),
        "ic_days": len(daily_ic),
    }