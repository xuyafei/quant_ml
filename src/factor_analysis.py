from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import norm


def calculate_ic_summary(
    daily_ic: pd.DataFrame,
    column: str = "rank_ic",
) -> dict:
    """
    对每日IC/RankIC进行统计汇总。

    约定：
    - ICIR不年化
    - 标准差使用ddof=1
    - NaN不参与统计
    """

    if column not in daily_ic.columns:
        raise ValueError(
            f"缺少字段：{column}"
        )

    values = pd.to_numeric(
        daily_ic[column],
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    count = len(values)

    if count == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "icir": np.nan,
            "positive_ratio": np.nan,
            "negative_ratio": np.nan,
            "median": np.nan,
        }

    mean = float(values.mean())

    std = (
        float(values.std(ddof=1))
        if count >= 2
        else np.nan
    )

    # 常数序列的均值舍入可能使计算出的标准差略大于零。
    if count >= 2 and values.eq(values.iloc[0]).all():
        std = 0.0

    if np.isfinite(std) and std > 0:
        icir = mean / std
    else:
        icir = np.nan

    return {
        "count": count,
        "mean": mean,
        "std": std,
        "icir": icir,
        "positive_ratio": float(
            (values > 0).mean()
        ),
        "negative_ratio": float(
            (values < 0).mean()
        ),
        "median": float(values.median()),
    }


def calculate_rolling_ic(
    daily_ic: pd.DataFrame,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    计算滚动IC/RankIC均值及滚动ICIR。

    window代表有效交易日观察窗口，
    并不自动等于自然日数量。
    """

    if window < 2:
        raise ValueError(
            "window至少为2"
        )

    if min_periods is None:
        min_periods = window

    if not 2 <= min_periods <= window:
        raise ValueError(
            "min_periods必须在2到window之间"
        )

    required = [
        "trade_date",
        "ic",
        "rank_ic",
    ]

    missing = [
        c for c in required
        if c not in daily_ic.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    result = daily_ic.copy()

    result["trade_date"] = pd.to_datetime(
        result["trade_date"]
    )

    if result["trade_date"].duplicated().any():
        raise ValueError(
            "每日IC数据存在重复日期"
        )

    result = result.sort_values(
        "trade_date"
    ).reset_index(drop=True)

    for column in ["ic", "rank_ic"]:

        series = pd.to_numeric(
            result[column],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

        rolling = series.rolling(
            window=window,
            min_periods=min_periods,
        )

        mean = rolling.mean()
        std = rolling.std(ddof=1)

        result[f"{column}_rolling_mean"] = mean

        result[f"{column}_rolling_icir"] = (
            mean / std.where(std > 0)
        )

    return result


def calculate_ic_hac(
    daily_ic: pd.DataFrame,
    column: str = "rank_ic",
    max_lags: int = 19,
) -> dict:
    """
    对IC均值进行Newey-West/HAC检验。

    使用Bartlett核及指定滞后阶数。

    仅用于研究性统计分析，不保证
    处理了所有市场依赖或多重检验问题。
    """

    if max_lags < 0:
        raise ValueError(
            "max_lags不能为负"
        )

    if column not in daily_ic.columns:
        raise ValueError(
            f"缺少字段：{column}"
        )

    df = daily_ic[
        ["trade_date", column]
    ].copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"]
    )

    if df["trade_date"].duplicated().any():
        raise ValueError(
            "IC数据存在重复交易日期"
        )

    df = df.sort_values("trade_date")

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    # HAC要求等间隔观察序列。
    # 缺失IC日期不应简单压缩后视为连续。
    if not np.isfinite(values).all():
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": np.nan,
        }

    n = len(values)

    if n < 3 or max_lags >= n:
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": np.nan,
        }

    centered = values - values.mean()

    gamma0 = (
        np.dot(centered, centered) / n
    )

    long_run_var = gamma0

    for lag in range(1, max_lags + 1):

        gamma = (
            np.dot(
                centered[lag:],
                centered[:-lag],
            ) / n
        )

        weight = (
            1 - lag / (max_lags + 1)
        )

        long_run_var += (
            2 * weight * gamma
        )

    if long_run_var <= 0:
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": max_lags,
        }

    se = np.sqrt(long_run_var / n)

    t_value = float(
        values.mean() / se
    )

    # 大样本正态近似，双侧检验
    pvalue = float(
        2 * norm.sf(abs(t_value))
    )

    return {
        "hac_t": t_value,
        "hac_pvalue": pvalue,
        "hac_se": float(se),
        "hac_lags": max_lags,
    }
