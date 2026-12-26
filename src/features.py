import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    根据历史行情构建特征。

    所有 rolling 操作都按股票分别计算，
    避免不同股票的数据相互混合。
    """

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).copy()

    groups = df.groupby(
        "symbol", group_keys=False
    )

    # 日收益率
    df["return_1d"] = groups["close"].pct_change(
        fill_method=None
    )

    # 过去5个交易日收益率
    df["momentum_5"] = groups["close"].pct_change(
        periods=5,
        fill_method=None,
    )

    # 过去20个交易日收益率
    df["momentum_20"] = groups["close"].pct_change(
        periods=20,
        fill_method=None,
    )

    # 20日波动率
    df["volatility_20"] = (
        df.groupby("symbol")["return_1d"]
        .transform(
            lambda s: s.rolling(
                20, min_periods=20
            ).std()
        )
    )

    # 过去20日平均成交额
    df["amount_ma20"] = (
        df.groupby("symbol")["amount"]
        .transform(
            lambda s: s.rolling(
                20, min_periods=20
            ).mean()
        )
    )

    # 过去20日成交额相对变化
    df["amount_ratio_20"] = (
        df["amount"] / df["amount_ma20"]
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    return df