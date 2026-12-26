import numpy as np
import pandas as pd


def calculate_forward_return(
    df: pd.DataFrame,
    horizon: int = 20,
    price_col: str = "close",
) -> pd.DataFrame:
    """
    计算未来N个观测交易日收益率。

    参数
    ----
    df:
        股票历史行情数据。

    horizon:
        预测周期，默认20。

    price_col:
        用于计算收益率的价格列。

    返回
    ----
    DataFrame:
        包含symbol、trade_date、未来收益率标签。

    注意
    ----
    1. 必须使用口径一致的价格序列。
    2. 同一股票必须按日期排序。
    3. 不允许重复的symbol-trade_date。
    4. 未来数据不足时，标签为NaN。
    5. horizon表示该股票后续第N条行情记录，
       不一定等于市场日历上的N个交易日。
    """

    if horizon <= 0:
        raise ValueError(
            "horizon必须大于0"
        )

    required = [
        "symbol",
        "trade_date",
        price_col,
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

    data = df[
        required
    ].copy()

    data["symbol"] = (
        data["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    data["trade_date"] = pd.to_datetime(
        data["trade_date"]
    )

    data[price_col] = pd.to_numeric(
        data[price_col],
        errors="coerce",
    )

    data = data.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    if (
        data[price_col].dropna() <= 0
    ).any():
        raise ValueError(
            "价格必须为正数"
        )

    # 按股票分组，取得未来价格
    grouped = data.groupby(
        "symbol",
        sort=False,
    )

    future_price = grouped[
        price_col
    ].shift(-horizon)

    # 记录标签结束日期，便于后续时间切分
    future_date = grouped[
        "trade_date"
    ].shift(-horizon)

    label_col = (
        f"label_return_{horizon}d"
    )

    data[label_col] = (
        future_price / data[price_col] - 1
    )

    data["label_end_date"] = future_date

    # 清理无穷值
    data[label_col] = data[
        label_col
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data[
        [
            "symbol",
            "trade_date",
            "label_end_date",
            label_col,
        ]
    ]