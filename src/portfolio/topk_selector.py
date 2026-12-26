from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "symbol",
    "trade_date",
    "prediction",
]


def select_topk(
    predictions: pd.DataFrame,
    top_k: int = 5,
    eligible_column: str | None = None,
    require_full_k: bool = True,
) -> pd.DataFrame:
    """
    按交易日选择预测值最高的Top-K股票。

    参数：
        predictions:
            包含symbol、trade_date、prediction

        top_k:
            每日目标持仓数量

        eligible_column:
            可选的候选资格字段，必须为布尔类型

        require_full_k:
            True：不足K只股票的日期报错
            False：允许少于K只并重新等权

    返回：
        signal_date
        symbol
        prediction
        rank
        target_weight
    """

    if top_k < 1:
        raise ValueError(
            "top_k必须至少为1"
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}"
        )

    df = predictions.copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="raise",
    )

    if df["trade_date"].isna().any():
        raise ValueError(
            "trade_date存在缺失值"
        )

    if df[["symbol", "trade_date"]].isna().any().any():
        raise ValueError(
            "symbol或trade_date存在缺失值"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复的股票日期记录"
        )

    df["prediction"] = pd.to_numeric(
        df["prediction"],
        errors="raise",
    )

    df = df.loc[
        np.isfinite(df["prediction"])
    ].copy()

    if eligible_column is not None:

        if eligible_column not in df.columns:
            raise ValueError(
                f"缺少资格字段：{eligible_column}"
            )

        if not pd.api.types.is_bool_dtype(
            df[eligible_column]
        ):
            raise ValueError(
                "资格字段必须是布尔类型"
            )

        df = df.loc[
            df[eligible_column].fillna(False)
        ].copy()

    if df.empty:
        raise ValueError(
            "没有可用的候选股票"
        )

    # 用股票代码作为同分时的确定性排序规则。
    df["symbol"] = df["symbol"].astype(str)

    df = df.sort_values(
        [
            "trade_date",
            "prediction",
            "symbol",
        ],
        ascending=[True, False, True],
        kind="mergesort",
    )

    counts = df.groupby(
        "trade_date"
    )["symbol"].nunique()

    if require_full_k:

        insufficient = counts[
            counts < top_k
        ]

        if not insufficient.empty:
            raise ValueError(
                "部分日期候选股票不足Top-K："
                f"{insufficient.to_dict()}"
            )

    selected = df.groupby(
        "trade_date",
        group_keys=False,
    ).head(top_k).copy()

    selected["rank"] = (
        selected.groupby("trade_date")
        .cumcount() + 1
    )

    selected["selected_count"] = (
        selected.groupby("trade_date")[
            "symbol"
        ].transform("size")
    )

    selected["target_weight"] = (
        1.0 / selected["selected_count"]
    )

    selected = selected.rename(
        columns={
            "trade_date": "signal_date"
        }
    )

    return selected[
        [
            "signal_date",
            "symbol",
            "prediction",
            "rank",
            "target_weight",
        ]
    ].reset_index(drop=True)


def summarize_topk(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    汇总每日选股数量、权重与持仓集合变化。

    注意：
    turnover_proxy不是实际交易换手率。
    """

    required = [
        "signal_date",
        "symbol",
        "target_weight",
    ]

    missing = [
        col for col in required
        if col not in signals.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    df = signals.copy()

    df["signal_date"] = pd.to_datetime(
        df["signal_date"]
    )

    if df.duplicated(
        ["signal_date", "symbol"]
    ).any():
        raise ValueError(
            "选股信号存在重复股票日期"
        )

    rows = []
    previous_symbols = None

    for date, group in df.groupby(
        "signal_date",
        sort=True,
    ):

        symbols = set(
            group["symbol"]
        )

        if previous_symbols is None:
            changed = np.nan
        else:
            changed = len(
                symbols.symmetric_difference(
                    previous_symbols
                )
            )

        weights = group[
            "target_weight"
        ].to_numpy(dtype=float)

        rows.append({
            "signal_date": date,
            "selected_count": len(symbols),
            "weight_sum": weights.sum(),
            "max_weight": weights.max(),
            "weight_hhi": (
                weights ** 2
            ).sum(),
            "membership_changes": changed,
        })

        previous_symbols = symbols

    return pd.DataFrame(rows)