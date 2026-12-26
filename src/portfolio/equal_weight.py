from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Account:
    """
    账户当前状态。

    cash:
        可用现金，单位元。

    positions:
        股票代码 -> 当前持股数量。
    """
    cash: float
    positions: dict[str, int]


def build_equal_weight_target(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    将Day32的Top-K信号转换为等权目标组合。

    输入：
        signal_date
        symbol
        prediction
        rank

    输出：
        signal_date
        symbol
        target_weight
    """

    required = [
        "signal_date",
        "symbol",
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

    if df.empty:
        raise ValueError(
            "选股信号不能为空"
        )

    df["signal_date"] = pd.to_datetime(
        df["signal_date"]
    )

    if df[
        ["signal_date", "symbol"]
    ].isna().any().any():
        raise ValueError(
            "信号日期或股票代码不能为空"
        )

    df["symbol"] = df[
        "symbol"
    ].astype(str)

    if df.duplicated(
        ["signal_date", "symbol"]
    ).any():
        raise ValueError(
            "存在重复股票信号"
        )

    counts = df.groupby(
        "signal_date"
    )["symbol"].transform("size")

    df["target_weight"] = (
        1.0 / counts
    )

    return df[
        [
            "signal_date",
            "symbol",
            "target_weight",
        ]
    ].sort_values(
        ["signal_date", "symbol"]
    ).reset_index(drop=True)


def validate_account(
    account: Account,
):
    if not np.isfinite(account.cash):
        raise ValueError(
            "现金必须为有限数值"
        )

    if account.cash < 0:
        raise ValueError(
            "现金不能为负"
        )

    for symbol, quantity in (
        account.positions.items()
    ):
        if (
            isinstance(quantity, bool)
            or not isinstance(quantity, int)
            or quantity < 0
        ):
            raise ValueError(
                f"{symbol}持仓数量不合法"
            )


def calculate_account_snapshot(
    account: Account,
    prices: dict[str, float],
) -> tuple[float, pd.DataFrame]:
    """
    按给定估值价格计算账户净值和持仓权重。
    """

    validate_account(account)

    rows = []
    market_value = 0.0

    for symbol, quantity in (
        account.positions.items()
    ):

        if quantity == 0:
            continue

        if symbol not in prices:
            raise ValueError(
                f"缺少{symbol}的估值价格"
            )

        price = float(prices[symbol])

        if not np.isfinite(price) or price <= 0:
            raise ValueError(
                f"{symbol}价格不合法"
            )

        value = quantity * price

        market_value += value

        rows.append({
            "symbol": symbol,
            "quantity": quantity,
            "price": price,
            "market_value": value,
        })

    nav = account.cash + market_value

    if nav <= 0:
        raise ValueError(
            "账户净值必须大于0"
        )

    snapshot = pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "quantity",
            "price",
            "market_value",
        ],
    )

    snapshot["actual_weight"] = (
        snapshot["market_value"] / nav
    )

    return nav, snapshot


def generate_order_intents(
    target: pd.DataFrame,
    account: Account,
    prices: dict[str, float],
    lot_size: int = 100,
) -> pd.DataFrame:
    """
    生成计划交易数量。

    注意：
    - 这是订单意图，不是成交回报。
    - 卖出可以按实际持仓数量计算，
      不强制要求100股整数倍。
    - 买入按lot_size向下取整。
    - 不处理手续费、滑点、T+1可卖数量、
      涨跌停、停牌或订单成交。
    """

    if lot_size <= 0:
        raise ValueError(
            "lot_size必须大于0"
        )

    if target.empty:
        raise ValueError(
            "目标组合不能为空"
        )

    if target["symbol"].duplicated().any():
        raise ValueError(
            "单期目标组合存在重复股票"
        )

    weights = pd.to_numeric(
        target["target_weight"],
        errors="raise",
    )

    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1.0)
    ):
        raise ValueError(
            "目标权重必须非负且合计为1"
        )

    nav, _ = calculate_account_snapshot(
        account,
        prices,
    )

    target_weights = dict(
        zip(
            target["symbol"].astype(str),
            weights,
        )
    )

    all_symbols = sorted(
        set(target_weights)
        | set(account.positions)
    )

    rows = []

    for symbol in all_symbols:

        if symbol not in prices:
            raise ValueError(
                f"缺少{symbol}的价格"
            )

        price = float(prices[symbol])

        if not np.isfinite(price) or price <= 0:
            raise ValueError(
                f"{symbol}价格不合法"
            )

        current_qty = (
            account.positions.get(
                symbol, 0
            )
        )

        weight = target_weights.get(
            symbol, 0.0
        )

        target_amount = nav * weight

        # 目标持仓按整手向下取整
        target_qty = (
            math.floor(
                target_amount
                / (price * lot_size)
            ) * lot_size
        )

        delta = target_qty - current_qty

        if delta > 0:
            side = "BUY"
        elif delta < 0:
            side = "SELL"
        else:
            side = "HOLD"

        rows.append({
            "symbol": symbol,
            "price": price,
            "current_quantity": current_qty,
            "target_weight": weight,
            "target_quantity": target_qty,
            "order_quantity": abs(delta),
            "side": side,
        })

    return pd.DataFrame(rows)