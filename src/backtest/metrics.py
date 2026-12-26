from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_backtest_metrics(
    nav_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_cash: float,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.0,
) -> dict:

    if initial_cash <= 0:
        raise ValueError(
            "initial_cash必须大于0"
        )

    if annual_trading_days <= 0:
        raise ValueError(
            "annual_trading_days必须大于0"
        )

    if nav_df.empty:
        raise ValueError(
            "净值序列不能为空"
        )

    df = nav_df.copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"]
    )

    if df["trade_date"].duplicated().any():
        raise ValueError(
            "净值序列存在重复日期"
        )

    df = df.sort_values(
        "trade_date"
    )

    nav = pd.to_numeric(
        df["nav"],
        errors="raise",
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(nav).all()
        or (nav <= 0).any()
    ):
        raise ValueError(
            "净值必须为正且有限"
        )

    # 将初始资金作为起点
    nav_with_initial = np.concatenate(
        [[initial_cash], nav]
    )

    daily_returns = (
        nav_with_initial[1:]
        / nav_with_initial[:-1]
        - 1
    )

    total_return = (
        nav[-1] / initial_cash - 1
    )

    n_days = len(daily_returns)

    annual_return = (
        (nav[-1] / initial_cash)
        ** (annual_trading_days / n_days)
        - 1
    )

    if n_days >= 2:
        volatility = float(
            np.std(
                daily_returns,
                ddof=1,
            )
        )
    else:
        volatility = np.nan

    annual_volatility = (
        volatility
        * np.sqrt(annual_trading_days)
    )

    daily_rf = (
        risk_free_rate
        / annual_trading_days
    )

    if (
        np.isfinite(volatility)
        and volatility > 0
    ):
        sharpe = (
            (daily_returns.mean() - daily_rf)
            / volatility
            * np.sqrt(annual_trading_days)
        )
    else:
        sharpe = np.nan

    running_peak = np.maximum.accumulate(
        nav_with_initial
    )

    drawdowns = (
        nav_with_initial / running_peak - 1
    )

    max_drawdown = float(
        drawdowns.min()
    )

    if trades_df.empty:
        trade_count = 0
        commission_total = 0.0
        stamp_tax_total = 0.0
        traded_notional = 0.0
    else:
        trade_count = len(trades_df)

        commission_total = float(
            trades_df["commission"].sum()
        )

        stamp_tax_total = float(
            trades_df["stamp_tax"].sum()
        )

        traded_notional = float(
            trades_df["notional"].sum()
        )

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(
            annual_volatility
        ),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown,
        "trade_count": trade_count,
        "commission_total": commission_total,
        "stamp_tax_total": stamp_tax_total,
        "traded_notional": traded_notional,
        "final_nav": float(nav[-1]),
    }


def build_nav_report(
    nav_df: pd.DataFrame,
    initial_cash: float,
) -> pd.DataFrame:

    df = nav_df.copy()

    df = df.sort_values(
        "trade_date"
    ).reset_index(drop=True)

    df["strategy_nav"] = (
        df["nav"] / initial_cash
    )

    df["daily_return"] = (
        df["nav"]
        / df["nav"].shift(1)
        - 1
    )

    if not df.empty:
        df.loc[
            0, "daily_return"
        ] = (
            df.loc[0, "nav"]
            / initial_cash - 1
        )

    df["running_peak"] = (
        df["strategy_nav"].cummax()
        .clip(lower=1.0)
    )

    df["drawdown"] = (
        df["strategy_nav"]
        / df["running_peak"]
        - 1
    )

    return df