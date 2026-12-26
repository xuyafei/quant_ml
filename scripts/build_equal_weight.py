from pathlib import Path

import pandas as pd

from src.portfolio.equal_weight import (
    Account,
    build_equal_weight_target,
    calculate_account_snapshot,
    generate_order_intents,
)


SIGNAL_PATH = Path(
    "data/signals/lightgbm_topk_test.parquet"
)

OUTPUT_DIR = Path(
    "data/portfolios"
)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not SIGNAL_PATH.exists():
        raise FileNotFoundError(
            SIGNAL_PATH
        )

    signals = pd.read_parquet(
        SIGNAL_PATH
    )

    target = build_equal_weight_target(
        signals
    )

    target.to_parquet(
        OUTPUT_DIR
        / "lightgbm_target.parquet",
        index=False,
    )

    latest_date = target[
        "signal_date"
    ].max()

    latest_target = target.loc[
        target["signal_date"]
        == latest_date
    ].copy()

    print("\n最新一期目标组合：")

    print(
        latest_target.to_string(
            index=False
        )
    )

    # 仅供组合构建功能验证。
    # 不代表真实A股历史价格。
    demo_prices = {
        symbol: float(
            10 + i * 5
        )
        for i, symbol in enumerate(
            latest_target["symbol"]
        )
    }

    account = Account(
        cash=100000.0,
        positions={},
    )

    nav, snapshot = (
        calculate_account_snapshot(
            account,
            demo_prices,
        )
    )

    print("\n初始账户净值：")
    print(nav)

    orders = generate_order_intents(
        latest_target,
        account,
        demo_prices,
        lot_size=100,
    )

    orders.to_csv(
        OUTPUT_DIR
        / "lightgbm_orders_demo.csv",
        index=False,
        encoding="utf-8-sig",
    )

    snapshot.to_csv(
        OUTPUT_DIR
        / "lightgbm_account_demo.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n计划订单：")
    print(
        orders.to_string(index=False)
    )

    planned_buy_amount = (
        orders.loc[
            orders["side"] == "BUY",
            "order_quantity",
        ]
        * orders.loc[
            orders["side"] == "BUY",
            "price",
        ]
    ).sum()

    print(
        "\n计划买入金额：",
        planned_buy_amount,
    )

    print(
        "未考虑费用的剩余现金：",
        account.cash - planned_buy_amount,
    )

    print(
        "\n注意：订单尚未成交，"
        "账户实际持仓仍为空。"
    )


if __name__ == "__main__":
    main()