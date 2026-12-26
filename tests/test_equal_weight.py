import pandas as pd
import pytest

from src.portfolio.equal_weight import (
    Account,
    build_equal_weight_target,
    calculate_account_snapshot,
    generate_order_intents,
)


def test_equal_weight_target():

    signals = pd.DataFrame({
        "signal_date": [
            "2025-01-02",
            "2025-01-02",
            "2025-01-02",
            "2025-01-03",
            "2025-01-03",
        ],
        "symbol": [
            "A", "B", "C",
            "A", "D",
        ],
    })

    result = build_equal_weight_target(
        signals
    )

    first = result.loc[
        result["signal_date"]
        == pd.Timestamp("2025-01-02")
    ]

    second = result.loc[
        result["signal_date"]
        == pd.Timestamp("2025-01-03")
    ]

    assert len(first) == 3
    assert len(second) == 2

    assert first[
        "target_weight"
    ].iloc[0] == pytest.approx(1 / 3)

    assert second[
        "target_weight"
    ].iloc[0] == pytest.approx(0.5)


def test_account_snapshot():

    account = Account(
        cash=10000.0,
        positions={
            "A": 100,
            "B": 200,
        },
    )

    prices = {
        "A": 20.0,
        "B": 30.0,
    }

    nav, snapshot = (
        calculate_account_snapshot(
            account,
            prices,
        )
    )

    assert nav == pytest.approx(
        18000.0
    )

    assert snapshot[
        "actual_weight"
    ].sum() == pytest.approx(
        8000 / 18000
    )


def test_generate_buy_orders():

    target = pd.DataFrame({
        "symbol": ["A", "B"],
        "target_weight": [0.5, 0.5],
    })

    account = Account(
        cash=100000.0,
        positions={},
    )

    prices = {
        "A": 20.0,
        "B": 25.0,
    }

    orders = generate_order_intents(
        target,
        account,
        prices,
    )

    a = orders.loc[
        orders["symbol"] == "A"
    ].iloc[0]

    b = orders.loc[
        orders["symbol"] == "B"
    ].iloc[0]

    assert a["side"] == "BUY"
    assert b["side"] == "BUY"

    assert a["order_quantity"] == 2500
    assert b["order_quantity"] == 2000


def test_generate_sell_order():

    target = pd.DataFrame({
        "symbol": ["B"],
        "target_weight": [1.0],
    })

    account = Account(
        cash=0.0,
        positions={
            "A": 100,
        },
    )

    prices = {
        "A": 20.0,
        "B": 10.0,
    }

    orders = generate_order_intents(
        target,
        account,
        prices,
    )

    a = orders.loc[
        orders["symbol"] == "A"
    ].iloc[0]

    assert a["side"] == "SELL"
    assert a["order_quantity"] == 100


def test_invalid_weights():

    target = pd.DataFrame({
        "symbol": ["A", "B"],
        "target_weight": [0.4, 0.4],
    })

    account = Account(
        cash=100000.0,
        positions={},
    )

    with pytest.raises(ValueError):

        generate_order_intents(
            target,
            account,
            {
                "A": 10.0,
                "B": 20.0,
            },
        )