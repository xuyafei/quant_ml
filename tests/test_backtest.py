import pandas as pd
import pytest

from src.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
)

from src.backtest.metrics import (
    calculate_backtest_metrics,
)


def make_market():

    dates = pd.bdate_range(
        "2025-01-01",
        periods=5,
    )

    rows = []

    for date in dates:

        rows.extend([
            {
                "trade_date": date,
                "symbol": "A",
                "open": 10.0,
                "close": 10.0,
            },
            {
                "trade_date": date,
                "symbol": "B",
                "open": 20.0,
                "close": 20.0,
            },
        ])

    df = pd.DataFrame(rows)
    df["adjust"] = "none"
    return df


def make_signals():

    return pd.DataFrame({
        "signal_date": [
            "2025-01-01",
            "2025-01-02",
        ],
        "symbol": [
            "A",
            "B",
        ],
        "target_weight": [
            1.0,
            1.0,
        ],
    })


def test_next_day_execution():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0,
        min_commission=0,
        stamp_tax_rate=0,
        slippage_rate=0,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    first_trade_date = (
        result.trades[
            "trade_date"
        ].min()
    )

    assert first_trade_date == pd.Timestamp(
        "2025-01-02"
    )


def test_no_negative_cash():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["cash"] >= -1e-6
    ).all()


def test_constant_price_without_cost():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0,
        min_commission=0,
        stamp_tax_rate=0,
        slippage_rate=0,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["nav"]
        .round(8) == 100000
    ).all()


def test_transaction_cost_reduces_nav():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0.0003,
        min_commission=5,
        stamp_tax_rate=0.0005,
        slippage_rate=0.0005,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["nav"].iloc[-1]
        < 100000
    )


def test_missing_close_price():

    market = make_market()

    # 删除A股票后续某日的行情，
    # 使持仓无法估值。
    mask = (
        (market["symbol"] == "A")
        & (
            market["trade_date"]
            == pd.Timestamp("2025-01-03")
        )
    )

    market = market.loc[
        ~mask
    ].copy()

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=20,
    )

    with pytest.raises(ValueError):

        BacktestEngine(
            config
        ).run(
            market,
            make_signals(),
        )


def test_metrics():

    nav = pd.DataFrame({
        "trade_date": pd.bdate_range(
            "2025-01-01",
            periods=3,
        ),
        "nav": [
            100000,
            110000,
            105000,
        ],
    })

    trades = pd.DataFrame()

    metrics = calculate_backtest_metrics(
        nav,
        trades,
        initial_cash=100000,
    )

    assert metrics[
        "total_return"
    ] == pytest.approx(0.05)

    assert metrics[
        "max_drawdown"
    ] == pytest.approx(
        105000 / 110000 - 1
    )

def test_reject_adjusted_market():
    import pytest

    market = make_market()
    market["adjust"] = "hfq"

    engine = BacktestEngine(
        BacktestConfig()
    )

    with pytest.raises(
        ValueError,
        match="未复权",
    ):
        engine.run(
            market,
            make_signals(),
        )