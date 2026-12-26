import numpy as np
import pandas as pd

from src.labels import (
    calculate_forward_return,
)


def test_forward_return():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000001",
            "000001",
            "000001",
        ],
        "trade_date": pd.to_datetime([
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",
            "2025-01-07",
        ]),
        "close": [
            10.0,
            11.0,
            12.0,
            13.0,
        ],
    })

    result = calculate_forward_return(
        df,
        horizon=2,
    )

    expected = [
        0.20,
        13.0 / 11.0 - 1,
        np.nan,
        np.nan,
    ]

    actual = result[
        "label_return_2d"
    ].to_numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        equal_nan=True,
    )


def test_multiple_stocks():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000001",
            "600519",
            "600519",
        ],
        "trade_date": pd.to_datetime([
            "2025-01-02",
            "2025-01-03",
            "2025-01-02",
            "2025-01-03",
        ]),
        "close": [
            10.0,
            11.0,
            100.0,
            90.0,
        ],
    })

    result = calculate_forward_return(
        df,
        horizon=1,
    )

    stock_a = result[
        result["symbol"] == "000001"
    ]

    stock_b = result[
        result["symbol"] == "600519"
    ]

    assert np.isclose(
        stock_a.iloc[0]["label_return_1d"],
        0.10,
    )

    assert np.isclose(
        stock_b.iloc[0]["label_return_1d"],
        -0.10,
    )