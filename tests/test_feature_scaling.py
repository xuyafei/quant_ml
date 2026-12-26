import numpy as np
import pandas as pd

from src.feature_scaling import (
    cross_sectional_zscore,
    cross_sectional_robust_scale,
)


def test_zscore():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03",
            "2025-03-03",
            "2025-03-03",
        ],
        "pe": [
            10.0,
            20.0,
            30.0,
        ],
    })

    result = cross_sectional_zscore(
        df,
        feature_columns=["pe"],
    )

    values = result[
        "pe_zscore"
    ].to_numpy()

    assert np.isclose(
        values.mean(),
        0.0,
    )

    assert np.isclose(
        values.std(ddof=0),
        1.0,
    )


def test_zero_std():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03",
            "2025-03-03",
            "2025-03-03",
        ],
        "pe": [
            10.0,
            10.0,
            10.0,
        ],
    })

    result = cross_sectional_zscore(
        df,
        feature_columns=["pe"],
    )

    assert (
        result["pe_zscore"] == 0
    ).all()


def test_robust_scale():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
            "000004",
            "000005",
        ],
        "trade_date": [
            "2025-03-03"
        ] * 5,
        "pe": [
            10.0,
            12.0,
            15.0,
            18.0,
            1000.0,
        ],
    })

    result = cross_sectional_robust_scale(
        df,
        feature_columns=["pe"],
    )

    assert np.isclose(
        result["pe_robust"].median(),
        0.0,
    )


def test_label_unchanged():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03"
        ] * 3,
        "pe": [
            10.0,
            20.0,
            30.0,
        ],
        "label_return_20d": [
            0.10,
            -0.05,
            np.nan,
        ],
    })

    result = cross_sectional_zscore(
        df,
        feature_columns=["pe"],
    )

    pd.testing.assert_series_equal(
        result["label_return_20d"],
        df["label_return_20d"],
    )