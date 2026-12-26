import numpy as np
import pandas as pd

from src.data_cleaning import (
    clean_features,
)


def test_missing_indicator():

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
            np.nan,
            20.0,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    assert (
        cleaned["pe_missing"].tolist()
        == [0, 1, 0]
    )

    assert np.isclose(
        cleaned.loc[1, "pe"],
        15.0,
    )


def test_label_unchanged():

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
            1000.0,
        ],
        "label_return_20d": [
            0.10,
            -0.05,
            np.nan,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    pd.testing.assert_series_equal(
        cleaned["label_return_20d"],
        df["label_return_20d"],
    )


def test_infinite_values():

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
            np.inf,
            20.0,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    assert np.isfinite(
        cleaned["pe"]
    ).all()

    assert (
        cleaned["pe_missing"].iloc[1] == 1
    )