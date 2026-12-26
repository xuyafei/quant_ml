import numpy as np
import pandas as pd
import pytest

from src.factor_analysis import (
    calculate_ic_summary,
    calculate_rolling_ic,
    calculate_ic_hac,
)


def test_ic_summary():

    df = pd.DataFrame({
        "rank_ic": [
            0.1,
            0.2,
            0.3,
            0.4,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["count"] == 4

    assert result["mean"] == pytest.approx(
        0.25
    )

    expected_std = np.std(
        [0.1, 0.2, 0.3, 0.4],
        ddof=1,
    )

    assert result["std"] == pytest.approx(
        expected_std
    )

    assert result["icir"] == pytest.approx(
        0.25 / expected_std
    )

    assert result["positive_ratio"] == 1.0


def test_empty_ic():

    df = pd.DataFrame({
        "rank_ic": [
            np.nan,
            np.nan,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["count"] == 0

    assert np.isnan(result["icir"])


def test_constant_ic():

    df = pd.DataFrame({
        "rank_ic": [
            0.1,
            0.1,
            0.1,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["std"] == pytest.approx(
        0.0,
        abs=1e-12,
    )

    assert np.isnan(result["icir"])


def test_rolling_ic():

    df = pd.DataFrame({
        "trade_date": pd.date_range(
            "2025-01-01",
            periods=5,
        ),
        "ic": [
            0.1, 0.2, 0.3, 0.4, 0.5
        ],
        "rank_ic": [
            0.2, 0.3, 0.4, 0.5, 0.6
        ],
    })

    result = calculate_rolling_ic(
        df,
        window=3,
    )

    assert np.isnan(
        result.loc[
            0,
            "rank_ic_rolling_mean",
        ]
    )

    assert result.loc[
        2,
        "rank_ic_rolling_mean",
    ] == pytest.approx(0.3)


def test_hac_insufficient_samples():

    df = pd.DataFrame({
        "trade_date": pd.date_range(
            "2025-01-01",
            periods=3,
        ),
        "rank_ic": [
            0.1, 0.2, 0.3
        ],
    })

    result = calculate_ic_hac(
        df,
        max_lags=19,
    )

    assert np.isnan(result["hac_t"])


def test_hac_valid_series():

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "trade_date": pd.bdate_range(
            "2025-01-01",
            periods=100,
        ),
        "rank_ic": (
            rng.normal(
                0.03,
                0.1,
                size=100,
            )
        ),
    })

    result = calculate_ic_hac(
        df,
        max_lags=5,
    )

    assert np.isfinite(result["hac_t"])
    assert np.isfinite(result["hac_se"])
    assert 0 <= result["hac_pvalue"] <= 1