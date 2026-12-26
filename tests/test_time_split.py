import numpy as np
import pandas as pd

from src.time_split import (
    chronological_split,
)


def build_test_dataset():

    dates = pd.bdate_range(
        "2025-01-01",
        periods=100,
    )

    records = []

    for symbol in [
        "000001",
        "000002",
        "600519",
    ]:

        for i, date in enumerate(dates):

            future_idx = i + 5

            if future_idx < len(dates):

                label_end = dates[
                    future_idx
                ]

                label = 0.01

            else:

                label_end = pd.NaT

                label = np.nan

            records.append({
                "symbol": symbol,
                "trade_date": date,
                "label_end_date": label_end,
                "label_return_20d": label,
            })

    return pd.DataFrame(records)


def test_time_order():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    assert (
        train["trade_date"].max()
        < validation["trade_date"].min()
    )

    assert (
        validation["trade_date"].max()
        < test["trade_date"].min()
    )


def test_purging():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    assert (
        train["label_end_date"].max()
        < metadata["validation_boundary"]
    )

    assert (
        validation["label_end_date"].max()
        < metadata["test_boundary"]
    )


def test_no_unknown_labels():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    for subset in [
        train,
        validation,
        test,
    ]:

        assert subset[
            "label_return_20d"
        ].notna().all()


def test_same_day_not_split():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    train_dates = set(
        train["trade_date"]
    )

    validation_dates = set(
        validation["trade_date"]
    )

    test_dates = set(
        test["trade_date"]
    )

    assert train_dates.isdisjoint(
        validation_dates
    )

    assert train_dates.isdisjoint(
        test_dates
    )

    assert validation_dates.isdisjoint(
        test_dates
    )