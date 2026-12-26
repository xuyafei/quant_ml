import pandas as pd
import pytest

from src.portfolio.topk_selector import (
    select_topk,
    summarize_topk,
)


def build_predictions():

    rows = []

    for date in [
        "2025-01-02",
        "2025-01-03",
    ]:
        for i in range(10):

            rows.append({
                "trade_date": date,
                "symbol": f"S{i:03d}",
                "prediction": float(i),
            })

    return pd.DataFrame(rows)


def test_select_topk():

    df = build_predictions()

    result = select_topk(
        df,
        top_k=3,
    )

    assert len(result) == 6

    for _, group in result.groupby(
        "signal_date"
    ):

        assert len(group) == 3

        assert group["symbol"].tolist() == [
            "S009",
            "S008",
            "S007",
        ]

        assert group[
            "target_weight"
        ].sum() == pytest.approx(1.0)


def test_insufficient_candidates():

    df = build_predictions()

    with pytest.raises(ValueError):

        select_topk(
            df,
            top_k=20,
            require_full_k=True,
        )


def test_allow_fewer_candidates():

    df = build_predictions()

    result = select_topk(
        df,
        top_k=20,
        require_full_k=False,
    )

    assert len(result) == 20

    assert result[
        "target_weight"
    ].iloc[0] == pytest.approx(0.1)


def test_eligible_filter():

    df = build_predictions()

    df["eligible"] = (
        df["symbol"] != "S009"
    )

    result = select_topk(
        df,
        top_k=2,
        eligible_column="eligible",
    )

    for _, group in result.groupby(
        "signal_date"
    ):

        assert group["symbol"].tolist() == [
            "S008",
            "S007",
        ]


def test_summary():

    df = build_predictions()

    signals = select_topk(
        df,
        top_k=3,
    )

    summary = summarize_topk(
        signals
    )

    assert len(summary) == 2

    assert (
        summary["weight_sum"]
        .round(10) == 1.0
    ).all()

    assert summary[
        "membership_changes"
    ].iloc[1] == 0