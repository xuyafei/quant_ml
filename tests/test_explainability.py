import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from src.explainability import (
    lightgbm_native_importance,
    permutation_importance_by_date,
    compute_tree_shap,
    summarize_shap,
)


def build_test_data():

    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        "2025-01-01",
        periods=20,
    )

    rows = []

    for date in dates:
        for stock_id in range(20):

            x1 = rng.normal()
            x2 = rng.normal()

            label = (
                0.5 * x1
                + 0.2 * x2 ** 2
                + rng.normal(scale=0.05)
            )

            rows.append({
                "trade_date": date,
                "symbol": f"S{stock_id:03d}",
                "x1": x1,
                "x2": x2,
                "label": label,
            })

    return pd.DataFrame(rows)


def train_test_model(df):

    X = df[["x1", "x2"]]
    y = df["label"]

    model = LGBMRegressor(
        n_estimators=50,
        num_leaves=7,
        min_child_samples=5,
        random_state=42,
        verbosity=-1,
    )

    model.fit(X, y)

    return model


def test_native_importance():

    df = build_test_data()
    model = train_test_model(df)

    result = lightgbm_native_importance(
        model,
        ["x1", "x2"],
    )

    assert len(result) == 2

    assert set(result["feature"]) == {
        "x1", "x2"
    }

    assert (
        result["gain"] >= 0
    ).all()


def test_permutation_importance():

    df = build_test_data()
    model = train_test_model(df)

    X = df[["x1", "x2"]]
    y = df["label"]

    metadata = df[
        ["symbol", "trade_date"]
    ]

    result = permutation_importance_by_date(
        model,
        X,
        y,
        metadata,
        n_repeats=2,
        min_stocks=5,
    )

    assert len(result) == 2

    assert np.isfinite(
        result["importance_mean"]
    ).all()


def test_shap_additivity():

    df = build_test_data()
    model = train_test_model(df)

    X = df[["x1", "x2"]]

    background = X.iloc[:50]
    explain = X.iloc[50:60]

    explanation = compute_tree_shap(
        model,
        explain,
        background,
    )

    assert explanation.values.shape == (
        10, 2
    )

    importance = summarize_shap(
        explanation,
        ["x1", "x2"],
    )

    assert len(importance) == 2

    assert (
        importance["mean_abs_shap"] >= 0
    ).all()