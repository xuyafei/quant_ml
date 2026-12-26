import numpy as np
import pandas as pd

from src.models.linear_model import (
    create_linear_model,
    create_ridge_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
)


def test_linear_regression():

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
    ])

    y = np.array([
        2.0,
        4.0,
        6.0,
        8.0,
    ])

    model = create_linear_model()

    model.fit(X, y)

    prediction = model.predict(X)

    np.testing.assert_allclose(
        prediction,
        y,
        atol=1e-10,
    )


def test_ridge_regression():

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
    ])

    y = np.array([
        2.0,
        4.0,
        6.0,
        8.0,
    ])

    model = create_ridge_model(
        alpha=1.0
    )

    model.fit(X, y)

    prediction = model.predict(X)

    assert np.isfinite(
        prediction
    ).all()


def test_regression_metrics():

    y_true = np.array([
        0.1,
        0.2,
        0.3,
    ])

    y_pred = np.array([
        0.1,
        0.2,
        0.3,
    ])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert np.isclose(
        metrics["mse"],
        0.0,
    )

    assert np.isclose(
        metrics["mae"],
        0.0,
    )

    assert np.isclose(
        metrics["r2"],
        1.0,
    )


def test_daily_ic():

    df = pd.DataFrame({
        "trade_date": [
            "2025-03-03"
        ] * 5,
        "prediction": [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
        ],
        "label_return_20d": [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
        ],
    })

    result = calculate_daily_ic(
        df
    )

    assert np.isclose(
        result["ic"].iloc[0],
        1.0,
    )

    assert np.isclose(
        result["rank_ic"].iloc[0],
        1.0,
    )


def test_training_evaluation_supports_three_stock_pool():
    from scripts.train_linear_model import evaluate_model

    X = np.array([[1.], [2.], [3.]])
    y = pd.Series([2., 4., 6.])
    model = create_linear_model().fit(X, y)
    metadata = pd.DataFrame({
        "trade_date": pd.to_datetime(["2025-03-03"] * 3),
        "symbol": ["000001", "000858", "600519"],
    })
    _, metrics = evaluate_model(model, X, y, metadata, "validation")
    assert np.isclose(metrics["rank_ic_mean"], 1.)
    _, strict_metrics = evaluate_model(
        model, X, y, metadata, "validation", min_ic_stocks=5,
    )
    assert np.isnan(strict_metrics["rank_ic_mean"])
