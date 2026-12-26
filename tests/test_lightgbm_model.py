import numpy as np

from src.models.lightgbm_model import (
    create_lightgbm_model,
    train_lightgbm_model,
)


def test_lightgbm_training():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(400, 3)
    )

    # 人工构造非线性标签
    y = (
        0.5 * X[:, 0] ** 2
        + 0.3 * X[:, 1]
        - 0.2 * X[:, 2]
    )

    X_train = X[:300]
    y_train = y[:300]

    X_validation = X[300:]
    y_validation = y[300:]

    model = create_lightgbm_model(
        n_estimators=100,
        min_child_samples=5,
    )

    model = train_lightgbm_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        early_stopping_rounds=10,
    )

    prediction = model.predict(
        X_validation
    )

    assert len(prediction) == len(
        y_validation
    )

    assert np.isfinite(
        prediction
    ).all()

    assert model.best_iteration_ > 0


def test_lightgbm_importance():

    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(200, 3)
    )

    y = (
        X[:, 0] ** 2
        + X[:, 1]
    )

    model = create_lightgbm_model(
        n_estimators=30,
        min_child_samples=5,
    )

    model.fit(X, y)

    importance = (
        model.feature_importances_
    )

    assert len(importance) == 3

    assert np.isfinite(
        importance
    ).all()