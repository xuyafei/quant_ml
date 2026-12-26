import numpy as np

from src.models.catboost_model import (
    create_catboost_model,
    train_catboost_model,
)


def test_catboost_training():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(400, 4)
    )

    y = (
        0.5 * X[:, 0] ** 2
        + 0.3 * X[:, 1]
        - 0.2 * X[:, 2]
    )

    X_train = X[:300]
    y_train = y[:300]

    X_validation = X[300:]
    y_validation = y[300:]

    model = create_catboost_model(
        iterations=100,
        depth=4,
    )

    model = train_catboost_model(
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

    assert model.get_best_iteration() >= 0


def test_catboost_importance():

    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(200, 3)
    )

    y = (
        X[:, 0] ** 2
        + X[:, 1]
    )

    model = create_catboost_model(
        iterations=50,
        depth=3,
    )

    model.fit(
        X,
        y,
    )

    importance = (
        model.get_feature_importance()
    )

    assert len(importance) == 3

    assert np.isfinite(
        importance
    ).all()


def test_invalid_depth():

    try:
        create_catboost_model(
            depth=0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "非法depth应该抛出ValueError"
        )