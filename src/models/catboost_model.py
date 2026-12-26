from __future__ import annotations

from catboost import CatBoostRegressor


def create_catboost_model(
    iterations: int = 500,
    learning_rate: float = 0.03,
    depth: int = 5,
    l2_leaf_reg: float = 3.0,
    random_seed: int = 42,
) -> CatBoostRegressor:
    """
    创建CatBoost回归模型。

    目标：
        预测未来20期股票收益率。
    """

    if iterations <= 0:
        raise ValueError(
            "iterations必须大于0"
        )

    if not 0 < learning_rate <= 1:
        raise ValueError(
            "learning_rate必须在(0, 1]之间"
        )

    if not 1 <= depth <= 16:
        raise ValueError(
            "depth必须在1～16之间"
        )

    if l2_leaf_reg < 0:
        raise ValueError(
            "l2_leaf_reg不能为负"
        )

    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=random_seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def train_catboost_model(
    model: CatBoostRegressor,
    X_train,
    y_train,
    X_validation,
    y_validation,
    early_stopping_rounds: int = 30,
) -> CatBoostRegressor:
    """
    使用训练集训练模型。

    Validation仅用于Early Stopping。
    """

    if early_stopping_rounds <= 0:
        raise ValueError(
            "early_stopping_rounds必须大于0"
        )

    model.fit(
        X_train,
        y_train,
        eval_set=(
            X_validation,
            y_validation,
        ),
        early_stopping_rounds=(
            early_stopping_rounds
        ),
        use_best_model=True,
        verbose=False,
    )

    return model