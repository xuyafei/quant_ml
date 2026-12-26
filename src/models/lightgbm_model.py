from __future__ import annotations

import lightgbm as lgb


def create_lightgbm_model(
    n_estimators: int = 500,
    learning_rate: float = 0.03,
    num_leaves: int = 15,
    max_depth: int = 5,
    min_child_samples: int = 50,
    random_state: int = 42,
) -> lgb.LGBMRegressor:
    """
    创建LightGBM回归模型。

    用于预测未来20期收益率。
    """

    if n_estimators <= 0:
        raise ValueError(
            "n_estimators必须大于0"
        )

    if not 0 < learning_rate <= 1:
        raise ValueError(
            "learning_rate必须在(0, 1]之间"
        )

    if num_leaves < 2:
        raise ValueError(
            "num_leaves必须至少为2"
        )

    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        reg_alpha=0.1,
        reg_lambda=1.0,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
        importance_type="gain",
    )


def train_lightgbm_model(
    model: lgb.LGBMRegressor,
    X_train,
    y_train,
    X_validation,
    y_validation,
    early_stopping_rounds: int = 30,
) -> lgb.LGBMRegressor:
    """
    使用Train训练，Validation进行Early Stopping。
    """

    if early_stopping_rounds <= 0:
        raise ValueError(
            "early_stopping_rounds必须大于0"
        )

    model.fit(
        X_train,
        y_train,
        eval_X=X_validation,
        eval_y=y_validation,
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )

    return model
