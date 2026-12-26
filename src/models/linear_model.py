from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)


def create_linear_model():
    """
    创建普通线性回归模型。
    """

    return LinearRegression()


def create_ridge_model(
    alpha: float = 1.0,
):
    """
    创建Ridge回归模型。
    """

    if alpha <= 0:
        raise ValueError(
            "alpha必须大于0"
        )

    return Ridge(
        alpha=alpha,
    )


def get_model_coefficients(
    model,
    feature_columns: list[str],
):
    """
    提取线性模型系数。
    """

    if not hasattr(model, "coef_"):
        raise ValueError(
            "模型尚未训练"
        )

    coefficients = dict(
        zip(
            feature_columns,
            model.coef_,
        )
    )

    return coefficients