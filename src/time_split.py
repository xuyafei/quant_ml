import pandas as pd


def validate_split_dataset(
    df: pd.DataFrame,
    label_col: str,
) -> pd.DataFrame:
    """
    验证时间序列切分所需字段。
    """

    required = [
        "symbol",
        "trade_date",
        "label_end_date",
        label_col,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}"
        )

    data = df.copy()

    data["trade_date"] = pd.to_datetime(
        data["trade_date"],
        errors="raise",
    )

    data["label_end_date"] = pd.to_datetime(
        data["label_end_date"],
        errors="raise",
    )

    if data["trade_date"].isna().any():
        raise ValueError(
            "trade_date存在缺失"
        )

    if data.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    # 标签有效的记录必须具有合法结束日期
    valid_label = data[label_col].notna()

    invalid_end = (
        valid_label
        & (
            data["label_end_date"].isna()
            | (
                data["label_end_date"]
                <= data["trade_date"]
            )
        )
    )

    if invalid_end.any():
        raise ValueError(
            "存在标签有效但结束日期不合法的样本"
        )

    return data.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    label_col: str = "label_return_20d",
    train_ratio: float = 0.60,
    validation_ratio: float = 0.20,
    embargo_days: int = 0,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    """
    按唯一交易日期进行时间序列切分。

    规则：
    1. Train < Validation < Test
    2. 同一交易日所有股票属于同一数据集
    3. 训练标签必须在Validation开始前实现
    4. 验证标签必须在Test开始前实现
    5. 只保留标签已知的监督学习样本

    embargo_days：
        额外隔离的市场交易日数量。
        默认0。
    """

    if not (
        0 < train_ratio < 1
        and 0 < validation_ratio < 1
        and train_ratio + validation_ratio < 1
    ):
        raise ValueError(
            "训练集和验证集比例不合法"
        )

    if embargo_days < 0:
        raise ValueError(
            "embargo_days不能小于0"
        )

    data = validate_split_dataset(
        df,
        label_col,
    )

    dates = pd.DatetimeIndex(
        sorted(
            data["trade_date"].unique()
        )
    )

    n_dates = len(dates)

    train_end_idx = int(
        n_dates * train_ratio
    )

    validation_end_idx = int(
        n_dates * (
            train_ratio + validation_ratio
        )
    )

    if not (
        0 < train_end_idx
        < validation_end_idx
        < n_dates
    ):
        raise ValueError(
            "交易日期数量不足，无法切分"
        )

    validation_start = dates[
        train_end_idx
    ]

    test_start = dates[
        validation_end_idx
    ]

    # 根据交易日期初步切分
    train = data[
        data["trade_date"] < validation_start
    ].copy()

    validation = data[
        (
            data["trade_date"]
            >= validation_start
        )
        & (
            data["trade_date"]
            < test_start
        )
    ].copy()

    test = data[
        data["trade_date"] >= test_start
    ].copy()

    # Purging：
    # 清除标签跨越下一数据集开始时间的样本
    train = train[
        train["label_end_date"]
        < validation_start
    ]

    validation = validation[
        validation["label_end_date"]
        < test_start
    ]

    # Embargo：
    # 额外剔除相邻边界之前的若干交易日
    if embargo_days > 0:

        train_dates = dates[
            :train_end_idx
        ]

        validation_dates = dates[
            train_end_idx:
            validation_end_idx
        ]

        if len(train_dates) <= embargo_days:
            raise ValueError(
                "训练期不足以设置Embargo"
            )

        if len(validation_dates) <= embargo_days:
            raise ValueError(
                "验证期不足以设置Embargo"
            )

        train_cutoff = train_dates[
            -embargo_days
        ]

        validation_cutoff = validation_dates[
            -embargo_days
        ]

        train = train[
            train["trade_date"]
            < train_cutoff
        ]

        validation = validation[
            validation["trade_date"]
            < validation_cutoff
        ]

    # 监督学习要求标签已知
    train = train[
        train[label_col].notna()
    ].copy()

    validation = validation[
        validation[label_col].notna()
    ].copy()

    test = test[
        test[label_col].notna()
    ].copy()

    train = train.reset_index(drop=True)

    validation = validation.reset_index(
        drop=True
    )

    test = test.reset_index(drop=True)

    if (
        train.empty
        or validation.empty
        or test.empty
    ):
        raise ValueError(
            "切分后存在空数据集，"
            "请检查数据时间范围、标签周期和切分比例"
        )

    # 最终边界检查
    assert (
        train["label_end_date"].max()
        < validation_start
    )

    assert (
        validation["label_end_date"].max()
        < test_start
    )

    assert (
        train["trade_date"].max()
        < validation["trade_date"].min()
    )

    assert (
        validation["trade_date"].max()
        < test["trade_date"].min()
    )

    metadata = {
        "train_start": train["trade_date"].min(),
        "train_end": train["trade_date"].max(),
        "validation_start": (
            validation["trade_date"].min()
        ),
        "validation_end": (
            validation["trade_date"].max()
        ),
        "test_start": test["trade_date"].min(),
        "test_end": test["trade_date"].max(),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_unique_dates": (
            train["trade_date"].nunique()
        ),
        "validation_unique_dates": (
            validation["trade_date"].nunique()
        ),
        "test_unique_dates": (
            test["trade_date"].nunique()
        ),
        "validation_boundary": validation_start,
        "test_boundary": test_start,
        "embargo_days": embargo_days,
    }

    return (
        train,
        validation,
        test,
        metadata,
    )