from pathlib import Path

from src.data_loader import fetch_stocks
from src.features import build_features
from scripts.supplement_fundamentals import supplement


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():

    symbols = [
        "000001",
        "600519",
        "000858",
        "600036",  # 招商银行
        "601318",  # 中国平安
        "600030",  # 中信证券
        "000333",  # 美的集团
        "000651",  # 格力电器
        "600690",  # 海尔智家
        "600276",  # 恒瑞医药
        "000538",  # 云南白药
        "002415",  # 海康威视
        "000725",  # 京东方A
        "002594",  # 比亚迪
        "600104",  # 上汽集团
        "600309",  # 万华化学
        "600887",  # 伊利股份
        "600900",  # 长江电力
        "601088",  # 中国神华
        "600028",  # 中国石化
    ]

    # 固定历史区间，保证实验可重复
    df = fetch_stocks(
        symbols=symbols,
        start_date="20240101",
        end_date="20251231",
    )

    # 保存原始行情
    df.to_csv(
        RAW_DIR / "stock_daily.csv",
        index=False,
        encoding="utf-8-sig",
    )

    df.to_parquet(
        RAW_DIR / "stock_daily.parquet",
        index=False,
    )

    print("\n原始数据：")
    print(df.head())

    # 检查重复记录
    duplicates = df.duplicated(
        ["symbol", "trade_date"]
    ).sum()

    print("\n重复记录：", duplicates)

    # 检查缺失值
    print("\n缺失值：")
    print(df.isna().sum())

    # 检查价格
    invalid_price = (
        (df["close"] <= 0) |
        (df["high"] < df["low"])
    ).sum()

    print("\n异常价格记录：", invalid_price)

    # 构建特征
    features = build_features(df)

    feature_columns = [
        "return_1d",
        "momentum_5",
        "momentum_20",
        "volatility_20",
        "amount_ratio_20",
    ]

    # 仅保留特征齐全的记录
    dataset = features.dropna(
        subset=feature_columns
    ).copy()

    # 保存特征数据
    dataset.to_csv(
        PROCESSED_DIR / "features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    dataset.to_parquet(
        PROCESSED_DIR / "features.parquet",
        index=False,
    )

    # 补充历史估值和按可用日期对齐的财务指标，默认复用下载缓存。
    supplement()

    print("\n特征数据：")
    print(
        dataset[
            ["symbol", "trade_date"]
            + feature_columns
        ].tail(10)
    )

    print("\n样本数量：", len(dataset))

    print("\n各股票样本数量：")
    print(dataset.groupby("symbol").size())

    print("\nDay21 数据构建完成！")


if __name__ == "__main__":
    main()
