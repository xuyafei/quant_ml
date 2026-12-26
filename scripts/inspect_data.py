from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/processed")


def inspect_dataframe(
    df: pd.DataFrame,
    name: str,
):

    print("=" * 60)
    print(f"Dataset: {name}")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDtypes:")
    print(df.dtypes)

    print("\nHead:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isna().sum())

    print("\nNumeric Statistics:")
    print(
        df.describe(
            include="number"
        )
    )

    if "trade_date" in df.columns:

        dates = pd.to_datetime(
            df["trade_date"],
            errors="coerce",
        )

        print("\nDate Range:")
        print(dates.min())
        print(dates.max())

    if "symbol" in df.columns:

        print("\nStock Count:")
        print(df["symbol"].nunique())


def main():

    files = sorted(
        DATA_DIR.glob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            "没有找到Parquet数据，请检查Day21输出"
        )

    for file in files:

        df = pd.read_parquet(file)

        inspect_dataframe(
            df,
            file.name,
        )


if __name__ == "__main__":
    main()