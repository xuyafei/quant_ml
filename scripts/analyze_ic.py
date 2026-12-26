from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import calculate_daily_ic

from src.factor_analysis import (
    calculate_ic_summary,
    calculate_rolling_ic,
    calculate_ic_hac,
)


PREDICTION_DIR = Path("data/predictions")
OUTPUT_DIR = Path("reports/ic_analysis")

MODELS = [
    "linear",
    "lightgbm",
    "catboost",
]

LABEL = "label_return_20d"

MIN_STOCKS = 30
ROLLING_WINDOW = 20
HAC_LAGS = 19


def load_common_predictions(dataset: str):

    merged = None

    for model_name in MODELS:

        path = (
            PREDICTION_DIR
            / f"{model_name}_{dataset}.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        required = [
            "symbol",
            "trade_date",
            "prediction",
            LABEL,
        ]

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{path}缺少字段：{missing}"
            )

        df = df[required].copy()

        df["symbol"] = df[
            "symbol"
        ].astype(str)

        df["trade_date"] = pd.to_datetime(
            df["trade_date"]
        )

        if df.duplicated(
            ["symbol", "trade_date"]
        ).any():
            raise ValueError(
                f"{path}存在重复股票日期"
            )

        df = df.rename(
            columns={
                "prediction": f"pred_{model_name}",
                LABEL: f"label_{model_name}",
            }
        )

        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on=["symbol", "trade_date"],
                how="inner",
                validate="one_to_one",
            )

    if merged is None or merged.empty:
        raise ValueError(
            f"{dataset}没有共同评价样本"
        )

    reference = merged[
        "label_linear"
    ].to_numpy(dtype=float)

    if not np.isfinite(reference).all():
        raise ValueError(
            "共同样本中存在无效真实标签"
        )

    for model_name in MODELS[1:]:

        other = merged[
            f"label_{model_name}"
        ].to_numpy(dtype=float)

        if not np.allclose(
            reference,
            other,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=False,
        ):
            raise ValueError(
                f"{model_name}的标签与Linear不一致"
            )

    for model_name in MODELS:

        prediction = merged[
            f"pred_{model_name}"
        ].to_numpy(dtype=float)

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{model_name}存在无效预测值"
            )

    return merged


def plot_ic(daily_df, dataset):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, 8),
        sharex=True,
    )

    for model_name in MODELS:

        df = daily_df[
            daily_df["model"] == model_name
        ].sort_values("trade_date")

        axes[0].plot(
            df["trade_date"],
            df["rank_ic"],
            alpha=0.55,
            label=model_name,
        )

        axes[1].plot(
            df["trade_date"],
            df["rank_ic_rolling_mean"],
            label=model_name,
        )

    axes[0].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[1].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[0].set_title(
        f"{dataset}: Daily RankIC"
    )

    axes[1].set_title(
        f"{dataset}: Rolling RankIC Mean"
    )

    axes[0].set_ylabel("RankIC")
    axes[1].set_ylabel("Rolling Mean")

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{dataset}_ic.png",
        dpi=160,
    )

    plt.close(fig)


def analyze_dataset(dataset):

    merged = load_common_predictions(
        dataset
    )

    daily_results = []
    rolling_results = []
    summary_results = []

    for model_name in MODELS:

        prediction_col = (
            f"pred_{model_name}"
        )

        frame = merged[
            [
                "trade_date",
                prediction_col,
                "label_linear",
            ]
        ].rename(
            columns={
                prediction_col: "prediction",
                "label_linear": LABEL,
            }
        )

        # 保留完整的日期轴。
        # 股票数不足或相关系数不可计算时记NaN。
        all_dates = pd.DataFrame({
            "trade_date": sorted(
                merged["trade_date"].unique()
            )
        })

        daily = calculate_daily_ic(
            frame,
            prediction_col="prediction",
            label_col=LABEL,
            min_stocks=MIN_STOCKS,
        )

        daily = all_dates.merge(
            daily,
            on="trade_date",
            how="left",
            validate="one_to_one",
        )

        daily["model"] = model_name
        daily["dataset"] = dataset

        rolling = calculate_rolling_ic(
            daily,
            window=ROLLING_WINDOW,
        )

        rank_summary = calculate_ic_summary(
            daily,
            column="rank_ic",
        )

        ic_summary = calculate_ic_summary(
            daily,
            column="ic",
        )

        hac = calculate_ic_hac(
            daily,
            column="rank_ic",
            max_lags=HAC_LAGS,
        )

        summary_results.append({
            "dataset": dataset,
            "model": model_name,
            "common_samples": len(merged),
            "total_dates": len(all_dates),
            "ic_days": ic_summary["count"],
            "ic_mean": ic_summary["mean"],
            "ic_std": ic_summary["std"],
            "icir": ic_summary["icir"],
            "rank_ic_days": rank_summary["count"],
            "rank_ic_mean": rank_summary["mean"],
            "rank_ic_std": rank_summary["std"],
            "rank_icir": rank_summary["icir"],
            "rank_ic_positive_ratio": (
                rank_summary["positive_ratio"]
            ),
            "rank_ic_median": (
                rank_summary["median"]
            ),
            **hac,
        })

        daily_results.append(daily)
        rolling_results.append(rolling)

    daily_df = pd.concat(
        daily_results,
        ignore_index=True,
    )

    rolling_df = pd.concat(
        rolling_results,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(
        summary_results
    )

    daily_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_daily_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    rolling_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_rolling_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_ic(
        rolling_df,
        dataset,
    )

    print(f"\n{dataset} IC分析结果：")

    print(
        summary_df.to_string(index=False)
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analyze_dataset("validation")
    analyze_dataset("test")

    print("\nIC研究报告已生成。")


if __name__ == "__main__":
    main()