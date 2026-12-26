from pathlib import Path

import pandas as pd

from src.portfolio.topk_selector import (
    select_topk,
    summarize_topk,
)


PREDICTION_DIR = Path(
    "data/predictions"
)

SIGNAL_DIR = Path(
    "data/signals"
)

MODELS = [
    "linear",
    "lightgbm",
    "catboost",
]

DATASET = "test"
TOP_K = 5


def main():

    SIGNAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []

    for model_name in MODELS:

        path = (
            PREDICTION_DIR
            / f"{model_name}_{DATASET}.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        predictions = pd.read_parquet(
            path
        )

        signals = select_topk(
            predictions,
            top_k=TOP_K,
            require_full_k=True,
        )

        output_path = (
            SIGNAL_DIR
            / f"{model_name}_topk_{DATASET}.parquet"
        )

        signals.to_parquet(
            output_path,
            index=False,
        )

        summary = summarize_topk(
            signals
        )

        summary["model"] = model_name
        summary["top_k"] = TOP_K

        all_summaries.append(
            summary
        )

        print(
            f"\n{model_name}："
            f"{len(signals)}条选股记录"
        )

        print(
            signals.head(10).to_string(
                index=False
            )
        )

    report = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    report.to_csv(
        SIGNAL_DIR / "topk_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nTop-K信号生成完成。")


if __name__ == "__main__":
    main()