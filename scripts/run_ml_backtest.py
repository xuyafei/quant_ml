from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import mkdtemp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.backtest.engine import BacktestConfig, BacktestEngine
from src.backtest.metrics import build_nav_report, calculate_backtest_metrics


DEFAULT_MARKET = Path("data/raw/stock_daily_unadjusted.parquet")
SIGNAL_DIR = Path("data/signals")
OUTPUT_DIR = Path("reports/backtest")


def normalize_dates(values: pd.Series, column: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"{column} 存在空值")
    # 转为字符串后解析，兼容 CSV 中的 YYYYMMDD 整数日期。
    return pd.to_datetime(values.astype(str), errors="raise").dt.normalize()


def load_market(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"行情文件不存在：{path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        # 保留股票代码前导零，以及表示未复权的空字符串。
        df = pd.read_csv(
            path,
            dtype={"symbol": "string", "adjust": "string"},
            keep_default_na=False,
        )
    else:
        raise ValueError("行情文件只支持 CSV 或 Parquet")

    required = ["trade_date", "symbol", "open", "close", "adjust"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"行情文件缺少字段：{missing}")

    market = df[required].copy()
    market["trade_date"] = normalize_dates(market["trade_date"], "trade_date")
    return market


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--market",
        type=Path,
        default=DEFAULT_MARKET,
        help=f"未复权日线行情 CSV/Parquet，默认 {DEFAULT_MARKET}",
    )
    parser.add_argument(
        "--model", choices=["linear", "lightgbm", "catboost"], default="lightgbm"
    )
    parser.add_argument("--dataset", choices=["validation", "test"], default="validation")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--rebalance", type=int, default=20)
    parser.add_argument(
        "--evaluation-end-date",
        metavar="YYYY-MM-DD",
        help="评价结束日，须为行情交易日。省略时采用引擎的默认评价窗口。",
    )
    args = parser.parse_args()

    signal_path = SIGNAL_DIR / f"{args.model}_topk_{args.dataset}.parquet"
    if not signal_path.is_file():
        message = f"选股信号文件不存在：{signal_path}"
        if args.dataset == "validation":
            message += "。请先生成该模型的 validation 信号。"
            test_path = SIGNAL_DIR / f"{args.model}_topk_test.parquet"
            if test_path.is_file():
                message += (
                    " 已有测试集信号，可用以下命令联调："
                    f"python -m scripts.run_ml_backtest --model {args.model} --dataset test"
                )
        parser.error(message)

    signals = pd.read_parquet(signal_path)
    if signals.empty:
        parser.error(f"选股信号文件为空：{signal_path}")
    if "signal_date" not in signals.columns:
        parser.error(f"选股信号缺少 signal_date 字段：{signal_path}")
    signals["signal_date"] = normalize_dates(signals["signal_date"], "signal_date")
    market = load_market(args.market)

    evaluation_end_date = None
    if args.evaluation_end_date is not None:
        try:
            evaluation_end = pd.Timestamp(args.evaluation_end_date).normalize()
        except ValueError:
            parser.error("--evaluation-end-date 必须是有效日期，格式为 YYYY-MM-DD")
        if evaluation_end not in pd.DatetimeIndex(market["trade_date"]):
            parser.error("--evaluation-end-date 必须是行情中的交易日")

        # 先限制市场交易日历，使结束日当天的信号无法在区间外成交。
        market = market.loc[market["trade_date"] <= evaluation_end]
        signals = signals.loc[signals["signal_date"] <= evaluation_end]
        if signals.empty:
            parser.error("评价结束日当天及之前没有选股信号")
        evaluation_end_date = evaluation_end.date().isoformat()

    config = BacktestConfig(
        initial_cash=args.cash,
        rebalance_interval=args.rebalance,
        evaluation_end_date=evaluation_end_date,
    )
    result = BacktestEngine(config).run(market, signals)

    nav_report = build_nav_report(result.nav, config.initial_cash)
    metrics = calculate_backtest_metrics(result.nav, result.trades, config.initial_cash)
    metrics_report = pd.DataFrame([metrics])
    start = pd.Timestamp(result.nav["trade_date"].min())
    end = pd.Timestamp(result.nav["trade_date"].max())

    prefix = f"{args.model}_{args.dataset}_r{args.rebalance}_{start:%Y%m%d}_{end:%Y%m%d}_"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=prefix, dir=OUTPUT_DIR))

    for name, report in (
        ("nav", nav_report),
        ("trades", result.trades),
        ("metrics", metrics_report),
    ):
        report.to_csv(run_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(12, 5))
    try:
        ax.plot(nav_report["trade_date"], nav_report["strategy_nav"], label=args.model)
        ax.axhline(1.0, linestyle="--", color="gray")
        ax.set_title(f"{args.model} Top-K Backtest ({args.dataset})")
        ax.set_ylabel("Normalized NAV")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(run_dir / "nav.png", dpi=160)
    finally:
        plt.close(fig)

    print(f"行情文件：{args.market}")
    print(f"信号文件：{signal_path}")
    print(f"实际回测及评价区间：{start:%Y-%m-%d} 至 {end:%Y-%m-%d}")
    print("\n回测结果：")
    print(metrics_report.T.to_string())
    print(f"\n报告目录：{run_dir}")


if __name__ == "__main__":
    main()
