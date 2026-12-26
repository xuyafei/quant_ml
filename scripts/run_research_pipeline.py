
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import traceback
import uuid

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


MARKET_DEFAULT = Path(
    "data/raw/stock_daily_unadjusted.parquet"
)

SIGNAL_DIR = Path("data/signals")
REPORT_DIR = Path("reports/backtest")
EXPERIMENT_DIR = Path("reports/experiments")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"文件不存在：{path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(
            path,
            dtype={"symbol": str},
        )

    raise ValueError(
        f"不支持的文件类型：{suffix}"
    )


def normalize_symbols(
    series: pd.Series,
) -> pd.Series:
    if series.isna().any():
        raise ValueError(
            "股票代码存在空值"
        )

    symbols = series.astype(str).str.strip()

    if (symbols == "").any():
        raise ValueError(
            "股票代码存在空字符串"
        )

    return symbols.str.zfill(6)


def validate_market(
    market: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "trade_date",
        "symbol",
        "open",
        "close",
        "adjust",
    }

    missing = required - set(market.columns)

    if missing:
        raise ValueError(
            f"行情缺少字段：{sorted(missing)}"
        )

    if market.empty:
        raise ValueError("行情为空")

    df = market.copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="raise",
    ).dt.normalize()

    if df["trade_date"].isna().any():
        raise ValueError(
            "行情日期存在空值"
        )

    df["symbol"] = normalize_symbols(
        df["symbol"]
    )

    adjust = (
        df["adjust"]
        .astype("string")
        .str.lower()
        .str.strip()
    )

    if (
        adjust.isna().any()
        or not adjust.isin(
            {"none", "raw", ""}
        ).all()
    ):
        raise ValueError(
            "回测必须使用未复权行情"
        )

    if df.duplicated(
        ["trade_date", "symbol"]
    ).any():
        raise ValueError(
            "行情存在重复股票日期"
        )

    for col in ("open", "close"):
        values = pd.to_numeric(
            df[col],
            errors="raise",
        )

        if (
            not np.isfinite(values).all()
            or (values <= 0).any()
        ):
            raise ValueError(
                f"{col} 存在无效价格"
            )

        df[col] = values

    return df


def validate_signals(
    signals: pd.DataFrame,
    market: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "signal_date",
        "symbol",
        "target_weight",
    }

    missing = required - set(signals.columns)

    if missing:
        raise ValueError(
            f"信号缺少字段：{sorted(missing)}"
        )

    if signals.empty:
        raise ValueError("信号为空")

    df = signals.copy()

    df["signal_date"] = pd.to_datetime(
        df["signal_date"],
        errors="raise",
    ).dt.normalize()

    if df["signal_date"].isna().any():
        raise ValueError(
            "信号日期存在空值"
        )

    df["symbol"] = normalize_symbols(
        df["symbol"]
    )

    df["target_weight"] = pd.to_numeric(
        df["target_weight"],
        errors="raise",
    )

    if (
        not np.isfinite(
            df["target_weight"]
        ).all()
        or (df["target_weight"] < 0).any()
    ):
        raise ValueError(
            "目标权重存在非法值"
        )

    if df.duplicated(
        ["signal_date", "symbol"]
    ).any():
        raise ValueError(
            "信号存在重复股票日期"
        )

    sums = df.groupby(
        "signal_date"
    )["target_weight"].sum()

    if not np.allclose(
        sums.to_numpy(),
        1.0,
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError(
            "每期目标权重之和必须为1"
        )

    market_dates = set(
        market["trade_date"]
    )

    signal_dates = set(
        df["signal_date"]
    )

    missing_dates = (
        signal_dates - market_dates
    )

    if missing_dates:
        raise ValueError(
            "存在不属于市场交易日历的信号日期："
            f"{sorted(missing_dates)[:5]}"
        )

    market_pairs = set(
        zip(
            market["trade_date"],
            market["symbol"],
        )
    )

    signal_pairs = set(
        zip(
            df["signal_date"],
            df["symbol"],
        )
    )

    missing_pairs = (
        signal_pairs - market_pairs
    )

    if missing_pairs:
        raise ValueError(
            "信号股票缺少信号日行情："
            f"{sorted(missing_pairs)[:5]}"
        )

    return df


def build_summary(
    market: pd.DataFrame,
    signals: pd.DataFrame,
) -> dict:
    return {
        "market_rows": len(market),
        "market_symbols": int(
            market["symbol"].nunique()
        ),
        "market_start": str(
            market["trade_date"].min().date()
        ),
        "market_end": str(
            market["trade_date"].max().date()
        ),
        "signal_rows": len(signals),
        "signal_dates": int(
            signals["signal_date"].nunique()
        ),
        "signal_start": str(
            signals["signal_date"].min().date()
        ),
        "signal_end": str(
            signals["signal_date"].max().date()
        ),
    }


def snapshot_reports(
    source_dir: Path,
    destination_dir: Path,
    started_ns: int,
) -> list[str]:
    """
    复制本次运行产生或修改的报告。

    注意：依赖运行脚本的文件修改时间。
    如果多个进程同时写入同一报告目录，
    应进一步采用独立输出目录隔离。
    """
    copied = []

    if not source_dir.exists():
        return copied

    for path in source_dir.iterdir():
        if not path.is_file():
            continue

        if path.stat().st_mtime_ns < started_ns:
            continue

        target = destination_dir / path.name
        shutil.copy2(path, target)
        copied.append(path.name)

    return sorted(copied)


def write_json(
    path: Path,
    data: dict,
) -> None:
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Day35 量化研究实验编排器"
        )
    )

    parser.add_argument(
        "--market",
        type=Path,
        default=MARKET_DEFAULT,
    )

    parser.add_argument(
        "--model",
        choices=[
            "linear",
            "lightgbm",
            "catboost",
        ],
        default="lightgbm",
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "validation",
            "test",
        ],
        default="test",
    )

    parser.add_argument(
        "--cash",
        type=float,
        default=100000.0,
    )

    parser.add_argument(
        "--rebalance",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if not np.isfinite(args.cash) or args.cash <= 0:
        parser.error(
            "--cash 必须是正数"
        )

    if args.rebalance < 1:
        parser.error(
            "--rebalance 必须大于0"
        )

    signal_path = (
        SIGNAL_DIR
        / (
            f"{args.model}_topk_"
            f"{args.dataset}.parquet"
        )
    )

    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        + "_"
        + uuid.uuid4().hex[:8]
    )

    experiment_path = (
        EXPERIMENT_DIR / run_id
    )

    experiment_path.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest_path = (
        experiment_path / "manifest.json"
    )

    manifest = {
        "run_id": run_id,
        "started_at": utc_now(),
        "status": "running",
        "configuration": {
            "model": args.model,
            "dataset": args.dataset,
            "cash": args.cash,
            "rebalance": args.rebalance,
            "market": str(args.market),
            "signals": str(signal_path),
        },
        "inputs": {},
        "summary": {},
        "outputs": [],
    }

    write_json(
        manifest_path,
        manifest,
    )

    try:
        print("=" * 60)
        print("Day35：量化研究实验流水线")
        print("=" * 60)

        print("\n[1/4] 读取并校验数据")

        market = validate_market(
            read_table(args.market)
        )

        signals = validate_signals(
            read_table(signal_path),
            market,
        )

        summary = build_summary(
            market,
            signals,
        )

        manifest["summary"] = summary

        manifest["inputs"] = {
            "market_sha256": sha256_file(
                args.market
            ),
            "signals_sha256": sha256_file(
                signal_path
            ),
        }

        print(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\n[2/4] 执行已有回测模块")

        command = [
            sys.executable,
            "-m",
            "scripts.run_ml_backtest",
            "--market",
            str(args.market),
            "--model",
            args.model,
            "--dataset",
            args.dataset,
            "--cash",
            str(args.cash),
            "--rebalance",
            str(args.rebalance),
        ]

        manifest["command"] = command

        write_json(
            manifest_path,
            manifest,
        )

        # 运行前记录报告目录中的文件状态，
        # 用于识别本次产生或更新的报告。
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        before = {
            p.relative_to(REPORT_DIR): (
                p.stat().st_mtime_ns,
                p.stat().st_size,
            )
            for p in REPORT_DIR.rglob("*")
            if p.is_file()
        }

        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
        )

        (experiment_path / "stdout.log").write_text(
            result.stdout,
            encoding="utf-8",
        )

        (experiment_path / "stderr.log").write_text(
            result.stderr,
            encoding="utf-8",
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(
                result.stderr,
                file=sys.stderr,
            )

        if result.returncode != 0:
            raise RuntimeError(
                "回测脚本执行失败，"
                f"退出码：{result.returncode}"
            )

        print("\n[3/4] 保存实验报告快照")

        changed = []

        for path in REPORT_DIR.rglob("*"):
            if not path.is_file():
                continue

            state = (
                path.stat().st_mtime_ns,
                path.stat().st_size,
            )

            relative_path = path.relative_to(REPORT_DIR)
            if (
                relative_path not in before
                or before[relative_path] != state
            ):
                target = experiment_path / relative_path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                changed.append(relative_path.as_posix())

        if not changed:
            raise RuntimeError(
                "回测执行成功，但没有检测到"
                "新增或更新的报告文件"
            )

        manifest["outputs"] = sorted(changed)

        print("已保存：")
        for filename in sorted(changed):
            print("  ", filename)

        print("\n[4/4] 写入实验清单")

        manifest["status"] = "success"
        manifest["finished_at"] = utc_now()

        write_json(
            manifest_path,
            manifest,
        )

        print("\n实验成功！")
        print("实验目录：", experiment_path)

    except Exception as exc:
        manifest["status"] = "failed"
        manifest["finished_at"] = utc_now()
        manifest["error"] = str(exc)

        write_json(
            manifest_path,
            manifest,
        )

        (experiment_path / "error.log").write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )

        raise


if __name__ == "__main__":
    main()
