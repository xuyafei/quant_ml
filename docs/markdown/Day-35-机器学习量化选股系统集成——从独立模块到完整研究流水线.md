# Day 35｜机器学习量化选股系统集成：从独立模块到完整研究流水线

## AI Quant Engineer · 量化机器学习课程 · 第 35 天

今天是我们这一阶段非常重要的一节课。

过去十几天，我们陆续完成了技术因子、基本面因子、数据清洗、模型训练、IC 分析、Top-K 选股、组合构建和历史回测。

但这些模块能够分别运行，并不意味着我们已经拥有一套可靠的量化研究系统。

Day35 的目标，是让这些模块形成一条可追踪、可验证、可重复运行的研究流水线。

今天不重新发明一套量化框架，而是继续使用你的 `quant_ml` 工程。

---

## 一、今天要学什么？

| 章节 | 内容 | 目标 |
|------|------|------|
| 1 | 量化研究流水线的架构 | 理解模块依赖关系 |
| 2 | 数据契约与时间一致性 | 防止数据错配和未来函数 |
| 3 | 研究配置管理 | 统一实验参数 |
| 4 | 流水线编排器 | 串联已有研究产物 |
| 5 | 实验记录与可复现性 | 每次运行留下证据 |
| 6 | 绩效诊断与结果检查 | 判断回测是否可信 |
| 7 | 自动化测试 | 验证关键约束 |
| 8 | 实践与完整参考答案 | 独立完成一次研究实验 |

预计学习时间：60～90 分钟。

---

## 二、先理解：什么是真正的量化研究流水线？

```text
原始数据 / 特征 / 标签
        ↓
模型训练与预测
        ↓
Top-K 选股信号
        ↓
目标组合 / 回测执行
        ↓
净值、交易日志、绩效报告
        ↓
实验清单（配置 + 校验 + 证据）
```

这里有一个重要区别：

> 研究流水线不等于实盘交易系统。

研究流水线解决的是：

- 使用了哪些数据？
- 使用了哪个模型？
- 生成了什么信号？
- 这些信号如何转化为持仓？
- 交易成本如何影响结果？
- 相同条件下能否重现结果？

而实盘系统还需要订单路由、交易所规则、券商接口、实时行情、故障恢复和风控。

我们目前处于研究系统工程化阶段。

### 1. 为什么不能直接把所有 Python 脚本串起来？

例如：

```bash
python -m scripts.build_features
python -m scripts.train_lightgbm
python -m scripts.generate_signals
python -m scripts.run_ml_backtest
```

这看起来像流水线，但存在几个隐患。

第一，某个脚本可能读取的是上一次运行生成的旧文件。

第二，模型预测可能来自测试集，但选股信号却来自验证集。

第三，某次运行修改了交易成本，报告却覆盖了以前的结果。

第四，模型训练可能使用了未来数据，而回测程序本身完全无法察觉。

因此，一套完整的流水线至少需要三个东西：

$$
\boxed{\text{Pipeline} = \text{Configuration} + \text{Validation} + \text{Execution}}
$$

即统一配置、数据校验和执行编排。

### 2. Day35 采用什么方案？

考虑到我们还没有逐一核对你工程里全部训练脚本的命令行参数，今天先做一个可实际运行的研究产物集成器。

它会读取现有的 LightGBM 测试集信号和未复权行情，完成数据校验、调用 Day34 回测引擎、保存报告和实验清单。

它不会假装已经重新训练模型，也不会调用未经确认的脚本名称。

这属于第一阶段的工程集成。之后再将特征生成、模型训练和信号生成逐个接入，形成完整的端到端自动流水线。

---

## 三、理论重点：数据契约与时间一致性

### 1. 什么是数据契约？

数据契约（Data Contract）就是模块之间对输入输出的约定。

例如，Day34 回测引擎要求行情至少包含：

| 字段 | 类型 | 含义 |
|------|------|------|
| `trade_date` | 日期 | 交易日期 |
| `symbol` | 字符串 | 六位股票代码 |
| `open` | 数值 | 当日开盘价 |
| `close` | 数值 | 当日收盘价 |
| `adjust` | 字符串 | 必须为 `none` |

选股信号则至少包含：

| 字段 | 类型 | 含义 |
|------|------|------|
| `signal_date` | 日期 | 信号产生日期 |
| `symbol` | 字符串 | 股票代码 |
| `target_weight` | 数值 | 目标权重 |

为什么要这么严格？

假设预测模块输出股票代码 `000001`，行情模块却把它读成整数 `1`。

虽然两者指的是同一只股票，但程序可能匹配不到，导致没有成交。

这类问题不属于机器学习算法问题，却可能彻底改变回测结果。

### 2. 什么是时间一致性？

量化机器学习有三种必须区分的时间：

- **信息可得时间**：投资者何时真正能够知道这条信息。
- **信号生成时间**：模型何时利用已有信息生成预测。
- **交易执行时间**：策略何时能够根据预测成交。

对于我们当前的日线策略：

```text
T 日收盘 · 信号
模型根据当时已经可得的特征生成 Top-K 目标组合。

T+1 日开盘 · 执行
使用未复权开盘价，考虑滑点、佣金和资金约束。

T+1 日收盘 · 估值
根据持仓数量、收盘价和剩余现金计算账户净值。
```

如果我们用 T 日收盘价计算特征，却假设在 T 日开盘成交，就使用了交易当时尚不可得的信息。

还有一个更隐蔽的问题：财务数据不能简单按财报所属季度进行匹配，而应考虑实际披露日期。

例如，某公司 2025 年第一季度的财务指标，即使属于 3 月 31 日的报告期，也不代表 3 月 31 日投资者已经知道这些指标。

Day35 的集成校验能够发现文件格式、日期和权重方面的错误，但无法仅凭现有信号文件证明所有上游特征都满足时间可得性要求。这个问题必须在后续的上游数据审计中单独解决。

---

## 四、实验管理：为什么每次回测都要留下记录？

假设我们做了三次 LightGBM 实验：

| 实验 | Top-K | 调仓周期 | 初始资金 |
|------|-------|----------|----------|
| A | 5 | 20 天 | 10 万元 |
| B | 5 | 10 天 | 10 万元 |
| C | 10 | 20 天 | 10 万元 |

如果报告只叫 `lightgbm_test_nav.csv`，下一次运行就可能覆盖前一次。

正确的做法是给每次实验一个唯一目录，并记录：

- 模型名称与数据集；
- 调仓周期、初始资金；
- 输入文件的 SHA-256 哈希；
- 实验开始和结束时间；
- 运行命令；
- 运行成功或失败的状态；
- 生成的报告文件。

这里的 SHA-256 可以帮助我们识别输入文件是否发生变化。

不过要注意：记录输入文件哈希不等于完整可复现。严格复现还需要记录模型文件、代码版本、依赖版本、随机种子，以及数据处理过程。

---

## 五、实战：给 `quant_ml` 增加研究实验编排器

今天新增一个脚本：

```text
quant_ml/
├── data/
│   ├── raw/
│   │   └── stock_daily_unadjusted.parquet
│   └── signals/
│       └── lightgbm_topk_test.parquet
├── src/
│   └── backtest/
│       ├── engine.py
│       └── metrics.py
├── scripts/
│   ├── run_ml_backtest.py
│   └── run_research_pipeline.py       # Day35 新增
└── reports/
    ├── backtest/
    └── experiments/                   # 自动创建
```

我们采用一种比较稳妥的设计：

`run_research_pipeline.py` 不重复实现回测引擎，也不复制 `run_ml_backtest.py` 的绩效计算。

它负责输入校验、执行已有回测脚本、保存实验快照和运行记录。

这样各模块的职责更加清晰。

### 完整代码：`scripts/run_research_pipeline.py`

```python
# ============================================================
# Day35：量化研究实验编排器
# - 校验行情 / 信号数据契约
# - 调用 Day34 回测入口
# - 保存实验清单与报告快照
# ============================================================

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
            p.name: (
                p.stat().st_mtime_ns,
                p.stat().st_size,
            )
            for p in REPORT_DIR.iterdir()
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

        for path in REPORT_DIR.iterdir():
            if not path.is_file():
                continue

            state = (
                path.stat().st_mtime_ns,
                path.stat().st_size,
            )

            if (
                path.name not in before
                or before[path.name] != state
            ):
                target = (
                    experiment_path / path.name
                )
                shutil.copy2(path, target)
                changed.append(path.name)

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
```

### 代码讲解

这个脚本可以分成四层。

#### 第一层：数据校验

`validate_market()` 和 `validate_signals()` 检查字段、价格、日期、股票代码、目标权重和信号对应关系。

例如：

```python
if not np.allclose(
    sums.to_numpy(),
    1.0,
    rtol=0,
    atol=1e-8,
):
    raise ValueError(
        "每期目标权重之和必须为1"
    )
```

这里使用 `np.allclose()`，而不是直接写 `sum == 1.0`。

因为浮点数存在精度误差，例如：

$$
0.1 + 0.2 + 0.7
$$

在计算机中不一定恰好等于 1。

#### 第二层：实验标识

每次运行生成独立的 `run_id`，不会把不同实验的快照放在同一个目录。

#### 第三层：复用 Day34

通过 `subprocess.run()` 调用现有的：

```text
scripts.run_ml_backtest
```

这是一种进程级编排方式，优点是不用改变原有模块的公共接口。

缺点是模块之间通过文件交互，后续如果要形成更强的工程化流水线，可以逐步改为 Python 函数调用，并将运行配置作为参数传递。

#### 第四层：实验清单

运行完成后保存 `manifest.json`。

例如：

```json
{
  "run_id": "20261112T070000Z_a1b2c3d4",
  "status": "success",
  "configuration": {
    "model": "lightgbm",
    "dataset": "test",
    "cash": 100000,
    "rebalance": 20
  }
}
```

这里仅展示关键字段，实际文件还会包含输入哈希、数据摘要、输出文件等信息。

需要注意，当前脚本通过文件修改时间识别本次报告，因此应串行运行实验。如果多个回测进程同时写入 `reports/backtest`，就可能出现报告混入。未来可以给 `run_ml_backtest.py` 增加独立的 `--output-dir` 参数，彻底解决这一问题。

---

## 六、运行 Day35 流水线

在 `quant_ml` 项目根目录执行：

```bash
python -m scripts.run_research_pipeline \
    --market data/raw/stock_daily_unadjusted.parquet \
    --model lightgbm \
    --dataset test \
    --cash 100000 \
    --rebalance 20
```

由于我们已经确认测试集信号存在，所以这次直接使用 `test`。它用于工程联调，不应该反复根据测试集结果调整模型参数。

运行成功后，预期产生类似下面的目录：

```text
reports/
├── backtest/
│   └── ...已有回测报告...
└── experiments/
    └── 20261112T070000Z_a1b2c3d4/
        ├── manifest.json
        ├── stdout.log
        ├── stderr.log
        └── ...本次回测报告快照...
```

其中时间和实验编号只是示例，实际运行会自动生成。

---

## 七、研究结果应该如何评价？

假设某次策略回测得到以下结果（纯教学示例，不是你的真实回测数据）：

```text
累计收益为正 ≠ 策略一定有效
还需看：基准超额、最大回撤、交易成本、是否存在未来信息泄漏
```

我们不能仅凭累计收益率为正，就认定策略有效。

### 1. 收益是否来自真正的选股能力？

需要与基准比较：

$$
R_{\text{excess}} = R_{\text{strategy}} - R_{\text{benchmark}}
$$

这里的简单收益差只适合相同起止日期的累计收益比较。

例如策略赚 12%，同期沪深 300 赚 20%，策略虽然盈利，却没有跑赢基准。

更进一步，还应该比较风险调整后的表现。

### 2. 最大回撤是否可以接受？

最大回撤的定义：

$$
MDD = \min_t\left(
\frac{NAV_t}{\max_{s \leq t} NAV_s} - 1
\right)
$$

如果某策略年化收益 15%，最大回撤却达到 50%，它的实际投资体验可能很差。

### 3. 收益是否被交易成本吞噬？

一个策略可能在不考虑交易成本时表现不错，但频繁调仓后，佣金、印花税和滑点会侵蚀收益。

这也是为什么我们在 Day34 中引入真实现金账户和交易成本，而不是简单累乘预测收益率。

### 4. 结果是否存在未来信息泄漏？

这一点尤其重要。

我们必须逐步审计：

- 特征是否只使用信号时点之前可得的数据；
- 财务数据是否按实际公告日期匹配；
- 训练标签的未来收益区间是否与验证、测试区间重叠；
- 标准化器是否仅在训练集上拟合；
- 模型参数是否曾根据测试集表现进行选择。

一个能正常运行的回测程序，并不能自动证明它不存在未来信息泄漏。

---

## 八、Day35 练习题与完整参考答案

今天安排三道练习，重点是工程理解和数据校验。

### 练习1：为什么不能使用后复权价格进行真实现金账户回测？

假设某股票的后复权价格是 1,500 元，但真实未复权价格只有 10 元。

账户有 10 万元，买入 100 股。

使用后复权价格时：

$$
100 \times 1500 = 150000
$$

需要 15 万元，超过账户资金。

使用未复权价格时：

$$
100 \times 10 = 1000
$$

只需要 1,000 元（不计费用）。

**参考答案：**

后复权价格是经过历史价格调整形成的研究价格，不是当时真实可以成交的价格。

如果把它用于现金账户：

1. 会错误计算买入成本；
2. 会错误计算持仓股数；
3. 会影响资金使用率；
4. 会影响佣金和交易金额；
5. 可能错误判断资金不足。

因此，现金账户模拟需要使用当时的真实交易价格，并单独处理公司行为。

但未复权价格本身也不足以完成真实总收益回测，因为除权除息后的价格变化还必须结合持仓数量、现金分红等进行处理。

### 练习2：实现一个函数，检查选股信号是否存在重复记录

要求输入 DataFrame，若同一日期同一股票出现两次，抛出异常。

完整参考答案：

```python
import pandas as pd


def check_duplicate_signals(
    signals: pd.DataFrame,
) -> None:
    required = {
        "signal_date",
        "symbol",
    }

    missing = required - set(signals.columns)

    if missing:
        raise ValueError(
            f"缺少字段：{sorted(missing)}"
        )

    duplicated = signals.duplicated(
        subset=[
            "signal_date",
            "symbol",
        ],
        keep=False,
    )

    if duplicated.any():
        rows = signals.loc[
            duplicated,
            ["signal_date", "symbol"],
        ]

        raise ValueError(
            "发现重复信号：\n"
            + rows.to_string(index=False)
        )


if __name__ == "__main__":
    df = pd.DataFrame({
        "signal_date": [
            "2025-10-10",
            "2025-10-10",
            "2025-10-10",
        ],
        "symbol": [
            "000001",
            "000333",
            "000001",
        ],
    })

    check_duplicate_signals(df)
```

运行后应该抛出异常，提示 `000001` 在同一信号日期重复出现。

这里使用 `keep=False`，是为了显示所有重复记录，而不仅仅显示第二条。

### 练习3：为什么每次实验都需要记录输入文件哈希？

**参考答案：**

假设两次实验使用同一个路径：

```text
data/signals/lightgbm_topk_test.parquet
```

第一次实验后，我们重新生成了信号文件，但文件名没有改变。

第二次实验虽然使用相同路径，输入内容却可能不同。

因此，不能仅凭文件名认定两次实验使用了相同数据。

SHA-256 能够识别文件字节内容是否一致。

但它不能独立回答以下问题：

- 模型训练代码是否改变；
- Python 依赖版本是否改变；
- 随机种子是否改变；
- 模型参数是否改变。

所以更完整的可复现性方案是：

$$
\text{Reproducibility} =
\text{Data} + \text{Code} + \text{Config} + \text{Environment} + \text{Random Seed}
$$

这些信息都应纳入实验记录。

---

## 九、Day35 完成标准

今日验收清单：

- [ ] 理解研究流水线 ≠ 实盘交易系统
- [ ] 理解 Configuration + Validation + Execution
- [ ] 理解数据契约与时间一致性
- [ ] 理解实验清单与输入哈希的作用
- [ ] 创建 `scripts/run_research_pipeline.py`
- [ ] 完成至少一次实验编排运行
- [ ] 生成带 `manifest.json` 的实验目录
- [ ] 明确当前只完成第一层集成，尚未完成端到端自动训练
- [ ] 明确尚未完成公司行为、交易约束与上游时间可得性全面审计

---

## 十、今天最重要的一句话

> 量化研究的可靠性，不仅取决于模型预测得有多准确，更取决于每一个研究结果能否被解释、验证和复现。

今天我们完成的是 Day35 的第一层集成：将已有信号、行情和回测模块组织成可记录的研究实验。

但我们还没有完成真正的端到端自动训练流水线，也没有完成公司行为、交易约束和上游时间可得性的全面审计。这些仍是后续工程建设的重点。

你可以先运行：

```bash
python -m scripts.run_research_pipeline \
    --model lightgbm \
    --dataset test \
    --cash 100000 \
    --rebalance 20
```

把运行结果发给我。我们先检查这条流水线在你现有工程里是否真正打通，再继续下一阶段，而不是直接把“脚本运行成功”当作策略研究完成。
