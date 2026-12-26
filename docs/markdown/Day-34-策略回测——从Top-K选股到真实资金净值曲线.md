# Day 34：策略回测——从 Top-K 选股到真实资金净值曲线

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：90～120 分钟。

今天是这一阶段最重要的工程实践之一。

在 Day32，我们完成了 Top-K 模型选股；Day33，我们完成了等权目标组合与订单意图。但是直到现在，我们还没有真正验证这些选股信号能否转化为投资收益。

今天我们将实现一个事件驱动思想的日线回测引擎，打通：

```text
模型预测 → Top-K 信号 → 目标权重 → 模拟成交 → 现金与持仓 → 净值曲线 → 绩效评价
```

本节课坚持一个重要原则：

> 宁可明确简化交易规则，也不能在回测中隐含使用未来数据。

---

## 一、今天的学习目标

| 模块 | 学习内容 | 交付结果 |
|------|----------|----------|
| 理论1 | 回测时间轴与未来函数 | T 日信号、T+1 执行 |
| 理论2 | 账户与订单状态 | 现金、持仓、成交 |
| 理论3 | 交易成本 | 佣金、印花税、滑点 |
| 理论4 | 调仓规则 | 每 20 个交易日调仓 |
| 实践1 | 回测引擎 | `src/backtest/engine.py` |
| 实践2 | 绩效分析 | `src/backtest/metrics.py` |
| 实践3 | 运行入口 | `scripts/run_ml_backtest.py` |
| 测试 | 资金守恒、时间逻辑 | `tests/test_backtest.py` |

今天会得到：

```text
quant_ml/
├── src/
│   └── backtest/
│       ├── __init__.py
│       ├── engine.py
│       └── metrics.py
├── scripts/
│   └── run_ml_backtest.py
├── tests/
│   └── test_backtest.py
└── reports/
    └── backtest/
        ├── lightgbm_nav.csv
        ├── lightgbm_trades.csv
        ├── lightgbm_metrics.csv
        └── lightgbm_nav.png
```

我们继续使用你已经扩展到 20 只股票的研究股票池，但需要明确：20 只股票足以验证工程逻辑，不足以支持对整个 A 股市场的稳健性结论。

---

## 二、回测最重要的问题：时间对齐

假设我们在 2025 年 6 月 10 日收盘后获得因子，并使用 LightGBM 预测未来 20 期收益。

正确的事件顺序应该是：

```text
T日收盘后：计算因子 / 模型预测 / 生成选股信号
          ↓
T+1日开盘：模拟执行买卖（含滑点与费用）
          ↓
T+1日收盘：按收盘价估值，更新 NAV
```

这里需要特别强调 Day23 的标签：

$$
y_{i,t} = \frac{Close_{i,t+20}}{Close_{i,t}} - 1
$$

它只是机器学习的训练目标。

而 Day34 真正的回测收益由账户实际成交和每日持仓估值计算：

$$
NAV_t = Cash_t + \sum_i Q_{i,t}\, Close_{i,t}
$$

我们不再直接把 `label_return_20d` 当作策略收益。

### 2.1 为什么今天选择每 20 个交易日调仓？

我们的模型预测目标是未来 20 期收益，因此先用每 20 个市场交易日调仓作为教学基线。

但这不是数学上必然的最优调仓频率。

以后需要比较：

- 每 5 个交易日调仓。
- 每 10 个交易日调仓。
- 每 20 个交易日调仓。

调仓周期属于策略超参数，应在验证集上选择，而不是根据测试集反复优化。

---

## 三、交易成本模型

今天使用一套教学假设参数，并非实时券商费率。

| 项目 | 假设 |
|------|------|
| 初始资金 | 100,000 元 |
| 买卖佣金 | 0.03% |
| 单笔最低佣金 | 5 元 |
| 卖出印花税 | 0.05% |
| 单边滑点 | 0.05% |
| 买入整手 | 100 股 |
| 调仓周期 | 20 个交易日 |

其中佣金、印花税和最低收费均应根据实际市场、交易日期和券商规则配置，不能把教学参数直接当作实盘费率。

买入有效价格：

$$
P_{buy} = Open_{t+1}(1 + s)
$$

卖出有效价格：

$$
P_{sell} = Open_{t+1}(1 - s)
$$

其中 $s$ 为滑点率。

买入总成本：

$$
Cost_{buy} = Q P_{buy} + Commission
$$

卖出净收入：

$$
Proceeds_{sell} = Q P_{sell} - Commission - StampTax
$$

例如：

- 买入 1000 股。
- 开盘价 10 元。
- 滑点 0.05%。
- 佣金 0.03%，最低 5 元。

则：

$$
P_{buy} = 10.005
$$

成交金额：

$$
1000 \times 10.005 = 10005
$$

佣金取 5 元，总支出：

$$
10010\text{ 元}
$$

因此，回测引擎必须先计算费用，再判断现金是否足够。

---

## 四、回测引擎的架构

我们采用三个相互独立的层次：

```text
MarketData
    │
    ▼
Signal / TargetPortfolio
    │
    ▼
BacktestEngine
    ├── Order Planning
    ├── Execution Simulation
    ├── Cash Accounting
    ├── Position Accounting
    └── Daily Valuation
    │
    ▼
BacktestResult
    ├── NAV History
    ├── Trade Log
    └── Performance Metrics
```

今天先实现一个可验证的日线引擎。

明确支持：

- T 日盘后信号、下一市场交易日开盘执行。
- 先卖后买。
- 现金约束。
- 100 股整手买入。
- 佣金、最低佣金、卖出印花税和滑点。
- 每日收盘估值。
- 交易日志。

暂不实现：

- 真实订单簿和部分成交。
- 分钟级市场冲击。
- 复杂涨跌停成交概率。
- 公司行为及分红现金流的完整处理。
- 多账户、融资融券。
- 严格的逐笔 T+1 可卖数量管理。

这些限制必须写入报告，不能把它们隐藏在漂亮的收益曲线后面。

---

## 五、正式代码：`src/backtest/engine.py`

先创建目录：

```bash
mkdir -p src/backtest
touch src/backtest/__init__.py
```

完整代码如下。这个版本采用严格数据校验：缺少持仓估值价格、价格不合法或交易日期重复时，直接报错，而不是静默填充未来价格。

```python
# ============================================================
# Day34：日线 Top-K 等权回测引擎
# 规则：T日盘后信号 → T+1开盘执行 → 先卖后买 → 收盘估值
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    slippage_rate: float = 0.0005
    lot_size: int = 100
    rebalance_interval: int = 20


@dataclass
class BacktestResult:
    nav: pd.DataFrame
    trades: pd.DataFrame


class BacktestEngine:
    """
    日线 Top-K 等权回测引擎。

    数据约定：

    market:
        trade_date, symbol, open, close

    signals:
        signal_date, symbol, target_weight

    执行规则：
        1. T日收盘后生成信号
        2. 下一市场交易日开盘执行
        3. 先卖出，再买入
        4. 当日收盘计算净值

    本版本要求行情价格为同一可交易价格口径，
    不允许直接混用前复权价格与真实现金账户。
    """

    def __init__(
        self,
        config: BacktestConfig,
    ):
        self.config = config
        self.cash = float(config.initial_cash)
        self.positions: Dict[str, int] = {}
        self.trades = []
        self.nav_records = []

        if config.initial_cash <= 0:
            raise ValueError("初始资金必须大于0")

        if config.lot_size < 1:
            raise ValueError("lot_size必须大于0")

        if config.rebalance_interval < 1:
            raise ValueError(
                "rebalance_interval必须大于0"
            )

        if (
            config.commission_rate < 0
            or config.min_commission < 0
            or config.stamp_tax_rate < 0
            or not 0 <= config.slippage_rate < 1
        ):
            raise ValueError("交易费用参数不合法")

    def _commission(self, amount: float) -> float:
        if amount <= 0:
            return 0.0

        return max(
            amount * self.config.commission_rate,
            self.config.min_commission,
        )

    def _buy_cost(
        self,
        quantity: int,
        open_price: float,
    ) -> tuple[float, float, float]:

        execution_price = (
            open_price
            * (1 + self.config.slippage_rate)
        )

        amount = quantity * execution_price
        commission = self._commission(amount)

        return (
            amount + commission,
            execution_price,
            commission,
        )

    def _sell_proceeds(
        self,
        quantity: int,
        open_price: float,
    ) -> tuple[float, float, float, float]:

        execution_price = (
            open_price
            * (1 - self.config.slippage_rate)
        )

        amount = quantity * execution_price
        commission = self._commission(amount)

        tax = (
            amount * self.config.stamp_tax_rate
        )

        return (
            amount - commission - tax,
            execution_price,
            commission,
            tax,
        )

    def _record_trade(
        self,
        date,
        symbol,
        side,
        quantity,
        price,
        commission,
        tax,
    ):
        self.trades.append({
            "trade_date": date,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "execution_price": price,
            "notional": quantity * price,
            "commission": commission,
            "stamp_tax": tax,
            "cash_after": self.cash,
        })

    def _portfolio_nav(
        self,
        close_prices: dict,
    ) -> float:

        value = self.cash

        for symbol, quantity in self.positions.items():

            if quantity <= 0:
                continue

            if symbol not in close_prices:
                raise ValueError(
                    f"持仓{symbol}缺少当日收盘价"
                )

            value += (
                quantity * close_prices[symbol]
            )

        return float(value)

    def _rebalance(
        self,
        date,
        target: pd.DataFrame,
        open_prices: dict,
        close_prices: dict,
    ):
        """
        在开盘执行目标组合。

        为保持实现简单：
        - 所有持仓必须有当日开盘价
        - 所有目标股票必须有当日开盘价
        - 先卖后买
        - 买入受现金约束
        """

        weights = dict(
            zip(
                target["symbol"],
                target["target_weight"],
            )
        )

        # 使用开盘前账户价值作为目标资金基准。
        pre_trade_nav = self.cash

        for symbol, quantity in self.positions.items():
            pre_trade_nav += (
                quantity * open_prices[symbol]
            )

        desired_qty = {}

        for symbol, weight in weights.items():

            price = open_prices[symbol]

            # 用含滑点价格估算目标股数。
            buy_price = (
                price
                * (1 + self.config.slippage_rate)
            )

            budget = pre_trade_nav * weight

            desired_qty[symbol] = (
                math.floor(
                    budget
                    / (buy_price * self.config.lot_size)
                )
                * self.config.lot_size
            )

        all_symbols = (
            set(self.positions)
            | set(desired_qty)
        )

        # 第一阶段：卖出
        for symbol in sorted(all_symbols):

            current = self.positions.get(
                symbol, 0
            )

            desired = desired_qty.get(
                symbol, 0
            )

            sell_qty = max(
                0,
                current - desired,
            )

            if sell_qty == 0:
                continue

            proceeds, price, fee, tax = (
                self._sell_proceeds(
                    sell_qty,
                    open_prices[symbol],
                )
            )

            if proceeds < 0:
                raise ValueError(
                    "卖出净收入为负，交易不可执行"
                )

            self.cash += proceeds

            self.positions[symbol] = (
                current - sell_qty
            )

            self._record_trade(
                date,
                symbol,
                "SELL",
                sell_qty,
                price,
                fee,
                tax,
            )

        # 第二阶段：买入
        for symbol in sorted(all_symbols):

            current = self.positions.get(
                symbol, 0
            )

            desired = desired_qty.get(
                symbol, 0
            )

            remaining = max(
                0,
                desired - current,
            )

            if remaining == 0:
                continue

            # 资金不足时逐手缩减。
            while remaining >= self.config.lot_size:

                total, price, fee = (
                    self._buy_cost(
                        remaining,
                        open_prices[symbol],
                    )
                )

                if total <= self.cash + 1e-8:
                    break

                remaining -= self.config.lot_size

            if remaining < self.config.lot_size:
                continue

            total, price, fee = (
                self._buy_cost(
                    remaining,
                    open_prices[symbol],
                )
            )

            self.cash -= total

            self.positions[symbol] = (
                current + remaining
            )

            self._record_trade(
                date,
                symbol,
                "BUY",
                remaining,
                price,
                fee,
                0.0,
            )

        if self.cash < -1e-6:
            raise RuntimeError(
                "现金约束被违反"
            )

    def run(
        self,
        market: pd.DataFrame,
        signals: pd.DataFrame,
    ) -> BacktestResult:

        required_market = {
            "trade_date", "symbol",
            "open", "close",
        }

        required_signals = {
            "signal_date", "symbol",
            "target_weight",
        }

        if not required_market.issubset(
            market.columns
        ):
            raise ValueError(
                "行情缺少必要字段"
            )

        if not required_signals.issubset(
            signals.columns
        ):
            raise ValueError(
                "信号缺少必要字段"
            )

        market = market.copy()
        signals = signals.copy()

        market["trade_date"] = pd.to_datetime(
            market["trade_date"]
        )

        signals["signal_date"] = pd.to_datetime(
            signals["signal_date"]
        )

        market["symbol"] = (
            market["symbol"].astype(str)
        )

        signals["symbol"] = (
            signals["symbol"].astype(str)
        )

        if (
            market[["trade_date", "symbol"]]
            .isna().any().any()
            or signals[["signal_date", "symbol"]]
            .isna().any().any()
        ):
            raise ValueError(
                "行情或信号存在空日期/股票代码"
            )

        if market.duplicated(
            ["trade_date", "symbol"]
        ).any():
            raise ValueError(
                "行情存在重复股票日期"
            )

        if signals.duplicated(
            ["signal_date", "symbol"]
        ).any():
            raise ValueError(
                "信号存在重复股票日期"
            )

        for col in ["open", "close"]:
            market[col] = pd.to_numeric(
                market[col],
                errors="raise",
            )

            if (
                not np.isfinite(market[col]).all()
                or (market[col] <= 0).any()
            ):
                raise ValueError(
                    f"{col}存在无效价格"
                )

        signals["target_weight"] = (
            pd.to_numeric(
                signals["target_weight"],
                errors="raise",
            )
        )

        if (
            not np.isfinite(
                signals["target_weight"]
            ).all()
            or (
                signals["target_weight"] < 0
            ).any()
        ):
            raise ValueError(
                "目标权重必须非负且有限"
            )

        weight_sums = signals.groupby(
            "signal_date"
        )["target_weight"].sum()

        if not np.allclose(
            weight_sums.to_numpy(),
            1.0,
        ):
            raise ValueError(
                "每期目标权重必须合计为1"
            )

        dates = sorted(
            market["trade_date"].unique()
        )

        if len(dates) < 2:
            raise ValueError(
                "至少需要两个市场交易日"
            )

        date_index = {
            date: i
            for i, date in enumerate(dates)
        }

        # 不允许把没有行情日期的信号
        # 悄悄映射到其他日期。
        for date in signals["signal_date"].unique():
            if date not in date_index:
                raise ValueError(
                    f"信号日期{date}不在市场日历中"
                )

        signal_dates = sorted(
            signals["signal_date"].unique()
        )

        # 以信号日期排序，每隔N个市场交易日
        # 接受一期信号。
        chosen_dates = []
        last_index = None

        for date in signal_dates:

            index = date_index[date]

            if (
                last_index is None
                or index - last_index
                >= self.config.rebalance_interval
            ):
                chosen_dates.append(date)
                last_index = index

        # T日信号映射到T+1市场交易日。
        execution_targets = {}

        for date in chosen_dates:

            index = date_index[date]

            if index + 1 >= len(dates):
                continue

            execution_date = dates[index + 1]

            execution_targets[execution_date] = (
                signals.loc[
                    signals["signal_date"] == date
                ].copy()
            )

        self.cash = float(
            self.config.initial_cash
        )

        self.positions = {}
        self.trades = []
        self.nav_records = []

        for date in dates:

            daily = market.loc[
                market["trade_date"] == date
            ]

            open_prices = dict(
                zip(
                    daily["symbol"],
                    daily["open"],
                )
            )

            close_prices = dict(
                zip(
                    daily["symbol"],
                    daily["close"],
                )
            )

            if date in execution_targets:

                target = execution_targets[date]

                required_symbols = (
                    set(target["symbol"])
                    | {
                        symbol
                        for symbol, qty
                        in self.positions.items()
                        if qty > 0
                    }
                )

                missing = (
                    required_symbols
                    - set(open_prices)
                )

                if missing:
                    raise ValueError(
                        f"{date}缺少开盘价格："
                        f"{sorted(missing)}"
                    )

                self._rebalance(
                    date,
                    target,
                    open_prices,
                    close_prices,
                )

            nav = self._portfolio_nav(
                close_prices
            )

            invested = sum(
                qty * close_prices[symbol]
                for symbol, qty
                in self.positions.items()
                if qty > 0
            )

            self.nav_records.append({
                "trade_date": date,
                "cash": self.cash,
                "invested_value": invested,
                "nav": nav,
                "position_count": sum(
                    qty > 0
                    for qty in self.positions.values()
                ),
            })

        return BacktestResult(
            nav=pd.DataFrame(
                self.nav_records
            ),
            trades=pd.DataFrame(
                self.trades,
                columns=[
                    "trade_date",
                    "symbol",
                    "side",
                    "quantity",
                    "execution_price",
                    "notional",
                    "commission",
                    "stamp_tax",
                    "cash_after",
                ],
            ),
        )
```

### 5.1 这份引擎代码解决了什么？

它解决了 Day33 尚未完成的资金流转问题。

以前我们只是生成：

```text
BUY A 1000股
SELL B 500股
```

今天会真正模拟：

```text
卖出股票
    ↓
扣除佣金和印花税
    ↓
增加现金
    ↓
检查买入金额与佣金
    ↓
扣除现金
    ↓
更新持仓数量
    ↓
按当日收盘价计算NAV
```

它还会在同一个交易日先执行卖出，再执行买入。

但这里的卖出默认允许全部当前持仓卖出，只适用于本课 20 个交易日调仓、没有其他日内买卖的简化场景。后续如果加入每日交易，就必须增加逐日可卖数量与 T+1 约束。

### 5.2 一个必须提前说明的数据问题

我们的回测引擎使用现金账户，因此需要真实可交易价格口径。

如果直接使用前复权价格：

```text
qfq_open
qfq_close
```

并把它们当成实际成交价格，会产生错误。

因为前复权价格是经过历史调整的研究价格，不是历史实际成交价格。

今天应使用真实未复权开盘价和收盘价进行成交与估值，并且对拆股、送转、现金分红等公司行为进行单独处理。

当前引擎尚未实现公司行为调整，因此只能作为不含公司行为的教学回测基线。如果回测区间内存在相关公司行为，就不能把结果当成可靠的真实策略绩效。

---

## 六、正式代码：`src/backtest/metrics.py`

我们需要根据净值序列计算：

- 累计收益率。
- 年化收益率。
- 年化波动率。
- 夏普比率。
- 最大回撤。
- 交易次数。
- 总交易费用。

### 6.1 绩效指标数学原理

累计收益率：

$$
R_{total} = \frac{NAV_T}{NAV_0} - 1
$$

年化收益率：

$$
R_{annual} = \left(\frac{NAV_T}{NAV_0}\right)^{252/T} - 1
$$

最大回撤：

$$
MDD = \min_t\left(
\frac{NAV_t}{\max_{s \leq t} NAV_s} - 1
\right)
$$

夏普比率：

$$
Sharpe =
\frac{\overline{r_d} - r_f / 252}{Std(r_d)}\sqrt{252}
$$

其中 $r_f$ 为年化无风险利率。

本课先设为 0。

这里有一个容易忽略的问题：我们要把初始资金作为净值基准点，不能仅以第一天收盘后的净值作为起点，否则可能遗漏首日成交费用及当日收益。

创建文件：

```text
src/backtest/metrics.py
```

完整代码：

```python
# ============================================================
# Day34：回测绩效指标
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_backtest_metrics(
    nav_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_cash: float,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.0,
) -> dict:

    if initial_cash <= 0:
        raise ValueError(
            "initial_cash必须大于0"
        )

    if annual_trading_days <= 0:
        raise ValueError(
            "annual_trading_days必须大于0"
        )

    if nav_df.empty:
        raise ValueError(
            "净值序列不能为空"
        )

    df = nav_df.copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"]
    )

    if df["trade_date"].duplicated().any():
        raise ValueError(
            "净值序列存在重复日期"
        )

    df = df.sort_values(
        "trade_date"
    )

    nav = pd.to_numeric(
        df["nav"],
        errors="raise",
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(nav).all()
        or (nav <= 0).any()
    ):
        raise ValueError(
            "净值必须为正且有限"
        )

    # 将初始资金作为起点
    nav_with_initial = np.concatenate(
        [[initial_cash], nav]
    )

    daily_returns = (
        nav_with_initial[1:]
        / nav_with_initial[:-1]
        - 1
    )

    total_return = (
        nav[-1] / initial_cash - 1
    )

    n_days = len(daily_returns)

    annual_return = (
        (nav[-1] / initial_cash)
        ** (annual_trading_days / n_days)
        - 1
    )

    if n_days >= 2:
        volatility = float(
            np.std(
                daily_returns,
                ddof=1,
            )
        )
    else:
        volatility = np.nan

    annual_volatility = (
        volatility
        * np.sqrt(annual_trading_days)
    )

    daily_rf = (
        risk_free_rate
        / annual_trading_days
    )

    if (
        np.isfinite(volatility)
        and volatility > 0
    ):
        sharpe = (
            (daily_returns.mean() - daily_rf)
            / volatility
            * np.sqrt(annual_trading_days)
        )
    else:
        sharpe = np.nan

    running_peak = np.maximum.accumulate(
        nav_with_initial
    )

    drawdowns = (
        nav_with_initial / running_peak - 1
    )

    max_drawdown = float(
        drawdowns.min()
    )

    if trades_df.empty:
        trade_count = 0
        commission_total = 0.0
        stamp_tax_total = 0.0
        traded_notional = 0.0
    else:
        trade_count = len(trades_df)

        commission_total = float(
            trades_df["commission"].sum()
        )

        stamp_tax_total = float(
            trades_df["stamp_tax"].sum()
        )

        traded_notional = float(
            trades_df["notional"].sum()
        )

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(
            annual_volatility
        ),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown,
        "trade_count": trade_count,
        "commission_total": commission_total,
        "stamp_tax_total": stamp_tax_total,
        "traded_notional": traded_notional,
        "final_nav": float(nav[-1]),
    }


def build_nav_report(
    nav_df: pd.DataFrame,
    initial_cash: float,
) -> pd.DataFrame:

    df = nav_df.copy()

    df = df.sort_values(
        "trade_date"
    ).reset_index(drop=True)

    df["strategy_nav"] = (
        df["nav"] / initial_cash
    )

    df["daily_return"] = (
        df["nav"]
        / df["nav"].shift(1)
        - 1
    )

    if not df.empty:
        df.loc[
            0, "daily_return"
        ] = (
            df.loc[0, "nav"]
            / initial_cash - 1
        )

    df["running_peak"] = (
        df["strategy_nav"].cummax()
        .clip(lower=1.0)
    )

    df["drawdown"] = (
        df["strategy_nav"]
        / df["running_peak"]
        - 1
    )

    return df
```

### 6.2 夏普比率高，就代表策略好吗？

不一定。

特别是 20 只股票的小股票池，收益分布可能高度依赖少数个股。

此外，夏普比率本身也有局限：

- 假设收益标准差能够有效描述风险。
- 对极端亏损的刻画有限。
- 可能受收益自相关影响。
- 对短样本非常敏感。

因此，Day34 需要把它与最大回撤、收益曲线、交易成本一起分析。

---

## 七、正式代码：`scripts/run_ml_backtest.py`

这个入口有一个关键前提：必须提供包含真实 `open`、`close` 的历史行情文件。

Day32 的预测结果文件不能代替真实交易行情。

为了避免猜测你现有的行情文件名与列结构，我们把行情路径设计成命令行参数，而不是硬编码一个可能不存在的文件。

创建：

```text
scripts/run_ml_backtest.py
```

完整代码：

```python
# ============================================================
# Day34：ML Top-K 策略回测入口
# 必需：真实未复权日线行情（open / close）
# ============================================================

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
)

from src.backtest.metrics import (
    calculate_backtest_metrics,
    build_nav_report,
)


SIGNAL_DIR = Path("data/signals")
OUTPUT_DIR = Path("reports/backtest")


def load_market(path: Path) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)

    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

    else:
        raise ValueError(
            "行情文件只支持CSV或Parquet"
        )

    required = [
        "trade_date",
        "symbol",
        "open",
        "close",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"行情文件缺少字段：{missing}"
        )

    return df[required].copy()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--market",
        type=Path,
        required=True,
        help="真实未复权日线行情CSV/Parquet路径",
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
        default="validation",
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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    signal_path = (
        SIGNAL_DIR
        / f"{args.model}_topk_{args.dataset}.parquet"
    )

    if not signal_path.exists():
        raise FileNotFoundError(
            f"选股信号不存在：{signal_path}"
        )

    signals = pd.read_parquet(
        signal_path
    )

    market = load_market(
        args.market
    )

    config = BacktestConfig(
        initial_cash=args.cash,
        rebalance_interval=args.rebalance,
    )

    engine = BacktestEngine(
        config
    )

    result = engine.run(
        market,
        signals,
    )

    nav_report = build_nav_report(
        result.nav,
        config.initial_cash,
    )

    metrics = calculate_backtest_metrics(
        result.nav,
        result.trades,
        config.initial_cash,
    )

    prefix = (
        f"{args.model}_{args.dataset}"
    )

    nav_report.to_csv(
        OUTPUT_DIR / f"{prefix}_nav.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result.trades.to_csv(
        OUTPUT_DIR / f"{prefix}_trades.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        OUTPUT_DIR / f"{prefix}_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        nav_report["trade_date"],
        nav_report["strategy_nav"],
        label=args.model,
    )

    ax.axhline(
        1.0,
        linestyle="--",
        color="gray",
    )

    ax.set_title(
        f"{args.model} Top-K Backtest"
    )

    ax.set_ylabel(
        "Normalized NAV"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{prefix}_nav.png",
        dpi=160,
    )

    plt.close(fig)

    print("\n回测结果：")

    print(
        pd.DataFrame(
            [metrics]
        ).T.to_string()
    )

    print(
        "\n报告目录：",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
```

### 7.1 如何运行？

先确认真实行情文件至少包含：

```text
trade_date
symbol
open
close
```

例如：

```text
2025-01-02,000001.SZ,11.20,11.35
2025-01-02,600519.SH,1400.00,1410.00
```

以上只是字段格式示例，不是真实历史价格。

然后运行：

```bash
python -m scripts.run_ml_backtest \
    --market data/raw/stock_daily_unadjusted.parquet \
    --model lightgbm \
    --dataset validation \
    --cash 100000 \
    --rebalance 20
```

其中行情路径必须替换为你工程中真实存在、经过核对的行情文件。

注意：Day32 的脚本默认生成的是 `test` 信号。因此在使用上面的 `validation` 命令前，需要先用验证集预测结果生成对应的 `lightgbm_topk_validation.parquet`。不能直接把测试集信号改名成验证集信号。

另外，行情应包含足够的信号前后日期。对于回测开始前的历史日期，今天的引擎会记录现金净值；正式绩效评价应从明确的策略起始日期开始，避免把过长的空仓准备期计入年化收益。

---

## 八、自动化测试：`tests/test_backtest.py`

今天的测试比以前更加重要。

因为回测引擎即使存在错误，也可能生成一条看起来很漂亮的净值曲线。

我们必须测试：

1. 信号不能在当天执行。
2. 买入不能造成负现金。
3. 卖出后资金能够正确回到账户。
4. 没有交易时，净值应保持不变。
5. 缺少持仓估值价格必须报错。

创建：

```text
tests/test_backtest.py
```

完整代码：

```python
# ============================================================
# Day34：回测引擎与绩效指标单元测试
# ============================================================

import pandas as pd
import pytest

from src.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
)

from src.backtest.metrics import (
    calculate_backtest_metrics,
)


def make_market():

    dates = pd.bdate_range(
        "2025-01-01",
        periods=5,
    )

    rows = []

    for date in dates:

        rows.extend([
            {
                "trade_date": date,
                "symbol": "A",
                "open": 10.0,
                "close": 10.0,
            },
            {
                "trade_date": date,
                "symbol": "B",
                "open": 20.0,
                "close": 20.0,
            },
        ])

    return pd.DataFrame(rows)


def make_signals():

    return pd.DataFrame({
        "signal_date": [
            "2025-01-01",
            "2025-01-02",
        ],
        "symbol": [
            "A",
            "B",
        ],
        "target_weight": [
            1.0,
            1.0,
        ],
    })


def test_next_day_execution():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0,
        min_commission=0,
        stamp_tax_rate=0,
        slippage_rate=0,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    first_trade_date = (
        result.trades[
            "trade_date"
        ].min()
    )

    assert first_trade_date == pd.Timestamp(
        "2025-01-02"
    )


def test_no_negative_cash():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["cash"] >= -1e-6
    ).all()


def test_constant_price_without_cost():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0,
        min_commission=0,
        stamp_tax_rate=0,
        slippage_rate=0,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["nav"]
        .round(8) == 100000
    ).all()


def test_transaction_cost_reduces_nav():

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=1,
        commission_rate=0.0003,
        min_commission=5,
        stamp_tax_rate=0.0005,
        slippage_rate=0.0005,
    )

    result = BacktestEngine(
        config
    ).run(
        make_market(),
        make_signals(),
    )

    assert (
        result.nav["nav"].iloc[-1]
        < 100000
    )


def test_missing_close_price():

    market = make_market()

    # 删除 A 股票后续某日的行情，
    # 使持仓无法估值。
    mask = (
        (market["symbol"] == "A")
        & (
            market["trade_date"]
            == pd.Timestamp("2025-01-03")
        )
    )

    market = market.loc[
        ~mask
    ].copy()

    config = BacktestConfig(
        initial_cash=100000,
        rebalance_interval=20,
    )

    with pytest.raises(ValueError):

        BacktestEngine(
            config
        ).run(
            market,
            make_signals(),
        )


def test_metrics():

    nav = pd.DataFrame({
        "trade_date": pd.bdate_range(
            "2025-01-01",
            periods=3,
        ),
        "nav": [
            100000,
            110000,
            105000,
        ],
    })

    trades = pd.DataFrame()

    metrics = calculate_backtest_metrics(
        nav,
        trades,
        initial_cash=100000,
    )

    assert metrics[
        "total_return"
    ] == pytest.approx(0.05)

    assert metrics[
        "max_drawdown"
    ] == pytest.approx(
        105000 / 110000 - 1
    )
```

运行：

```bash
pytest -q tests/test_backtest.py
```

再运行前几天的相关测试：

```bash
pytest -q \
    tests/test_topk_selector.py \
    tests/test_equal_weight.py \
    tests/test_backtest.py
```

### 8.1 为什么这些测试比收益率测试更重要？

假设某个回测引擎有一个错误：

```python
cash -= buy_amount
```

但忘记扣除手续费。

最终收益可能只被高估 0.5%。

看起来差距不大，但对于一个真实年化超额收益只有 2% 的策略，这种错误可能改变研究结论。

又比如，程序把 T 日信号错误地放到 T 日开盘执行。

这种时间错误可能导致严重的未来信息泄漏。

因此：

> 回测引擎首先要保证会计正确、时间正确，然后才讨论策略是否赚钱。

---

## 九、如何分析最终的回测结果？

假设三个模型在相同测试区间得到了以下结果。

以下为教学示例，不是你的真实量化工程结果。

| 指标 | Linear | LightGBM | CatBoost |
|------|--------|----------|----------|
| 累计收益率 | 12.5% | 19.8% | 17.3% |
| 年化收益率 | 10.2% | 16.1% | 14.0% |
| 年化波动率 | 21.0% | 23.5% | 20.2% |
| 夏普比率 | 0.49 | 0.69 | 0.71 |
| 最大回撤 | -18.5% | -20.1% | -15.8% |

这里的关键并不是简单选择累计收益最高的 LightGBM。

还需要观察：

- LightGBM 的收益是否来自少数股票？
- CatBoost 的回撤是否更加稳定？
- 两者的收益差距能否覆盖交易成本？
- 不同时间区间的表现是否一致？
- 是否只是整体市场上涨带来的收益？

所以，Day35 的阶段整合中，还需要加入基准收益、超额收益、统一配置与研究报告。

---

## 十、今天的高质量练习题

### 理论题

**题1：** 为什么使用 T 日收盘因子生成的选股信号，不能在 T 日开盘执行？

**题2：** 为什么 Day23 的 `label_return_20d` 不能直接当作 Day34 的真实策略收益？

**题3：** 为什么卖出股票时除了佣金，还可能涉及印花税？

**题4：** 为什么回测需要同时记录现金和持仓数量，而不能只记录目标权重？

**题5：** 为什么同一策略在不同交易成本参数下，可能得到完全不同的绩效结论？

### 编程题

**题6：** 在交易日志中增加 `slippage_cost` 字段，单独记录滑点产生的成本。

**题7：** 在净值报告中增加每日股票仓位比例：

$$
Exposure_t = \frac{InvestedValue_t}{NAV_t}
$$

**题8：** 比较每 5、10、20 个交易日调仓的结果，并分析交易成本变化。

**题9：** 设计一个单元测试：当现金不足以支付买入金额和最低佣金时，程序不得买入。

**题10：** 设计一个回测基准：使用相同日期区间的沪深 300 指数净值，与模型策略净值进行比较。

---

## 十一、练习参考答案与解析

### 题1～5

| 题目 | 参考答案 |
|------|----------|
| 1 | 因为 T 日开盘时尚不知道 T 日完整收盘因子，属于未来数据 |
| 2 | 标签从 T 日收盘开始，而策略通常 T+1 才成交，且真实收益还受费用、持仓和交易限制影响 |
| 3 | A 股股票卖出通常涉及证券交易印花税，实际税率应按交易日期和品种确定 |
| 4 | 现金与持仓数量决定实际可交易资金、真实市值和净值，目标权重只是期望状态 |
| 5 | 高频调仓或低预期收益策略可能对手续费、滑点特别敏感，成本足以吞噬收益 |

### 题6：记录滑点成本

在 `src/backtest/engine.py` 的 `_record_trade()` 中增加一个参数：

```python
slippage_cost: float
```

交易日志中增加：

```python
"slippage_cost": slippage_cost,
```

买入和卖出时均可计算：

```python
slippage_cost = (
    quantity
    * open_price
    * self.config.slippage_rate
)
```

同时需要在所有 `_record_trade()` 调用处传入该值，并更新 `BacktestResult.trades` 的列定义。

滑点成本已经体现在成交价格中，因此记录它是为了成本归因，不能再从现金中扣除第二次。

### 题7：股票仓位比例

在 `src/backtest/metrics.py` 的 `build_nav_report()` 中增加：

```python
df["exposure"] = (
    df["invested_value"]
    / df["nav"]
)
```

例如：

```text
NAV = 100000
股票市值 = 95000
现金 = 5000
```

则：

$$
Exposure = 95\%
$$

### 题8：比较调仓周期

可以分别运行：

```bash
python -m scripts.run_ml_backtest \
    --market data/raw/your_unadjusted_daily.parquet \
    --rebalance 5 \
    --dataset validation

python -m scripts.run_ml_backtest \
    --market data/raw/your_unadjusted_daily.parquet \
    --rebalance 10 \
    --dataset validation

python -m scripts.run_ml_backtest \
    --market data/raw/your_unadjusted_daily.parquet \
    --rebalance 20 \
    --dataset validation
```

这里还有一个工程问题：当前入口会使用相同文件名保存结果，因此三次运行会覆盖前一次报告。

实际比较时，应给输出文件增加调仓周期标识，例如：

```python
prefix = (
    f"{args.model}_{args.dataset}"
    f"_rebalance_{args.rebalance}"
)
```

这样就可以保留三组实验结果。

### 题9：最低佣金约束测试

```python
def test_cannot_buy_without_fee():

    config = BacktestConfig(
        initial_cash=1000,
        commission_rate=0.0003,
        min_commission=5,
        stamp_tax_rate=0,
        slippage_rate=0,
        lot_size=100,
        rebalance_interval=1,
    )

    market = pd.DataFrame({
        "trade_date": [
            "2025-01-01",
            "2025-01-02",
        ],
        "symbol": ["A", "A"],
        "open": [10.0, 10.0],
        "close": [10.0, 10.0],
    })

    signals = pd.DataFrame({
        "signal_date": ["2025-01-01"],
        "symbol": ["A"],
        "target_weight": [1.0],
    })

    result = BacktestEngine(
        config
    ).run(
        market,
        signals,
    )

    assert result.trades.empty
    assert result.nav["cash"].iloc[-1] == 1000
```

因为 100 股的买入金额正好 1000 元，还需要至少 5 元佣金，因此不能成交。

### 题10：基准净值

假设已经获得与策略回测区间一致的沪深 300 指数数据：

```python
benchmark["benchmark_nav"] = (
    benchmark["close"]
    / benchmark["close"].iloc[0]
)
```

需要注意，基准的起始日期和策略起始日期必须一致。

如果使用的是沪深 300 价格指数，结果不包含现金分红再投资的全部收益；如果要进行更严格的总收益比较，应使用适当的全收益指数或明确披露基准口径。

---

## 十二、Day34 工程验收

今日验收清单：

- [ ] 理解 T 日信号、T+1 执行的时间轴
- [ ] 理解标签收益与真实净值收益的区别
- [ ] 理解佣金、最低佣金、印花税、滑点
- [ ] 创建 `src/backtest/__init__.py`
- [ ] 创建 `src/backtest/engine.py`
- [ ] 创建 `src/backtest/metrics.py`
- [ ] 创建 `scripts/run_ml_backtest.py`
- [ ] 创建 `tests/test_backtest.py`
- [ ] 自动化测试通过
- [ ] 使用真实未复权行情完成至少一次回测
- [ ] 生成净值、交易日志与绩效报告
- [ ] 明确记录本引擎尚未覆盖的交易约束与公司行为

---

## 十三、Day34 总结与工程注意事项

今天我们完成了量化机器学习项目从预测到模拟交易的核心闭环。

```text
历史行情与财务数据
        ↓
      特征工程
        ↓
  Linear / LightGBM / CatBoost
        ↓
     预测未来收益
        ↓
     Top-K股票排序
        ↓
     等权目标组合
        ↓
     T+1开盘模拟成交
        ↓
     现金与持仓更新
        ↓
     每日净值计算
        ↓
  收益 / 夏普 / 最大回撤
```

但有四项工作必须在正式使用回测结果之前完成：

1. **行情口径检查**：使用真实成交价格，并正确处理公司行为，不能把前复权价格直接用于现金账户。
2. **交易可行性检查**：补充停牌、涨跌停、可卖数量、成交量和流动性约束。
3. **时间范围检查**：明确策略开始日期、市场交易日历和信号实际可获得时间。
4. **样本外评价**：先在验证集固定模型与策略参数，再进行测试集评价，不根据测试集结果反复调参。

特别是第一、第二项，目前的教学引擎尚未实现完整处理。因此，今天得到的结果应标记为简化回测结果，不能直接作为实盘策略的可靠收益预测。

---

## 下一课：Day35——阶段项目：完整 ML 选股系统

我们将整合 Day21～Day34 的工程模块，建立统一配置、运行入口和实验报告，并检查数据泄漏、模型版本、股票池、交易日历及回测假设。

Day35 的目标不只是让所有脚本运行成功，而是让整个量化机器学习系统做到：

> 可重复运行、可验证结果、可追踪实验、可定位错误，并且明确区分研究结果与真实交易能力。

今天最重要的一句话：

> 回测不是为了证明策略能够赚钱，而是为了在尽可能接近真实交易的约束下，检验策略是否真的具有价值。
