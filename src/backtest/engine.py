
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import math

import numpy as np
import pandas as pd


TRADE_COLUMNS = [
    "trade_date",
    "symbol",
    "side",
    "quantity",
    "execution_price",
    "notional",
    "commission",
    "stamp_tax",
    "cash_after",
]


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    slippage_rate: float = 0.0005
    lot_size: int = 100
    rebalance_interval: int = 20

    # 可选：明确指定策略评价结束日期。
    # 不指定时，最多持有到最后一次执行后的
    # rebalance_interval - 1 个交易日。
    evaluation_end_date: str | None = None


@dataclass
class BacktestResult:
    nav: pd.DataFrame
    trades: pd.DataFrame


class BacktestEngine:
    """
    日线 Top-K 目标权重回测引擎。

    输入 market:
        trade_date, symbol, open, close, adjust

    输入 signals:
        signal_date, symbol, target_weight

    规则:
        T 日收盘形成信号
        T+1 市场交易日开盘执行
        先卖出，再买入
        当日收盘估值

    重要限制:
        1. 仅接受未复权行情。
        2. 不处理现金分红、送转、配股等公司行为。
        3. 不处理停牌、涨跌停、成交量限制。
        4. 不处理订单部分成交。
        5. 本版本仅用于教学和工程联调。
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self._validate_config()
        self._reset()

    def _validate_config(self) -> None:
        c = self.config

        if not np.isfinite(c.initial_cash) or c.initial_cash <= 0:
            raise ValueError("初始资金必须为正数")

        if c.lot_size < 1:
            raise ValueError("lot_size 必须大于0")

        if c.rebalance_interval < 1:
            raise ValueError("rebalance_interval 必须大于0")

        for name in (
            "commission_rate",
            "min_commission",
            "stamp_tax_rate",
            "slippage_rate",
        ):
            value = getattr(c, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须是非负有限数")

        if c.slippage_rate >= 1:
            raise ValueError("slippage_rate 必须小于1")

        if c.evaluation_end_date is not None:
            pd.Timestamp(c.evaluation_end_date)

    def _reset(self) -> None:
        self.cash = float(self.config.initial_cash)
        self.positions: Dict[str, int] = {}
        self.trades: list[dict] = []
        self.nav_records: list[dict] = []

    @staticmethod
    def _normalize_symbols(series: pd.Series) -> pd.Series:
        if series.isna().any():
            raise ValueError("股票代码存在空值")

        result = series.astype(str).str.strip()

        if (result == "").any():
            raise ValueError("股票代码存在空字符串")

        return result.str.zfill(6)

    def _prepare_market(
        self,
        market: pd.DataFrame,
    ) -> pd.DataFrame:
        required = {
            "trade_date",
            "symbol",
            "open",
            "close",
        }

        missing = required - set(market.columns)
        if missing:
            raise ValueError(
                f"行情缺少字段：{sorted(missing)}"
            )

        df = market.copy()

        if df.empty:
            raise ValueError("行情数据为空")

        # 对于当前 quant_ml 工程，要求明确标注未复权。
        if "adjust" not in df.columns:
            raise ValueError(
                "行情缺少 adjust 字段，"
                "无法确认是否为未复权价格"
            )

        adjust_values = (
            df["adjust"]
            .astype("string")
            .str.lower()
            .str.strip()
        )

        if adjust_values.isna().any():
            raise ValueError("adjust 存在空值")

        if not adjust_values.isin({"none", "raw", ""}).all():
            raise ValueError(
                "现金账户回测只能使用未复权行情；"
                f"当前 adjust={sorted(adjust_values.unique().tolist())}"
            )

        df["trade_date"] = pd.to_datetime(
            df["trade_date"],
            errors="raise",
        ).dt.normalize()

        if df["trade_date"].isna().any():
            raise ValueError("行情日期存在空值")

        df["symbol"] = self._normalize_symbols(
            df["symbol"]
        )

        if df.duplicated(["trade_date", "symbol"]).any():
            raise ValueError("行情存在重复股票日期")

        for col in ("open", "close"):
            df[col] = pd.to_numeric(
                df[col],
                errors="raise",
            )

            if (
                not np.isfinite(df[col]).all()
                or (df[col] <= 0).any()
            ):
                raise ValueError(
                    f"行情 {col} 存在无效价格"
                )

        return df.sort_values(
            ["trade_date", "symbol"]
        ).reset_index(drop=True)

    def _prepare_signals(
        self,
        signals: pd.DataFrame,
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

        df = signals.copy()

        if df.empty:
            raise ValueError("选股信号为空")

        df["signal_date"] = pd.to_datetime(
            df["signal_date"],
            errors="raise",
        ).dt.normalize()

        if df["signal_date"].isna().any():
            raise ValueError("信号日期存在空值")

        df["symbol"] = self._normalize_symbols(
            df["symbol"]
        )

        if df.duplicated(["signal_date", "symbol"]).any():
            raise ValueError("信号存在重复股票日期")

        df["target_weight"] = pd.to_numeric(
            df["target_weight"],
            errors="raise",
        )

        if (
            not np.isfinite(df["target_weight"]).all()
            or (df["target_weight"] < 0).any()
        ):
            raise ValueError(
                "目标权重必须非负且有限"
            )

        weight_sums = df.groupby(
            "signal_date"
        )["target_weight"].sum()

        if not np.allclose(
            weight_sums.to_numpy(),
            1.0,
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(
                "每个信号日期的目标权重必须合计为1"
            )

        return df.sort_values(
            ["signal_date", "symbol"]
        ).reset_index(drop=True)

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
            open_price * (1 + self.config.slippage_rate)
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
            open_price * (1 - self.config.slippage_rate)
        )

        amount = quantity * execution_price
        commission = self._commission(amount)
        tax = amount * self.config.stamp_tax_rate

        return (
            amount - commission - tax,
            execution_price,
            commission,
            tax,
        )

    def _record_trade(
        self,
        date: pd.Timestamp,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        commission: float,
        tax: float,
    ) -> None:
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
        close_prices: dict[str, float],
    ) -> float:
        value = self.cash

        for symbol, quantity in self.positions.items():
            if quantity <= 0:
                continue

            if symbol not in close_prices:
                raise ValueError(
                    f"持仓 {symbol} 缺少当日收盘价"
                )

            value += quantity * close_prices[symbol]

        return float(value)

    def _rebalance(
        self,
        date: pd.Timestamp,
        target: pd.DataFrame,
        open_prices: dict[str, float],
    ) -> None:
        weights = dict(zip(
            target["symbol"],
            target["target_weight"],
        ))

        pre_trade_nav = self.cash

        for symbol, quantity in self.positions.items():
            if quantity > 0:
                pre_trade_nav += (
                    quantity * open_prices[symbol]
                )

        desired_qty: dict[str, int] = {}

        for symbol, weight in weights.items():
            buy_price = (
                open_prices[symbol]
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

        all_symbols = sorted(
            set(self.positions) | set(desired_qty)
        )

        # 第一阶段：卖出。
        for symbol in all_symbols:
            current = self.positions.get(symbol, 0)
            desired = desired_qty.get(symbol, 0)
            sell_qty = max(0, current - desired)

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
                    f"{symbol} 卖出净收入为负"
                )

            self.cash += proceeds
            self.positions[symbol] = current - sell_qty

            self._record_trade(
                date,
                symbol,
                "SELL",
                sell_qty,
                price,
                fee,
                tax,
            )

        # 第二阶段：买入。
        for symbol in all_symbols:
            current = self.positions.get(symbol, 0)
            desired = desired_qty.get(symbol, 0)
            remaining = max(0, desired - current)

            if remaining < self.config.lot_size:
                continue

            # 资金不足时，按手数减少订单。
            while remaining >= self.config.lot_size:
                total, price, fee = self._buy_cost(
                    remaining,
                    open_prices[symbol],
                )

                if total <= self.cash + 1e-8:
                    break

                remaining -= self.config.lot_size

            if remaining < self.config.lot_size:
                continue

            total, price, fee = self._buy_cost(
                remaining,
                open_prices[symbol],
            )

            self.cash -= total
            self.positions[symbol] = current + remaining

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
            raise RuntimeError("现金约束被违反")

        # 清理已经清仓的股票。
        self.positions = {
            symbol: qty
            for symbol, qty in self.positions.items()
            if qty > 0
        }

    def run(
        self,
        market: pd.DataFrame,
        signals: pd.DataFrame,
    ) -> BacktestResult:
        # 同一个引擎实例允许重复运行。
        self._reset()

        market = self._prepare_market(market)
        signals = self._prepare_signals(signals)

        dates = [
            pd.Timestamp(d)
            for d in sorted(market["trade_date"].unique())
        ]

        if len(dates) < 2:
            raise ValueError(
                "至少需要两个市场交易日"
            )

        date_index = {
            date: i
            for i, date in enumerate(dates)
        }

        signal_dates = [
            pd.Timestamp(d)
            for d in sorted(signals["signal_date"].unique())
        ]

        for date in signal_dates:
            if date not in date_index:
                raise ValueError(
                    f"信号日期 {date.date()} "
                    "不在行情交易日历中"
                )

        # 每隔 N 个市场交易日接受一期信号。
        chosen_dates: list[pd.Timestamp] = []
        last_index: int | None = None

        for date in signal_dates:
            index = date_index[date]

            if (
                last_index is None
                or index - last_index
                >= self.config.rebalance_interval
            ):
                chosen_dates.append(date)
                last_index = index

        execution_targets: dict[
            pd.Timestamp, pd.DataFrame
        ] = {}

        for date in chosen_dates:
            index = date_index[date]

            # 最后一个市场交易日的信号
            # 没有下一日开盘价，不能执行。
            if index + 1 >= len(dates):
                continue

            execution_date = dates[index + 1]

            execution_targets[execution_date] = (
                signals.loc[
                    signals["signal_date"] == date
                ].copy()
            )

        if not execution_targets:
            raise ValueError(
                "没有可执行信号："
                "至少需要信号日之后一个交易日的行情"
            )

        # 从第一期信号日开始评价，
        # 不计入此前无信号的长期空仓。
        start_date = chosen_dates[0]

        last_execution_date = max(
            execution_targets
        )

        last_execution_index = date_index[
            last_execution_date
        ]

        # 默认给最后一期执行后的持仓
        # 保留一个调仓周期的估值窗口。
        default_end_index = min(
            len(dates) - 1,
            last_execution_index
            + self.config.rebalance_interval - 1,
        )

        end_date = dates[default_end_index]

        if self.config.evaluation_end_date is not None:
            requested_end = pd.Timestamp(
                self.config.evaluation_end_date
            ).normalize()

            if requested_end not in date_index:
                raise ValueError(
                    "evaluation_end_date "
                    "必须是行情中的交易日"
                )

            if requested_end < last_execution_date:
                raise ValueError(
                    "评价结束日期不能早于最后一次执行日期"
                )

            end_date = requested_end

        # 日期范围以信号评价窗口为准。
        active_dates = [
            date
            for date in dates
            if start_date <= date <= end_date
        ]

        market = market.loc[
            market["trade_date"].between(
                start_date,
                end_date,
            )
        ].copy()

        # 按日期建立行情索引，避免每天全表筛选。
        market_by_date = {
            pd.Timestamp(date): frame
            for date, frame in market.groupby(
                "trade_date",
                sort=True,
            )
        }

        for date in active_dates:
            daily = market_by_date.get(date)

            if daily is None or daily.empty:
                raise ValueError(
                    f"{date.date()} 缺少市场行情"
                )

            open_prices = dict(zip(
                daily["symbol"],
                daily["open"],
            ))

            close_prices = dict(zip(
                daily["symbol"],
                daily["close"],
            ))

            if date in execution_targets:
                target = execution_targets[date]

                required_symbols = (
                    set(target["symbol"])
                    | set(self.positions)
                )

                missing = (
                    required_symbols - set(open_prices)
                )

                if missing:
                    raise ValueError(
                        f"{date.date()} 缺少开盘价："
                        f"{sorted(missing)}"
                    )

                self._rebalance(
                    date,
                    target,
                    open_prices,
                )

            nav = self._portfolio_nav(
                close_prices
            )

            invested = sum(
                qty * close_prices[symbol]
                for symbol, qty in self.positions.items()
                if qty > 0
            )

            exposure = (
                invested / nav
                if nav > 0
                else 0.0
            )

            self.nav_records.append({
                "trade_date": date,
                "cash": float(self.cash),
                "invested_value": float(invested),
                "nav": float(nav),
                "position_count": len(self.positions),
                "exposure": float(exposure),
            })

        return BacktestResult(
            nav=pd.DataFrame(self.nav_records),
            trades=pd.DataFrame(
                self.trades,
                columns=TRADE_COLUMNS,
            ),
        )
