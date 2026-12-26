
from __future__ import annotations

import math
import re

from datetime import date
from pathlib import Path
from typing import Annotated, Any, Self

import pandas as pd

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


# ============================================================
# 1. 公共类型
# ============================================================

StockSymbol = Annotated[
    str,
    StringConstraints(
        pattern=r"^\d{6}\.(SH|SZ|BJ)$",
    ),
]

DateString = Annotated[
    str,
    StringConstraints(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    ),
]


# ============================================================
# 2. 业务异常
# ============================================================

class MarketDataError(ValueError):
    """行情数据缺失或不符合数据质量要求。"""


class FutureDataError(ValueError):
    """查询日期超过宿主程序允许的研究截止日。"""


# ============================================================
# 3. 日期校验
# ============================================================

def parse_date(value: str) -> date:

    if not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}",
        value,
    ):
        raise ValueError(
            "日期必须使用 YYYY-MM-DD 格式"
        )

    try:
        return date.fromisoformat(value)

    except ValueError as exc:
        raise ValueError(
            f"无效日期: {value}"
        ) from exc


# ============================================================
# 4. 工具参数基础模型
# ============================================================

class ToolArguments(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )


# ============================================================
# 5. 日期区间查询参数
# ============================================================

class StockRangeArgs(ToolArguments):

    symbol: StockSymbol = Field(
        description="A股股票代码，例如600519.SH"
    )

    start_date: DateString = Field(
        description="查询开始日期，包含该日期"
    )

    end_date: DateString = Field(
        description="查询结束日期，包含该日期"
    )

    @model_validator(mode="after")
    def validate_range(self) -> Self:

        start = parse_date(self.start_date)
        end = parse_date(self.end_date)

        if start > end:
            raise ValueError(
                "start_date 不能晚于 end_date"
            )

        if (end - start).days > 366:
            raise ValueError(
                "单次查询区间不能超过366个自然日"
            )

        return self


# ============================================================
# 6. 最近N条行情查询参数
# ============================================================

class RecentStockArgs(ToolArguments):

    symbol: StockSymbol = Field(
        description="A股股票代码"
    )

    end_date: DateString = Field(
        description="查询截止日期，包含该日期"
    )

    count: int = Field(
        ge=1,
        le=250,
        description="需要查询的最近日线记录数量",
    )

    @field_validator("end_date")
    @classmethod
    def validate_end_date(
        cls,
        value: str,
    ) -> str:

        parse_date(value)

        return value


# ============================================================
# 7. 本地行情数据仓库
# ============================================================

class StockDataRepository:
    """
    将不同来源的行情字段统一转换为：

        symbol
        trade_date
        close

    不负责下载行情，不修改原始文件。
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        as_of: str,
        source: str,
        price_basis: str = "unadjusted",
        symbol_col: str = "ts_code",
        date_col: str = "trade_date",
        close_col: str = "close",
    ) -> None:

        self.as_of = parse_date(as_of)

        self.source = source

        self.price_basis = price_basis

        required = [
            symbol_col,
            date_col,
            close_col,
        ]

        if len(set(required)) != 3:
            raise MarketDataError(
                "三个行情字段必须使用不同的列"
            )

        missing = [
            col
            for col in required
            if col not in frame.columns
        ]

        if missing:
            raise MarketDataError(
                f"行情缺少字段: {missing}；"
                f"实际字段: {list(frame.columns)}"
            )

        data = frame[required].copy()

        data.columns = [
            "symbol",
            "trade_date",
            "close",
        ]

        if data.empty:
            raise MarketDataError(
                "行情数据为空"
            )

        # 统一股票代码格式。
        data["symbol"] = (
            data["symbol"]
            .astype("string")
            .str.strip()
            .str.upper()
        )

        valid_symbols = (
            data["symbol"]
            .str.fullmatch(
                r"\d{6}\.(SH|SZ|BJ)$"
            )
            .fillna(False)
        )

        if not valid_symbols.all():
            raise MarketDataError(
                "行情包含无效股票代码"
            )

        # 支持 YYYYMMDD 和 YYYY-MM-DD。
        raw_dates = (
            data["trade_date"]
            .astype("string")
            .str.strip()
        )

        compact_mask = (
            raw_dates
            .str.fullmatch(r"\d{8}")
            .fillna(False)
        )

        raw_dates.loc[compact_mask] = (
            raw_dates.loc[compact_mask]
            .str.slice(0, 4)
            + "-"
            + raw_dates.loc[compact_mask]
            .str.slice(4, 6)
            + "-"
            + raw_dates.loc[compact_mask]
            .str.slice(6, 8)
        )

        parsed_dates = pd.to_datetime(
            raw_dates,
            format="ISO8601",
            errors="coerce",
        )

        if parsed_dates.isna().any():
            raise MarketDataError(
                "行情包含无法解析的交易日期"
            )

        if parsed_dates.dt.tz is not None:
            raise MarketDataError(
                "日线交易日期不应包含时区"
            )

        data["trade_date"] = (
            parsed_dates.dt.normalize()
        )

        # 研究日期之后的数据不进入可查询仓库。
        data = data.loc[
            data["trade_date"]
            <= pd.Timestamp(self.as_of)
        ].copy()

        if data.empty:
            raise MarketDataError(
                "研究截止日前没有可用行情"
            )

        # 严格检查价格。
        data["close"] = pd.to_numeric(
            data["close"],
            errors="coerce",
        )

        invalid_prices = (
            data["close"].isna()
            | ~data["close"].map(math.isfinite)
            | (data["close"] <= 0)
        )

        if invalid_prices.any():
            raise MarketDataError(
                "行情包含缺失、非有限或非正数收盘价"
            )

        duplicates = data.duplicated(
            subset=[
                "symbol",
                "trade_date",
            ],
            keep=False,
        )

        if duplicates.any():
            raise MarketDataError(
                "发现重复股票交易日记录"
            )

        self._data = (
            data.sort_values(
                ["symbol", "trade_date"]
            )
            .reset_index(drop=True)
        )

    @classmethod
    def from_parquet(
        cls,
        path: Path,
        as_of: str,
        symbol_col: str = "ts_code",
        date_col: str = "trade_date",
        close_col: str = "close",
    ) -> Self:

        if not path.is_file():
            raise FileNotFoundError(
                f"行情文件不存在: {path}"
            )

        frame = pd.read_parquet(path)

        return cls(
            frame=frame,
            as_of=as_of,
            source=str(path),
            price_basis="unadjusted",
            symbol_col=symbol_col,
            date_col=date_col,
            close_col=close_col,
        )

    def _check_end_date(
        self,
        end_date: str,
    ) -> None:

        end = parse_date(end_date)

        if end > self.as_of:
            raise FutureDataError(
                f"查询截止日 {end_date} "
                f"超过研究截止日 {self.as_of}"
            )

    def query_range(
        self,
        args: StockRangeArgs,
    ) -> pd.DataFrame:

        self._check_end_date(
            args.end_date
        )

        start = pd.Timestamp(
            args.start_date
        )

        end = pd.Timestamp(
            args.end_date
        )

        selected = self._data.loc[
            (
                self._data["symbol"]
                == args.symbol
            )
            & (
                self._data["trade_date"]
                >= start
            )
            & (
                self._data["trade_date"]
                <= end
            )
        ]

        if selected.empty:
            raise MarketDataError(
                f"{args.symbol} 在指定区间没有行情"
            )

        return selected.copy()

    def query_recent(
        self,
        args: RecentStockArgs,
    ) -> pd.DataFrame:

        self._check_end_date(
            args.end_date
        )

        end = pd.Timestamp(
            args.end_date
        )

        selected = self._data.loc[
            (
                self._data["symbol"]
                == args.symbol
            )
            & (
                self._data["trade_date"]
                <= end
            )
        ].tail(args.count)

        if selected.empty:
            raise MarketDataError(
                f"{args.symbol} 没有可用行情"
            )

        return selected.copy()


# ============================================================
# 8. DataFrame 转换为 JSON 兼容数据
# ============================================================

def serialize_prices(
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:

    records: list[dict[str, Any]] = []

    for row in frame.itertuples(
        index=False
    ):

        records.append(
            {
                "trade_date": (
                    row.trade_date
                    .strftime("%Y-%m-%d")
                ),
                "close": float(row.close),
            }
        )

    return records


# ============================================================
# 9. 金融工具实现
# ============================================================

class StockTools:

    def __init__(
        self,
        repository: StockDataRepository,
    ) -> None:

        self.repository = repository

    def _metadata(self) -> dict[str, Any]:

        return {
            "source": self.repository.source,
            "price_basis": (
                self.repository.price_basis
            ),
            "as_of": (
                self.repository.as_of.isoformat()
            ),
        }

    def get_stock_prices(
        self,
        args: StockRangeArgs,
    ) -> dict[str, Any]:

        frame = self.repository.query_range(
            args
        )

        records = serialize_prices(frame)

        return {
            **self._metadata(),
            "symbol": args.symbol,
            "requested_start_date": (
                args.start_date
            ),
            "requested_end_date": (
                args.end_date
            ),
            "actual_start_date": (
                records[0]["trade_date"]
            ),
            "actual_end_date": (
                records[-1]["trade_date"]
            ),
            "record_count": len(records),
            "prices": records,
        }

    def get_recent_stock_prices(
        self,
        args: RecentStockArgs,
    ) -> dict[str, Any]:

        frame = self.repository.query_recent(
            args
        )

        records = serialize_prices(frame)

        return {
            **self._metadata(),
            "symbol": args.symbol,
            "requested_end_date": (
                args.end_date
            ),
            "requested_count": args.count,
            "record_count": len(records),
            "has_requested_count": (
                len(records) == args.count
            ),
            "actual_start_date": (
                records[0]["trade_date"]
            ),
            "actual_end_date": (
                records[-1]["trade_date"]
            ),
            "prices": records,
        }

    def calculate_stock_return(
        self,
        args: StockRangeArgs,
    ) -> dict[str, Any]:

        frame = self.repository.query_range(
            args
        )

        if len(frame) < 2:
            raise MarketDataError(
                "计算区间收益率至少需要两条行情"
            )

        first = frame.iloc[0]

        last = frame.iloc[-1]

        start_close = float(
            first["close"]
        )

        end_close = float(
            last["close"]
        )

        return_pct = (
            end_close / start_close - 1.0
        ) * 100.0

        if not math.isfinite(return_pct):
            raise MarketDataError(
                "收益率计算结果不是有限数值"
            )

        return {
            **self._metadata(),
            "symbol": args.symbol,
            "requested_start_date": (
                args.start_date
            ),
            "requested_end_date": (
                args.end_date
            ),
            "actual_start_date": (
                first["trade_date"]
                .strftime("%Y-%m-%d")
            ),
            "actual_end_date": (
                last["trade_date"]
                .strftime("%Y-%m-%d")
            ),
            "start_close": start_close,
            "end_close": end_close,
            "record_count": len(frame),
            "return_pct": round(
                return_pct,
                6,
            ),
            "return_type": "price_return",
            "includes_dividends": False,
            "includes_transaction_cost": False,
        }
