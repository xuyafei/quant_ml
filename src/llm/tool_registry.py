
from __future__ import annotations

import json

from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from pydantic import (
    BaseModel,
    ValidationError,
)

from src.llm.stock_tools import (
    StockTools,
    StockRangeArgs,
    RecentStockArgs,
    MarketDataError,
    FutureDataError,
)


# ============================================================
# 1. 泛型参数
# ============================================================

ArgsT = TypeVar(
    "ArgsT",
    bound=BaseModel,
)


# ============================================================
# 2. 工具定义
# ============================================================

@dataclass(frozen=True)
class ToolDefinition:

    name: str

    description: str

    args_model: type[BaseModel]

    handler: Callable[
        [BaseModel],
        dict[str, Any],
    ]

    def to_schema(self) -> dict[str, Any]:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    self.description
                ),
                "parameters": (
                    self.args_model
                    .model_json_schema(
                        mode="validation"
                    )
                ),
            },
        }


# ============================================================
# 3. 工具注册中心
# ============================================================

class ToolRegistry:

    def __init__(self) -> None:

        self._tools: dict[
            str,
            ToolDefinition,
        ] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[ArgsT],
        handler: Callable[
            [ArgsT],
            dict[str, Any],
        ],
    ) -> None:

        if not name or not description:
            raise ValueError(
                "工具名称和描述不能为空"
            )

        if name in self._tools:
            raise ValueError(
                f"工具已经注册: {name}"
            )

        def invoke(
            args: BaseModel,
        ) -> dict[str, Any]:

            if not isinstance(
                args,
                args_model,
            ):
                raise TypeError(
                    "工具参数模型不匹配"
                )

            return handler(args)

        definition = ToolDefinition(
            name=name,
            description=description,
            args_model=args_model,
            handler=invoke,
        )

        self._tools[name] = definition

    def schemas(
        self,
    ) -> list[dict[str, Any]]:

        return [
            tool.to_schema()
            for tool in self._tools.values()
        ]

    def names(self) -> list[str]:

        return list(self._tools.keys())

    @staticmethod
    def _error(
        code: str,
        message: str,
        details: Any = None,
    ) -> dict[str, Any]:

        return {
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "details": details,
            },
        }

    def execute(
        self,
        name: str,
        raw_arguments: str,
    ) -> dict[str, Any]:

        definition = self._tools.get(name)

        if definition is None:
            return self._error(
                code="UNKNOWN_TOOL",
                message="请求的工具未注册",
                details={
                    "available_tools": (
                        self.names()
                    )
                },
            )

        if not isinstance(
            raw_arguments,
            str,
        ):
            return self._error(
                code="INVALID_ARGUMENTS",
                message="工具参数必须为JSON字符串",
            )

        if len(raw_arguments) > 16_000:
            return self._error(
                code="ARGUMENTS_TOO_LARGE",
                message="工具参数超过长度限制",
            )

        try:

            args = (
                definition.args_model
                .model_validate_json(
                    raw_arguments
                )
            )

        except ValidationError as exc:

            return self._error(
                code="INVALID_ARGUMENTS",
                message="工具参数校验失败",
                details=exc.errors(
                    include_url=False,
                    include_context=False,
                    include_input=False,
                ),
            )

        try:

            result = definition.handler(
                args
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "工具必须返回字典"
                )

            # 检查工具结果是否能够安全地
            # 序列化为标准JSON。
            json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
            )

            return {
                "ok": True,
                "tool": name,
                "data": result,
            }

        except FutureDataError as exc:

            return self._error(
                code="FUTURE_DATA",
                message=str(exc),
            )

        except MarketDataError as exc:

            return self._error(
                code="MARKET_DATA_ERROR",
                message=str(exc),
            )

        except Exception:

            # 不将内部堆栈、密钥或敏感
            # 系统信息直接返回给模型。
            return self._error(
                code="TOOL_EXECUTION_ERROR",
                message="工具执行失败",
            )


# ============================================================
# 4. 注册金融工具
# ============================================================

def build_stock_registry(
    stock_tools: StockTools,
) -> ToolRegistry:

    registry = ToolRegistry()

    registry.register(
        name="get_stock_prices",

        description=(
            "查询指定A股股票在明确起止日期"
            "之间的历史日线收盘价。"
            "日期区间包含起止日期。"
            "返回实际交易日期、收盘价、"
            "记录数量和价格口径。"
            "单次最多查询366个自然日。"
            "不能用于获取实时行情。"
        ),

        args_model=StockRangeArgs,

        handler=stock_tools.get_stock_prices,
    )

    registry.register(
        name="get_recent_stock_prices",

        description=(
            "查询指定股票截止end_date"
            "最近count条有效日线行情。"
            "适用于最近5日、20日等查询。"
            "count最大250。"
            "如果数据不足，将返回实际数量，"
            "不能将不足数量描述为完整区间。"
        ),

        args_model=RecentStockArgs,

        handler=(
            stock_tools.get_recent_stock_prices
        ),
    )

    registry.register(
        name="calculate_stock_return",

        description=(
            "查询指定股票在起止日期之间的"
            "首尾有效收盘价，并由Python计算"
            "区间价格收益率。"
            "至少需要两条行情。"
            "适用于股票历史收益率比较。"
            "不包含现金分红、交易费用，"
            "不能视为完整投资总收益率。"
        ),

        args_model=StockRangeArgs,

        handler=(
            stock_tools.calculate_stock_return
        ),
    )

    return registry
