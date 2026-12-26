
from __future__ import annotations

import copy
import json

from typing import Any

import pandas as pd
import pytest

from pydantic import ValidationError

from src.llm.stock_tools import (
    StockDataRepository,
    StockTools,
    StockRangeArgs,
    RecentStockArgs,
    MarketDataError,
    FutureDataError,
)

from src.llm.tool_registry import (
    ToolRegistry,
    build_stock_registry,
)

from src.llm.tool_calling import (
    ToolCall,
    AssistantReply,
    ToolCallingRunner,
    ToolCallingError,
    ToolBudgetExceeded,
)


# ============================================================
# 1. Fake Client
# ============================================================

class FakeToolClient:

    def __init__(
        self,
        replies: list[AssistantReply],
    ) -> None:

        self.replies = replies.copy()

        self.requests: list[
            list[dict[str, Any]]
        ] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AssistantReply:

        self.requests.append(
            copy.deepcopy(messages)
        )

        if not self.replies:
            raise RuntimeError(
                "Fake Client响应已耗尽"
            )

        return self.replies.pop(0)


# ============================================================
# 2. 测试行情
# ============================================================

@pytest.fixture
def market_frame() -> pd.DataFrame:

    return pd.DataFrame(
        {
            "ts_code": [
                "600519.SH",
                "600519.SH",
                "600519.SH",
                "600519.SH",
                "000858.SZ",
                "000858.SZ",
            ],
            "trade_date": [
                "20251201",
                "20251202",
                "20251203",
                "20251204",
                "20251201",
                "20251203",
            ],
            "close": [
                100.0,
                105.0,
                110.0,
                999.0,
                100.0,
                103.0,
            ],
        }
    )


@pytest.fixture
def repository(
    market_frame,
) -> StockDataRepository:

    return StockDataRepository(
        frame=market_frame,
        as_of="2025-12-03",
        source="unit_test_market",
    )


@pytest.fixture
def stock_tools(
    repository,
) -> StockTools:

    return StockTools(repository)


@pytest.fixture
def registry(
    stock_tools,
) -> ToolRegistry:

    return build_stock_registry(
        stock_tools
    )


@pytest.fixture
def valid_args() -> dict[str, Any]:

    return {
        "symbol": "600519.SH",
        "start_date": "2025-12-01",
        "end_date": "2025-12-03",
    }


# ============================================================
# 3. 构造模拟工具调用
# ============================================================

def make_call(
    arguments: dict[str, Any],
    name: str = "calculate_stock_return",
    call_id: str = "call_001",
) -> ToolCall:

    return ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps(arguments),
    )


def tool_reply(
    *calls: ToolCall,
) -> AssistantReply:

    return AssistantReply(
        content=None,
        tool_calls=tuple(calls),
        finish_reason="tool_calls",
    )


def final_reply(
    content: str = "研究完成",
) -> AssistantReply:

    return AssistantReply(
        content=content,
        finish_reason="stop",
    )


def make_runner(
    client,
    registry,
    **kwargs,
) -> ToolCallingRunner:

    return ToolCallingRunner(
        client=client,
        registry=registry,
        as_of="2025-12-03",
        **kwargs,
    )


# ============================================================
# 4. 正常行情查询
# ============================================================

def test_query_stock_prices(
    stock_tools,
    valid_args,
):

    result = stock_tools.get_stock_prices(
        StockRangeArgs(**valid_args)
    )

    assert result["record_count"] == 3

    assert result["prices"][0]["close"] == 100

    assert result["prices"][-1]["close"] == 110


# ============================================================
# 5. 收益率计算
# ============================================================

def test_calculate_return(
    stock_tools,
    valid_args,
):

    result = (
        stock_tools.calculate_stock_return(
            StockRangeArgs(**valid_args)
        )
    )

    assert result["return_pct"] == 10.0

    assert (
        result["return_type"]
        == "price_return"
    )

    assert not result["includes_dividends"]


# ============================================================
# 6. 最近N条行情
# ============================================================

def test_recent_prices(stock_tools):

    result = (
        stock_tools.get_recent_stock_prices(
            RecentStockArgs(
                symbol="600519.SH",
                end_date="2025-12-03",
                count=2,
            )
        )
    )

    assert result["record_count"] == 2

    assert result["has_requested_count"]

    assert (
        result["actual_start_date"]
        == "2025-12-02"
    )


# ============================================================
# 7. 历史记录不足
# ============================================================

def test_recent_prices_insufficient(
    stock_tools,
):

    result = (
        stock_tools.get_recent_stock_prices(
            RecentStockArgs(
                symbol="600519.SH",
                end_date="2025-12-03",
                count=20,
            )
        )
    )

    assert result["record_count"] == 3

    assert not result["has_requested_count"]


# ============================================================
# 8. 拒绝未来行情
# ============================================================

def test_future_data_rejected(
    stock_tools,
    valid_args,
):

    valid_args["end_date"] = "2025-12-04"

    with pytest.raises(FutureDataError):

        stock_tools.get_stock_prices(
            StockRangeArgs(**valid_args)
        )


# ============================================================
# 9. 无效日期
# ============================================================

def test_invalid_date(valid_args):

    valid_args["end_date"] = "2025-02-30"

    with pytest.raises(ValidationError):

        StockRangeArgs(**valid_args)


# ============================================================
# 10. 日期顺序错误
# ============================================================

def test_invalid_date_range(valid_args):

    valid_args["start_date"] = "2025-12-05"

    with pytest.raises(ValidationError):

        StockRangeArgs(**valid_args)


# ============================================================
# 11. 不存在的股票
# ============================================================

def test_unknown_stock(
    stock_tools,
    valid_args,
):

    valid_args["symbol"] = "999999.SH"

    with pytest.raises(MarketDataError):

        stock_tools.get_stock_prices(
            StockRangeArgs(**valid_args)
        )


# ============================================================
# 12. 重复行情记录
# ============================================================

def test_duplicate_market_rows(
    market_frame,
):

    duplicated = pd.concat(
        [
            market_frame,
            market_frame.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(MarketDataError):

        StockDataRepository(
            frame=duplicated,
            as_of="2025-12-03",
            source="test",
        )


# ============================================================
# 13. 无效价格
# ============================================================

@pytest.mark.parametrize(
    "invalid_price",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_market_price(
    market_frame,
    invalid_price,
):

    market_frame.loc[
        0,
        "close",
    ] = invalid_price

    with pytest.raises(MarketDataError):

        StockDataRepository(
            frame=market_frame,
            as_of="2025-12-03",
            source="test",
        )


# ============================================================
# 14. 工具Schema
# ============================================================

def test_tool_schemas(registry):

    schemas = registry.schemas()

    assert len(schemas) == 3

    schema = next(
        item["function"]["parameters"]
        for item in schemas
        if (
            item["function"]["name"]
            == "calculate_stock_return"
        )
    )

    assert schema["additionalProperties"] is False

    assert set(schema["required"]) == {
        "symbol",
        "start_date",
        "end_date",
    }


# ============================================================
# 15. 拒绝未注册工具
# ============================================================

def test_unknown_tool(registry):

    result = registry.execute(
        name="delete_all_files",
        raw_arguments="{}",
    )

    assert result["ok"] is False

    assert (
        result["error"]["code"]
        == "UNKNOWN_TOOL"
    )


# ============================================================
# 16. 非法JSON参数
# ============================================================

def test_invalid_json_arguments(
    registry,
):

    result = registry.execute(
        name="get_stock_prices",
        raw_arguments='{"symbol":',
    )

    assert result["ok"] is False

    assert (
        result["error"]["code"]
        == "INVALID_ARGUMENTS"
    )


# ============================================================
# 17. 拒绝额外参数
# ============================================================

def test_extra_arguments(
    registry,
    valid_args,
):

    valid_args["as_of"] = "2030-01-01"

    result = registry.execute(
        name="get_stock_prices",
        raw_arguments=json.dumps(valid_args),
    )

    assert result["ok"] is False

    assert (
        result["error"]["code"]
        == "INVALID_ARGUMENTS"
    )


# ============================================================
# 18. 直接回答
# ============================================================

def test_direct_answer(registry):

    client = FakeToolClient(
        [
            final_reply(
                "市盈率是股价与每股收益之比"
            )
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    result = runner.run(
        "什么是市盈率"
    )

    assert result.model_calls == 1

    assert not result.tool_executions


# ============================================================
# 19. 单工具调用完整流程
# ============================================================

def test_single_tool_call(
    registry,
    valid_args,
):

    client = FakeToolClient(
        [
            tool_reply(
                make_call(valid_args)
            ),
            final_reply(
                "区间价格收益率为10%"
            ),
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    result = runner.run(
        "计算股票区间收益率"
    )

    assert result.model_calls == 2

    assert len(result.tool_executions) == 1

    assert (
        result.tool_executions[0]
        .result["data"]["return_pct"]
        == 10.0
    )

    second_request = client.requests[1]

    assert (
        second_request[-2]["role"]
        == "assistant"
    )

    assert (
        second_request[-1]["role"]
        == "tool"
    )

    assert (
        second_request[-1]["tool_call_id"]
        == "call_001"
    )


# ============================================================
# 20. 同一轮多个工具调用
# ============================================================

def test_multiple_tool_calls(
    registry,
    valid_args,
):

    second_args = {
        **valid_args,
        "symbol": "000858.SZ",
    }

    client = FakeToolClient(
        [
            tool_reply(
                make_call(
                    valid_args,
                    call_id="call_001",
                ),
                make_call(
                    second_args,
                    call_id="call_002",
                ),
            ),
            final_reply("比较完成"),
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    result = runner.run(
        "比较两只股票收益率"
    )

    assert result.model_calls == 2

    assert len(result.tool_executions) == 2

    assert (
        result.tool_executions[1]
        .result["data"]["return_pct"]
        == 3.0
    )

    tool_messages = [
        message
        for message in client.requests[1]
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 2


# ============================================================
# 21. 参数错误后重新调用
# ============================================================

def test_tool_error_recovery(
    registry,
    valid_args,
):

    invalid_args = {
        **valid_args,
        "end_date": "2025-12-04",
    }

    client = FakeToolClient(
        [
            tool_reply(
                make_call(
                    invalid_args,
                    call_id="call_001",
                )
            ),
            tool_reply(
                make_call(
                    valid_args,
                    call_id="call_002",
                )
            ),
            final_reply(
                "已修正查询日期"
            ),
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    result = runner.run(
        "查询研究截止日内的收益率"
    )

    assert result.model_calls == 3

    assert (
        result.tool_executions[0]
        .result["error"]["code"]
        == "FUTURE_DATA"
    )

    assert (
        result.tool_executions[1]
        .result["ok"]
        is True
    )


# ============================================================
# 22. 工具调用预算
# ============================================================

def test_tool_budget_exceeded(
    registry,
    valid_args,
):

    client = FakeToolClient(
        [
            tool_reply(
                make_call(
                    valid_args,
                    call_id="call_001",
                ),
                make_call(
                    valid_args,
                    call_id="call_002",
                ),
            )
        ]
    )

    runner = make_runner(
        client,
        registry,
        max_tool_calls=1,
    )

    with pytest.raises(
        ToolBudgetExceeded
    ):

        runner.run("查询收益率")


# ============================================================
# 23. 模型请求轮次上限
# ============================================================

def test_round_budget_exceeded(
    registry,
    valid_args,
):

    client = FakeToolClient(
        [
            tool_reply(
                make_call(
                    valid_args,
                    call_id="call_001",
                )
            ),
            tool_reply(
                make_call(
                    valid_args,
                    call_id="call_002",
                )
            ),
        ]
    )

    runner = make_runner(
        client,
        registry,
        max_rounds=2,
    )

    with pytest.raises(
        ToolBudgetExceeded
    ):

        runner.run("不断查询行情")


# ============================================================
# 24. 拒绝重复调用ID
# ============================================================

def test_duplicate_call_id(
    registry,
    valid_args,
):

    client = FakeToolClient(
        [
            tool_reply(
                make_call(valid_args),
                make_call(valid_args),
            )
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    with pytest.raises(ToolCallingError):

        runner.run("查询行情")


# ============================================================
# 25. 模型输出截断
# ============================================================

def test_truncated_reply(registry):

    client = FakeToolClient(
        [
            AssistantReply(
                content="不完整内容",
                finish_reason="length",
            )
        ]
    )

    runner = make_runner(
        client,
        registry,
    )

    with pytest.raises(ToolCallingError):

        runner.run("查询股票")


# ============================================================
# 26. 强制要求成功工具调用
# ============================================================

def test_require_successful_tool(
    registry,
):

    client = FakeToolClient(
        [
            final_reply(
                "未经查询的收益率是10%"
            )
        ]
    )

    runner = make_runner(
        client,
        registry,
        require_successful_tool=True,
    )

    with pytest.raises(ToolCallingError):

        runner.run("查询股票收益率")


# ============================================================
# 27. 工具结果长度限制
# ============================================================

def test_result_size_limit(
    registry,
    valid_args,
):

    client = FakeToolClient(
        [
            tool_reply(
                make_call(
                    valid_args,
                    name="get_stock_prices",
                )
            ),
            final_reply(
                "请缩小查询范围"
            ),
        ]
    )

    runner = make_runner(
        client,
        registry,
        max_result_chars=256,
    )

    result = runner.run("查询全部行情")

    assert (
        result.tool_executions[0]
        .result["error"]["code"]
        == "RESULT_TOO_LARGE"
    )


# ============================================================
# 28. 单条行情不能计算区间收益率
# ============================================================

def test_return_requires_two_prices(
    stock_tools,
    valid_args,
):

    valid_args["end_date"] = "2025-12-01"

    with pytest.raises(MarketDataError):

        stock_tools.calculate_stock_return(
            StockRangeArgs(**valid_args)
        )
