
from __future__ import annotations

import json

from pathlib import Path

import pytest

from pydantic import ValidationError

from src.llm.financial_schema import (
    SourceDocument,
    FinancialMetric,
    FinancialReportAnalysis,
    AnnouncementEvent,
    EvidenceValidationError,
    calculate_growth,
    normalize_amount,
    validate_evidence,
)

from src.llm.structured_output import (
    LLMResponse,
    StructuredOutputService,
    StructuredOutputError,
    get_json_schema,
    parse_analysis,
    save_analysis,
)


# ============================================================
# 1. Fake LLM Client
# ============================================================

class FakeJSONClient:

    def __init__(
        self,
        responses: list[LLMResponse],
    ) -> None:

        self.responses = responses.copy()

        self.calls = 0

        self.prompts: list[str] = []

        self.token_budgets: list[int] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> LLMResponse:

        self.calls += 1

        self.prompts.append(user_prompt)

        self.token_budgets.append(max_tokens)

        if not self.responses:
            raise RuntimeError(
                "Fake Client 响应已耗尽"
            )

        return self.responses.pop(0)


# ============================================================
# 2. 测试数据
# ============================================================

@pytest.fixture
def document() -> SourceDocument:

    return SourceDocument(
        document_id="test_report",
        document_type="financial_report",
        source="unit_test",
        available_at="2026-03-31T18:00:00+08:00",
        text=(
            "测试公司2025年营业收入为120亿元，"
            "上年同期为100亿元。"
            "以上金额均为人民币。"
        ),
    )


@pytest.fixture
def valid_payload() -> dict:

    return {
        "document_type": "financial_report",
        "company_name": "测试公司",
        "symbol": None,
        "report_period": "2025年度",
        "metrics": [
            {
                "name": "revenue",
                "current": 120.0,
                "previous": 100.0,
                "unit": "亿元",
                "currency": "CNY",
                "evidence": (
                    "营业收入为120亿元，"
                    "上年同期为100亿元"
                ),
            }
        ],
        "summary": "营业收入同比增长",
    }


def make_response(
    content: str,
    finish_reason: str = "stop",
) -> LLMResponse:

    return LLMResponse(
        content=content,
        model="fake-deepseek",
        finish_reason=finish_reason,
    )


# ============================================================
# 3. 正常场景
# ============================================================

def test_valid_financial_report(
    document,
    valid_payload,
):

    result = parse_analysis(
        document,
        json.dumps(valid_payload),
    )

    assert isinstance(
        result,
        FinancialReportAnalysis,
    )

    assert result.metrics[0].current == 120.0

    assert result.metrics[0].growth_pct == 20.0

    assert (
        result.metrics[0].current_base
        == 12_000_000_000.0
    )


# ============================================================
# 4. JSON 语法错误
# ============================================================

def test_invalid_json(document):

    with pytest.raises(ValidationError):

        parse_analysis(
            document,
            '{"document_type":',
        )


# ============================================================
# 5. 缺少必填字段
# ============================================================

def test_missing_field(
    document,
    valid_payload,
):

    del valid_payload["summary"]

    with pytest.raises(ValidationError):

        parse_analysis(
            document,
            json.dumps(valid_payload),
        )


# ============================================================
# 6. 严格数值类型
# ============================================================

def test_invalid_numeric_type(
    document,
    valid_payload,
):

    valid_payload["metrics"][0]["current"] = "120"

    with pytest.raises(ValidationError):

        parse_analysis(
            document,
            json.dumps(valid_payload),
        )


# ============================================================
# 7. 禁止额外字段
# ============================================================

def test_extra_field(
    document,
    valid_payload,
):

    valid_payload["prediction"] = "明天上涨"

    with pytest.raises(ValidationError):

        parse_analysis(
            document,
            json.dumps(valid_payload),
        )


# ============================================================
# 8. 原文证据错误
# ============================================================

def test_invalid_evidence(
    document,
    valid_payload,
):

    valid_payload["metrics"][0]["evidence"] = (
        "营业收入为999亿元"
    )

    with pytest.raises(
        EvidenceValidationError
    ):

        parse_analysis(
            document,
            json.dumps(valid_payload),
        )


# ============================================================
# 9. 重复财务指标
# ============================================================

def test_duplicate_metrics(valid_payload):

    valid_payload["metrics"].append(
        valid_payload["metrics"][0].copy()
    )

    with pytest.raises(ValidationError):

        FinancialReportAnalysis.model_validate(
            valid_payload
        )


# ============================================================
# 10. 增长率边界条件
# ============================================================

@pytest.mark.parametrize(
    "current,previous,expected",
    [
        (120.0, 100.0, 20.0),
        (8.0, 9.0, -11.1111),
        (5.0, 12.0, -58.3333),
        (8.0, 0.0, None),
        (8.0, -5.0, None),
        (None, 10.0, None),
        (10.0, None, None),
    ],
)
def test_growth(
    current,
    previous,
    expected,
):

    assert (
        calculate_growth(
            current,
            previous,
        )
        == expected
    )


# ============================================================
# 11. 单位转换
# ============================================================

def test_normalize_amount():

    assert (
        normalize_amount(2.0, "亿元")
        == 200_000_000.0
    )

    assert (
        normalize_amount(2.0, "万元")
        == 20_000.0
    )

    assert (
        normalize_amount(None, "元")
        is None
    )


# ============================================================
# 12. 公告金额业务校验
# ============================================================

def test_announcement_amount_validation():

    with pytest.raises(ValidationError):

        AnnouncementEvent(
            event_type="share_repurchase",
            description="拟回购股份",
            event_date=None,
            amount=2.0,
            amount_unit=None,
            currency="CNY",
            evidence="拟回购股份",
        )


# ============================================================
# 13. 日期校验
# ============================================================

def test_invalid_event_date():

    with pytest.raises(ValidationError):

        AnnouncementEvent(
            event_type="major_contract",
            description="签订合同",
            event_date="2026-02-30",
            amount=None,
            amount_unit=None,
            currency=None,
            evidence="签订合同",
        )


# ============================================================
# 14. 信息可得时间必须包含时区
# ============================================================

def test_available_at_requires_timezone():

    with pytest.raises(ValidationError):

        SourceDocument(
            document_id="invalid_time",
            document_type="announcement",
            source="unit_test",
            available_at="2026-04-10T18:00:00",
            text="测试公告",
        )


# ============================================================
# 15. 非有限数值
# ============================================================

def test_non_finite_metric():

    with pytest.raises(ValidationError):

        FinancialMetric(
            name="revenue",
            current=float("nan"),
            previous=100.0,
            unit="亿元",
            currency="CNY",
            evidence="测试证据",
        )


# ============================================================
# 16. Schema 不包含计算字段
# ============================================================

def test_schema_excludes_computed_fields(
    document,
):

    schema = get_json_schema(document)

    metric_schema = (
        schema["$defs"]["FinancialMetric"]
    )

    properties = metric_schema["properties"]

    assert "growth_pct" not in properties

    assert "current_base" not in properties

    assert "previous_base" not in properties


# ============================================================
# 17. 校验失败后成功恢复
# ============================================================

def test_retry_success(
    document,
    valid_payload,
):

    client = FakeJSONClient(
        [
            make_response(
                '{"invalid": true}'
            ),
            make_response(
                json.dumps(valid_payload)
            ),
        ]
    )

    service = StructuredOutputService(
        client=client,
        max_attempts=3,
        retry_delay=0,
    )

    result = service.analyze(document)

    assert result.attempts == 2

    assert client.calls == 2

    assert (
        "上一次输出未通过程序校验"
        in client.prompts[1]
    )


# ============================================================
# 18. 达到最大尝试次数
# ============================================================

def test_retry_exhausted(document):

    client = FakeJSONClient(
        [
            make_response("{}"),
            make_response("{}"),
            make_response("{}"),
        ]
    )

    service = StructuredOutputService(
        client=client,
        max_attempts=3,
        retry_delay=0,
    )

    with pytest.raises(
        StructuredOutputError
    ):

        service.analyze(document)

    assert client.calls == 3


# ============================================================
# 19. Token 截断恢复
# ============================================================

def test_truncated_response(
    document,
    valid_payload,
):

    client = FakeJSONClient(
        [
            make_response(
                '{"document_type":',
                finish_reason="length",
            ),
            make_response(
                json.dumps(valid_payload)
            ),
        ]
    )

    service = StructuredOutputService(
        client=client,
        max_attempts=3,
        max_tokens=1000,
        token_limit=4000,
        retry_delay=0,
    )

    result = service.analyze(document)

    assert result.attempts == 2

    assert client.token_budgets == [
        1000,
        2000,
    ]


# ============================================================
# 20. 保存 JSON
# ============================================================

def test_save_analysis(
    document,
    valid_payload,
    tmp_path: Path,
):

    client = FakeJSONClient(
        [
            make_response(
                json.dumps(valid_payload)
            )
        ]
    )

    service = StructuredOutputService(
        client=client,
    )

    result = service.analyze(document)

    output_path = (
        tmp_path / "report.json"
    )

    save_analysis(
        result,
        output_path,
    )

    assert output_path.exists()

    saved = json.loads(
        output_path.read_text(
            encoding="utf-8"
        )
    )

    assert saved["schema_version"] == "1.0"

    assert (
        saved["document_id"]
        == document.document_id
    )

    assert (
        saved["analysis"]["metrics"][0]["growth_pct"]
        == 20.0
    )

    assert (
        saved["available_at"]
        == document.available_at
    )


# ============================================================
# 21. 证据存在不代表数值正确
# ============================================================

def test_evidence_validation_limitation(
    document,
    valid_payload,
):
    """
    此测试刻意展示证据匹配的局限性。

    模型引用了真实原文，
    但提取的数值仍可能错误。
    """

    valid_payload["metrics"][0]["current"] = 999.0

    analysis = (
        FinancialReportAnalysis.model_validate(
            valid_payload
        )
    )

    # 原文证据存在，因此当前证据检查通过。
    validate_evidence(
        document,
        analysis,
    )

    # 但数值实际上与原文不一致。
    assert analysis.metrics[0].current == 999.0
