
from __future__ import annotations

import math
import re

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)


# ============================================================
# 1. 公共类型定义
# ============================================================

NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

FiniteNumber = Annotated[
    float,
    Field(allow_inf_nan=False),
]

StockSymbol = Annotated[
    str,
    StringConstraints(
        pattern=r"^\d{6}\.(SH|SZ|BJ)$",
    ),
]

Currency = Literal[
    "CNY",
    "USD",
    "HKD",
    "OTHER",
]

MoneyUnit = Literal[
    "元",
    "万元",
    "亿元",
]

MetricName = Literal[
    "revenue",
    "net_profit",
    "operating_cash_flow",
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
]

EventType = Literal[
    "share_repurchase",
    "major_contract",
    "earnings_forecast",
    "dividend",
    "shareholder_reduction",
    "merger_acquisition",
    "regulatory_penalty",
    "other",
]


# ============================================================
# 2. 公共基础模型
# ============================================================

class StrictModel(BaseModel):
    """
    所有金融数据模型的公共基类。

    strict:
        尽量禁止隐式类型转换。

    extra="forbid":
        禁止模型输出未定义字段。
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )


# ============================================================
# 3. 日期校验
# ============================================================

def validate_date_string(value: str) -> str:
    """
    校验 YYYY-MM-DD 格式及真实日历日期。
    """

    if not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}",
        value,
    ):
        raise ValueError(
            "日期必须使用 YYYY-MM-DD 格式"
        )

    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"无效日期: {value}"
        ) from exc

    return value


# ============================================================
# 4. 原始金融文档
# ============================================================

class SourceDocument(StrictModel):
    """
    文档元数据由外部数据源或调用方提供。

    available_at 不允许由 LLM 猜测。
    """

    document_id: NonEmptyText

    document_type: Literal[
        "financial_report",
        "announcement",
    ]

    source: NonEmptyText

    available_at: NonEmptyText

    text: NonEmptyText

    @field_validator("available_at")
    @classmethod
    def validate_available_at(
        cls,
        value: str,
    ) -> str:

        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                "available_at 必须是 ISO 8601 时间"
            ) from exc

        if parsed.utcoffset() is None:
            raise ValueError(
                "available_at 必须包含时区"
            )

        return value


# ============================================================
# 5. 金额单位转换
# ============================================================

UNIT_MULTIPLIERS: dict[str, float] = {
    "元": 1.0,
    "万元": 10_000.0,
    "亿元": 100_000_000.0,
}


def normalize_amount(
    value: float | None,
    unit: MoneyUnit,
) -> float | None:
    """
    将金额转换为对应币种的基础货币单位。

    注意：
        这里只转换数量级，不进行汇率转换。
    """

    if value is None:
        return None

    result = value * UNIT_MULTIPLIERS[unit]

    if not math.isfinite(result):
        raise ValueError("金额单位转换后数值溢出")

    return result


def calculate_growth(
    current: float | None,
    previous: float | None,
) -> float | None:
    """
    计算同比增长率，返回百分数。

    本课程采用保守口径：
        本期或上期缺失 -> None
        上期 <= 0 -> None
    """

    if current is None or previous is None:
        return None

    if previous <= 0:
        return None

    result = (
        (current - previous)
        / previous
        * 100.0
    )

    if not math.isfinite(result):
        raise ValueError("增长率计算结果不是有限数值")

    return round(result, 4)


# ============================================================
# 6. 财务指标模型
# ============================================================

class FinancialMetric(StrictModel):

    name: MetricName

    current: FiniteNumber | None

    previous: FiniteNumber | None

    unit: MoneyUnit

    currency: Currency

    evidence: NonEmptyText

    @model_validator(mode="after")
    def validate_metric(
        self,
    ) -> FinancialMetric:

        if (
            self.current is None
            and self.previous is None
        ):
            raise ValueError(
                "本期和上期数值不能同时为空"
            )

        # 资产与负债余额不应为负数。
        # 净利润、现金流、所有者权益允许为负。
        if self.name in {
            "total_assets",
            "total_liabilities",
        }:
            for value in (
                self.current,
                self.previous,
            ):
                if value is not None and value < 0:
                    raise ValueError(
                        f"{self.name} 不能为负数"
                    )

        # 提前检查确定性计算是否有效。
        normalize_amount(self.current, self.unit)
        normalize_amount(self.previous, self.unit)
        calculate_growth(self.current, self.previous)

        return self

    @computed_field
    @property
    def current_base(self) -> float | None:

        return normalize_amount(
            self.current,
            self.unit,
        )

    @computed_field
    @property
    def previous_base(self) -> float | None:

        return normalize_amount(
            self.previous,
            self.unit,
        )

    @computed_field
    @property
    def growth_pct(self) -> float | None:

        return calculate_growth(
            self.current,
            self.previous,
        )


# ============================================================
# 7. 财报分析结果
# ============================================================

class FinancialReportAnalysis(StrictModel):

    document_type: Literal["financial_report"]

    company_name: NonEmptyText | None

    symbol: StockSymbol | None

    report_period: NonEmptyText | None

    metrics: list[FinancialMetric]

    summary: NonEmptyText

    @model_validator(mode="after")
    def validate_report(
        self,
    ) -> FinancialReportAnalysis:

        names = [
            metric.name
            for metric in self.metrics
        ]

        if len(names) != len(set(names)):
            raise ValueError(
                "财务指标不能重复"
            )

        return self


# ============================================================
# 8. 公告事件模型
# ============================================================

class AnnouncementEvent(StrictModel):

    event_type: EventType

    description: NonEmptyText

    event_date: str | None

    amount: FiniteNumber | None

    amount_unit: MoneyUnit | None

    currency: Currency | None

    evidence: NonEmptyText

    @field_validator("event_date")
    @classmethod
    def validate_event_date(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        return validate_date_string(value)

    @model_validator(mode="after")
    def validate_amount(
        self,
    ) -> AnnouncementEvent:

        if self.amount is None:

            if (
                self.amount_unit is not None
                or self.currency is not None
            ):
                raise ValueError(
                    "金额为空时，金额单位和币种也必须为空"
                )

        else:

            if self.amount < 0:
                raise ValueError(
                    "公告涉及金额不能为负数"
                )

            if (
                self.amount_unit is None
                or self.currency is None
            ):
                raise ValueError(
                    "金额存在时必须提供单位和币种"
                )

            normalize_amount(
                self.amount,
                self.amount_unit,
            )

        return self

    @computed_field
    @property
    def amount_base(self) -> float | None:

        if (
            self.amount is None
            or self.amount_unit is None
        ):
            return None

        return normalize_amount(
            self.amount,
            self.amount_unit,
        )


# ============================================================
# 9. 公告分析结果
# ============================================================

class AnnouncementAnalysis(StrictModel):

    document_type: Literal["announcement"]

    company_name: NonEmptyText | None

    symbol: StockSymbol | None

    announcement_date: str | None

    events: list[AnnouncementEvent]

    summary: NonEmptyText

    @field_validator("announcement_date")
    @classmethod
    def validate_announcement_date(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        return validate_date_string(value)


# ============================================================
# 10. 金融分析结果联合类型
# ============================================================

FinancialAnalysis = (
    FinancialReportAnalysis
    | AnnouncementAnalysis
)


# ============================================================
# 11. 原文证据校验
# ============================================================

class EvidenceValidationError(ValueError):
    """
    模型引用的证据未在原文中找到。
    """


def normalize_text(text: str) -> str:
    """
    消除换行及空白差异。

    不改变数字、标点和实际文字内容。
    """

    return re.sub(r"\s+", "", text)


def validate_evidence(
    document: SourceDocument,
    analysis: FinancialAnalysis,
) -> None:
    """
    检查模型返回的证据是否存在于原始文档。

    注意：
        原文匹配只能验证引用存在，
        不能证明所有提取字段均正确。
    """

    source_text = normalize_text(document.text)

    if isinstance(
        analysis,
        FinancialReportAnalysis,
    ):
        records = analysis.metrics

    else:
        records = analysis.events

    for index, record in enumerate(records):

        evidence = normalize_text(
            record.evidence
        )

        if not evidence:
            raise EvidenceValidationError(
                f"第 {index + 1} 条证据为空"
            )

        if evidence not in source_text:
            raise EvidenceValidationError(
                f"第 {index + 1} 条证据不在原文中: "
                f"{record.evidence}"
            )


# ============================================================
# 12. 最终持久化数据模型
# ============================================================

class AnalysisEnvelope(StrictModel):
    """
    将原始文档元数据和模型分析结果封装在一起。
    """

    schema_version: Literal["1.0"] = "1.0"

    document_id: NonEmptyText

    source: NonEmptyText

    available_at: NonEmptyText

    processed_at: NonEmptyText

    model: NonEmptyText

    attempts: int = Field(ge=1)

    analysis: FinancialAnalysis
