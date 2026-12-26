
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


# 加载项目根目录下的 .env。
# 默认不覆盖已经存在的环境变量。
load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    """LLM 服务连接配置。"""

    provider: str
    model: str
    api_key: str
    base_url: str
    timeout: float = 30.0

    def __post_init__(self) -> None:
        if self.provider not in {"openai", "deepseek"}:
            raise ValueError(
                f"不支持的 Provider：{self.provider}"
            )

        if not self.model.strip():
            raise ValueError("模型名称不能为空")

        if not self.api_key.strip():
            raise ValueError("API Key 不能为空")

        if not self.base_url.startswith(
            ("https://", "http://")
        ):
            raise ValueError("base_url 必须是 HTTP(S) 地址")

        if self.timeout <= 0:
            raise ValueError("timeout 必须大于0")


@dataclass(frozen=True)
class LLMResponse:
    """将服务商响应统一为简单的数据结构。"""

    provider: str
    model: str
    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


def load_llm_config(
    provider: str | None = None,
) -> LLMConfig:
    """
    从环境变量读取配置。

    provider:
        openai 或 deepseek。

    如果没有传入，则使用 LLM_PROVIDER。
    """

    name = (
        provider
        or os.getenv("LLM_PROVIDER", "deepseek")
    ).strip().lower()

    if name == "deepseek":
        key = os.getenv("DEEPSEEK_API_KEY", "")
        model = os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-chat",
        )
        base_url = os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        )

    elif name == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv(
            "OPENAI_MODEL",
            "gpt-4o-mini",
        )
        base_url = os.getenv(
            "OPENAI_BASE_URL",
            "https://api.openai.com/v1",
        )

    else:
        raise ValueError(
            f"不支持的 Provider：{name}"
        )

    if not key.strip():
        raise ValueError(
            f"缺少 {name} API Key，"
            "请检查 .env 或环境变量"
        )

    return LLMConfig(
        provider=name,
        model=model,
        api_key=key,
        base_url=base_url,
    )


class LLMClient:
    """
    Day36 单轮 LLM API 客户端。

    使用 OpenAI Python SDK 的
    Chat Completions 兼容接口。

    后续 Day38 可以在此基础上
    增加多轮消息管理。
    """

    def __init__(
        self,
        config: LLMConfig,
        sdk_client: Any | None = None,
    ) -> None:
        self.config = config

        # 允许注入模拟客户端，
        # 方便不联网的单元测试。
        if sdk_client is not None:
            self._client = sdk_client
        else:
            self._client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
                max_retries=0,
            )

    def ask(
        self,
        question: str,
        max_tokens: int = 500,
    ) -> LLMResponse:
        """
        发送一个 User 消息，获取模型回复。

        参数:
            question: 用户问题
            max_tokens: 本次最大生成 Token 数

        返回:
            LLMResponse

        注意:
            本节只实现单轮调用。
        """

        if not isinstance(question, str):
            raise TypeError(
                "question 必须是字符串"
            )

        if not question.strip():
            raise ValueError(
                "问题不能为空"
            )

        if not isinstance(max_tokens, int):
            raise TypeError(
                "max_tokens 必须是整数"
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens 必须大于0"
            )

        response = (
            self._client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                max_tokens=max_tokens,
            )
        )

        if not response.choices:
            raise RuntimeError(
                "LLM 返回的 choices 为空"
            )

        choice = response.choices[0]
        content = choice.message.content

        if not isinstance(content, str):
            raise RuntimeError(
                "LLM 没有返回文本内容"
            )

        if not content.strip():
            raise RuntimeError(
                "LLM 返回了空文本"
            )

        usage = response.usage

        return LLMResponse(
            provider=self.config.provider,
            model=response.model,
            content=content,
            finish_reason=choice.finish_reason,
            prompt_tokens=(
                usage.prompt_tokens
                if usage is not None
                else None
            ),
            completion_tokens=(
                usage.completion_tokens
                if usage is not None
                else None
            ),
            total_tokens=(
                usage.total_tokens
                if usage is not None
                else None
            ),
        )

    def close(self) -> None:
        """释放底层 HTTP 客户端资源。"""

        close_method = getattr(
            self._client,
            "close",
            None,
        )

        if callable(close_method):
            close_method()
