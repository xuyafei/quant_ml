from __future__ import annotations

from typing import Sequence

from openai import OpenAI

from src.llm.messages import Message

from src.llm.conversation import ChatResult


class OpenAIChatTransport:
    """
    OpenAI 兼容的多轮消息通信适配器。

    可以连接支持 Chat Completions
    协议的模型服务商。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:

        if not api_key.strip():
            raise ValueError(
                "API Key 不能为空"
            )

        if not base_url.strip():
            raise ValueError(
                "Base URL 不能为空"
            )

        if not model.strip():
            raise ValueError(
                "Model 不能为空"
            )

        self.model = model

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
    ) -> ChatResult:

        if not messages:
            raise ValueError(
                "消息列表不能为空"
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens 必须大于0"
            )

        payload = [
            message.to_dict()
            for message in messages
        ]

        response = (
            self._client.chat.completions.create(
                model=self.model,
                messages=payload,
                max_tokens=max_tokens,
                stream=False,
            )
        )

        if not response.choices:
            raise RuntimeError(
                "模型未返回 choices"
            )

        choice = response.choices[0]

        usage = response.usage

        return ChatResult(
            content=(
                choice.message.content or ""
            ),
            finish_reason=(
                choice.finish_reason
            ),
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

        self._client.close()