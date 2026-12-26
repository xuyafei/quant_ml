
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.llm.client import (
    LLMClient,
    LLMConfig,
    load_llm_config,
)


def make_config() -> LLMConfig:
    return LLMConfig(
        provider="deepseek",
        model="deepseek-chat",
        api_key="fake-test-key",
        base_url="https://api.deepseek.com",
    )


def make_response(
    content: str = "市盈率是价格与每股收益的比值。",
    finish_reason: str = "stop",
):
    return SimpleNamespace(
        model="deepseek-chat",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=30,
            total_tokens=50,
        ),
    )


def make_mock_client(response=None):
    sdk_client = Mock()

    if response is None:
        response = make_response()

    sdk_client.chat.completions.create.return_value = (
        response
    )

    return sdk_client


def test_config_valid():
    config = make_config()

    assert config.provider == "deepseek"
    assert config.model == "deepseek-chat"


def test_config_reject_empty_key():
    with pytest.raises(
        ValueError,
        match="API Key",
    ):
        LLMConfig(
            provider="deepseek",
            model="deepseek-chat",
            api_key="",
            base_url="https://api.deepseek.com",
        )


def test_load_config_from_environment(monkeypatch):
    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        "test-key",
    )

    monkeypatch.setenv(
        "DEEPSEEK_MODEL",
        "deepseek-chat",
    )

    config = load_llm_config("deepseek")

    assert config.api_key == "test-key"
    assert config.model == "deepseek-chat"


def test_ask_success():
    mock_sdk = make_mock_client()

    client = LLMClient(
        config=make_config(),
        sdk_client=mock_sdk,
    )

    result = client.ask(
        "什么是市盈率？",
        max_tokens=200,
    )

    assert "市盈率" in result.content
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 30
    assert result.total_tokens == 50
    assert result.finish_reason == "stop"

    mock_sdk.chat.completions.create.assert_called_once_with(
        model="deepseek-chat",
        messages=[
            {
                "role": "user",
                "content": "什么是市盈率？",
            }
        ],
        max_tokens=200,
    )


def test_reject_empty_question():
    client = LLMClient(
        config=make_config(),
        sdk_client=make_mock_client(),
    )

    with pytest.raises(
        ValueError,
        match="问题不能为空",
    ):
        client.ask("   ")


def test_reject_invalid_max_tokens():
    client = LLMClient(
        config=make_config(),
        sdk_client=make_mock_client(),
    )

    with pytest.raises(
        ValueError,
        match="max_tokens",
    ):
        client.ask(
            "什么是PE？",
            max_tokens=0,
        )


def test_reject_empty_response():
    mock_sdk = make_mock_client(
        make_response(content="")
    )

    client = LLMClient(
        config=make_config(),
        sdk_client=mock_sdk,
    )

    with pytest.raises(
        RuntimeError,
        match="空文本",
    ):
        client.ask("什么是PE？")


def test_reject_empty_choices():
    response = SimpleNamespace(
        model="deepseek-chat",
        choices=[],
        usage=None,
    )

    client = LLMClient(
        config=make_config(),
        sdk_client=make_mock_client(response),
    )

    with pytest.raises(
        RuntimeError,
        match="choices",
    ):
        client.ask("什么是PE？")


def test_token_usage_can_be_missing():
    response = SimpleNamespace(
        model="deepseek-chat",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="测试成功"
                ),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    client = LLMClient(
        config=make_config(),
        sdk_client=make_mock_client(response),
    )

    result = client.ask("测试")

    assert result.content == "测试成功"
    assert result.total_tokens is None


def test_provider_switch(monkeypatch):
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "openai-test-key",
    )

    config = load_llm_config("openai")

    assert config.provider == "openai"
    assert config.api_key == "openai-test-key"
