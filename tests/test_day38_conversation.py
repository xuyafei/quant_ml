from __future__ import annotations

from typing import Sequence

import pytest

from src.llm.messages import (
    Message,
    Role,
    ConversationTurn,
)

from src.llm.conversation import (
    ChatResult,
    ContextPolicy,
    Conversation,
    ContextOverflowError,
    IncompleteResponseError,
    estimate_message_tokens,
)


class FakeTransport:
    """不依赖网络的测试通信组件。"""

    def __init__(self) -> None:

        self.requests: list[
            tuple[Message, ...]
        ] = []

        self.output_limits: list[int] = []

        self.answer = "模拟模型回答"

        self.finish_reason = "stop"

        self.error: Exception | None = None

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
    ) -> ChatResult:

        self.requests.append(
            tuple(messages)
        )

        self.output_limits.append(
            max_tokens
        )

        if self.error is not None:

            raise self.error

        return ChatResult(
            content=self.answer,
            finish_reason=self.finish_reason,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )


def simple_counter(
    message: Message,
) -> int:
    """便于测试的确定性估算器。"""

    return len(message.content)


@pytest.fixture
def transport():

    return FakeTransport()


@pytest.fixture
def conversation(transport):

    return Conversation(
        transport=transport,
        system_prompt="system",
        policy=ContextPolicy(
            context_window=1000,
            max_output_tokens=100,
            safety_margin=10,
            max_history_turns=10,
        ),
        token_counter=simple_counter,
    )


def test_message_to_dict():

    message = Message(
        role=Role.USER,
        content="你好",
    )

    assert message.to_dict() == {
        "role": "user",
        "content": "你好",
    }


def test_empty_message():

    with pytest.raises(
        ValueError,
        match="不能为空",
    ):

        Message(
            role=Role.USER,
            content="   ",
        )


def test_invalid_role():

    with pytest.raises(ValueError):

        Message(
            role="unknown",
            content="test",
        )


def test_invalid_turn():

    with pytest.raises(ValueError):

        ConversationTurn(
            user=Message(
                Role.SYSTEM,
                "system",
            ),
            assistant=Message(
                Role.ASSISTANT,
                "answer",
            ),
        )


def test_invalid_policy():

    with pytest.raises(ValueError):

        ContextPolicy(
            context_window=100,
            max_output_tokens=100,
            safety_margin=10,
        )


def test_token_estimator():

    message = Message(
        Role.USER,
        "金融研究",
    )

    expected = (
        len("金融研究".encode("utf-8"))
        + len("user".encode("utf-8"))
        + 8
    )

    assert (
        estimate_message_tokens(message)
        == expected
    )


def test_first_turn(
    conversation,
    transport,
):

    result = conversation.ask(
        "什么是PE？"
    )

    assert result.content == (
        "模拟模型回答"
    )

    assert conversation.turn_count == 1

    messages = transport.requests[0]

    assert len(messages) == 2

    assert messages[0].role == Role.SYSTEM

    assert messages[1].role == Role.USER

    assert transport.output_limits == [100]


def test_second_turn(
    conversation,
    transport,
):

    conversation.ask("什么是PE？")

    conversation.ask("它有什么缺点？")

    messages = transport.requests[1]

    assert [
        message.role
        for message in messages
    ] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.USER,
    ]

    assert messages[1].content == (
        "什么是PE？"
    )

    assert messages[2].content == (
        "模拟模型回答"
    )

    assert messages[3].content == (
        "它有什么缺点？"
    )


def test_history_turn_limit(transport):

    conversation = Conversation(
        transport=transport,
        system_prompt="system",
        policy=ContextPolicy(
            context_window=1000,
            max_output_tokens=100,
            safety_margin=10,
            max_history_turns=2,
        ),
        token_counter=simple_counter,
    )

    for index in range(5):

        conversation.ask(
            f"question-{index}"
        )

    context = conversation.prepare_context(
        "new question"
    )

    assert context.retained_turns == 2

    assert context.dropped_turns == 3

    assert len(context.messages) == 6

    assert context.messages[1].content == (
        "question-3"
    )

    assert context.messages[3].content == (
        "question-4"
    )

    assert conversation.turn_count == 5


def test_zero_history_limit(transport):

    conversation = Conversation(
        transport=transport,
        system_prompt="system",
        policy=ContextPolicy(
            max_history_turns=0
        ),
        token_counter=simple_counter,
    )

    conversation.ask("question1")

    conversation.ask("question2")

    context = conversation.prepare_context(
        "question3"
    )

    assert context.retained_turns == 0

    assert context.dropped_turns == 2

    assert len(context.messages) == 2


def test_budget_truncation(transport):

    transport.answer = "A" * 20

    conversation = Conversation(
        transport=transport,
        system_prompt="system",
        policy=ContextPolicy(
            context_window=100,
            max_output_tokens=20,
            safety_margin=10,
            max_history_turns=10,
        ),
        token_counter=simple_counter,
    )

    for _ in range(3):

        conversation.ask("U" * 10)

    context = conversation.prepare_context(
        "new"
    )

    # 输入预算：70
    # 基础消息：16 + 6 + 3 = 25
    # 每轮历史：10 + 20 = 30
    # 只能保留一轮历史。

    assert context.input_budget == 70

    assert context.retained_turns == 1

    assert context.dropped_turns == 2

    assert context.estimated_input_tokens == 55


def test_system_always_preserved(
    conversation,
):

    for _ in range(5):

        conversation.ask("question")

    context = conversation.prepare_context(
        "new"
    )

    assert context.messages[0].role == (
        Role.SYSTEM
    )

    assert context.messages[0].content == (
        "system"
    )

    assert context.messages[-1].content == (
        "new"
    )


def test_base_context_overflow(
    conversation,
    transport,
):

    with pytest.raises(
        ContextOverflowError
    ):

        conversation.ask(
            "X" * 2000
        )

    assert conversation.turn_count == 0

    assert len(transport.requests) == 0


def test_transport_error(
    conversation,
    transport,
):

    conversation.ask("first")

    transport.error = TimeoutError(
        "network timeout"
    )

    with pytest.raises(TimeoutError):

        conversation.ask("second")

    assert conversation.turn_count == 1

    assert (
        conversation.history[0].user.content
        == "first"
    )


def test_empty_response(
    conversation,
    transport,
):

    transport.answer = ""

    with pytest.raises(
        IncompleteResponseError
    ):

        conversation.ask("question")

    assert conversation.turn_count == 0


def test_truncated_response(
    conversation,
    transport,
):

    transport.finish_reason = "length"

    with pytest.raises(
        IncompleteResponseError
    ):

        conversation.ask("question")

    assert conversation.turn_count == 0


def test_prepare_does_not_modify_history(
    conversation,
):

    conversation.prepare_context(
        "question"
    )

    assert conversation.turn_count == 0


def test_reset(conversation):

    conversation.ask("first")

    conversation.ask("second")

    conversation.reset()

    assert conversation.turn_count == 0

    assert conversation.last_context is None

    assert conversation.last_result is None

    assert (
        conversation.system_message.content
        == "system"
    )


def test_export_messages(conversation):

    conversation.ask("question1")

    conversation.ask("question2")

    exported = conversation.export_messages()

    assert len(exported) == 5

    assert [
        message["role"]
        for message in exported
    ] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_usage_statistics(conversation):

    result = conversation.ask("question")

    assert result.prompt_tokens == 100

    assert result.completion_tokens == 20

    assert result.total_tokens == 120

    assert conversation.last_result == result