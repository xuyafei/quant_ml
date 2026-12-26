from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    """LLM 消息角色。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class Message:
    """不可变的对话消息。"""

    role: Role
    content: str

    def __post_init__(self) -> None:

        object.__setattr__(
            self,
            "role",
            Role(self.role),
        )

        if not isinstance(self.content, str):
            raise TypeError(
                "消息内容必须是字符串"
            )

        if not self.content.strip():
            raise ValueError(
                "消息内容不能为空"
            )

    def to_dict(self) -> dict[str, str]:
        """转换为 Chat Completions 消息格式。"""

        return {
            "role": self.role.value,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """一个已经成功完成的对话轮次。"""

    user: Message
    assistant: Message

    def __post_init__(self) -> None:

        if self.user.role != Role.USER:
            raise ValueError(
                "user 消息角色必须为 USER"
            )

        if self.assistant.role != Role.ASSISTANT:
            raise ValueError(
                "assistant 消息角色必须为 ASSISTANT"
            )

    def to_messages(self) -> tuple[Message, Message]:

        return self.user, self.assistant