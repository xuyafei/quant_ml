"""LLM generator for evidence-based financial answers."""

from __future__ import annotations

import os

from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI


class GenerationError(RuntimeError):
    """LLM generation failed."""


class GeneratorProtocol(Protocol):

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Return a structured JSON answer."""
        raise NotImplementedError


class OpenAICompatibleGenerator:
    """Minimal chat-completion adapter for Day44."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 60.0,
    ) -> None:

        if not api_key.strip():
            raise ValueError(
                "API key cannot be empty"
            )

        if not model.strip():
            raise ValueError(
                "Model cannot be empty"
            )

        if not 0.0 <= temperature <= 2.0:
            raise ValueError(
                "Invalid temperature"
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens must be positive"
            )

        self.model = model

        self.temperature = temperature

        self.max_tokens = max_tokens

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    @classmethod
    def from_env(
        cls,
    ) -> OpenAICompatibleGenerator:

        load_dotenv()

        api_key = os.getenv(
            "DEEPSEEK_API_KEY",
            "",
        )

        if not api_key.strip():

            raise GenerationError(
                "DEEPSEEK_API_KEY is missing"
            )

        return cls(
            api_key=api_key,
            base_url=os.getenv(
                "DEEPSEEK_BASE_URL",
                "https://api.deepseek.com",
            ),
            model=os.getenv(
                "DEEPSEEK_MODEL",
                "deepseek-chat",
            ),
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:

        try:

            response = (
                self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={
                        "type": "json_object"
                    },
                )
            )

        except Exception as exc:

            raise GenerationError(
                f"LLM request failed: "
                f"{type(exc).__name__}"
            ) from exc

        if not response.choices:

            raise GenerationError(
                "LLM returned no choices"
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":

            raise GenerationError(
                "Generation did not finish normally: "
                f"{choice.finish_reason}"
            )

        content = choice.message.content

        if (
            not isinstance(content, str)
            or not content.strip()
        ):

            raise GenerationError(
                "LLM returned empty content"
            )

        return content