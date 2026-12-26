
from __future__ import annotations

import json
import math
import os
import random
import time

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI


# ============================================================
# 1. 生成参数配置
# ============================================================

@dataclass(frozen=True)
class SamplingConfig:
    """
    LLM 生成参数配置。

    top_k:
        本地采样实验使用。
        API 调用时，只有供应商明确支持 top_k 才能启用。

    temperature:
        控制概率分布的尖锐程度。

    top_p:
        Nucleus Sampling 的累计概率阈值。
    """

    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int | None = None
    max_tokens: int = 500

    def validate(self) -> None:
        if not math.isfinite(self.temperature):
            raise ValueError("temperature 必须是有限数值")

        if self.temperature < 0:
            raise ValueError("temperature 不能小于 0")

        if not 0 < self.top_p <= 1:
            raise ValueError("top_p 必须位于 (0, 1]")

        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")


# ============================================================
# 2. Softmax
# ============================================================

def softmax(
    logits: list[float],
    temperature: float = 1.0,
) -> list[float]:
    """
    根据 logits 和 temperature 计算概率分布。

    使用减去最大值的技巧，避免 exp 溢出。

    temperature == 0 时，采用贪心选择：
    最大 logit 对应概率为 1，其余为 0。
    """

    if not logits:
        raise ValueError("logits 不能为空")

    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是非负有限数值")

    if any(not math.isfinite(x) for x in logits):
        raise ValueError("logits 必须全部是有限数值")

    if temperature == 0:
        max_index = max(
            range(len(logits)),
            key=logits.__getitem__,
        )

        return [
            1.0 if i == max_index else 0.0
            for i in range(len(logits))
        ]

    scaled = [
        value / temperature
        for value in logits
    ]

    max_value = max(scaled)

    exp_values = [
        math.exp(value - max_value)
        for value in scaled
    ]

    total = sum(exp_values)

    return [
        value / total
        for value in exp_values
    ]


# ============================================================
# 3. Top-K
# ============================================================

def apply_top_k(
    probabilities: list[float],
    k: int | None,
) -> list[float]:
    """
    保留概率最高的 K 个候选 Token。

    被保留的概率重新归一化。
    """

    if not probabilities:
        raise ValueError("probabilities 不能为空")

    if k is None:
        return probabilities.copy()

    if k <= 0:
        raise ValueError("k 必须大于 0")

    if any(
        not math.isfinite(p) or p < 0
        for p in probabilities
    ):
        raise ValueError("概率必须是非负有限数值")

    if not math.isclose(
        sum(probabilities),
        1.0,
        rel_tol=1e-7,
        abs_tol=1e-7,
    ):
        raise ValueError("输入概率之和必须为 1")

    k = min(k, len(probabilities))

    selected_indices = sorted(
        range(len(probabilities)),
        key=lambda i: probabilities[i],
        reverse=True,
    )[:k]

    selected_set = set(selected_indices)

    filtered = [
        p if i in selected_set else 0.0
        for i, p in enumerate(probabilities)
    ]

    total = sum(filtered)

    return [
        p / total
        for p in filtered
    ]


# ============================================================
# 4. Top-P
# ============================================================

def apply_top_p(
    probabilities: list[float],
    p: float,
) -> list[float]:
    """
    Nucleus Sampling。

    按概率从高到低排序，保留累计概率达到
    或超过 p 的最小候选集合。

    注意：至少保留一个候选 Token。
    """

    if not probabilities:
        raise ValueError("probabilities 不能为空")

    if not 0 < p <= 1:
        raise ValueError("p 必须位于 (0, 1]")

    if any(
        not math.isfinite(x) or x < 0
        for x in probabilities
    ):
        raise ValueError("概率必须是非负有限数值")

    if not math.isclose(
        sum(probabilities),
        1.0,
        rel_tol=1e-7,
        abs_tol=1e-7,
    ):
        raise ValueError("输入概率之和必须为 1")

    sorted_indices = sorted(
        range(len(probabilities)),
        key=lambda i: probabilities[i],
        reverse=True,
    )

    selected_indices: set[int] = set()

    cumulative = 0.0

    for index in sorted_indices:
        selected_indices.add(index)
        cumulative += probabilities[index]

        if cumulative >= p:
            break

    filtered = [
        value if i in selected_indices else 0.0
        for i, value in enumerate(probabilities)
    ]

    total = sum(filtered)

    return [
        value / total
        for value in filtered
    ]


# ============================================================
# 5. 组合采样
# ============================================================

def sample_token(
    tokens: list[str],
    logits: list[float],
    config: SamplingConfig,
    seed: int | None = None,
) -> str:
    """
    根据 Temperature、Top-K、Top-P 进行采样。

    这里的处理顺序是：
        Softmax + Temperature
        -> Top-K
        -> Top-P
        -> 随机采样

    这是本地教学实现，实际模型服务的处理顺序
    可能因供应商和推理框架而不同。
    """

    config.validate()

    if len(tokens) != len(logits):
        raise ValueError("tokens 和 logits 长度必须一致")

    if not tokens:
        raise ValueError("tokens 不能为空")

    probabilities = softmax(
        logits,
        config.temperature,
    )

    probabilities = apply_top_k(
        probabilities,
        config.top_k,
    )

    probabilities = apply_top_p(
        probabilities,
        config.top_p,
    )

    rng = random.Random(seed)

    return rng.choices(
        tokens,
        weights=probabilities,
        k=1,
    )[0]


# ============================================================
# 6. API Client
# ============================================================


class LLMExperimentClient:
    """
    DeepSeek API 实验客户端。

    使用 OpenAI Python SDK 调用 DeepSeek 的兼容接口。

    环境变量：
        DEEPSEEK_API_KEY
        DEEPSEEK_BASE_URL
        DEEPSEEK_MODEL
        LLM_SEND_TOP_K

    注意：
        SDK 是 OpenAI Python SDK，
        实际调用的是 DeepSeek 模型服务。
    """

    def __init__(self) -> None:
        api_key = os.getenv("DEEPSEEK_API_KEY")

        if not api_key:
            raise RuntimeError(
                "没有设置 DEEPSEEK_API_KEY 环境变量"
            )

        base_url = os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        )

        self.model = os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-chat",
        )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
            max_retries=2,
        )

        self.send_top_k = (
            os.getenv("LLM_SEND_TOP_K", "false").lower()
            in {"1", "true", "yes"}
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        config: SamplingConfig,
    ) -> dict[str, Any]:

        config.validate()

        if config.top_k is not None and not self.send_top_k:
            raise ValueError(
                "API Top-K 未启用。"
                "请确认 DeepSeek 当前模型及接口支持 top_k 后，"
                "再设置 LLM_SEND_TOP_K=true。"
            )

        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
        }

        if config.top_k is not None:
            request["extra_body"] = {
                "top_k": config.top_k,
            }

        started = time.perf_counter()

        response = self.client.chat.completions.create(
            **request
        )

        elapsed = time.perf_counter() - started

        if not response.choices:
            raise RuntimeError("模型没有返回任何候选结果")

        choice = response.choices[0]
        content = choice.message.content

        if not isinstance(content, str):
            raise RuntimeError(
                "模型返回内容不是文本，"
                "本实验暂不支持多模态响应"
            )

        usage = response.usage

        return {
            "provider": "deepseek",
            "model": self.model,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "content": content,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": (
                usage.prompt_tokens if usage else None
            ),
            "completion_tokens": (
                usage.completion_tokens if usage else None
            ),
            "elapsed_seconds": round(elapsed, 3),
        }


# ============================================================
# 7. 重复实验
# ============================================================

def run_experiments(
    client: LLMExperimentClient,
    system_prompt: str,
    user_prompt: str,
    configs: list[SamplingConfig],
    repetitions: int = 3,
) -> list[dict[str, Any]]:

    if repetitions <= 0:
        raise ValueError("repetitions 必须大于 0")

    results: list[dict[str, Any]] = []

    for config_index, config in enumerate(configs):

        for repetition in range(repetitions):

            print(
                f"实验配置 {config_index + 1}/{len(configs)}，"
                f"重复 {repetition + 1}/{repetitions}"
            )

            try:
                result = client.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    config=config,
                )

                result["config_index"] = config_index
                result["repetition"] = repetition + 1
                result["status"] = "success"

            except Exception as exc:
                result = {
                    "config_index": config_index,
                    "repetition": repetition + 1,
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "top_k": config.top_k,
                    "status": "failed",
                    "error": str(exc),
                }

            results.append(result)

    return results


# ============================================================
# 8. 保存实验结果
# ============================================================

def save_results(
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for result in results:

            record = {
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                **result,
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )
