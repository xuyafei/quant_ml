# AI Quant Engineer · Day36

# LLM API 基本原理：从 Transformer 到第一个金融 AI 程序

## 第三阶段 · 第 1 课 / 共 15 课

建议学习时间：60～75 分钟。

今天正式进入第三阶段。

前 35 天，我们已经建立了一套以数值型数据为核心的机器学习量化研究系统：行情、技术因子、基本面因子、模型预测、Top-K 选股、组合构建和历史回测。

从今天开始，我们要为 `quant_ml` 增加另一种能力：

> 让程序能够调用大语言模型，理解自然语言，并逐步处理财报、公告、新闻等非结构化金融信息。

但 Day36 不会提前进入 Prompt Engineering、RAG 或 Agent。我们严格按照原始课程表，今天只完成 LLM 的基本工作机制和第一个 API 程序。

---

## 一、今日学习目标

| 学习内容 | 完成标准 |
|----------|----------|
| LLM 工作机制 | 理解 Token、Transformer、自回归生成 |
| Token 与上下文窗口 | 能解释输入、输出 Token 和上下文限制 |
| API 请求与响应 | 理解 HTTP、JSON、消息和返回结构 |
| 模型选择 | 能区分不同模型及接口兼容性 |
| Python 工程实践 | 实现可切换 DeepSeek / OpenAI 的 LLM 客户端 |
| 自动化测试 | 在不消耗 API 费用的情况下测试核心逻辑 |

今天的工程产物规划如下，全部作为新增文件，不修改 Day21–Day35 已有的量化模块。

```text
quant_ml/
├── src/
│   └── llm/
│       ├── __init__.py
│       └── client.py
├── scripts/
│   └── day36_first_llm.py
├── tests/
│   └── test_day36_llm.py
└── .env.example
```

我们尚未核对你本地是否已经有同名文件，因此创建前应先检查，避免覆盖现有实现。

---

## 二、核心理论：大语言模型究竟在做什么？

### 2.1 LLM 与我们之前训练的模型有什么不同？

第二阶段，我们训练 LightGBM 来预测未来收益率。

可以抽象为：

$$
\hat{y} = f_\theta(x)
$$

其中：

- $x$：PE、ROE、动量、波动率等特征；
- $\theta$：模型参数；
- $\hat{y}$：预测的未来收益率。

而大语言模型主要处理 Token 序列。

假设输入：

> 请解释市盈率 PE 的含义。

模型并不是先从数据库中找到一段固定答案，再原样返回。

它根据输入上下文，逐步预测后续 Token 的概率分布：

$$
P_\theta(x_{t+1} \mid x_1, x_2, \ldots, x_t)
$$

这里：

- $x_1,\ldots,x_t$ 是已经出现的 Token；
- $x_{t+1}$ 是下一个 Token；
- $\theta$ 是模型训练得到的参数。

模型生成一个 Token 后，再把它纳入上下文，继续预测下一个。

这就是自回归生成（Autoregressive Generation）。

```text
输入 Token 序列
      ↓
预测下一个 Token 的概率分布
      ↓
采样 / 选择一个 Token
      ↓
追加到上下文
      ↓
继续预测……
```

完整文本的联合概率可以写成：

$$
P(x_1,\ldots,x_n)=\prod_{t=1}^{n}P(x_t\mid x_1,\ldots,x_{t-1})
$$

这来自概率论中的链式法则。

在训练时，模型通过大量文本学习条件概率；在推理时，模型根据已学到的规律不断生成 Token。

#### 一个重要区别

LLM 可以生成看起来合理、语言流畅的答案，但这不保证答案在事实层面正确。

例如：

> 某上市公司 2025 年的净利润是多少？

如果没有提供财报，也没有连接数据查询工具，模型可能无法获得准确数据。

因此，我们后续要学习 RAG 和 Tool Calling，让模型能够使用外部证据。

今天先理解模型本身和 API 调用。

### 2.2 Transformer 为什么重要？

现代主流 LLM 大多建立在 Transformer 架构之上，尤其是用于文本生成的 Decoder-only Transformer。

它的关键机制之一是 Self-Attention（自注意力）。

假设输入：

> 这家公司今年的利润增长了，但它的股价却下跌了。

模型需要理解“它”指的是“这家公司”，还要理解“利润增长”和“股价下跌”之间的转折关系。

自注意力允许不同位置的 Token 根据上下文建立关联。

#### Attention 的核心数学公式

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(
\frac{QK^{\top}}{\sqrt{d_k}}+M
\right)V
$$

其中：

| 符号 | 含义 |
|------|------|
| $Q$ | Query，查询向量 |
| $K$ | Key，键向量 |
| $V$ | Value，值向量 |
| $d_k$ | Key 向量维度 |
| $M$ | 注意力掩码 |
| softmax | 将分数转换为概率权重 |

计算分为四步。

**第一步：将输入映射为 Q、K、V。**

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

其中 $X$ 是输入 Token 的向量表示，$W_Q,W_K,W_V$ 是模型训练得到的权重矩阵。

**第二步：计算注意力分数。**

$$
S = \frac{QK^{\top}}{\sqrt{d_k}}
$$

分数越高，表示某个位置对另一个位置的关注程度越高。

除以 $\sqrt{d_k}$ 是为了控制点积数值的尺度，避免维度较大时 softmax 过度饱和。

**第三步：应用掩码并进行 softmax。**

对于自回归语言模型，未来位置不能被当前 Token 提前看到。

这称为 Causal Mask（因果掩码）。

**第四步：对 Value 进行加权求和。**

最终每个 Token 得到融合上下文信息的新表示。

#### 为什么需要多头注意力？

单个注意力头只能在一个投影空间中学习关联。

Multi-Head Attention 使用多组 Q、K、V 投影，使模型能够在不同表示空间中关注不同关系。

例如，有的头可能更关注语法关系，有的可能更关注远距离语义关联。这是直观解释，不意味着每个头都具有固定且可解释的职责。

完整 Transformer Block 还包含残差连接、归一化、前馈网络等组件。

#### Transformer 的推理流程

```text
Token IDs
   ↓
Embedding + Position
   ↓
Decoder Blocks
（Self-Attention + FFN）
   ↓
Logits / Softmax
   ↓
下一个 Token
```

Day36 不要求我们从零实现 Transformer，因为本节核心是调用和理解 LLM API。但你需要理解：API 背后并不是简单的字符串处理，而是模型在高维向量空间中的推理过程。

---

## 三、Token、上下文窗口与模型生成

### 3.1 Token 不等于字符，也不等于单词

Tokenizer 会把文本转换为 Token ID。

例如：

原始文本：

> 请分析贵州茅台的盈利能力

可能的切分：

```text
请 | 分析 | 贵州 | 茅台 | 的 | 盈利 | 能力
```

实际切分取决于具体模型的 Tokenizer。

中文字符、英文单词、数字和标点可能对应不同数量的 Token。

因此：

$$
\text{Token 数量} \neq \text{字符数量}
$$

#### 为什么程序员必须关心 Token？

因为 Token 通常直接影响：

1. API 费用；
2. 请求是否超出上下文窗口；
3. 响应延迟；
4. 模型能够保留多少上下文；
5. 生成内容是否被长度限制截断。

### 3.2 什么是上下文窗口？

上下文窗口（Context Window）表示模型在一次请求中能够处理的 Token 范围。

通常需要考虑：

$$
T_{\text{input}} + T_{\text{output}} \leq T_{\text{context}}
$$

其中：

- $T_{\text{input}}$：输入 Token；
- $T_{\text{output}}$：生成 Token；
- $T_{\text{context}}$：模型上下文容量。

部分模型还对单次最大输出长度设置独立限制，推理型模型也可能消耗额外的内部推理 Token。

例如，假设某模型上下文容量为 32,000 Token：

- 输入文本占用 20,000；
- 计划输出 4,000；
- 总计 24,000。

那么从上下文容量角度看可以容纳，但仍需满足服务商的其他限制。

注意：这里的 32,000 只是教学假设，不代表今天所用模型的实际规格。

### 3.3 输入和输出 Token 为什么可能分别计费？

因为推理过程不同。

输入阶段通常称为 Prefill，模型对输入上下文进行处理。

输出阶段通常称为 Decode，模型逐步生成新 Token，并利用 KV Cache 避免重复计算大量历史注意力信息。

所以 API 通常分别统计输入和输出 Token，计费规则以服务商实际公布的价格为准。

---

## 四、LLM API 是如何工作的？

### 4.1 从客户端到模型服务

对于你熟悉的客户端开发，可以把 LLM API 理解为一种远程推理服务。

它和调用普通 HTTP REST API 在网络层面非常相似：

```text
Python Client
     ↓  HTTPS + JSON
API Gateway / Auth
     ↓
Model Inference Service
     ↓
Response JSON
```

一个典型的 Chat Completions 请求可以表示为：

```text
POST /v1/chat/completions
Authorization: Bearer YOUR_API_KEY
Content-Type: application/json
```

请求体示例：

```json
{
  "model": "example-model",
  "messages": [
    {
      "role": "user",
      "content": "什么是市盈率？"
    }
  ],
  "max_tokens": 300
}
```

`example-model` 是说明格式的占位名称，实际调用时必须使用服务商支持的模型 ID。

#### 响应结构

典型响应包含：

```json
{
  "id": "chatcmpl-example",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "市盈率是股票价格与每股收益的比值。"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 20,
    "total_tokens": 45
  }
}
```

以上是结构示例，不是实际 API 返回。

我们需要特别关注三个字段：

| 字段 | 含义 |
|------|------|
| `choices[0].message.content` | 模型生成的文本 |
| `choices[0].finish_reason` | 为什么结束生成 |
| `usage` | Token 使用情况 |

常见的 `finish_reason` 包括：

- `stop`：正常结束；
- `length`：达到生成长度或上下文限制；
- `tool_calls`：模型请求调用工具。

不同服务商和模型的字段可能存在差异，后续课程会逐步处理。

### 4.2 HTTP 成功不代表业务成功

假设服务器返回 HTTP 200，但 `content` 为空，或者响应被截断。

从网络层看，请求成功了；从金融分析业务层看，却未必成功。

因此客户端至少要区分：

1. 网络连接错误；
2. 认证失败；
3. 速率限制；
4. 服务端异常；
5. 响应格式异常；
6. 模型输出为空；
7. 生成被长度限制截断。

Day36 我们实现基本检查；Day49 再系统学习缓存、重试、成本控制和日志。

---

## 五、如何选择 DeepSeek 与 OpenAI 模型？

我们今天选择使用 OpenAI Python SDK 的 Chat Completions 接口，以便在两个兼容服务之间切换。

需要理解三个概念：

| 概念 | 示例 | 职责 |
|------|------|------|
| Provider | OpenAI、DeepSeek | 服务提供方 |
| Base URL | API 服务地址 | 请求发送到哪里 |
| Model | gpt-4o-mini、deepseek-chat | 请求哪个模型 |

示例配置：

| 服务商 | Base URL | 示例模型 |
|--------|----------|----------|
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| DeepSeek | `https://api.deepseek.com` | `deepseek-chat` |

这些是用于课程的接口配置示例。模型可用性、价格、上下文限制和参数支持会变化，应以对应服务商当前文档及账号权限为准。

特别注意：ChatGPT 会员订阅与 OpenAI API 计费是两套独立服务。拥有 ChatGPT 会员不代表自动拥有 API 额度。

对于 Day36，如果你已经有 DeepSeek API Key，可以优先使用 DeepSeek；如果有 OpenAI API Key，也可以使用 OpenAI。

这次工程不依赖某一个固定模型的专有能力。

---

## 六、Day36 工程实践：第一个 LLM API 程序

### 6.1 工程设计

今天我们要实现三个能力：

1. 从环境变量安全读取 API Key。
2. 使用统一 Python 接口调用 DeepSeek 或 OpenAI。
3. 返回生成文本、结束原因和 Token 使用量。

今天只实现单轮对话。多轮消息管理属于 Day38，不能提前改变课程主题。

为了便于测试，我们把客户端与命令行入口分开。

```text
.env / 环境变量
      ↓
LLMConfig
      ↓
LLMClient.ask()
      ↓
LLMResponse
      ↓
scripts/day36_first_llm.py
```

### 6.2 创建目录和安装依赖

在现有 `quant_ml` 项目根目录执行：

```bash
cd /Users/dev/Work/AI/projects/quant_ml

source .venv/bin/activate

python -m pip install openai python-dotenv pytest

mkdir -p src/llm scripts tests
```

如果你的虚拟环境采用 `uv` 管理，也可以在激活环境后使用：

```bash
uv pip install openai python-dotenv pytest
```

今天新增文件：

```text
src/llm/__init__.py
src/llm/client.py
scripts/day36_first_llm.py
tests/test_day36_llm.py
.env.example
```

其中 `src/llm/__init__.py` 是一个空文件，用于明确包结构。

如果上述路径已经存在，请先检查其内容，尤其不要覆盖已有的 `client.py`。

### 6.3 配置 API Key

首先创建 `.env.example`。

文件：`.env.example`

```bash
# Day36 LLM API 配置示例
# 复制为 .env 后填入自己的密钥。
# 不要将真实密钥提交到 Git。

LLM_PROVIDER=deepseek

DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com

OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1
```

然后执行：

```bash
cp -n .env.example .env
```

打开 `.env`，填写你自己的密钥。例如使用 DeepSeek：

```bash
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=你的真实密钥
```

其他配置可以沿用 `.env.example` 的默认值。

请确认项目 `.gitignore` 已包含 `.env`，防止密钥被提交到 Git。不要直接覆盖现有 `.gitignore`。

### 6.4 完整代码一：统一 LLM 客户端

文件：`src/llm/client.py`

```python
# ============================================================
# Day36：统一 LLM 客户端
# 支持 DeepSeek / OpenAI Chat Completions 兼容接口
# ============================================================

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
```

#### 核心设计解析

**1. 为什么把配置放在 `LLMConfig`？**

因为服务商、模型、API Key、Base URL 是一组相互关联的配置。

使用 `dataclass(frozen=True)` 可以避免程序运行过程中意外修改配置。

**2. 为什么需要 `LLMResponse`？**

因为不同服务商返回的 SDK 对象可能包含很多字段。

我们的业务模块不应该到处访问：

```python
response.choices[0].message.content
```

而应该使用统一的：

```python
result.content
```

这样未来更换服务商时，业务层的修改会更少。

**3. 为什么关闭 SDK 自动重试？**

今天的目标是学习一次 API 调用的完整过程，遇到错误时直接观察。

生产环境通常需要合理的重试机制，但不能对所有错误无限重试。

例如：

- 认证失败通常不应该重试；
- 临时网络错误可以考虑重试；
- 速率限制应考虑退避；
- 有副作用的工具调用还需要幂等性设计。

这些内容会在 Day49 详细学习。

**4. 为什么不在客户端里写股票分析逻辑？**

因为 LLM Client 应该只负责模型通信。

未来金融 Prompt、文档检索、股票数据查询等业务能力，都应该在独立模块中实现。

这与你熟悉的 C++ Facade 和接口分层思想类似。

### 6.5 完整代码二：第一个金融 LLM 程序

文件：`scripts/day36_first_llm.py`

```python
# ============================================================
# Day36：第一个金融 LLM API 程序
# ============================================================

from __future__ import annotations

import argparse
import sys

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from src.llm.client import (
    LLMClient,
    load_llm_config,
)


DEFAULT_QUESTION = (
    "请解释股票市盈率 PE 的定义、"
    "计算公式，以及为什么不能仅凭"
    "低 PE 就认定股票被低估。"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Day36：第一个金融 LLM API 程序"
        )
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "deepseek"],
        default=None,
        help="模型服务商",
    )

    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="向模型提出的问题",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=500,
        help="最大生成 Token 数",
    )

    args = parser.parse_args()

    client = None

    try:
        config = load_llm_config(
            provider=args.provider
        )

        client = LLMClient(config)

        print("=" * 60)
        print("Day36：第一个金融 LLM API 程序")
        print("=" * 60)

        print("Provider：", config.provider)
        print("Model：", config.model)
        print("Question：", args.question)

        print("\n正在请求模型...\n")

        result = client.ask(
            question=args.question,
            max_tokens=args.max_tokens,
        )

        print("模型回答：")
        print("-" * 60)
        print(result.content)
        print("-" * 60)

        print("\nAPI 使用情况：")
        print(
            "实际模型：",
            result.model,
        )
        print(
            "结束原因：",
            result.finish_reason,
        )
        print(
            "输入 Token：",
            result.prompt_tokens,
        )
        print(
            "输出 Token：",
            result.completion_tokens,
        )
        print(
            "总 Token：",
            result.total_tokens,
        )

        if result.finish_reason == "length":
            print(
                "\n警告：输出达到长度限制，"
                "回答可能不完整。"
            )

        return 0

    except AuthenticationError:
        print(
            "认证失败：请检查 API Key",
            file=sys.stderr,
        )

    except RateLimitError:
        print(
            "请求受到速率限制，"
            "请检查额度和频率限制",
            file=sys.stderr,
        )

    except APITimeoutError:
        print(
            "API 请求超时",
            file=sys.stderr,
        )

    except APIConnectionError:
        print(
            "无法连接模型服务，"
            "请检查网络和 Base URL",
            file=sys.stderr,
        )

    except APIStatusError as exc:
        print(
            f"API 返回错误：HTTP {exc.status_code}",
            file=sys.stderr,
        )

    except (
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        print(
            f"运行失败：{exc}",
            file=sys.stderr,
        )

    finally:
        if client is not None:
            client.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

#### 为什么选择 PE 作为第一个金融问题？

因为我们第二阶段已经使用过 PE、PB、ROE 等基本面因子。

这个例子可以帮助你比较两种 AI 能力：

- LightGBM 可以使用 PE 等数值因子预测目标变量；
- LLM 可以解释 PE 的经济含义、局限性和使用场景。

但这里 LLM 只是在解释金融概念，没有访问实时股票数据，也没有验证某只股票是否被低估。

---

## 七、运行程序

### 7.1 使用 DeepSeek

```bash
python -m scripts.day36_first_llm \
    --provider deepseek
```

### 7.2 使用 OpenAI

前提是 `.env` 中已经配置 `OPENAI_API_KEY`。

```bash
python -m scripts.day36_first_llm \
    --provider openai
```

### 7.3 自定义金融问题

```bash
python -m scripts.day36_first_llm \
    --provider deepseek \
    --question "什么是ROE？它与PE有什么关系？" \
    --max-tokens 800
```

#### 预期输出

下面仅是示例，具体内容和 Token 数量由实际模型决定。

```text
============================================================
Day36：第一个金融 LLM API 程序
============================================================
Provider： deepseek
Model： deepseek-chat
Question： 请解释股票市盈率 PE 的定义...

正在请求模型...

模型回答：
------------------------------------------------------------
市盈率是股票价格与每股收益的比值。

PE = 股票价格 / 每股收益

低PE可能代表估值较低，
但也可能反映盈利下滑、行业风险等因素。
------------------------------------------------------------

API 使用情况：
实际模型： deepseek-chat
结束原因： stop
输入 Token： 42
输出 Token： 135
总 Token： 177
```

这个程序可以切换服务商，但“接口兼容”不等于“模型行为完全一致”。

不同模型在 Tokenizer、输出质量、生成参数、上下文容量和错误处理方面可能存在差异。

---

## 八、自动化测试：不调用真实 API，也能验证客户端

作为有经验的开发者，你应该很熟悉一个原则：

> 业务代码的单元测试，不应该依赖真实网络服务。

否则测试会出现三个问题：

- 每次运行可能产生 API 费用；
- 网络故障会造成测试不稳定；
- 模型生成结果存在变化，不能直接用固定文本做严格断言。

因此，今天使用 Mock Client 模拟 SDK 返回。

### 8.1 完整测试文件

文件：`tests/test_day36_llm.py`

```python
# ============================================================
# Day36：LLM 客户端单元测试（不调用真实 API）
# ============================================================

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
```

### 8.2 执行测试

```bash
python -m pytest tests/test_day36_llm.py -v
```

预期是 10 个测试通过：

```text
collected 10 items

test_config_valid PASSED
test_config_reject_empty_key PASSED
test_load_config_from_environment PASSED
test_ask_success PASSED
test_reject_empty_question PASSED
test_reject_invalid_max_tokens PASSED
test_reject_empty_response PASSED
test_reject_empty_choices PASSED
test_token_usage_can_be_missing PASSED
test_provider_switch PASSED

10 passed
```

这是预期输出，不代表我已经在你的 macOS 环境中运行过测试。

### 8.3 常见错误排查

| 错误 | 可能原因 | 解决方法 |
|------|----------|----------|
| `ModuleNotFoundError: openai` | SDK 未安装到当前虚拟环境 | 检查 `.venv` 并安装依赖 |
| 缺少 API Key | `.env` 未配置或变量名错误 | 检查对应服务商密钥 |
| HTTP 401 | 密钥错误、失效或权限问题 | 检查服务商控制台 |
| HTTP 429 | 速率限制或额度限制 | 查看 API 服务商的错误信息 |
| 请求超时 | 网络问题或响应时间较长 | 检查连接、适当调整超时 |
| 模型不存在 | 模型 ID 不受支持或没有权限 | 使用服务商当前支持的模型 |
| `finish_reason=length` | 输出长度限制 | 检查输出是否完整，调整预算 |

---

## 九、今日练习题

今天安排五道题，覆盖理论、机制、API 和工程设计。

### 练习1：解释 LLM 的自回归生成

请回答：

1. 什么是自回归生成？
2. 为什么 LLM 生成的文本可能很流畅，却存在事实错误？
3. LLM 和第二阶段的 LightGBM 在预测目标上有什么不同？

### 练习2：理解 Attention

已知两个 Token 的 Query 和 Key 向量：

$$
Q=\begin{bmatrix}1&0\\0&1\end{bmatrix}
$$

$$
K=\begin{bmatrix}1&0\\0&1\end{bmatrix}
$$

假设：

$$
V=\begin{bmatrix}10&0\\0&20\end{bmatrix}
$$

要求：

1. 计算 $QK^{\top}$；
2. 解释为什么需要除以 $\sqrt{d_k}$；
3. 说明 Self-Attention 与传统全连接层的区别。

### 练习3：Token 预算计算

假设某模型的上下文窗口是 32,000 Token。

输入包含：

- System Prompt：1,000 Token；
- User Prompt：6,000 Token；
- 历史消息：18,000 Token；
- 预计输出：8,000 Token。

请判断是否超出上下文窗口，并给出两种优化方法。

### 练习4：实现 Token 统计函数

编写一个函数：

```python
def summarize_token_usage(
    prompt_tokens: int,
    completion_tokens: int,
) -> dict:
```

要求：

- 校验参数非负；
- 计算总 Token；
- 计算输出 Token 占比；
- 返回字典；
- 提供完整运行示例。

### 练习5：实现 API 响应完整性检查

要求编写一个函数，输入 `LLMResponse`，判断：

1. 回答是否为空；
2. 是否因为长度限制而结束；
3. Token 统计是否存在明显不一致。

并提供完整测试代码。

---

## 十、练习题完整参考答案与解析

### 练习1 参考答案

**第一问：什么是自回归生成？**

自回归生成是指模型根据已有 Token 序列预测下一个 Token，然后把生成的 Token 加入上下文，重复这个过程。

数学表达：

$$
P(x_{t+1}\mid x_1,\ldots,x_t)
$$

模型不是一次性独立生成所有 Token，而是逐步生成。

**第二问：为什么会出现事实错误？**

因为语言模型主要通过训练学习 Token 之间的统计规律。

生成概率较高的文本，不一定对应真实世界中的正确事实。

例如模型可能知道财报分析的常见表达方式，但并不知道某家公司刚刚公布的实际净利润。

**第三问：与 LightGBM 的区别。**

LightGBM 通常对结构化特征进行回归或分类预测，例如预测未来 20 日收益率。

LLM 主要对 Token 序列建模，并可通过提示词执行解释、分类、摘要、问答等任务。

两者都属于机器学习模型，但输入表示、训练目标和应用场景不同。

### 练习2 参考答案

首先计算：

$$
QK^{\top}=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
$$

因为：

$$
d_k=2
$$

所以缩放后的分数为：

$$
S=
\frac{1}{\sqrt{2}}
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
$$

数值近似：

$$
S=
\begin{bmatrix}
0.7071&0\\
0&0.7071
\end{bmatrix}
$$

不考虑掩码时，对每一行应用 softmax：

$$
A\approx
\begin{bmatrix}
0.6698&0.3302\\
0.3302&0.6698
\end{bmatrix}
$$

最终：

$$
AV\approx
\begin{bmatrix}
6.698&6.604\\
3.302&13.396
\end{bmatrix}
$$

这说明每个位置的输出可以融合其他位置的信息，而不是仅保留自己的输入。

需要注意，这个计算采用的是无因果掩码的简化 Attention。真实自回归语言模型在当前位置不能关注未来 Token。

**为什么需要缩放？**

当向量维度增加时，点积的数值尺度通常会增大，使 softmax 更容易产生非常尖锐的分布，从而影响梯度和训练稳定性。

Self-Attention 与普通全连接层的重要区别在于：Attention 的位置间混合权重依赖当前输入内容，而固定全连接层的参数不会针对每个输入序列重新计算这种注意力分布。

### 练习3 参考答案

总 Token：

$$
1000+6000+18000+8000=33000
$$

上下文窗口为 32,000。

因此：

$$
33000 > 32000
$$

超出 1,000 Token。

**优化方法：**

方法一：缩短历史消息。

例如将历史消息从 18,000 压缩到 12,000 Token：

$$
1000+6000+12000+8000=27000
$$

这样就低于 32,000。

方法二：减少输出预算。

例如将输出预算从 8,000 降低到 4,000：

$$
1000+6000+18000+4000=29000
$$

同样满足容量约束。

实际工程中，还应保留安全余量，并考虑服务商对输出 Token 的独立限制。

### 练习4 完整参考代码

独立练习文件：`examples/day36_exercise4.py`

```python
from __future__ import annotations


def summarize_token_usage(
    prompt_tokens: int,
    completion_tokens: int,
) -> dict:
    """
    统计输入、输出和总 Token 数量。
    """

    for name, value in (
        ("prompt_tokens", prompt_tokens),
        ("completion_tokens", completion_tokens),
    ):
        if type(value) is not int:
            raise TypeError(
                f"{name} 必须是整数"
            )

        if value < 0:
            raise ValueError(
                f"{name} 不能为负数"
            )

    total = (
        prompt_tokens + completion_tokens
    )

    output_ratio = (
        completion_tokens / total
        if total > 0
        else 0.0
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
        "output_ratio": output_ratio,
    }


def main() -> None:
    result = summarize_token_usage(
        prompt_tokens=1200,
        completion_tokens=300,
    )

    print("输入 Token：", result["prompt_tokens"])
    print("输出 Token：", result["completion_tokens"])
    print("总 Token：", result["total_tokens"])
    print(
        "输出占比：",
        f"{result['output_ratio']:.2%}",
    )


if __name__ == "__main__":
    main()
```

运行：

```bash
mkdir -p examples
python -m examples.day36_exercise4
```

预期输出：

```text
输入 Token： 1200
输出 Token： 300
总 Token： 1500
输出占比： 20.00%
```

复杂度分析：

- 时间复杂度：$O(1)$；
- 空间复杂度：$O(1)$。

因为输入只有固定数量的整数，计算步骤不会随 Token 数量增加。

### 练习5 完整参考代码

独立练习文件：`examples/day36_exercise5.py`

```python
from __future__ import annotations

from src.llm.client import LLMResponse


def validate_llm_response(
    response: LLMResponse,
) -> dict:
    """
    检查 LLM 响应是否完整。

    返回:
        valid: 是否通过检查
        warnings: 发现的问题
    """

    warnings: list[str] = []

    if not response.content.strip():
        warnings.append(
            "模型返回了空回答"
        )

    if response.finish_reason == "length":
        warnings.append(
            "模型输出达到长度限制，"
            "内容可能被截断"
        )

    token_values = [
        response.prompt_tokens,
        response.completion_tokens,
        response.total_tokens,
    ]

    if all(
        value is not None
        for value in token_values
    ):
        prompt = response.prompt_tokens
        completion = response.completion_tokens
        total = response.total_tokens

        assert prompt is not None
        assert completion is not None
        assert total is not None

        if min(
            prompt,
            completion,
            total,
        ) < 0:
            warnings.append(
                "Token 数量不能为负"
            )

        if total < prompt + completion:
            warnings.append(
                "总 Token 数小于输入与输出之和"
            )

    return {
        "valid": len(warnings) == 0,
        "warnings": warnings,
    }


def main() -> None:
    response = LLMResponse(
        provider="deepseek",
        model="deepseek-chat",
        content="市盈率是价格与每股收益的比值。",
        finish_reason="stop",
        prompt_tokens=20,
        completion_tokens=30,
        total_tokens=50,
    )

    result = validate_llm_response(
        response
    )

    print("检查通过：", result["valid"])
    print("警告信息：", result["warnings"])


if __name__ == "__main__":
    main()
```

完整测试文件：`tests/test_day36_exercise5.py`

```python
from __future__ import annotations

from src.llm.client import LLMResponse
from examples.day36_exercise5 import (
    validate_llm_response,
)


def make_response(
    content: str = "正常回答",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    total_tokens: int = 30,
) -> LLMResponse:
    return LLMResponse(
        provider="deepseek",
        model="deepseek-chat",
        content=content,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def test_valid_response():
    result = validate_llm_response(
        make_response()
    )

    assert result["valid"] is True
    assert result["warnings"] == []


def test_empty_response():
    result = validate_llm_response(
        make_response(content="")
    )

    assert result["valid"] is False
    assert any(
        "空回答" in warning
        for warning in result["warnings"]
    )


def test_length_limit():
    result = validate_llm_response(
        make_response(
            finish_reason="length"
        )
    )

    assert result["valid"] is False
    assert any(
        "长度限制" in warning
        for warning in result["warnings"]
    )


def test_invalid_token_usage():
    result = validate_llm_response(
        make_response(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=120,
        )
    )

    assert result["valid"] is False
    assert any(
        "总 Token" in warning
        for warning in result["warnings"]
    )
```

运行：

```bash
python -m pytest \
    tests/test_day36_llm.py \
    tests/test_day36_exercise5.py \
    -v
```

这里的 Token 一致性检查采用的是保守规则：总 Token 不应小于输入与输出之和。不同服务商可能还包含额外的 Token 统计类别，不能简单假设所有接口都只存在两项用量。

此外，Day36 的客户端在收到空文本时会直接抛出异常，所以练习 5 的空回答测试是通过手动构造 `LLMResponse` 来测试校验函数本身。

---

## 十一、Day36 总结

### 今天最重要的五个知识点

1. **LLM 的基本生成机制是自回归预测。** 模型根据已有 Token 计算下一个 Token 的概率。
2. **Transformer 的核心机制之一是 Self-Attention。** 它能够根据上下文动态计算 Token 之间的关联。
3. **Token 是模型处理文本的基本单位。** Token 数量影响上下文容量、延迟和费用。
4. **LLM API 本质上是远程模型推理接口。** 我们需要理解请求、响应、认证、错误处理和 Token 统计。
5. **LLM Client 应与业务逻辑解耦。** 统一接口能够让后续 Prompt、RAG 和 Agent 模块复用同一模型调用能力。

### 今日工程成果

完成本节实践后，`quant_ml` 将新增一个独立的 LLM 基础模块。

它具备：

- DeepSeek / OpenAI 服务商切换；
- 环境变量读取 API Key；
- 单轮金融问题调用；
- 统一响应结构；
- Token 用量统计；
- 常见 API 错误处理；
- 不依赖网络的单元测试。

这是第三阶段后续所有 LLM 开发的基础。

### 今日验收清单

- [ ] 理解自回归生成与 LightGBM 的差异
- [ ] 理解 Attention / Causal Mask 的基本思想
- [ ] 理解 Token 与上下文窗口
- [ ] 理解 Chat Completions 请求与响应结构
- [ ] 创建 `src/llm/client.py`
- [ ] 创建 `scripts/day36_first_llm.py`
- [ ] 配置 `.env`（不提交真实密钥）
- [ ] 单元测试通过
- [ ] 至少完成一次真实 API 调用

### 今天最重要的一句话

> 理解 LLM 的生成机制，是为了知道模型能做什么；掌握 LLM API 工程化调用，是为了真正把这种能力集成进自己的软件系统。

---

## 下一课预告

**Day37：Prompt Engineering**

我们将在今天的 `LLMClient` 基础上，学习 Zero-shot、Few-shot、任务约束、角色设定和金融 Prompt 设计，并实现可复用的金融 Prompt 模板库。

今天先完成两个关键命令：

```bash
python -m pytest tests/test_day36_llm.py -v

python -m scripts.day36_first_llm \
    --provider deepseek
```

第一个验证代码逻辑，第二个验证真实 API 调用。

等你运行完毕，可以把测试结果和模型返回内容发给我。我们先确保 Day36 的工程真正落地，再按照固定课表进入 Day37。
