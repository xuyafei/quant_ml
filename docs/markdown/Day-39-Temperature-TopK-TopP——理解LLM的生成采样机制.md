# AI Quant Engineer · Day39

# Temperature / Top-K / Top-P——理解 LLM 的生成采样机制

## 第三阶段 · 第 4 课

建议学习时间：60～75 分钟。

今天进入第三阶段的第四课。

Day36，我们学习了如何通过 API 调用大语言模型；Day37，学习了如何设计 Prompt，让模型更准确地理解任务；Day38，学习了 System、User、Assistant 三种消息角色，以及多轮对话的上下文组织。

今天我们进一步研究一个重要问题：

> 当 Prompt 和上下文完全相同时，为什么大语言模型每次生成的答案可能不一样？

答案与模型的生成采样机制有关。Temperature、Top-K、Top-P 都是控制生成行为的重要参数。

今天不只是调用 API、调整几个数字，而是要理解模型如何从概率分布中选择下一个 Token，并通过实验观察参数变化对金融分析结果的影响。

**Day39 核心主题：采样机制与生成参数。**

---

## 一、今日课程概览

| 项目 | 内容 |
|------|------|
| 今日主题 | Temperature / Top-K / Top-P |
| 学习目标 | 理解 Token 概率分布、采样机制和生成随机性 |
| 前置课程 | Day36 API、Day37 Prompt、Day38 多轮对话 |
| 核心理论 | Softmax、Temperature、Top-K、Top-P |
| 工程实践 | 建立生成参数实验程序 |
| 最终产物 | 能够对比不同参数下的金融分析结果 |
| 预计时间 | 60～75 分钟 |

今天的工程实践会独立建立一个实验模块，不擅自修改你之前已经完成的 LLM Client，也不假设 Day36～Day38 的文件名和函数名。

---

## 二、核心理论：大语言模型究竟如何生成文字？

### 2.1 LLM 不是直接生成一句话，而是逐个生成 Token

假设我们向模型提出问题：

> 请分析某上市公司本季度营业收入增长的原因。

模型不会一次性在内部直接写出完整答案。

它采用自回归（Autoregressive）方式生成内容：

1. 读取输入消息。
2. 预测下一个 Token 的概率分布。
3. 根据生成策略选出一个 Token。
4. 将这个 Token 加入已有上下文。
5. 再预测下一个 Token。
6. 重复上述过程，直到生成结束。

例如，假设模型已经生成：

```text
该公司本季度营业收入
```

接下来模型可能预测：

| 候选 Token | 概率 |
|------------|------|
| 增长 | 0.55 |
| 下降 | 0.20 |
| 保持 | 0.12 |
| 主要 | 0.08 |
| 其他 | 0.05 |

这里有一个关键概念：

> 模型输出的是概率分布，而不只是一个固定答案。

如果每次都选择概率最高的 Token，就是贪心解码（Greedy Decoding）。

如果根据概率分布随机抽取 Token，就是采样（Sampling）。

两者的差别非常重要。

### 2.2 Softmax：Token 概率是如何得到的？

Transformer 最终会通过输出层得到一个 Logits 向量。

Logits 可以理解为每个候选 Token 的未归一化分数。

假设词表中有五个候选 Token，其 Logits 为：

$$
z=[2.0,\ 1.5,\ 1.0,\ 0.5,\ 0.0]
$$

模型通过 Softmax 将它们转换为概率：

$$
P(x_i)=\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}
$$

其中：

* $z_i$：第 $i$ 个 Token 的 Logit。
* $V$：候选 Token 的数量。
* $e$：自然常数。
* $P(x_i)$：第 $i$ 个 Token 被选中的概率。

Softmax 有两个重要性质：

1. 每个概率都大于 0。
2. 所有候选 Token 的概率之和等于 1。

例如：

| Token | Logit | Softmax 概率 |
|-------|-------|--------------|
| 增长 | 2.0 | 42.9% |
| 下降 | 1.5 | 26.0% |
| 保持 | 1.0 | 15.8% |
| 主要 | 0.5 | 9.6% |
| 其他 | 0.0 | 5.8% |

概率为上述 Logits 经 Softmax 计算后的近似值。

不同候选 Token 的预测概率示意：

```text
增长 ████████████████████████████ 42.9%
下降 ████████████████             26.0%
保持 ██████████                   15.8%
主要 ██████                        9.6%
其他 ████                          5.8%
```

注意：概率最高不代表模型已经确定了这个 Token。

模型还需要通过解码策略决定究竟如何选择。

### 2.3 Temperature：控制概率分布的尖锐程度

Temperature 是今天最重要的参数之一。

它的数学定义是：

$$
P(x_i)=
\frac{\exp(z_i/T)}
{\sum_{j=1}^{V}\exp(z_j/T)}
$$

其中：

* $z_i$：原始 Logit。
* $T$：Temperature。
* $P(x_i)$：调整后的 Token 概率。

Temperature 的核心作用是：

> 改变概率分布的形状，而不是改变模型已经学到的知识。

我们继续使用刚才的 Logits：

$$
z=[2.0,\ 1.5,\ 1.0,\ 0.5,\ 0.0]
$$

观察不同 Temperature 的变化：

```text
T → 0     分布极度尖锐，几乎只剩最高概率 Token
T = 0.2   高概率 Token 更突出，答案更稳定
T = 0.7   相对自然，兼顾多样性
T = 1.0   Softmax 原始形态
T = 1.5+  分布更平缓，低概率 Token 更容易被选中
```

我们可以总结：

| Temperature | 概率分布 | 生成倾向 |
|-------------|---------|----------|
| 接近 0 | 极度集中 | 更偏向高概率 Token |
| 0.2～0.5 | 比较集中 | 相对稳定 |
| 0.7～1.0 | 相对自然 | 兼顾多样性 |
| 1.0～1.5 | 更平缓 | 多样性增加 |
| 大于 1.5 | 更平缓 | 更容易选择低概率 Token |

这里要特别强调：

> Temperature 越低，不意味着模型越准确。

它只是让模型更倾向于选择原本概率较高的 Token。

如果模型的原始预测就错了，那么降低 Temperature 可能只是让它更稳定地重复错误。

#### 一个金融场景

假设我们要求模型：

> 根据下面的财报数据，分析营业收入和净利润的变化。

Temperature 较低时，模型可能更倾向于使用固定、直接的表达。

Temperature 较高时，模型可能出现更多不同的措辞、分析角度和解释方式。

但是：

* 它不能让错误的财务数据变正确。
* 它不能自动识别未来信息泄漏。
* 它不能证明某个股票值得买入。
* 它不能代替统计检验。

对金融研究而言，我们需要区分表达多样性和事实准确性。

### 2.4 Top-K：只从概率最高的 K 个 Token 中采样

Top-K 是一种候选集合截断策略。

假设模型得到如下概率：

| Token | 概率 |
|-------|------|
| 增长 | 42.9% |
| 下降 | 26.0% |
| 保持 | 15.8% |
| 主要 | 9.6% |
| 其他 | 5.8% |

如果设置：

$$
K=3
$$

那么模型只保留概率最高的三个候选：

* 增长
* 下降
* 保持

其余候选被排除。

然后对保留下来的概率重新归一化：

$$
P'(x_i)=
\frac{P(x_i)}
{\sum_{x_j\in \mathrm{TopK}}P(x_j)}
$$

此时三个候选的概率约为：

| Token | 原始概率 | Top-K 后概率 |
|-------|----------|--------------|
| 增长 | 42.9% | 50.7% |
| 下降 | 26.0% | 30.7% |
| 保持 | 15.8% | 18.6% |

Top-K 的核心思想：限制候选 Token 的数量。

它解决的问题是：

> 模型虽然知道某些 Token 概率很低，但在随机采样时仍然有可能选中它们。Top-K 通过限制候选集合，排除尾部低概率 Token。

不同 $K$ 值的效果：

| K 值 | 结果 |
|------|------|
| 1 | 只保留最高概率 Token，等价于贪心选择 |
| 3 | 只保留前三名 |
| 10 | 保留前十名 |
| 50 | 保留前五十名 |
| 很大 | 逐渐接近不使用 Top-K |

注意，Top-K 与 Temperature 不一样：

* Temperature 调整概率分布。
* Top-K 删除一部分候选 Token。

它们可以组合使用。

### 2.5 Top-P：Nucleus Sampling，核采样

Top-P 也叫 Nucleus Sampling。

它和 Top-K 的目标类似，但选择候选集合的方式不同。

* Top-K 是固定数量。
* Top-P 是固定累计概率阈值。

假设模型预测：

| Token | 概率 | 累计概率 |
|-------|------|----------|
| 增长 | 42.9% | 42.9% |
| 下降 | 26.0% | 68.9% |
| 保持 | 15.8% | 84.7% |
| 主要 | 9.6% | 94.3% |
| 其他 | 5.8% | 100% |

如果设置：

$$
P=0.90
$$

那么模型按照概率从高到低排列，依次加入候选 Token，直到累计概率达到或超过 90%。

因此最终保留：

* 增长
* 下降
* 保持
* 主要

最后一个 Token 加入后累计概率达到 94.3%，超过了 90%。

然后重新归一化概率。

Top-P 的核心思想：保留累计概率达到指定阈值的最小候选集合。

这和 Top-K 的差异在于：

> 当模型非常确定时，Top-P 可能只保留很少的候选；当模型不确定时，Top-P 可能保留更多候选。

这使 Top-P 可以根据当前 Token 的概率分布动态调整候选数量。

#### Top-K 和 Top-P 对比

| 比较维度 | Top-K | Top-P |
|----------|-------|-------|
| 核心规则 | 保留前 K 个 | 保留累计概率达到 P 的候选 |
| 候选数量 | 固定 | 动态 |
| 适应概率分布 | 相对固定 | 更灵活 |
| 主要作用 | 剪掉低概率尾部 | 保留主要概率质量 |
| 参数含义 | 整数 K | 0～1 的概率阈值 |

实际应用中，很多模型服务支持 Temperature 和 Top-P，但并不一定支持 Top-K。

这点对工程开发非常重要：不要因为某个模型理论上支持 Top-K，就认定它的 API 一定接受 `top_k` 参数。

Day39 的实践会分别验证：

1. 在本地用数学程序实现 Temperature、Top-K、Top-P。
2. 通过 LLM API 实际比较 Temperature、Top-P。
3. 只有模型供应商明确支持 Top-K 时，才把 Top-K 传给 API。

### 2.6 三种参数组合使用时，究竟发生什么？

一个简化的生成过程可以理解为：

```text
Logits
  ↓
Softmax + Temperature
  ↓
Top-K 截断（可选）
  ↓
Top-P 截断（可选）
  ↓
重新归一化
  ↓
按概率采样下一个 Token
```

这是帮助理解的概念流程。具体模型服务内部的参数处理顺序、是否同时支持 Top-K 和 Top-P，以及默认值，可能因推理框架和供应商而异。

### 2.7 Greedy、Sampling、Beam Search 的区别

今天重点是采样，但还需要知道另外两种常见解码方法。

| 方法 | 核心思想 | 特点 |
|------|----------|------|
| Greedy Search | 每一步选概率最高的 Token | 简单、确定性较强 |
| Sampling | 根据概率分布抽取 Token | 多样性更高 |
| Beam Search | 同时保留多个候选序列，寻找较优序列 | 搜索更广，但计算量更大 |

Greedy Search：

$$
x_t=\arg\max_x P(x\mid x_{<t})
$$

意思是：每一步直接选择条件概率最大的 Token。

Sampling：

$$
x_t\sim P(x\mid x_{<t})
$$

意思是：按照模型预测的概率分布随机抽取 Token。

Beam Search 则维护多个候选序列，而不是只保留当前最优的一条路径。

在通用对话和生成式应用中，Sampling 很常见；在部分机器翻译、受约束文本生成等任务中，Beam Search 仍有应用价值。

### 2.8 为什么同一个 Prompt，模型每次答案不一样？

原因主要包括：

1. 采样本身具有随机性。
2. Temperature、Top-P 等参数改变了候选分布。
3. 模型服务可能存在不同的默认参数。
4. 某些服务端推理实现具有非确定性。
5. 模型版本、系统 Prompt、上下文和工具返回内容可能发生变化。

如果我们要做严谨的金融研究实验，就不能只记录 Prompt。

至少要记录：

* 模型名称和版本（供应商能提供时）。
* Prompt 内容或版本号。
* Temperature。
* Top-P。
* Top-K（如果使用）。
* 最大输出 Token 数。
* 调用时间。
* 输入数据的版本。
* 模型原始响应。

否则，后续很难复现一次实验。

---

## 三、金融研究中，参数应该怎么选择？

先给出一个实用的经验表。

| 金融任务 | Temperature 建议起点 | 说明 |
|----------|----------------------|------|
| 财报数字提取 | 0～0.2 | 追求稳定、少变化 |
| 公告事实摘要 | 0～0.3 | 尽量避免不必要的发挥 |
| 财务指标解释 | 0.2～0.4 | 需要一定解释能力 |
| 多角度行业分析 | 0.5～0.7 | 允许更多分析视角 |
| 研究报告初稿 | 0.4～0.7 | 兼顾可读性与多样性 |
| 创意性研究问题 | 0.7～1.0 | 探索更多可能性 |

这些只是实验起点，不是准确率保证，也不是所有模型都适用的最佳值。

对于我们的 `quant_ml` 项目，我建议采用两类任务配置：

#### 第一类：事实型金融任务

例如：

* 提取营业收入。
* 提取净利润。
* 判断同比增长或下降。
* 提取公告日期。
* 识别公司名称和股票代码。

优先使用较低 Temperature，并通过结构化输出和数据校验约束结果。

#### 第二类：解释型金融任务

例如：

* 分析收入变化原因。
* 归纳公告影响。
* 对比行业竞争情况。
* 生成研究报告。

可以适当提高 Temperature，但必须限制证据范围，要求模型区分事实、推断和未知信息。

最重要的是：

> Temperature 不是准确性开关，而是生成策略参数。

---

## 四、工程实践：建立 LLM 生成参数实验室

今天的目标不是简单地在 API 调用中修改一个参数，而是建立一个可以重复运行的实验框架。

我们会做两部分。

#### 核心实践 A：本地实现采样算法

* Softmax + Temperature
* Top-K 筛选
* Top-P 筛选
* 重新归一化
* 根据概率抽样

#### 核心实践 B：真实 LLM API 实验

* 相同 System Prompt。
* 相同 User Prompt。
* 不同 Temperature。
* 不同 Top-P。
* 重复调用并保存结果。
* 对比金融分析的稳定性与多样性。

### 4.1 项目目录

在现有 `quant_ml` 根目录下新增以下文件，不修改原有模块：

```text
quant_ml/
├── src/
│   └── llm/
│       ├── __init__.py
│       └── sampling_experiment.py
├── scripts/
│   └── run_sampling_experiment.py
└── tests/
    └── test_sampling_experiment.py
```

如果 `src/llm` 目录还不存在，就新建；如果已经存在（例如 Day36～Day38 已创建），不要覆盖里面其他文件。`__init__.py` 若已存在，可保留原内容，只需新增 `sampling_experiment.py`。

### 4.2 安装依赖

在项目根目录执行：

```bash
pip install openai pandas pytest
```

API Key 使用环境变量，不写入代码。

例如 DeepSeek 的 OpenAI 兼容接口：

```bash
export OPENAI_API_KEY="你的API_KEY"
export OPENAI_BASE_URL="https://api.deepseek.com"
export OPENAI_MODEL="deepseek-chat"
```

如果使用 OpenAI：

```bash
export OPENAI_API_KEY="你的API_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="你的可用模型名称"
```

注意：

* 不要把真实密钥提交到 Git。
* 模型名称必须是账号当前有权限调用的名称。
* API 请求会产生费用，重复实验前要检查供应商的计费方式。
* 不同模型对 Temperature 的支持范围可能不同。
* `top_p`、`temperature` 是否支持，最终以当前模型 API 文档为准。

### 4.3 文件一：`src/llm/__init__.py`

这是包初始化文件。若 Day36～Day38 已存在该文件，请勿覆盖。

```python
"""LLM application modules for quant_ml."""
```

### 4.4 文件二：`src/llm/sampling_experiment.py`

这个文件是今天的核心模块。

它负责：

1. 实现本地采样数学算法。
2. 定义生成参数配置。
3. 调用 OpenAI 兼容 API。
4. 执行重复实验。
5. 保存实验结果。

```python
# ============================================================
# Day39：LLM 生成采样实验模块
# Softmax / Temperature / Top-K / Top-P / API 对比实验
# ============================================================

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
    OpenAI 兼容接口实验客户端。

    通过环境变量配置：
        OPENAI_API_KEY
        OPENAI_BASE_URL
        OPENAI_MODEL

    不在代码中硬编码 API Key。
    """

    def __init__(self) -> None:

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "没有设置 OPENAI_API_KEY 环境变量"
            )

        base_url = os.getenv(
            "OPENAI_BASE_URL",
            "https://api.openai.com/v1",
        )

        self.model = os.getenv(
            "OPENAI_MODEL",
            "",
        )

        if not self.model:
            raise RuntimeError(
                "没有设置 OPENAI_MODEL 环境变量"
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
                "请确认供应商支持 top_k 后设置 "
                "LLM_SEND_TOP_K=true；"
                "否则只在本地进行 Top-K 实验。"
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
```

### 4.5 文件三：`scripts/run_sampling_experiment.py`

这个脚本是运行入口。

我们选择一个金融研究问题，固定 Prompt，只改变生成参数。

```python
# ============================================================
# Day39：LLM 生成参数对比实验入口
# ============================================================

from __future__ import annotations

import argparse
import json

from pathlib import Path

from src.llm.sampling_experiment import (
    LLMExperimentClient,
    SamplingConfig,
    run_experiments,
    save_results,
)


SYSTEM_PROMPT = """
你是一名严谨的金融研究助手。

请遵循以下要求：

1. 只根据用户提供的数据进行分析。
2. 不得编造公司经营数据。
3. 明确区分已知事实和推测。
4. 不得把收入增长直接等同于利润增长。
5. 不得直接给出没有证据支持的买卖建议。
6. 如果数据不足，明确说明信息不足。
7. 使用中文回答。
"""


USER_PROMPT = """
请分析下面这组模拟财务数据。

公司：示例上市公司
报告期：2025年第三季度

营业收入：
本期 120 亿元
上年同期 100 亿元

归母净利润：
本期 8 亿元
上年同期 9 亿元

经营活动现金流净额：
本期 5 亿元
上年同期 12 亿元

请回答：

1. 营业收入同比增长多少？
2. 归母净利润同比变化多少？
3. 经营活动现金流净额同比变化多少？
4. 收入增长是否代表盈利能力改善？
5. 现有数据还不能支持哪些结论？

请给出计算过程。
"""


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="LLM 生成参数对比实验"
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="每组参数重复调用次数",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/llm/sampling_experiments.jsonl"
        ),
    )

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    if args.repetitions <= 0:
        raise ValueError(
            "repetitions 必须大于 0"
        )

    client = LLMExperimentClient()

    configs = [
        SamplingConfig(
            temperature=0.0,
            top_p=1.0,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=0.2,
            top_p=0.9,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=0.7,
            top_p=0.9,
            max_tokens=500,
        ),
        SamplingConfig(
            temperature=1.0,
            top_p=0.95,
            max_tokens=500,
        ),
    ]

    results = run_experiments(
        client=client,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        configs=configs,
        repetitions=args.repetitions,
    )

    save_results(
        results,
        args.output,
    )

    success_count = sum(
        result["status"] == "success"
        for result in results
    )

    failed_count = len(results) - success_count

    print("\n实验完成")
    print("总调用次数：", len(results))
    print("成功次数：", success_count)
    print("失败次数：", failed_count)
    print("结果文件：", args.output)

    for result in results:

        print("\n" + "=" * 60)

        print(
            "Temperature:",
            result["temperature"],
        )

        print(
            "Top-P:",
            result["top_p"],
        )

        print(
            "状态:",
            result["status"],
        )

        if result["status"] == "success":
            print(result["content"])
        else:
            print(result["error"])


if __name__ == "__main__":
    main()
```

这里故意不把 Top-K 传给 DeepSeek 默认 API 实验。原因是不同服务商对该参数的支持不一致，贸然传入可能导致整个请求失败。

如果你使用的推理服务明确支持 Top-K，可以在确认文档后：

```bash
export LLM_SEND_TOP_K=true
```

然后在配置中加入：

```python
SamplingConfig(
    temperature=0.7,
    top_p=0.9,
    top_k=40,
)
```

如果供应商不支持，就保持 `LLM_SEND_TOP_K` 关闭，使用本地采样模块研究 Top-K。

### 4.6 文件四：`tests/test_sampling_experiment.py`

我们不能只看 API 返回了什么，还要验证本地数学算法是否正确。

下面的测试覆盖：

* Softmax 概率归一化。
* Temperature 为 0 时的贪心选择。
* Top-K 候选截断。
* Top-P 累计概率截断。
* 采样参数非法输入。
* 随机种子可复现。

```python
# ============================================================
# Day39：采样算法单元测试
# ============================================================

import pytest

from src.llm.sampling_experiment import (
    SamplingConfig,
    softmax,
    apply_top_k,
    apply_top_p,
    sample_token,
)


def test_softmax_probability_sum():

    probabilities = softmax(
        [2.0, 1.0, 0.0],
        temperature=1.0,
    )

    assert sum(probabilities) == pytest.approx(1.0)

    assert probabilities[0] > probabilities[1]
    assert probabilities[1] > probabilities[2]


def test_temperature_zero_is_greedy():

    probabilities = softmax(
        [1.0, 3.0, 2.0],
        temperature=0,
    )

    assert probabilities == [0.0, 1.0, 0.0]


def test_low_temperature_makes_distribution_sharper():

    logits = [2.0, 1.0, 0.0]

    low = softmax(
        logits,
        temperature=0.2,
    )

    high = softmax(
        logits,
        temperature=2.0,
    )

    assert low[0] > high[0]


def test_top_k_keeps_only_k_tokens():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_k(
        probabilities,
        k=2,
    )

    assert result == pytest.approx(
        [4 / 7, 3 / 7, 0.0, 0.0]
    )

    assert sum(result) == pytest.approx(1.0)


def test_top_p_keeps_minimum_probability_mass():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_p(
        probabilities,
        p=0.65,
    )

    # 前两个候选的累计概率为 0.7，
    # 已经达到并超过 0.65。
    assert result == pytest.approx(
        [4 / 7, 3 / 7, 0.0, 0.0]
    )


def test_top_p_one_keeps_all_tokens():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_p(
        probabilities,
        p=1.0,
    )

    assert result == pytest.approx(probabilities)


def test_invalid_temperature():

    with pytest.raises(ValueError):
        softmax(
            [1.0, 2.0],
            temperature=-1,
        )


def test_invalid_top_p():

    with pytest.raises(ValueError):
        apply_top_p(
            [0.5, 0.5],
            p=0,
        )


def test_invalid_top_k():

    with pytest.raises(ValueError):
        apply_top_k(
            [0.5, 0.5],
            k=0,
        )


def test_sampling_is_reproducible_with_seed():

    tokens = [
        "增长",
        "下降",
        "保持",
    ]

    logits = [
        2.0,
        1.0,
        0.5,
    ]

    config = SamplingConfig(
        temperature=0.8,
        top_p=1.0,
    )

    first = sample_token(
        tokens,
        logits,
        config,
        seed=42,
    )

    second = sample_token(
        tokens,
        logits,
        config,
        seed=42,
    )

    assert first == second


def test_sampling_rejects_length_mismatch():

    config = SamplingConfig()

    with pytest.raises(ValueError):
        sample_token(
            ["增长", "下降"],
            [1.0],
            config,
        )
```

### 4.7 运行和验证

先运行本地算法测试：

```bash
python -m pytest tests/test_sampling_experiment.py -v
```

预期结果：

```text
tests/test_sampling_experiment.py::test_softmax_probability_sum PASSED
tests/test_sampling_experiment.py::test_temperature_zero_is_greedy PASSED
tests/test_sampling_experiment.py::test_low_temperature_makes_distribution_sharper PASSED
tests/test_sampling_experiment.py::test_top_k_keeps_only_k_tokens PASSED
tests/test_sampling_experiment.py::test_top_p_keeps_minimum_probability_mass PASSED
tests/test_sampling_experiment.py::test_top_p_one_keeps_all_tokens PASSED
tests/test_sampling_experiment.py::test_invalid_temperature PASSED
tests/test_sampling_experiment.py::test_invalid_top_p PASSED
tests/test_sampling_experiment.py::test_invalid_top_k PASSED
tests/test_sampling_experiment.py::test_sampling_is_reproducible_with_seed PASSED
tests/test_sampling_experiment.py::test_sampling_rejects_length_mismatch PASSED
```

预期：11 项通过。

然后运行真实 API 实验：

```bash
python -m scripts.run_sampling_experiment --repetitions 3
```

默认情况下：

* 4 组参数。
* 每组重复 3 次。
* 总计 12 次 API 调用。

实验结果保存在：

```text
reports/llm/sampling_experiments.jsonl
```

一条结果对应一次调用，示意如下：

```json
{
  "created_at": "2026-12-06T08:00:00+00:00",
  "model": "deepseek-chat",
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": null,
  "content": "营业收入同比增长20%……",
  "finish_reason": "stop",
  "prompt_tokens": 150,
  "completion_tokens": 180,
  "elapsed_seconds": 2.5,
  "config_index": 2,
  "repetition": 1,
  "status": "success"
}
```

以上仅为输出格式示意，不代表已经在你的机器上执行过。

如果 API 返回参数不支持、模型名错误、密钥错误或余额不足，程序会把对应调用记录为 `failed`，继续执行其他实验。

### 4.8 代码设计解析

#### 第一层：SamplingConfig

它把生成参数统一封装起来。

这样后续 Day40 的结构化输出、Day41 的 Tool Calling、Day44 的 RAG 都可以复用同一套参数配置思想。

#### 第二层：本地采样算法

* `softmax()` 负责把 Logits 转成概率。
* `apply_top_k()` 负责保留前 K 个候选。
* `apply_top_p()` 负责保留累计概率达到阈值的候选。
* `sample_token()` 将它们组合起来。

这里有一个重要的工程边界：本地算法模拟的是采样规则，不代表我们能够直接拿到云端 LLM 的内部 Logits。常规 Chat Completions API 不会把完整的 Token 概率分布直接交给这段代码。

#### 第三层：LLMExperimentClient

负责 API 调用。

这里把 API 配置与采样算法分开，是为了避免以后更换供应商时重写数学模块。

#### 第四层：实验运行器

`run_experiments()` 对每组参数重复调用，并保存原始响应。

为什么需要重复？

因为一次回答无法说明模型的生成稳定性。重复实验至少可以让我们观察：

* 同一参数下回答是否变化。
* 不同参数下回答是否变化。
* 事实结论是否保持一致。
* 文字表达是否更加多样。

### 4.9 如何科学比较实验结果？

不要只凭感觉判断哪组参数最好。

我们可以先建立三个观察维度：

| 评价维度 | 观察内容 | 评价方式 |
|----------|----------|----------|
| 事实一致性 | 数字、同比变化、结论是否一致 | 与已知数据和计算结果核对 |
| 表达多样性 | 多次回答的措辞和结构是否不同 | 人工审阅或文本相似度 |
| 证据约束 | 是否出现数据未提供的原因或推断 | 检查无依据陈述 |

本次模拟财务数据的正确计算结果是：

$$
收入增长率=\frac{120-100}{100}=20\%
$$

$$
净利润变化率=\frac{8-9}{9}\approx-11.11\%
$$

$$
经营现金流变化率=\frac{5-12}{12}\approx-58.33\%
$$

这组数据有一个很有意思的地方：

> 收入增长 20%，但净利润下降约 11.11%，经营现金流下降约 58.33%。

因此，不能简单得出“公司经营状况全面改善”的结论。

我们希望模型在不同生成参数下，始终保持这些客观计算结果一致。可以改变的是分析表达和解释角度，而不是事实数字。

---

## 五、一个非常重要的实验设计问题：如何避免误判参数效果？

今天的实验有一个需要注意的限制。

我们使用同一个 Prompt、不同参数进行调用，但真实 API 实验可能同时受到以下因素影响：

* 模型服务端版本变化。
* 服务端负载和推理实现。
* 不同调用产生的随机性。
* 模型的默认参数和参数兼容性。
* Prompt 与上下文中的微小变化。

所以，如果我们发现 Temperature=0.7 的回答更好，不能直接认定 0.7 就是最佳值。

更严谨的研究设计应该是：

1. 固定模型版本。
2. 固定 System Prompt 和 User Prompt。
3. 固定输入数据。
4. 每个参数组合重复多次。
5. 使用相同的评价标准。
6. 对结果进行盲评或自动评分。
7. 在独立测试集上再次验证。

后续 Day47，我们会专门学习 LLM Evaluation，到时候会把今天的实验结果纳入自动化评估体系。

#### 关于随机种子

本地 Python 的 `random.Random(seed)` 可以让我们的采样程序在同样输入下复现抽样结果。

但这不等于云端 LLM API 可以通过设置相同 Seed 获得完全相同的结果。

不同供应商可能不提供 Seed 参数；即便提供，也不一定保证跨版本、跨硬件、跨服务端实例完全一致。

---

## 六、今日练习题

今天安排 5 道练习，覆盖数学原理、参数对比、编程和金融场景。

### 练习 1：Temperature 的数学理解

给定 Logits：

$$
z=[3.0,\ 2.0,\ 1.0]
$$

分别计算 Temperature=1 和 Temperature=0.5 时的 Softmax 概率。

并解释为什么降低 Temperature 会让最高概率 Token 更突出。

### 练习 2：Top-K 与 Top-P

给定概率分布：

$$
P=[0.40,\ 0.30,\ 0.20,\ 0.10]
$$

分别计算：

1. Top-K，$K=2$。
2. Top-P，$P=0.65$。
3. Top-P，$P=0.95$。

比较它们保留的候选数量。

### 练习 3：编程实践

编写一个 Python 程序：

* 输入任意 Logits。
* 输入 Temperature。
* 计算 Softmax 概率。
* 输出每个候选 Token 的概率。
* 验证概率之和是否为 1。

要求处理非法 Temperature 和空输入。

### 练习 4：金融分析参数选择

假设你正在构建公告分析系统，需要完成：

* A. 提取公告发布日期。
* B. 提取交易金额。
* C. 判断公告事件类型。
* D. 生成公告影响分析报告。

请分别说明哪些任务适合较低 Temperature，哪些任务可以适当提高 Temperature，并解释原因。

### 练习 5：实验设计

你发现：

* Temperature=0.1 时，模型每次回答几乎一致。
* Temperature=0.8 时，模型回答差异明显。
* Temperature=1.2 时，模型开始出现一些没有证据支持的解释。

请设计一个实验，判断 Temperature=0.8 是否真的优于 0.1。

至少包含：

* 实验输入。
* 参数组合。
* 重复次数。
* 评价指标。
* 如何防止主观判断。

---

## 七、练习题完整参考答案与解析

### 参考答案 1：Temperature 的数学理解

给定：

$$
z=[3,2,1]
$$

当 Temperature=1：

$$
P_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

近似结果：

| Token | Logit | 概率 |
|-------|-------|------|
| A | 3 | 66.52% |
| B | 2 | 24.47% |
| C | 1 | 9.00% |

当 Temperature=0.5：

$$
P_i=\frac{e^{z_i/0.5}}{\sum_j e^{z_j/0.5}}
$$

近似结果：

| Token | Logit | 概率 |
|-------|-------|------|
| A | 3 | 86.69% |
| B | 2 | 11.71% |
| C | 1 | 1.59% |

可以看到，Temperature 从 1 降到 0.5 后，最高概率 Token 的概率从约 66.52% 上升到了 86.69%。

原因是除以较小的 Temperature 后，Logits 之间的差距被放大，再经过 Softmax，概率分布变得更加集中。

### 参考答案 2：Top-K 与 Top-P

原始概率：

$$
P=[0.4,0.3,0.2,0.1]
$$

#### 1. Top-K，$K=2$

只保留前两个：

$$
[0.4,0.3,0,0]
$$

重新归一化：

$$
P'=[0.5714,0.4286,0,0]
$$

#### 2. Top-P，$P=0.65$

累计概率：

* 第一个：0.4。
* 前两个：0.7。

因为 0.7 已经超过 0.65，所以保留前两个。

结果同样为：

$$
P'=[0.5714,0.4286,0,0]
$$

#### 3. Top-P，$P=0.95$

累计概率依次是：

* 0.4
* 0.7
* 0.9
* 1.0

直到第四个候选才达到 0.95，因此四个候选全部保留。

归一化后仍然是：

$$
P'=[0.4,0.3,0.2,0.1]
$$

| 方法 | 保留数量 |
|------|----------|
| Top-K，$K=2$ | 2 |
| Top-P，$P=0.65$ | 2 |
| Top-P，$P=0.95$ | 4 |

注意：Top-P 不是固定保留几个 Token，而是由概率分布决定候选数量。

### 参考答案 3：编程实践

下面是独立可运行的完整代码：

```python
# ============================================================
# Day39 练习3：Softmax 概率计算
# ============================================================

import math


def softmax(
    logits: list[float],
    temperature: float,
) -> list[float]:

    if not logits:
        raise ValueError("logits 不能为空")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须是大于 0 的有限数值")

    if any(not math.isfinite(x) for x in logits):
        raise ValueError("logits 必须全部是有限数值")

    scaled = [
        x / temperature
        for x in logits
    ]

    max_value = max(scaled)

    exp_values = [
        math.exp(x - max_value)
        for x in scaled
    ]

    total = sum(exp_values)

    return [
        x / total
        for x in exp_values
    ]


def main() -> None:

    tokens = [
        "增长",
        "下降",
        "保持",
    ]

    logits = [
        3.0,
        2.0,
        1.0,
    ]

    temperature = 0.5

    probabilities = softmax(
        logits,
        temperature,
    )

    print("Temperature:", temperature)

    for token, probability in zip(
        tokens,
        probabilities,
    ):
        print(
            f"{token}: {probability:.4%}"
        )

    print(
        "概率总和:",
        sum(probabilities),
    )


if __name__ == "__main__":
    main()
```

预期输出：

```text
Temperature: 0.5
增长: 86.69%
下降: 11.71%
保持: 1.59%
概率总和: 1.0
```

时间复杂度为：

$$
O(n)
$$

其中 $n$ 是候选 Token 数量。

空间复杂度也是：

$$
O(n)
$$

因为需要保存缩放后的 Logits 和指数计算结果。

说明：本练习版 Softmax 要求 `temperature > 0`；课程主模块 `sampling_experiment.softmax` 额外支持 `temperature == 0` 的贪心特例。

### 参考答案 4：金融分析参数选择

| 任务 | 参数选择 | 原因 |
|------|----------|------|
| 提取公告发布日期 | 低 Temperature | 这是事实提取，尽量保持稳定 |
| 提取交易金额 | 低 Temperature | 数字必须准确，不需要创造性 |
| 判断公告事件类型 | 低至中低 Temperature | 需要按照分类规则判断 |
| 生成公告影响分析报告 | 中低至中等 Temperature | 允许一定解释和多角度分析 |

我的建议是把公告分析拆成两个阶段：

**第一阶段：事实提取。**

提取日期、公司、金额、事件类型、涉及对象等结构化信息。

**第二阶段：研究解释。**

基于第一阶段提取的事实，解释可能产生的影响，并标明证据和不确定性。

这样可以降低模型在事实提取阶段进行自由发挥的风险。

### 参考答案 5：实验设计

目标是判断 Temperature=0.8 是否真的优于 0.1。

不能只比较哪组回答更长、语言更漂亮，而应建立统一的评价体系。

建议实验如下：

#### 第一步：准备测试集

从历史公告中选取 30 份不同类型的公告：

* 业绩预告。
* 重大合同。
* 股权变动。
* 资产重组。
* 风险提示。

人工准备标准答案，包括事件日期、金额、事件类型和证据位置。

#### 第二步：设置参数

| 组别 | Temperature | Top-P |
|------|-------------|-------|
| A | 0.1 | 0.9 |
| B | 0.3 | 0.9 |
| C | 0.5 | 0.9 |
| D | 0.8 | 0.9 |

每份公告每种参数重复 3 次。

总调用次数：

$$
30\times 4\times 3=360
$$

#### 第三步：评价指标

| 指标 | 权重示例 | 衡量内容 |
|------|----------|----------|
| 事实准确率 | 40% | 日期、金额、公司等是否正确 |
| 事件分类准确率 | 25% | 事件类型是否正确 |
| 证据忠实度 | 25% | 是否有无依据的结论 |
| 表达完整性 | 10% | 是否完整回答问题 |

这里的权重只是实验方案示例，需要在正式评估前确定，不能根据实验结果临时调整。

#### 第四步：统计分析

比较不同 Temperature 的平均得分、标准差、错误率和重复回答差异。

例如：

| 指标 | T=0.1 | T=0.8 |
|------|-------|-------|
| 事实准确率 | 98% | 96% |
| 分类准确率 | 93% | 94% |
| 证据忠实度 | 97% | 89% |
| 表达完整性 | 85% | 94% |

如果出现这样的结果，不能简单说 0.8 更好。

它的表达完整性提高了，但事实准确性和证据忠实度下降了。

对于金融研究助手，我们应该优先考虑事实准确性和证据忠实度，而不是只追求表达丰富。

#### 第五步：独立验证

再准备一组没有参与参数调优的公告作为独立测试集，避免只在训练实验样本上选择参数。

这也是我们后续 Day47 学习 LLM Evaluation 的基础。

---

## 八、今日总结

### 8.1 今天最重要的 5 个知识点

1. Logits：模型输出层给出候选 Token 的原始分数。
2. Softmax：将 Logits 转换为概率分布。
3. Temperature：控制概率分布的尖锐程度。
4. Top-K：限制候选 Token 的数量。
5. Top-P：根据累计概率动态选择候选集合。

### 8.2 今天完成的工程能力

今天建立了一套生成参数实验模块，具备：

* 本地 Softmax 和采样算法。
* Temperature、Top-K、Top-P 数学实现。
* OpenAI 兼容 API 调用。
* 多组参数对比实验。
* 重复调用和结果记录。
* pytest 自动化测试。

### 8.3 今日最重要的一句话

> 生成参数决定模型如何表达，不决定模型是否掌握真相。

在金融 AI 系统中，生成的多样性不能替代事实准确性，稳定的回答也不能替代正确的证据。

### 8.4 今日验收清单

```text
[ ] sampling_experiment.py 本地 Softmax / Top-K / Top-P 可运行
[ ] tests/test_sampling_experiment.py 11 项测试通过
[ ] 能解释 Temperature 改变分布尖锐程度的数学含义
[ ] 能区分 Top-K 与 Top-P
[ ] 能说明事实型 / 解释型金融任务的参数选择差异
[ ] （可选）完成 API 对比实验并保存 jsonl 结果
```

### 8.5 下一节课预告：Day40

Structured Output / JSON——让 LLM 输出可以被程序可靠使用的数据。

下一节我们会学习：

* JSON 与 JSON Schema。
* Pydantic 模型。
* 结构化输出与普通文本输出的区别。
* 数据类型和字段校验。
* 模型输出错误的恢复机制。
* 将财报和公告分析结果转换为标准 JSON。

最终我们会让金融研究助手不只是生成一段文字，而是输出可以进入 Python 程序、数据库和后续量化研究流程的标准化数据。

这一步非常重要：它将 LLM 从一个能够聊天的模型，逐步变成我们量化工程中可以调用、验证和集成的组件。

---

Day39 完成。

今天最值得记住的是：我们已经从“怎样向模型提问”，进一步走到了“怎样控制模型生成答案的过程”。下一步，就是让这些答案拥有可靠、统一的程序接口。
