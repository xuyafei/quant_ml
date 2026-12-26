# Day 6：Causal Self-Attention——GPT 为什么不能“偷看答案”

Day5 我们已经把 Attention 的核心拆开了：

```
Embedding
↓
Q / K / V
↓
QKᵀ
↓
Softmax
↓
Attention Weight
↓
加权 V
```

今天继续解决一个非常关键的问题：

**如果 GPT 的任务是“预测下一个 Token”，那训练时它为什么不会直接看到后面的正确答案？**

答案就是：

**Mask**

更准确地说：

**Causal Mask**

今天你要真正理解 GPT 和普通 Self-Attention 的区别。

---

## 一、先看一个问题

假设训练文本：

> 我 喜欢 学习 人工智能

GPT 训练任务是预测下一个 Token。

也就是：

```
我
↓
预测：喜欢
```

然后：

```
我 喜欢
↓
预测：学习
```

再：

```
我 喜欢 学习
↓
预测：人工智能
```

问题来了。

如果使用昨天普通的 Self-Attention：

```
我
喜欢
学习
人工智能
```

每个 Token 都可以看到所有 Token。

那么当模型在位置：

`喜欢`

预测：

`学习`

的时候，它居然可以直接看到后面的：

`学习`

那就相当于考试的时候：

**题目和答案同时摆在桌面上。**

模型根本不用学预测。

---

## 二、所以 GPT 必须限制注意力范围

规则非常简单：

> 一个 Token 只能看到自己和它前面的 Token，不能看到未来。

例如：

> 我 喜欢 学习 人工智能

Attention 允许关系应该是：

| Token | 可以看 |
|-------|--------|
| 我 | 我 |
| 喜欢 | 我 喜欢 |
| 学习 | 我 喜欢 学习 |
| 人工智能 | 我 喜欢 学习 人工智能 |

不能反过来看未来。

---

## 三、用矩阵看最直观

普通 Self-Attention：

```
             我   喜欢   学习   AI

我            ✓    ✓     ✓     ✓
喜欢          ✓    ✓     ✓     ✓
学习          ✓    ✓     ✓     ✓
AI            ✓    ✓     ✓     ✓
```

这叫：

**Bidirectional Attention**

类似 BERT 的思路。

但 GPT 要这样：

```
             我   喜欢   学习   AI

我            ✓    ✗     ✗     ✗
喜欢          ✓    ✓     ✗     ✗
学习          ✓    ✓     ✓     ✗
AI            ✓    ✓     ✓     ✓
```

形成一个：

**下三角矩阵**

这就是：

**Causal Mask**

---

## 四、为什么叫 Causal

Causal：

**因果的**

意思是：

未来不能影响过去。

预测第 3 个 Token 时：

只能依赖前 1、2 个 Token

不能依赖：

第4、第5个 Token

所以：

```
past → future
```

而不能：

```
future → past
```

这符合语言生成的因果顺序。

---

## 五、Mask 到底怎么实现？

昨天：

```python
scores = Q @ K.T
```

得到：

Attention Scores

比如：

```
[
 [2.1, 1.8, 3.2, 1.5],
 [1.3, 2.9, 4.1, 0.8],
 [0.7, 1.9, 3.3, 2.5],
 [1.0, 2.1, 1.5, 3.8]
]
```

我们不希望第一行看到：

- 位置2
- 位置3
- 位置4

怎么办？

把未来位置改成：

`-inf`

例如：

```
[
 [2.1, -inf, -inf, -inf],
 [1.3, 2.9, -inf, -inf],
 [0.7, 1.9, 3.3, -inf],
 [1.0, 2.1, 1.5, 3.8]
]
```

然后做：

```python
softmax()
```

---

## 六、为什么是 -inf？

Softmax：

```text
softmax(x_i) = e^(x_i) / Σ_j e^(x_j)
```

意思是：

- 分子：当前这个分数的指数
- 分母：所有分数指数加起来
- 结果：变成一组加起来等于 1 的权重

如果：

```
x = -∞
```

那么：

```
e^-∞ = 0
```

所以这个位置最后权重就是：

`0`

例如：

```
[2, -inf, -inf]
```

Softmax 后：

```
[1, 0, 0]
```

于是未来 Token 完全看不到。

这个设计非常巧妙。

---

## 七、今天第一个实践：手写 Causal Mask

创建：`day6_causal_mask.py`

代码：

```python
# ============================================================
# Day6 实验1：手写 Causal Mask
# 目标：看懂「把未来位置改成 -inf，Softmax 后权重变 0」
# ============================================================

import torch
import torch.nn.functional as F

# ------------------------------------------------------------
# 1. 假装已经算好了 Attention Scores
# Shape = [4, 4]
# 第 i 行 = 第 i 个 Token 看所有 Token 的原始分数
# ------------------------------------------------------------
scores = torch.tensor([
    [2.0, 1.0, 3.0, 4.0],   # Token0 看 0/1/2/3
    [1.0, 2.0, 3.0, 1.0],   # Token1 看 0/1/2/3
    [2.0, 1.0, 4.0, 3.0],   # Token2 看 0/1/2/3
    [1.0, 3.0, 2.0, 4.0],   # Token3 看 0/1/2/3
])

seq_len = scores.shape[-1]   # 4

# ------------------------------------------------------------
# 2. 构造 Causal Mask（上三角，不含对角线）
# ------------------------------------------------------------
# torch.triu(..., diagonal=1)：
#   取出主对角线以上的位置（未来位置）
# True  = 禁止访问（未来）
# False = 允许访问（自己和过去）
#
# 结果类似：
# False True  True  True
# False False True  True
# False False False True
# False False False False
mask = torch.triu(
    torch.ones(seq_len, seq_len),
    diagonal=1
).bool()

print("Mask:")
print(mask)

# ------------------------------------------------------------
# 3. 把被 Mask 的位置填成 -inf
# ------------------------------------------------------------
# Softmax(-inf) = 0，所以未来 Token 最终权重一定是 0
masked_scores = scores.masked_fill(
    mask,
    float("-inf")
)

print("\nMasked Scores:")
print(masked_scores)

# ------------------------------------------------------------
# 4. Softmax → Attention Weight
# ------------------------------------------------------------
# dim=-1：每一行各自归一化
# 第一行只能看自己 → 权重变成 [1, 0, 0, 0]
weights = F.softmax(
    masked_scores,
    dim=-1
)

print("\nAttention Weights:")
print(weights)

print("\n每行权重和:")
print(weights.sum(dim=-1))   # 应该全是 1
```

---

## 八、重点观察 Mask

```python
# 取上三角矩阵
torch.triu(...)
```

会取矩阵的：

上三角

我们使用：

```python
# diagonal=1：不包括主对角线
# 也就是：自己还能看自己，只能屏蔽未来
diagonal=1
```

表示不包括主对角线。

结果类似：

```
False True  True  True
False False True  True
False False False True
False False False False
```

其中：

`True`

表示：

禁止访问

---

## 九、Softmax 后你应该看到

类似：

```
[
 [1.000, 0.000, 0.000, 0.000],

 [0.269, 0.731, 0.000, 0.000],

 [0.114, 0.042, 0.844, 0.000],

 [...]
]
```

注意：

- 第一行：只能看自己
- 第二行：只能看前两个
- 第三行：只能看前三个

这就是 GPT。

---

## 十、把 Day5 的 SelfAttention 升级成 GPT 版本

昨天：

```python
class SelfAttention(nn.Module)
```

今天改造成：

`CausalSelfAttention`

创建：`day6_causal_self_attention.py`

完整代码：

```python
# ============================================================
# Day6 实验2：GPT 风格 Causal Self-Attention
# = Day5 Self-Attention + Causal Mask
# 核心区别：每个 Token 只能看自己和过去，不能看未来
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalSelfAttention(nn.Module):
    """
    因果自注意力：
    输入 x: [B, T, C]
    输出   : [B, T, C]
    同时返回 weights，方便观察下三角结构
    """

    def __init__(self, embed_dim):
        super().__init__()

        self.embed_dim = embed_dim

        # 三套线性层：同一个 X 投影成 Q / K / V
        self.q_proj = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.k_proj = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.v_proj = nn.Linear(
            embed_dim,
            embed_dim
        )


    def forward(self, x):
        # x Shape: [B, T, C]
        # B=batch, T=序列长度, C=embedding 维度

        # ---------- 1. 生成 Q K V ----------
        Q = self.q_proj(x)   # [B, T, C]
        K = self.k_proj(x)   # [B, T, C]
        V = self.v_proj(x)   # [B, T, C]

        # ---------- 2. 计算相似度分数 ----------
        # K.transpose(-2, -1): [B, C, T]
        # Q @ Kᵀ → [B, T, T]
        scores = (
            Q @ K.transpose(-2, -1)
        )

        # ---------- 3. Scale ----------
        scores = (
            scores /
            math.sqrt(self.embed_dim)
        )

        # ---------- 4. Causal Mask ----------
        # x.shape[-2] = T（序列长度）
        seq_len = x.shape[-2]

        # 上三角（不含对角线）= 未来位置
        # device=x.device：保证 mask 和 scores 在同一设备（CPU/GPU）
        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device
            ),
            diagonal=1
        ).bool()

        # 未来位置改成 -inf，Softmax 后权重变 0
        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        # ---------- 5. Softmax → 权重 ----------
        weights = F.softmax(
            scores,
            dim=-1
        )
        # 此时 weights 呈下三角形态：
        # 第 0 行只有自己有权重
        # 第 1 行只能看前 2 个
        # ...

        # ---------- 6. 加权 Value ----------
        output = weights @ V   # [B, T, C]

        return output, weights
```

测试：

```python
# ------------------------------------------------------------
# 测试：2 句话，每句 4 个 Token，每个 Token 8 维
# ------------------------------------------------------------
torch.manual_seed(42)

x = torch.randn(
    2,   # batch
    4,   # seq_len
    8    # embed_dim
)

model = CausalSelfAttention(
    embed_dim=8
)

output, weights = model(x)

print(
    "Input:",
    x.shape
)          # [2, 4, 8]

print(
    "Output:",
    output.shape
)          # [2, 4, 8]

print(
    "Weights:",
    weights.shape
)          # [2, 4, 4]

print(
    "\n第一个样本 Attention:"
)

# 重点观察：上三角应接近 0（被 Mask 掉的未来）
print(weights[0])
```

---

## 十一、现在这个模型已经很像 GPT 里的 Attention 了

输入：

```
[Batch, Sequence, Embedding]
```

例如：

```
[2, 4, 8]
```

输出：

```
[2, 4, 8]
```

Attention：

```
[2, 4, 4]
```

关键变化就是：

未来位置全部为 0

所以：

```
普通 Self-Attention
+
Causal Mask
=
GPT-style Self-Attention
```

当然真正 GPT 还会有 Multi-Head、Residual、LayerNorm 等。

---

## 十二、Causal Mask 和 Padding Mask 是一回事吗？

不是。

这是今天非常容易混淆的一点。

Day4 我们学过：

**Padding Mask**

例如：

```
我 喜欢 量化 PAD PAD
```

Mask：

```
1 1 1 0 0
```

它解决：

不要关注无意义的 PAD。

而今天的：

**Causal Mask**

解决：

不要偷看未来。

所以：

Padding Mask

和：

Causal Mask

解决的问题不同。

---

## 十三、一个真实 Batch 可能两个 Mask 都有

例如：

样本1：

```
我 喜欢 AI PAD PAD
```

样本2：

```
我 喜欢 学习 量化 投资
```

样本1：

Padding Mask：

```
1 1 1 0 0
```

Causal Mask：

```
✓ ✗ ✗ ✗ ✗
✓ ✓ ✗ ✗ ✗
✓ ✓ ✓ ✗ ✗
✓ ✓ ✓ ✓ ✗
✓ ✓ ✓ ✓ ✓
```

真正模型可能需要：

```
Causal Mask
+
Padding Mask
```

共同限制 Attention。

---

## 十四、为什么 GPT 训练效率还很高？

你可能会产生一个疑问：

既然 GPT：

- 第1个 Token 看1个
- 第2个 Token 看2个
- 第3个 Token 看3个

是不是必须：

一个 Token 一个 Token 训练？

并不是。

这是 Transformer 极其重要的优势。

训练时，可以把整句话：

> 我 喜欢 学习 人工智能

一次性输入 GPU。

通过：

Mask

让每个位置只能看到应该看到的位置。

也就是：

**一次矩阵运算**

同时完成多个预测任务。

---

## 十五、这就是 Transformer 相比 RNN 的巨大优势

RNN：

```
我
↓
喜欢
↓
学习
↓
AI
```

必须：

一步一步算

很难并行。

Transformer：

```
我 喜欢 学习 AI
```

可以同时算：

所有 Token

然后靠：

Causal Mask

维护因果关系。

所以：

> Transformer 最大优势之一，就是训练阶段可以高度并行。

这也是大模型能够在巨大数据集上训练的重要基础。

---

## 十六、训练和推理有一个巨大区别

这也是今天极其重要的一点。

### 训练时

整句话已经知道：

> 我 喜欢 学习 人工智能

所以可以一次输入：

> 我 喜欢 学习 人工智能

然后 Mask。

---

### 推理时

比如你输入：

> 我喜欢

模型只能预测：

`学习`

然后把学习加进去：

> 我喜欢学习

再预测：

`人工智能`

然后：

> 我喜欢学习人工智能

继续。

所以推理是：

**自回归 Autoregressive**

一个 Token 一个 Token 生成。

---

## 十七、GPT 的生成过程

例如输入：

> 人工智能未来会

第一轮：

```
人工智能未来会
↓
Transformer
↓
改变
```

第二轮：

```
人工智能未来会改变
↓
Transformer
↓
很多
```

拼接：

> 人工智能未来会改变很多

第三轮：

```
↓
行业
```

最后：

> 人工智能未来会改变很多行业

这就是：

**Autoregressive Generation**

---

## 十八、GPT 的训练目标到底是什么？

例如：

> 我 喜欢 学习 人工智能

输入可以理解为：

```
X:
我 喜欢 学习

目标：
Y:
喜欢 学习 人工智能
```

也就是整体向右错一位：

| 输入 | 目标 |
|------|------|
| 我 | 喜欢 |
| 喜欢 | 学习 |
| 学习 | 人工智能 |

模型一次计算所有位置。

---

## 十九、今天实践升级版：做一个“下一 Token 训练样本”

创建：`day6_next_token_dataset.py`

```python
# ============================================================
# Day6 实验3：构造「预测下一个 Token」训练样本
# 核心：整体向右错一位
#   输入 X = tokens[:-1]
#   目标 Y = tokens[1:]
# ============================================================

tokens = [
    "我",
    "喜欢",
    "学习",
    "人工智能",
    "和",
    "量化"
]

# 去掉最后一个：作为模型输入
X = tokens[:-1]
# 去掉第一个：作为预测目标
Y = tokens[1:]

print("输入:")
print(X)
# ['我', '喜欢', '学习', '人工智能', '和']

print("\n目标:")
print(Y)
# ['喜欢', '学习', '人工智能', '和', '量化']

print("\n训练样本:")

# 一一对应：看到前面，预测下一个
for x, y in zip(X, Y):
    print(
        f"{x} -> {y}"
    )
# 我 -> 喜欢
# 喜欢 -> 学习
# ...
#
# 注意：真正 Transformer 在预测「学习」时，
# 实际利用的是上下文「我 喜欢」，不是孤立的「喜欢」
```

输出：

```
我 -> 喜欢
喜欢 -> 学习
学习 -> 人工智能
人工智能 -> 和
和 -> 量化
```

但要注意：

真正 Transformer 不是简单：

```
喜欢 → 学习
```

而是在位置2实际上利用上下文：

```
我 喜欢
↓
预测 学习
```

---

## 二十、把 Tokenizer、Embedding、Mask 串起来

现在我们已经可以画一个越来越完整的 GPT：

```
"我喜欢学习AI"

        ↓

Tokenizer

        ↓

[101, 235, 876, 998]

        ↓

Embedding

        ↓

Token Vectors

        ↓

Q K V

        ↓

QKᵀ

        ↓

Causal Mask

        ↓

Softmax

        ↓

Attention

        ↓

Context Vector
```

后面再加入：

- Multi-Head
- Feed Forward
- Residual
- LayerNorm

就越来越像真正 Transformer Block。

---

## 二十一、为什么这对量化 Agent 有关系？

未来我们很可能让 LLM 读取：

> 公司预计2026年度净利润同比增长100%，主要由于主营业务需求增长。

然后模型一个 Token 一个 Token 生成：

```
事件类型：业绩预增
情绪：正面
置信度：0.92
```

例如输出 JSON：

```json
{
  "event": "业绩预增",
  "sentiment": "positive",
  "confidence": 0.92
}
```

模型生成这个 JSON 的底层过程，本质仍然是：

```
预测 {
↓
预测 "
↓
预测 event
↓
预测 "
...
```

逐 Token 生成。

所以以后我们调 API 时看到：

- `max_tokens`
- `temperature`
- `top_p`

其实都直接作用于这个：

**下一个 Token 生成过程**

---

## 二十二、这里引出一个非常重要的问题：模型怎么选下一个 Token？

假设模型算出来：

| Token | 概率 |
|-------|------|
| 上涨 | 0.40 |
| 增长 | 0.30 |
| 下跌 | 0.10 |
| 下降 | 0.08 |
| 其他 | ... |

到底选哪个？

最简单：

`argmax`

选：

上涨

但这样每次结果都完全一样。

后面我们会学习：

- Temperature
- Top-K Sampling
- Top-P Sampling

这就是为什么：

`temperature = 0`

通常更确定。

而：

`temperature = 1`

更有随机性。

这对 Agent 尤其重要。

量化 Agent 通常希望：

- 低随机性
- 结构化
- 可复现

而写文章可能希望：

稍高随机性

---

## 二十三、Causal Mask 会带来一个计算问题

Attention Matrix：

```
Sequence Length × Sequence Length
```

如果：

`Seq = 128`

就是：

`128 × 128`

如果：

`Seq = 10000`

就是：

```
10000 × 10000 = 1亿
```

所以 Attention 的经典复杂度近似：

**O(n²)**

这就是为什么：

Context Window

越长，计算和显存压力通常越大。

以后我们会接触：

- FlashAttention
- Sparse Attention
- KV Cache

但现在先知道这个问题即可。

---

## 二十四、今天作业

1. 为什么普通 Self-Attention 不适合直接用于 GPT 的下一个 Token 预测？

2. Causal Mask 做了什么？

3. 为什么被 Mask 的位置设置成 -inf？

4. Padding Mask 与 Causal Mask 有什么区别？

5. Transformer 训练时为什么可以一次计算完整序列，而 RNN 通常需要顺序计算？

6. GPT 为什么叫：Autoregressive Model

7. 假设：`Seq Length = 512`，单头 Attention Score Matrix 有多少个元素？

---

## 二十五、作业参考答案

### 第1题

普通 Self-Attention 可以：

看到未来 Token

例如预测：

`学习`

时直接看到：

`学习`

导致信息泄漏。

所以 GPT 必须禁止访问未来位置。

---

### 第2题

Causal Mask 将：

当前位置之后的 Attention Score

屏蔽掉。

形成：

下三角结构

保证：

当前位置

只能依赖自己和过去

### 第3题

因为：

```
softmax(-∞) = 0
```

因此被 Mask 的 Token：

```
Attention Weight = 0
```

彻底不参与信息聚合。

---

### 第4题

**Padding Mask：**

屏蔽 PAD

解决不同序列长度。

**Causal Mask：**

屏蔽未来

保证自回归预测没有信息泄漏。

---

### 第5题

Transformer 可以对整个序列进行：

矩阵并行计算

然后使用 Causal Mask 保证因果约束。

RNN 则需要：

```
h1 → h2 → h3 → h4
```

后一个状态依赖前一个状态，因此难以完全并行。

---

### 第6题

因为模型不断：

根据之前生成的 Token

预测下一个 Token

然后把新 Token 加回输入继续预测。

即：

```
过去
↓
预测未来
↓
未来变成新的过去
↓
继续预测
```

这叫自回归。

---

### 第7题

Attention Matrix：

```
512 × 512
```

所以：

`262144`

个元素。

如果再乘：

```
Batch × Head数量
```

内存需求会进一步增加。

---

## 二十六、今天一定要完成的三个实验

你的目录建议：

```
AIQuantCourse/

day6/
├── day6_causal_mask.py
├── day6_causal_self_attention.py
└── day6_next_token_dataset.py
```

三个实验分别对应：

1. **实验1**：理解 Mask
2. **实验2**：写出 GPT Style Attention
3. **实验3**：理解 Next Token Prediction

其中最重要的是：

`day6_causal_self_attention.py`

建议你在 VSCode Debug 模式里单步跟：

- scores
- mask
- masked_scores
- weights

尤其观察：

`4 × 4`

矩阵每一步发生了什么。

---

## Day 6 最重要的一句话

> GPT 的核心训练任务是预测下一个 Token，而 Causal Mask 保证模型只能根据过去预测未来，不能偷看答案。

现在六天连起来：

```
文本
↓
Tokenizer             Day4
↓
Token ID
↓
Embedding             Day3
↓
Q / K / V
↓
Self-Attention        Day5
↓
Causal Mask           Day6
↓
上下文表示
↓
???
```

接下来这个 ??? 就是 Transformer 的另一个核心：

**Day 7：Multi-Head Attention + Transformer Block**

到 Day7，我们会第一次把前几天学的东西真正组装起来：

```
Embedding
↓
Multi-Head Attention
↓
Residual
↓
LayerNorm
↓
Feed Forward
↓
Residual
↓
LayerNorm
```

最终亲手写出我们的第一个：

```python
class TransformerBlock(nn.Module):
```

那时候你会发现，Transformer 已经不再是一个神秘的“大模型名词”，而就是我们这几天一层一层搭出来的代码。
