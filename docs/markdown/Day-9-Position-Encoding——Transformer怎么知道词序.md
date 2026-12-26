# Day 9：Position Encoding / Position Embedding——Transformer 怎么知道词序？

Day8 我们已经把 GPT 的推理过程串起来了：

```text
Prompt
↓
Tokenizer
↓
Token IDs
↓
Embedding
↓
Transformer Blocks
↓
LM Head
↓
Logits
↓
Next Token
↓
Autoregressive Generation
```

但是这里还藏着一个非常关键的问题：

> Self-Attention 本身知道 Token 的先后顺序吗？

答案是：

**不知道。**

所以今天要补上 Transformer 的另一个核心拼图：

**位置信息 Position Information**

今天我们重点学习两种经典方法：

1. **Positional Encoding** —— 固定位置编码
2. **Position Embedding** —— 可学习位置向量

并亲手实现 GPT 风格的 Position Embedding。

---

## 一、为什么 Transformer 必须知道位置？

考虑两句话：

> 我 喜欢 你

和：

> 你 喜欢 我

它们拥有完全相同的 Token：

- 我
- 喜欢
- 你

但意思明显不同。

再比如：

> 公司收购竞争对手

和：

> 竞争对手收购公司

主体和客体完全反过来了。

所以模型不仅要知道：

有哪些 Token

还必须知道：

Token 出现在什么位置

---

## 二、RNN 为什么没有这个问题？

以前的 RNN/LSTM 天然按照顺序处理：

```text
我
↓
喜欢
↓
人工智能
↓
和
↓
量化
```

第 3 个状态依赖：

第2个状态

第2个状态又依赖：

第1个状态

所以：

顺序天然存在于计算过程里。

---

## 三、Transformer 不一样

Transformer 最大的优势之一就是：

```text
Token1 ─┐
Token2 ─┤
Token3 ─┼→ 并行计算
Token4 ─┤
Token5 ─┘
```

Self-Attention 可以一次处理整个序列。

这是优势。

但也产生一个问题：

如果不额外加入位置信息，模型没有天然的序列位置概念。

---

## 四、从数学上看看为什么

假设三个 Token 的 Embedding：

```text
我      → A
喜欢    → B
量化    → C
```

输入：

```text
[A, B, C]
```

如果交换：

```text
[C, B, A]
```

Self-Attention 仍然只是基于这些向量计算：

```text
Q = XWq
K = XWk
V = XWv
```

然后：

```text
Attention(Q,K,V)
```

它能建立 Token 间关系，但如果没有额外的位置表示，没有一个输入特征直接告诉它“A 是第1位、C 是第3位”。

所以我们必须主动加入：

**Position Information**

---

## 五、最直觉的方法：直接给位置编号

比如：

| Token | Position |
|-------|----------|
| 我 | 0 |
| 喜欢 | 1 |
| 人工智能 | 2 |

那么：

```text
Token Embedding + Position
```

是不是就行？

例如：

```text
我：
Token Embedding = [0.2, 0.7, 0.3]
Position = 0
```

但直接把：

0 / 1 / 2 / 3 / ...

作为一个普通数值并不是理想方案。

因为位置也需要与 Embedding Dimension 匹配，并且需要一种模型容易利用的表示。

所以我们把：

Position

也变成一个向量。

---

## 六、Position Embedding

假设：

```text
Embedding Dim = 4
```

Token Embedding：

```text
我 = [0.2, 0.5, -0.1, 0.8]
```

第0位置：

```text
Position 0 = [0.1, 0.3, 0.2, -0.2]
```

两者相加：

```text
最终输入 =

[0.2, 0.5, -0.1, 0.8]
+
[0.1, 0.3,  0.2, -0.2]
=
[0.3, 0.8,  0.1,  0.6]
```

于是这个向量同时包含：

- “我是谁”
- “我在哪里”

的信息。

---

## 七、GPT 输入其实可以这样理解

以前我们画：

```text
Token ID
↓
Token Embedding
↓
Transformer
```

现在应该升级成：

```text
                    Token IDs
                       │
            ┌──────────┴──────────┐
            ↓                     ↓
      Token Embedding       Position Embedding
            │                     │
            └──────────┬──────────┘
                       ↓
                       +
                       ↓
                Transformer
```

公式非常简单：

```text
X = E_token + E_position
```

其中：

- `E_token` = Token Embedding
- `E_position` = Position Embedding

---

## 八、为什么可以直接相加？

这个问题值得理解。

假设：

```text
Token Embedding Shape = [T, C]
Position Embedding Shape = [T, C]
```

两个 Shape 完全相同：

```text
Token:    [Sequence, Embedding]
Position: [Sequence, Embedding]
```

所以可以：

```python
x = token_embedding + position_embedding
```

结果仍然：

```text
[T, C]
```

这样不会增加 Transformer 后续的输入维度。

---

## 九、今天第一个实践：手写 Position Embedding

创建：`day9_position_embedding.py`

```python
# ============================================================
# Day9 实验1：手写 Position Embedding
# 核心：X = Token Embedding + Position Embedding
# ============================================================

import torch
import torch.nn as nn


torch.manual_seed(42)


# -------------------------
# 参数
# -------------------------

vocab_size = 100      # 词表大小
max_seq_len = 16      # 最大支持位置：0 ~ 15
embed_dim = 8         # 每个向量 8 维


# -------------------------
# Token Embedding：这个 Token 是什么
# Shape: [vocab_size, embed_dim] = [100, 8]
# -------------------------

token_embedding = nn.Embedding(
    vocab_size,
    embed_dim
)


# -------------------------
# Position Embedding：这个 Token 在哪里
# Shape: [max_seq_len, embed_dim] = [16, 8]
# -------------------------

position_embedding = nn.Embedding(
    max_seq_len,
    embed_dim
)


# -------------------------
# 模拟一句话的 Token IDs
# -------------------------

token_ids = torch.tensor([
    10,
    20,
    30,
    40
])


# -------------------------
# Token Embedding 查表
# 输入 [4] → 输出 [4, 8]
# -------------------------

token_vectors = token_embedding(
    token_ids
)


# -------------------------
# Position IDs：0, 1, 2, 3
# -------------------------

position_ids = torch.arange(
    len(token_ids)
)


# -------------------------
# Position Embedding 查表
# 输入 [4] → 输出 [4, 8]
# -------------------------

position_vectors = position_embedding(
    position_ids
)


# -------------------------
# 相加：语义 + 位置
# Shape 仍然是 [4, 8]
# -------------------------

x = (
    token_vectors
    +
    position_vectors
)


print("Token IDs:")
print(token_ids)

print("\nPosition IDs:")
print(position_ids)

print("\nToken Embedding Shape:")
print(token_vectors.shape)

print("\nPosition Embedding Shape:")
print(position_vectors.shape)

print("\nFinal Input Shape:")
print(x.shape)
```

运行：

```bash
python day9_position_embedding.py
```

你应该看到：

```text
Token IDs:
tensor([10, 20, 30, 40])

Position IDs:
tensor([0, 1, 2, 3])

Token Embedding Shape:
torch.Size([4, 8])

Position Embedding Shape:
torch.Size([4, 8])

Final Input Shape:
torch.Size([4, 8])
```

注意：

加入位置以后 Shape 完全没有改变。

---

## 十、Position Embedding 也是参数吗？

是。

这一点特别重要。

我们写：

```python
position_embedding = nn.Embedding(
    max_seq_len,
    embed_dim
)
```

这和 Day3：

```python
token_embedding = nn.Embedding(
    vocab_size,
    embed_dim
)
```

本质一样。

所以：

- Token Embedding 是可以训练的
- Position Embedding 也可以训练

训练：

```text
Forward
↓
Loss
↓
Backward
↓
Optimizer
```

时，两者都会被更新。

---

## 十一、计算 Position Embedding 参数量

假设：

```text
max_seq_len = 1024
embed_dim = 768
```

那么：

```text
Position Embedding 参数量
=
1024 × 768
=
786432
```

大约：

78.6 万个参数。

而 Token Embedding 假设：

```text
vocab_size = 50000
```

那么：

```text
50000 × 768 = 38,400,000
```

也就是：

3840 万参数。

因此通常 Token Embedding 的参数量远大于这种位置 Embedding。

---

## 十二、Batch 情况怎么办？

真实模型输入不是：

`[T]`

而通常是：

`[B, T]`

例如：

```python
token_ids = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])
```

Shape：

```text
[2, 4]
```

其中：

- B = 2
- T = 4

我们只需要：

```python
position_ids = torch.arange(4)
```

得到：

```text
[0, 1, 2, 3]
```

Position Embedding：

`[4, 8]`

Token Embedding：

`[2, 4, 8]`

PyTorch 会通过 broadcasting：

```text
[2, 4, 8]
+
   [4, 8]
=
[2, 4, 8]
```

---

## 十三、今日第二个实践：Batch Position Embedding

创建：`day9_batch_position.py`

```python
# ============================================================
# Day9 实验2：Batch 下的 Position Embedding
# 重点：Position 只有 [T, C]，靠 Broadcasting 加到 [B, T, C]
# ============================================================

import torch
import torch.nn as nn


torch.manual_seed(42)


vocab_size = 100
max_seq_len = 16
embed_dim = 8


token_embedding = nn.Embedding(
    vocab_size,
    embed_dim
)

position_embedding = nn.Embedding(
    max_seq_len,
    embed_dim
)


# 2 句话，每句 4 个 Token
token_ids = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])


B, T = token_ids.shape


# Token Embedding: [2, 4] → [2, 4, 8]
token_vectors = token_embedding(
    token_ids
)


# 两句话共享同一套位置：0,1,2,3
position_ids = torch.arange(
    T
)


# Position Embedding: [4] → [4, 8]
position_vectors = position_embedding(
    position_ids
)


# Broadcasting:
# [2, 4, 8] + [4, 8] = [2, 4, 8]
x = (
    token_vectors
    +
    position_vectors
)


print("Token IDs:", token_ids.shape)
print("Token Embedding:", token_vectors.shape)
print("Position IDs:", position_ids.shape)
print("Position Embedding:", position_vectors.shape)
print("Final X:", x.shape)
```

结果：

```text
Token IDs: [2, 4]
Token Embedding: [2, 4, 8]
Position IDs: [4]
Position Embedding: [4, 8]
Final X: [2, 4, 8]
```

这个 Shape 非常重要。

---

## 十四、现在把 Day3 和 Day9 区分清楚

Day3：

**Token Embedding**

解决：

这个 Token 是什么？

例如：

股票

和：

基金

应该具有不同表示。

Day9：

**Position Embedding**

解决：

这个 Token 在哪里？

例如：

股票

出现在：

Position 3

还是：

Position 20

不同。

所以可以记：

```text
Token Embedding = What
Position Embedding = Where
```

最后：

```text
What + Where
↓
Transformer Input
```

---

## 十五、那什么是 Positional Encoding？

这里开始讲今天第二个重要概念。

除了：

Learned Position Embedding

还可以不用训练参数。

原始 Transformer 使用了一种：

**Sinusoidal Positional Encoding**

也就是：

正弦 / 余弦位置编码

核心思想：

使用数学函数直接根据 Position 计算一个固定向量。

而不是：

`nn.Embedding`

训练出来。

---

## 十六、为什么想到使用 sin/cos？

我们希望不同位置：

Position 0 / 1 / 2 / ...

都有不同表示。

而且希望模型能够捕捉：

相对位置

例如：

Token A 距离 Token B 有 3 个位置

Sin/Cos 函数天然具有周期和连续变化结构，因此经典 Transformer 使用不同频率的正弦/余弦波来编码位置。

---

## 十七、经典 Positional Encoding 公式

经典 Transformer 使用：

```text
PE(pos, 2i)     = sin( pos / 10000^(2i/d) )
PE(pos, 2i + 1) = cos( pos / 10000^(2i/d) )
```

今天不要求背公式。

只需要理解：

```text
Position
↓
多个不同频率的 Sin/Cos
↓
生成一个向量
```

例如：

```text
Position 0 → [0, 1, 0, 1, ...]
Position 1 → [0.84, 0.54, 0.01, 0.99, ...]
Position 2 → [0.91, -0.42, 0.02, 0.99, ...]
```

不同 Position 会得到不同向量。

---

## 十八、手写 Sinusoidal Positional Encoding

创建：`day9_sinusoidal_position.py`

```python
# ============================================================
# Day9 实验3：手写 Sinusoidal Positional Encoding
# 特点：不用 nn.Embedding，用 sin/cos 公式直接生成固定位置向量
# ============================================================

import torch
import math


def positional_encoding(
    max_seq_len,
    embed_dim
):
    # pe Shape: [max_seq_len, embed_dim]
    pe = torch.zeros(
        max_seq_len,
        embed_dim
    )

    # position: [0], [1], [2], ... → Shape [max_seq_len, 1]
    position = torch.arange(
        max_seq_len
    ).unsqueeze(1)

    # 不同维度使用不同频率
    div_term = torch.exp(
        torch.arange(
            0,
            embed_dim,
            2
        )
        *
        (
            -math.log(10000.0)
            /
            embed_dim
        )
    )

    # 偶数维用 sin，奇数维用 cos
    pe[:, 0::2] = torch.sin(
        position * div_term
    )

    pe[:, 1::2] = torch.cos(
        position * div_term
    )

    return pe


pe = positional_encoding(
    max_seq_len=10,
    embed_dim=8
)


print("Shape:", pe.shape)

print("\nPosition 0:")
print(pe[0])

print("\nPosition 1:")
print(pe[1])

print("\nPosition 2:")
print(pe[2])
```

你会看到：

```text
Shape: [10, 8]
```

每个 Position 都拥有 8 维位置向量。

---

## 十九、今天做一个可视化实验

这个实验非常值得做。

创建：`day9_position_visualization.py`

```python
# ============================================================
# Day9 实验4：可视化 Sinusoidal Positional Encoding
# 横轴：Embedding Dimension
# 纵轴：Position
# ============================================================

import torch
import math
import matplotlib.pyplot as plt


def positional_encoding(
    max_seq_len,
    embed_dim
):

    pe = torch.zeros(
        max_seq_len,
        embed_dim
    )

    position = torch.arange(
        max_seq_len
    ).unsqueeze(1)

    div_term = torch.exp(
        torch.arange(
            0,
            embed_dim,
            2
        )
        *
        (
            -math.log(10000.0)
            /
            embed_dim
        )
    )

    pe[:, 0::2] = torch.sin(
        position * div_term
    )

    pe[:, 1::2] = torch.cos(
        position * div_term
    )

    return pe


pe = positional_encoding(
    100,
    32
)


plt.imshow(
    pe.numpy(),
    aspect="auto"
)

plt.xlabel("Embedding Dimension")
plt.ylabel("Position")
plt.title("Sinusoidal Positional Encoding")
plt.colorbar()
plt.show()
```

你会看到一张很漂亮的规律图。

它非常直观地展示：

不同 Position + 不同 Embedding Dimension

拥有不同周期模式。

---

## 二十、两种方法到底有什么区别？

| | Sinusoidal Encoding | Learned Position Embedding |
|--|---------------------|----------------------------|
| 是否训练 | ❌ | ✅ |
| 参数 | 0 | 有 |
| 生成方式 | Sin/Cos 公式 | nn.Embedding |
| 是否固定 | 是 | 否 |
| 是否受训练影响 | 否 | 是 |
| 经典代表 | 原始 Transformer | GPT-2 等 |

注意：

现代 LLM 的位置处理已经发展出了更多方案，例如：

- RoPE
- ALiBi
- Relative Position

尤其 RoPE，你以后看现代 LLM 架构时会经常遇到。

但今天不展开。

我们先真正掌握 Absolute Position Embedding，后面再专门讲现代位置编码。

---

## 二十一、为什么 Position Embedding 有最大长度？

假设：

```python
position_embedding = nn.Embedding(
    1024,
    768
)
```

那么只有：

Position 0 ... Position 1023

如果输入：

Position 1024

就不存在对应 Embedding。

所以这种 Learned Absolute Position Embedding 天然受到：

`max_seq_len`

限制。

这也是位置表示和 Context Length 之间存在联系的原因之一。

当然现代 LLM 的长上下文问题远比这复杂，我们后面再展开。

前面已经解决了：

```text
Token Embedding = 这个 Token 是什么
Position Embedding = 这个 Token 在哪里
```

并学习了两种经典方案：

1. Learned Position Embedding
2. Sinusoidal Positional Encoding

下面把它真正接入我们前面的 Transformer。

---

## 二十二、Position Embedding 和 Context Window 是一回事吗？

不是，但有联系。

假设：

```python
position_embedding = nn.Embedding(
    1024,
    768
)
```

它只有 0 ~ 1023，共 1024 个位置向量。

所以这种模型至少从位置 Embedding 本身来说：

最大支持位置 = 1024

但是：

Context Window 并不单纯由 Position Embedding 决定。

真正的大模型上下文长度还涉及：

- 位置编码方案
- Attention 计算
- 训练时最大序列长度
- 显存
- KV Cache
- 模型架构
- 推理实现

所以不能简单认为：

Position Embedding 数量 = 模型所有意义上的 Context Window

不过对于早期使用 Learned Absolute Position Embedding 的模型，两者关系确实非常直接。

---

## 二十三、为什么长上下文这么难？

假设：

```text
Sequence Length = 1,000
```

Attention Matrix：

```text
1000 × 1000 = 1,000,000
```

如果：

```text
Sequence Length = 10,000
```

变成：

```text
10000 × 10000 = 100,000,000
```

所以经典 Attention 的序列长度扩大 10 倍，Attention score 元素数量会扩大约：

100 倍

这就是我们 Day6 提到的经典 Attention：

```text
O(n²)
```

问题。

因此长上下文并不是简单：

```text
max_seq_len = 1000000
```

就解决了。

---

## 二十四、把 Day3 + Day9 真正组合起来

现在正式写一个：

GPT Input Embedding

创建：`day9_gpt_embedding.py`

```python
# ============================================================
# Day9 实验5：GPTEmbedding
# Token Embedding + Position Embedding → Transformer 输入
# ============================================================

import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embed_dim
    ):
        super().__init__()

        # Token 是什么
        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        # Token 在哪里
        self.position_embedding = nn.Embedding(
            max_seq_len,
            embed_dim
        )


    def forward(self, token_ids):

        # token_ids: [Batch, Sequence]
        B, T = token_ids.shape

        # ---------------------
        # Token Embedding
        # [B, T] → [B, T, C]
        # ---------------------

        token_vectors = self.token_embedding(
            token_ids
        )

        # ---------------------
        # Position IDs: 0, 1, ..., T-1
        # ---------------------

        position_ids = torch.arange(
            T,
            device=token_ids.device
        )

        # ---------------------
        # Position Embedding
        # [T] → [T, C]
        # ---------------------

        position_vectors = (
            self.position_embedding(
                position_ids
            )
        )

        # ---------------------
        # 相加（Broadcasting）
        # [B, T, C] + [T, C] = [B, T, C]
        # ---------------------

        x = (
            token_vectors
            +
            position_vectors
        )

        return x


# --------------------
# 测试
# --------------------

torch.manual_seed(42)

embedding = GPTEmbedding(
    vocab_size=10000,
    max_seq_len=128,
    embed_dim=64
)

token_ids = torch.randint(
    0,
    10000,
    (2, 16)
)

x = embedding(
    token_ids
)

print("Token IDs:", token_ids.shape)
print("Transformer Input:", x.shape)
```

输出：

```text
Token IDs: torch.Size([2, 16])
Transformer Input: torch.Size([2, 16, 64])
```

---

## 二十五、这一段代码非常重要

你现在已经开始接近真正 GPT 的模型代码了。

以前：

Token IDs 是 `[B, T]`

比如：

`[32, 128]`

经过：

GPTEmbedding

变成：

`[B, T, C]`

例如：

`[32, 128, 768]`

这才是 Transformer 真正接收的数据。

所以可以记：

```text
Token IDs
[B, T]
↓
Token Embedding + Position Embedding
↓
Hidden States
[B, T, C]
```

这里：

- B = Batch
- T = Sequence / Time
- C = Channel / Embedding Dimension

以后看 GPT 源码时，经常会看到：

`B, T, C`

现在你应该知道分别是什么了。

---

## 二十六、真正接到 Day7 Transformer Block

我们 Day7 已经写过：

`TransformerBlock`

它接收：

`[B, T, C]`

今天的：

`GPTEmbedding`

正好输出：

`[B, T, C]`

所以：

```python
x = embedding(token_ids)
x = transformer_block(x)
```

就接上了。

整体：

```text
Token IDs
[B, T]
   ↓
GPTEmbedding
   ↓
[B, T, C]
   ↓
TransformerBlock
   ↓
[B, T, C]
```

---

## 二十七、今日实践升级版：做一个 GPT Backbone

我们暂时不做完整 MiniGPT。

因为那是 Day16。

今天只把已经学过的组件组起来。

创建：`day9_gpt_backbone.py`

假设你把 Day7 的 TransformerBlock 放在：

`transformer.py`

那么：

```python
# ============================================================
# Day9 升级版：GPT Backbone
# Embedding + 多层 TransformerBlock + Final LayerNorm
# 注意：还没有 LM Head，所以还不是完整 GPT
# ============================================================

import torch
import torch.nn as nn

from transformer import TransformerBlock


class GPTBackbone(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embed_dim,
        num_heads,
        ff_dim,
        num_layers
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embed_dim
        )

        # 堆叠多层 Transformer Block
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim,
                num_heads,
                ff_dim
            )
            for _ in range(
                num_layers
            )
        ])

        self.final_norm = nn.LayerNorm(
            embed_dim
        )


    def forward(self, token_ids):

        B, T = token_ids.shape

        positions = torch.arange(
            T,
            device=token_ids.device
        )

        token_vectors = (
            self.token_embedding(
                token_ids
            )
        )

        position_vectors = (
            self.position_embedding(
                positions
            )
        )

        # What + Where
        x = (
            token_vectors
            +
            position_vectors
        )

        for block in self.blocks:

            x = block(x)

        x = self.final_norm(x)

        return x


# --------------------
# 测试
# --------------------

model = GPTBackbone(
    vocab_size=10000,
    max_seq_len=128,
    embed_dim=64,
    num_heads=4,
    ff_dim=256,
    num_layers=4
)

token_ids = torch.randint(
    0,
    10000,
    (2, 16)
)

output = model(
    token_ids
)

print("Input:", token_ids.shape)
print("Output:", output.shape)
```

应该：

```text
Input: [2, 16]
Output: [2, 16, 64]
```

---

## 二十八、为什么这还不是 GPT？

这是一个很好的检查题。

我们现在已经有：

- Token Embedding
- Position Embedding
- Transformer Blocks
- Final LayerNorm

但最后输出：

`[2, 16, 64]`

64 是：

Hidden Dimension

而真正语言模型需要：

Vocabulary Dimension

假设：

Vocabulary Size = 10000

我们最终应该得到：

`[2, 16, 10000]`

怎么变？

需要：

**LM Head**

即：

```python
nn.Linear(
    embed_dim,
    vocab_size
)
```

变成：

```text
[B, T, C]
↓
LM Head
↓
[B, T, Vocab]
```

得到：

Logits

但是：

今天先停在这里。

因为 Day10 就是：

Logits + Softmax + Cross Entropy + Loss

到时候我们再把：

```text
GPT Backbone
↓
LM Head
↓
Logits
↓
Loss
```

完整接起来。

这样课程不会再提前抢后面的内容。

---

## 二十九、做一个非常有意思的思想实验

假设：

句子A：

> 我 喜欢 量化

句子B：

> 量化 喜欢 我

它们 Token 完全一样，只是顺序不同。

如果只有 Token Embedding：

```text
我     → Vector A
喜欢   → Vector B
量化   → Vector C
```

两个句子只是排列顺序不同。

加入 Position Embedding：

句子A：

```text
我   = A + P0
喜欢 = B + P1
量化 = C + P2
```

句子B：

```text
量化 = C + P0
喜欢 = B + P1
我   = A + P2
```

注意：

同一个「我」在两句话中的最终输入已经不同：

```text
A + P0
vs
A + P2
```

所以 Transformer 能知道：

“我”出现在不同位置。

---

## 三十、但是位置编码并不等于理解语序

这是一个容易过度理解的地方。

Position Embedding 只是提供：

位置信息

真正理解：

- 谁收购谁
- 谁增长
- 谁下降
- 哪个词修饰哪个词

仍然依赖：

- Position Information
- Attention
- 大量训练数据
- 模型参数学习

所以不是：

加了 Position Embedding = 自动理解语言

而是：

> Position Information 给 Transformer 提供了学习语序所需要的重要信号。

---

## 三十一、现代 LLM 为什么经常使用 RoPE？

今天只建立概念，不深入公式。

RoPE：

**Rotary Position Embedding**

和简单的：

`TokenEmbedding + PositionEmbedding`

思路有所不同。

它会把位置信息更直接地融入：

Q / K

的表示/旋转中。

这样 Attention 在比较 Q 和 K 的时候，就能自然包含相对位置信息。

现代 LLM 中经常可以看到 RoPE 或其变体。

所以你的知识结构应该是：

```text
Position Information
│
├── Sinusoidal Encoding
│
├── Learned Absolute Position Embedding
│
├── Relative Position
│
├── RoPE
│
└── ALiBi
```

今天真正要求掌握：

前两个

RoPE 后面再深入。

---

## 三十二、Position 为什么对量化文本特别重要？

来看两个句子。

**A**

> 公司预计净利润同比增长30%，但现金流下降20%。

**B**

> 公司预计现金流增长30%，但净利润下降20%。

词非常相似：

公司 / 预计 / 净利润 / 现金流 / 增长 / 下降 / 30% / 20%

但意义完全不同。

模型必须理解：

增长30% 修饰的是谁。

以及：

下降20% 修饰的是谁。

这就依赖：

Token语义 + 位置 + Attention关系

如果未来我们构建公告事件因子，模型必须区分：

净利润增长

和：

净利润下降

更要区分：

收入增长，但利润下降

这种复杂关系。

---

## 三十三、未来 Quant AI 中的位置

例如公告：

> 受原材料价格上涨影响，公司营业收入同比增长20%，但归母净利润同比下降35%。

进入：

```text
Tokenizer
↓
Token Embedding
+
Position Information
↓
Transformer
↓
上下文理解
↓
结构化抽取
```

最后：

```json
{
    "revenue_growth": 0.20,
    "profit_growth": -0.35,
    "event": "profit_decline",
    "sentiment": "negative"
}
```

如果模型搞错「增长」和「下降」分别对应谁，那么整个 AI 因子都会错。

所以 Position Information 对金融 NLP 同样非常重要。

---

## 三十四、今天作业

### 理论题 1

为什么 Transformer 需要额外的位置编码，而 RNN 通常不需要？

### 理论题 2

Token Embedding 和 Position Embedding 分别解决什么问题？

### 理论题 3

为什么两者可以直接相加？

### 理论题 4

`nn.Embedding(2048, 768)` 如果用作 Position Embedding，代表什么？有多少参数？

### 理论题 5

Sinusoidal Positional Encoding 和 Learned Position Embedding 最大区别是什么？

### 理论题 6

Position Embedding 和 Context Window 是完全相同的概念吗？

### 理论题 7

输入：

Batch = 32，Sequence = 128，Embedding = 768

Token Embedding 的 Shape 是多少？

Position Embedding 常见 Shape 是多少？

相加后 Shape 是多少？

### 理论题 8

为什么现代 LLM 还需要 RoPE 等更复杂的位置方案？

---

## 三十五、作业参考答案

### 1. 为什么 Transformer 需要位置编码？

RNN：

```text
Token1 → Token2 → Token3
```

天然按照顺序计算。

Transformer 的 Self-Attention 可以并行处理整个序列，本身没有 RNN 那种天然的顺序递归结构。

因此需要额外提供 Position Information。

### 2. Token Embedding 和 Position Embedding

可以记：

```text
Token Embedding = What
Position Embedding = Where
```

- Token Embedding：表示 Token 的基础语义身份
- Position Embedding：表示 Token 在序列中的位置

### 3. 为什么可以直接相加？

因为二者 Embedding Dimension 相同。

例如：

```text
Token Embedding: [B, T, C]
Position:        [T, C]
```

通过 Broadcasting：

```text
[B, T, C] + [T, C] = [B, T, C]
```

因此既加入位置信息，又不改变 Transformer 输入维度。

### 4. `nn.Embedding(2048, 768)`

表示：

- 最大位置数量：2048
- 每个位置：768 维向量

参数量：

```text
2048 × 768 = 1,572,864
```

即大约 157 万个参数。

### 5. 两者最大区别

Sinusoidal：

- 数学公式计算
- 固定
- 不可训练

Learned Position Embedding：

- nn.Embedding
- 参数由训练学习

所以核心区别：

一个是固定函数，一个是可学习参数。

### 6. Position Embedding = Context Window 吗？

不是。

Context Window 还受到：

- 位置方案
- Attention 机制
- 训练长度
- 模型架构
- 显存
- KV Cache
- 推理实现

等因素影响。

但是 Learned Absolute Position Embedding 的最大位置数量会直接构成一个重要长度约束。

### 7. Shape

```text
Token Embedding:     [32, 128, 768]
Position Embedding:  [128, 768]

Broadcasting:
[32, 128, 768] + [128, 768] = [32, 128, 768]
```

### 8. 为什么需要 RoPE 等方案？

简单 Absolute Position Embedding 虽然能告诉模型 Token 在第几个位置，但现代 LLM 还希望更好地表示：

- Token 之间的相对距离
- 长上下文
- 位置外推
- Attention 中的位置关系

因此发展出了 Relative Position / RoPE / ALiBi 等方法。

今天不用掌握它们的具体数学实现。

---

## 三十六、今日编程作业

今天至少真正运行三个程序：

```text
day9/
├── day9_position_embedding.py
├── day9_sinusoidal_position.py
└── day9_gpt_embedding.py
```

如果时间充足，再运行：

`day9_gpt_backbone.py`

### 编程题1

修改：

```python
max_seq_len = 16
```

为：

```python
max_seq_len = 4
```

然后尝试：

```python
position_ids = torch.arange(5)
```

看看会发生什么。

思考：为什么报错？

答案：

因为 Position Embedding 只有 0 / 1 / 2 / 3 四个位置。

你访问 4 已经越界。

### 编程题 2：Position Embedding 真的是可训练参数吗？

先打印：

```python
print(position_embedding.weight)
```

然后检查：

```python
for name, param in position_embedding.named_parameters():
    print(
        name,
        param.shape,
        param.requires_grad
    )
```

你应该看到类似：

```text
weight
torch.Size([16, 8])
True
```

其中 `True` 说明：

Position Embedding 的参数会参与梯度计算，可以通过 `loss.backward()` 和优化器进行训练。

这和 Day3 的 Token Embedding 本质完全一样。

以后训练 MiniGPT 时：

```text
Loss
 ↓
Backward
 ↓
┌──────────────────────────┐
│ Token Embedding          │
│ Position Embedding       │
│ Attention Wq/Wk/Wv       │
│ FFN                      │
│ LayerNorm                │
│ LM Head                  │
└──────────────────────────┘
 ↓
全部获得梯度
 ↓
optimizer.step()
 ↓
一起更新
```

### 编程题 3：证明“同一个 Token + 不同位置 = 不同输入”

创建：`day9_same_token_position.py`

```python
# ============================================================
# 同一个 Token ID，放在不同位置，最终输入不同
# ============================================================

import torch
import torch.nn as nn


torch.manual_seed(42)

vocab_size = 100
max_seq_len = 10
embed_dim = 4


token_embedding = nn.Embedding(
    vocab_size,
    embed_dim
)

position_embedding = nn.Embedding(
    max_seq_len,
    embed_dim
)


# 故意让三个位置都是同一个 Token
token_ids = torch.tensor([
    [10, 10, 10]
])


token_vectors = token_embedding(
    token_ids
)


position_ids = torch.arange(
    token_ids.shape[1]
)


position_vectors = position_embedding(
    position_ids
)


x = (
    token_vectors
    +
    position_vectors
)


print("Token Embedding:")
print(token_vectors)

print("\nPosition Embedding:")
print(position_vectors)

print("\nFinal Input:")
print(x)
```

重点观察：

三个 `Token ID = 10`，所以 Token Embedding 完全一样。

但是它们分别位于 Position 0 / 1 / 2，因此 Position Embedding 不同。

最终：

```text
Token10 + P0
Token10 + P1
Token10 + P2
```

得到三个不同向量。

这就是 Position Embedding 真正做的事情。

### 编程题 4：交换词序

再做一个特别直观的实验。

假设：

句子A：我 喜欢 量化

句子B：量化 喜欢 我

我们简单用：

- 我 = 10
- 喜欢 = 20
- 量化 = 30

代码：

```python
sentence_a = torch.tensor([
    [10, 20, 30]
])

sentence_b = torch.tensor([
    [30, 20, 10]
])


positions = torch.arange(3)


pos_vectors = position_embedding(
    positions
)


x_a = (
    token_embedding(sentence_a)
    +
    pos_vectors
)


x_b = (
    token_embedding(sentence_b)
    +
    pos_vectors
)


print("Sentence A:")
print(x_a)

print("\nSentence B:")
print(x_b)
```

你应该理解：

句子 A：

```text
我   + P0
喜欢 + P1
量化 + P2
```

句子 B：

```text
量化 + P0
喜欢 + P1
我   + P2
```

因此两个输入表示不同。

---

## 三十七、今日实践升级版最终任务

今天最值得保留下来的模块其实就是：

`class GPTEmbedding(nn.Module)`

我建议你最终整理成：

```python
import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embed_dim
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embed_dim
        )


    def forward(self, token_ids):

        B, T = token_ids.shape

        positions = torch.arange(
            T,
            device=token_ids.device
        )

        token_vectors = (
            self.token_embedding(
                token_ids
            )
        )

        position_vectors = (
            self.position_embedding(
                positions
            )
        )

        return (
            token_vectors
            +
            position_vectors
        )
```

以后 Day16 做 MiniGPT 时，这段代码几乎可以直接拿回来使用。

---

## 三十八、现在把 Day3～Day9 串起来

我们已经从文字走到了：

```text
                    原始文本
                       │
                       ↓
                   Tokenizer
                     Day4
                       │
                       ↓
                   Token IDs
                     [B,T]
                       │
              ┌────────┴────────┐
              ↓                 ↓
       Token Embedding    Position Embedding
            Day3               Day9
              │                 │
              └────────┬────────┘
                       ↓
                       +
                       ↓
                    [B,T,C]
                       │
                       ↓
               Transformer Block
                     Day7
                       │
              ┌────────┴────────┐
              ↓                 ↓
       Multi-Head Attention     FFN
              ↑
        Causal Mask
           Day5/6
                       │
                       ↓
              Transformer Block
                       ↓
                     ...
                       ↓
                    LM Head
                       ↓
                    Logits
                       ↓
                  Next Token
                     Day8
```

到这里，GPT 的前向推理结构已经基本看清楚了。

---

## 三十九、我们现在还缺什么？

这时候有一个特别关键的问题：

假设模型预测：

真实答案：上涨

模型输出：

| Token | Logit |
|-------|-------|
| 上涨 | 3.2 |
| 下跌 | 4.7 |
| 震荡 | 2.1 |

模型明显预测错了。

那么：

我们怎么用数学方法告诉模型：“你错了，而且错了多少”？

这就是：

```text
Logits
↓
Softmax
↓
Cross Entropy
↓
Loss
```

Loss 再：

```text
Loss
↓
Backward
↓
Gradient
↓
Optimizer
↓
修改模型参数
```

于是下一次模型预测：

| Token | Logit |
|-------|-------|
| 上涨 | 5.3 |
| 下跌 | 3.1 |
| 震荡 | 1.8 |

逐渐学会正确答案。

这就是接下来课程从：

“GPT怎么运行”

正式转向：

“GPT怎么学习”

的分界线。

---

## Day 9 最重要的一句话

> Token Embedding 告诉 Transformer“这个 Token 是什么”，Position Information 告诉 Transformer“这个 Token 在哪里”；二者结合后，模型才拥有学习词序和上下文关系所需的信息。

如果压缩成最值得记住的一行代码：

```python
x = token_embedding(token_ids) + position_embedding(position_ids)
```

这行代码背后就是：

```text
语义 + 位置 = Transformer Input
```

Day9 到这里完整结束。

---

## 预告：Day 10

下一课严格按照我们的 80 天正式课程：

**Day 10：Logits、Softmax、Cross Entropy 与 Loss**

Day10 会非常重要，因为我们第一次真正回答：

模型为什么会“学会”？

我们会从一个只有三个 Token 的例子开始，亲手计算：

```text
Logits → Probability → Cross Entropy → Loss
```

然后用 PyTorch 验证手算结果，最后把 Loss 接到我们现在这个 GPT Backbone 后面，为后面真正训练 MiniGPT 做准备。
