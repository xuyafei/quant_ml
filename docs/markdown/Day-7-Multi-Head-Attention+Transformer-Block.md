# Day 7：Multi-Head Attention + Transformer Block

前 6 天我们已经把 Transformer 最核心的零件拆得差不多了：

- Day3：Embedding
- Day4：Tokenizer
- Day5：Self-Attention
- Day6：Causal Mask

今天要做两件真正关键的事：

1. 把单头 Attention 升级成 Multi-Head Attention
2. 把 Attention、残差连接、LayerNorm、FFN 组装成 Transformer Block

也就是说，今天结束以后，你第一次能真正看懂这句话：

```python
class TransformerBlock(nn.Module):
```

而且不是“知道它叫什么”，而是知道里面每一层为什么存在。

---

## 一、为什么单头 Attention 还不够

昨天我们有：

```
一个 Query
↓
和所有 Key 比较
↓
得到 Attention
```

问题是：

**一个 Attention Head 只能学习一套“关注方式”。**

但语言里的关系有很多种。

例如一句话：

> 贵州茅台发布年报，公司净利润同比增长18%，但经营现金流下降。

模型可能需要同时关注：

- 关系1：贵州茅台 ↔ 公司
- 关系2：净利润 ↔ 增长18%
- 关系3：经营现金流 ↔ 下降
- 关系4：增长 ↔ 但 ↔ 下降

如果只有一个 Attention Head：

```
所有关系
↓
挤在同一个 Attention 空间里
```

表达能力有限。

于是 Transformer 使用：

**Multi-Head Attention**

---

## 二、Multi-Head Attention 的直觉

假设我们有 4 个 Head。

每个 Head 可以学不同的关注方式：

- Head 1：关注主体关系
- Head 2：关注时间关系
- Head 3：关注因果关系
- Head 4：关注情绪/转折关系

比如：

> 公司净利润增长，但是现金流下降

可能：

- Head1：公司 → 净利润
- Head2：净利润 → 增长
- Head3：但是 → 现金流下降
- Head4：增长 ↔ 下降

注意：

这些 Head 的具体含义不是人工规定的。

而是训练中自动学出来。

我们只能事后分析它可能在关注什么。

---

## 三、为什么叫 Multi-Head

Day5 我们做的是：

```
Embedding Dim = 8
```

一个 Attention：

Q / K / V

都是：

8维

那么：

```
Head Dim = 8 / 2 = 4
```

于是：

- Head1：4维
- Head2：4维

分别做 Attention。

最后：

```
Head1 Output
+
Head2 Output
```

不是直接相加，而是：

**Concat**

拼接回来：

```
4 + 4 = 8维
```

---

## 四、数据 Shape 怎么变化

这一部分一定要理解。

假设输入：

- Batch Size = 2
- Sequence Length = 4
- Embedding Dim = 8
- Head Num = 2

输入：

```
X Shape = [2, 4, 8]
```

经过 Q：

```
Q = [2, 4, 8]
```

然后拆 Head：

```
[2, 4, 8]
↓
[2, 4, 2, 4]
```

这里分别是：

- Batch
- Sequence
- Head
- HeadDim

为了方便矩阵计算，再变成：

```
[2, 2, 4, 4]
```

也就是：

- Batch
- Head
- Sequence
- HeadDim

这会是以后 Transformer 里最常见的 Shape。

---

## 五、为什么要 transpose

假设：

`Q.shape`

最初是：

```
[B, T, C]
```

也就是：

- Batch
- Token
- Channel

拆头后：

```
[B, T, H, D]
```

但我们希望：

每个 Head 独立做 Attention

所以变成：

```
[B, H, T, D]
```

这样：

```python
Q @ K.transpose(-2, -1)
```

就会在每个 Head 内分别进行。

---

## 六、Multi-Head Attention 的完整 Shape

假设：

- B = 2
- T = 4
- C = 8
- H = 2
- D = 4

那么：

```
X
[2,4,8]

↓ Linear

Q K V
[2,4,8]

↓ split heads

[2,4,2,4]

↓ transpose

[2,2,4,4]
```

计算：

```
Q @ Kᵀ
```

得到：

```
[2,2,4,4]
```

解释：

- 2个样本
- 2个Head
- 每个Head：4个Token × 4个Token

然后：

```
Attention @ V
```

还是：

```
[2,2,4,4]
```

最后 transpose 回：

```
[2,4,2,4]
```

再 reshape：

```
[2,4,8]
```

所以输入输出维度一致。

这一点特别重要：

**Multi-Head Attention**

输入：

```
[B,T,C]
```

输出：

```
[B,T,C]
```

---

## 七、今天第一个实践：手写 Multi-Head Attention

创建：`day7_multi_head_attention.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads,
        causal=True
    ):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal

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

        self.out_proj = nn.Linear(
            embed_dim,
            embed_dim
        )


    def forward(self, x):

        B, T, C = x.shape

        # ----------------
        # 1. 生成 Q K V
        # ----------------

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 当前：
        # [B, T, C]

        # ----------------
        # 2. 拆分 Head
        # ----------------

        Q = Q.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        )

        K = K.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        )

        V = V.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        )

        # [B,T,H,D]
        # ->
        # [B,H,T,D]

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # ----------------
        # 3. Attention Score
        # ----------------

        scores = (
            Q @ K.transpose(-2, -1)
        )

        scores = (
            scores /
            math.sqrt(self.head_dim)
        )

        # ----------------
        # 4. Causal Mask
        # ----------------

        if self.causal:

            mask = torch.triu(
                torch.ones(
                    T,
                    T,
                    device=x.device
                ),
                diagonal=1
            ).bool()

            scores = scores.masked_fill(
                mask,
                float("-inf")
            )

        # ----------------
        # 5. Softmax
        # ----------------

        weights = F.softmax(
            scores,
            dim=-1
        )

        # ----------------
        # 6. 加权 V
        # ----------------

        output = weights @ V

        # 当前：
        # [B,H,T,D]

        # ----------------
        # 7. 拼回 Embedding
        # ----------------

        output = output.transpose(
            1,
            2
        )

        # [B,T,H,D]

        output = output.contiguous().view(
            B,
            T,
            C
        )

        # [B,T,C]

        # ----------------
        # 8. 最终线性层
        # ----------------

        output = self.out_proj(
            output
        )

        return output, weights
```

测试：

```python
torch.manual_seed(42)

x = torch.randn(
    2,
    4,
    8
)

attention = MultiHeadSelfAttention(
    embed_dim=8,
    num_heads=2
)

output, weights = attention(x)

print("Input:")
print(x.shape)

print("Output:")
print(output.shape)

print("Attention Weights:")
print(weights.shape)
```

应该得到：

```
Input:
torch.Size([2, 4, 8])

Output:
torch.Size([2, 4, 8])

Attention Weights:
torch.Size([2, 2, 4, 4])
```

这三个 Shape 建议你背下来：

- Input：`[B,T,C]`
- Output：`[B,T,C]`
- Attention：`[B,H,T,T]`

---

## 八、为什么最后还有 out_proj

你可能会问：

已经：

Head1 / Head2 / Head3 / ...

拼接成：

Embedding Dim

为什么还要：

```python
self.out_proj
```

因为不同 Head 独立学到了不同信息。

拼接以后，我们希望模型：

重新混合不同 Head 的信息

所以：

```
Head1
Head2
Head3
...
↓
Concat
↓
Linear
↓
重新融合
```

这就是：

**out_proj**

---

## 九、Attention 结束了吗？

还没有。

真实 Transformer Block 不只有 Attention。

一个标准 Transformer Block 里还有：

- Attention
- Feed Forward Network
- Residual Connection
- LayerNorm

---

## 十、Feed Forward Network 是什么

Transformer 每个 Block 里面通常都有一个 MLP。

例如：

```
Embedding Dim = 768
```

FFN 可能：

```
768
↓
3072
↓
768
```

也就是：

```python
Linear(768, 3072)
GELU()
Linear(3072, 768)
```

你可能会问：

Attention 都已经这么强了，为什么还需要 MLP？

因为 Attention 主要负责：

**Token 和 Token 之间的信息交换**

而 FFN 负责：

**每个 Token 自己内部做非线性变换**

非常重要。

---

## 十一、Attention 和 FFN 的分工

可以这样理解：

- Attention = 和别人交流
- FFN = 自己消化思考

例如：

> 贵州茅台 净利润 增长

Attention：

```
净利润
↓
获取“贵州茅台”和“增长”的信息
```

FFN：

把获得的信息进一步非线性加工

所以：

- Attention 负责“关系”
- FFN 负责“变换”

---

## 十二、为什么 FFN 中间维度通常更大

例如：

```
768
↓
3072
↓
768
```

这相当于：

```
先扩展表达空间
↓
做非线性变换
↓
再压缩回来
```

经典 Transformer 常见：

```
FFN Dim ≈ 4 × Embedding Dim
```

例如：

```
768 × 4 = 3072
```

现代模型比例会变化，但基本思想一致。

---

## 十三、为什么不用 ReLU，而经常使用 GELU

早期神经网络常用：

ReLU

Transformer 里常见：

GELU

GELU：

**Gaussian Error Linear Unit**

直觉上：

ReLU 比较硬：

```
x < 0 → 直接0
```

GELU 更平滑。

现在很多 Transformer 还会使用：

SwiGLU

但现在不用展开。

课程里先掌握：

```
Linear
↓
GELU
↓
Linear
```

即可。

---

## 十四、第二个关键概念：Residual Connection

Residual：

**残差连接**

写成：

```python
x = x + attention(x)
```

非常简单。

但是极其重要。

结构：

```
      ┌─────────────┐
      │             │
x ────┼→ Attention ─┼→ +
      │             │
      └─────────────┘
```

也就是说：

原始 x + Attention 结果

---

## 十五、为什么需要残差连接

假设网络有：

100层

如果每层都完全重新计算：

```
Layer1
↓
Layer2
↓
Layer3
↓
...
```

训练会很困难。

Residual 给模型提供一条：

**高速公路**

信息可以直接：

```
x
↓
下一层
```

而 Attention 只学习：

需要补充什么

所以：

```
新表示 = 旧表示 + 模型学到的修正
```

---

## 十六、从数学上理解 Residual

没有 Residual：

```
y = F(x)
```

有 Residual：

```
y = x + F(x)
```

模型不必重新学习：

完整的 y

只需要学习：

`y - x`

也就是：

变化量

这就是：

**Residual**

---

## 十七、第三个关键概念：LayerNorm

LayerNorm：

**Layer Normalization**

作用：

把神经网络中间数据控制到比较稳定的数值范围。

假设某 Token 的表示：

```
[1000, -800, 500, 300]
```

另一层可能：

```
[0.01, 0.02, -0.03, 0.01]
```

层与层之间数值分布变化特别大，会让训练困难。

LayerNorm 会：

```
减均值
↓
除标准差
↓
缩放
↓
平移
```

让网络更加稳定。

---

## 十八、LayerNorm 和我们量化里的标准化很像

你已经学过：

Z-Score

公式：

\[
z=\frac{x-\mu}{\sigma}
\]

LayerNorm 也有类似的标准化思想。

但它是在：

神经网络内部

对特征维度进行 normalization。

所以你可以把它理解成：

> 神经网络内部自动做的一种动态标准化。

---

## 十九、Transformer Block 的完整结构

现在零件齐了：

```
Input
↓
LayerNorm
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
Output
```

这个结构通常叫：

**Pre-Norm Transformer**

现代 LLM 中很常见。

公式：

```
x = x + Attention(LayerNorm(x))

x = x + FFN(LayerNorm(x))
```

把这两句话记住。

---

## 二十、为什么是 Pre-Norm

有两种：

- Post-Norm
- Pre-Norm

Post-Norm：

```
x
↓
Attention
↓
Residual
↓
LayerNorm
```

Pre-Norm：

```
x
↓
LayerNorm
↓
Attention
↓
Residual
```

现代大模型大量采用类似 Pre-Norm 的设计，因为训练深层模型通常更稳定。

我们课程也采用：

**Pre-Norm**

---

## 二十一、今天最重要的实践：Transformer Block

创建：`day7_transformer_block.py`

完整代码：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads
    ):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = (
            embed_dim // num_heads
        )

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

        self.out_proj = nn.Linear(
            embed_dim,
            embed_dim
        )


    def forward(self, x):

        B, T, C = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q = Q.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        K = K.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        V = V.view(
            B,
            T,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        scores = (
            Q @ K.transpose(-2, -1)
        )

        scores = (
            scores /
            math.sqrt(self.head_dim)
        )

        mask = torch.triu(
            torch.ones(
                T,
                T,
                device=x.device
            ),
            diagonal=1
        ).bool()

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        weights = F.softmax(
            scores,
            dim=-1
        )

        output = weights @ V

        output = output.transpose(
            1,
            2
        ).contiguous()

        output = output.view(
            B,
            T,
            C
        )

        output = self.out_proj(
            output
        )

        return output


class FeedForward(nn.Module):

    def __init__(
        self,
        embed_dim,
        hidden_dim
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                embed_dim,
                hidden_dim
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                embed_dim
            )
        )


    def forward(self, x):

        return self.net(x)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        self.attention = (
            MultiHeadSelfAttention(
                embed_dim,
                num_heads
            )
        )

        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        self.ffn = FeedForward(
            embed_dim,
            ff_dim
        )


    def forward(self, x):

        # Attention + Residual

        x = (
            x
            +
            self.attention(
                self.norm1(x)
            )
        )

        # FFN + Residual

        x = (
            x
            +
            self.ffn(
                self.norm2(x)
            )
        )

        return x
```

测试：

```python
torch.manual_seed(42)

batch_size = 2
seq_len = 8
embed_dim = 32

x = torch.randn(
    batch_size,
    seq_len,
    embed_dim
)

block = TransformerBlock(
    embed_dim=32,
    num_heads=4,
    ff_dim=128
)

output = block(x)

print(
    "Input shape:",
    x.shape
)

print(
    "Output shape:",
    output.shape
)
```

应该：

```
Input shape:
torch.Size([2, 8, 32])

Output shape:
torch.Size([2, 8, 32])
```

注意一个关键规律：

**Transformer Block 前后 Shape 不变。**

这意味着：

```
Block
↓
Block
↓
Block
↓
Block
```

可以非常容易地堆起来。

---

## 二十二、为什么 GPT 可以有几十层甚至上百层

因为：

```
输入
[B,T,C]

↓

Transformer Block

↓

输出
[B,T,C]
```

Shape 不变。

所以可以：

```python
blocks = nn.Sequential(
    TransformerBlock(...),
    TransformerBlock(...),
    TransformerBlock(...),
    TransformerBlock(...)
)
```

不断堆叠。

比如：

```
Block 1
↓
Block 2
↓
Block 3
↓
...
↓
Block N
```

模型就越来越深。

---

## 二十三、今天实践升级版：堆一个 Mini Transformer

创建：`day7_mini_transformer.py`

我们直接复用上面的 TransformerBlock。

```python
class MiniTransformer(nn.Module):

    def __init__(
        self,
        embed_dim=32,
        num_heads=4,
        ff_dim=128,
        num_layers=4
    ):
        super().__init__()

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


    def forward(self, x):

        for block in self.blocks:

            x = block(x)

        x = self.final_norm(x)

        return x


model = MiniTransformer(
    embed_dim=32,
    num_heads=4,
    ff_dim=128,
    num_layers=4
)

x = torch.randn(
    2,
    16,
    32
)

output = model(x)

print(
    "Input:",
    x.shape
)

print(
    "Output:",
    output.shape
)
```

运行：

```
Input:
[2,16,32]

Output:
[2,16,32]
```

到这里，你已经亲手写出了：

**4 层 Mini Transformer。**

但是它现在还不能预测文字。

为什么？

因为缺：

- Tokenizer
- Embedding
- Position Embedding
- Output Head
- Loss

这些会在接下来的课程加进去。

---

## 二十四、现在来看真正 GPT 的雏形

目前我们的模型：

```
Token
↓
Embedding
↓
Transformer Block
↓
Transformer Block
↓
Transformer Block
↓
...
```

但 GPT 完整架构大概是：

```
Token IDs
     ↓
Token Embedding
     +
Position Embedding
     ↓

Transformer Block
     ↓
Transformer Block
     ↓
Transformer Block
     ↓
...
     ↓

LayerNorm
     ↓

Linear
     ↓

Vocabulary Logits
     ↓

Softmax
     ↓

下一个 Token
```

现在你应该第一次觉得：

GPT 好像已经没那么神秘了。

因为其中的大部分东西，我们已经自己写过。

---

## 二十五、还有一个关键东西没讲：Position

Attention 有一个天然问题。

看：

> 我 喜欢 AI

和：

> AI 喜欢 我

如果只看 Token 集合：

- 我
- 喜欢
- AI

是一样的。

Self-Attention 本身没有天然的循环结构去告诉模型：

- 谁在第1位
- 谁在第2位
- 谁在第3位

所以必须加入：

**Position Information**

也就是：

**Positional Encoding / Position Embedding**

这会是接下来非常重要的一课。

---

## 二十六、和量化结合：Multi-Head 为什么有价值

以后如果我们处理一条公告：

> 公司预计2026年度营业收入增长35%，但受原材料涨价影响，净利润预计下降15%。

不同 Head 可以从不同角度捕捉关系。

比如粗略想象：

- Head1：公司 ↔ 营业收入 ↔ 增长35%
- Head2：原材料 ↔ 涨价
- Head3：净利润 ↔ 下降15%
- Head4：但 ↔ 前后转折关系

然后模型综合判断：

收入增长

但是

利润下降

最终可能：

事件情绪：偏负面

这比：

关键词“增长”出现 = 利好

聪明得多。

---

## 二十七、再往未来一步看：量化文本因子

最终我们的系统可以：

```
公告
新闻
研报

↓ Transformer

文本Embedding

↓

情绪分数
事件类型
置信度

↓

构造文本因子

↓

PE
PB
ROE
Momentum
文本情绪
公告事件
新闻热度

↓

CatBoost / MLP

↓

未来收益预测
```

所以你现在学习 Transformer，不只是为了以后调 ChatGPT API。

更重要的是理解：

> NLP 模型怎么把文本转化成可被量化程序使用的信号。

---

## 二十八、今日作业

1. 为什么需要 Multi-Head Attention？

2. 如果：`Embedding Dim = 768`，`Head Num = 12`，每个 Head 的维度是多少？

3. 输入：`[B=32,T=128,C=768]`，12 Head 拆分以后 Q 的 Shape 是多少？

4. FFN 在 Transformer 中起什么作用？

5. Residual Connection 为什么重要？

6. LayerNorm 和普通数据标准化有什么相似之处？

7. 为什么 Transformer Block 可以连续堆很多层？

8. Transformer Block 中，Attention 和 FFN 分别负责什么？

---

## 二十九、作业参考答案

### 1

因为一个 Attention Head 只有一套注意力表示。

多个 Head 可以在不同子空间学习不同类型的关系。

最后把多个 Head 的信息融合，增强模型表达能力。

---

### 2

```
768 / 12 = 64
```

所以：

`Head Dim = 64`

### 3

最开始：

```
Q = [32,128,768]
```

拆 Head：

```
[32,128,12,64]
```

transpose 后：

```
[32,12,128,64]
```

这就是实际进行 Multi-Head Attention 时常见的 Shape。

---

### 4

FFN 对每个 Token 的表示进行：

非线性变换

Attention 主要负责 Token 之间交流。

FFN 负责每个 Token 对得到的信息进一步处理。

---

### 5

Residual：

```
y = x + F(x)
```

可以：

- 保留原始信息
- 促进梯度传播
- 使深层网络更容易训练

同时让网络主要学习：

“应该修改多少”

而不是每层都重新构造完整表示。

---

### 6

两者都有类似思想：

- 减均值
- 除标准差

目的都是稳定数值分布。

但 LayerNorm 是模型内部针对每个样本/Token 的特征维度进行 normalization，而且还有可学习的缩放和平移参数。

---

### 7

因为每一个 Transformer Block：

输入：

```
[B,T,C]
```

输出：

```
[B,T,C]
```

Shape 保持不变。

因此可以直接：

```
Block1
↓
Block2
↓
Block3
...
```

连续堆叠。

---

### 8

可以记成一句非常形象的话：

- Attention：和别人交流
- FFN：自己思考

更严格地说：

- Attention → 跨 Token 信息聚合
- FFN → 每个 Token 的非线性特征变换

---

## 三十、今日实践建议

Day7 建议你至少真正运行两个程序：

```
day7/
├── day7_multi_head_attention.py
├── day7_transformer_block.py
└── day7_mini_transformer.py
```

其中今天最重要的是：

`day7_transformer_block.py`

建议你打断点观察这几个 Shape：

- x
- Q
- Q 拆 Head 后
- scores
- weights
- attention output
- FFN output
- 最终 output

尤其确保自己能不看答案推出来：

```
[B,T,C]
↓
[B,H,T,D]
↓
[B,H,T,T]
↓
[B,H,T,D]
↓
[B,T,C]
```

如果这个 Shape 流程真正吃透，后面看 Hugging Face、PyTorch Transformer、GPT 源码会轻松非常多。

---

## Day 7 最重要的一句话

> Multi-Head Attention 让模型从多个角度建立 Token 间的关系，而 Transformer Block 通过 Attention + FFN + Residual + LayerNorm，把这种关系建模变成可以不断堆叠的深层网络。

现在 7 天已经拼出：

```
文本
↓
Tokenizer                  Day4
↓
Token ID
↓
Embedding                  Day3
↓
Multi-Head Attention       Day5-7
↓
Causal Mask                Day6
↓
Residual
↓
LayerNorm
↓
FFN                        Day7
↓
Transformer Block
↓
Transformer Block
↓
...
↓
GPT 雏形
```

---

## 预告：Day 8

下一课 Day8，我们会补上最后一个非常关键的拼图：

**Position Embedding + 从 Transformer 到 Mini GPT**

然后我们会第一次把：

- Token Embedding
- Position Embedding
- Transformer Blocks
- Linear Head

真正组装成一个能够输出：

Vocabulary Logits

的 Mini GPT 模型。

从 Day8 开始，我们就不再只是“实现 Transformer 组件”，而开始真正朝着自己训练一个小语言模型走。
